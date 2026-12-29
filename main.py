from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from runtime_bootstrap import preload_windows_runtime

preload_windows_runtime()

# Keep the local ASR runtime in its own process, independent of Qt and OCR.
if __name__ == "__main__" and sys.argv[1:2] == ["--voice-worker"]:
    from voice_worker import main as run_voice
    raise SystemExit(run_voice(sys.argv[2:]))

from PyQt6.QtCore import QLockFile
from PyQt6.QtWidgets import QApplication, QMessageBox
from async_scheduler import create_event_loop

from config import load_config, save_config
from context_manager import ContextManager
from translator import Translator
from overlay import OverlayWindow
from hooker import HookerService
from hotkeys import GlobalHotkeys
from controller import ControllerService
from controller_binding import binding_label
from fonts import initialize_fonts
from screenshot_service import ScreenshotService
from story_library import StoryLibrary, save_context_file
from manual_reader import ManualReader, ScreenCache
from summary_worker import BackgroundSummarizer
from observation_service import ObservationService

DATA_DIR = Path.home() / ".config" / "vntl"
AUTOSAVE_PATH = DATA_DIR / "contexts" / "自动保存.json"
logger = logging.getLogger("vntl")


def _setup_logging() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(DATA_DIR / "vntl.log", maxBytes=2 * 1024 * 1024,
                                  backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])


def check_provider_key(cfg, role: str) -> None:
    provider = getattr(cfg, role + "_provider")
    if provider != "ollama" and not getattr(cfg, provider + "_api_key", ""):
        raise RuntimeError("请先打开设置，填写所选模型供应商的 API Key。")


def friendly_error(exc: Exception) -> str:
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if status == 401 or "Authentication" in name:
        return "API 身份验证失败，请检查设置中的密钥。"
    if status == 402:
        return "API 余额不足，请检查模型账户余额。"
    if status == 429 or "RateLimit" in name:
        return "API 请求过于频繁或额度不足，请稍后重试。"
    if "Timeout" in name:
        return "模型响应超时，请重试。"
    if "Connection" in name:
        return "无法连接模型服务，请检查网络。"
    if status is not None:
        return f"模型接口返回 HTTP {status}，请检查模型名称和服务状态。"
    if type(exc) in (RuntimeError, ValueError) and str(exc) and len(str(exc)) < 180:
        return str(exc)
    return f"处理失败（{name}），请重试。"


def exclude_capture_windows(screenshots: ScreenshotService) -> None:
    """Exclude visible VNTL windows on the Qt thread, preserving visibility."""
    for window in QApplication.topLevelWidgets():
        if window.isVisible() and not screenshots.exclude_window(int(window.winId())):
            raise RuntimeError(screenshots.exclusion_error_text())


def translation_blocked_by_dialog(overlay: OverlayWindow | None = None) -> bool:
    return QApplication.activeModalWidget() is not None or (overlay is not None and overlay.settings_open)


async def capture_game(screenshots: ScreenshotService, overlay: OverlayWindow | None = None) -> str:
    """Capture on demand while keeping the overlay and its backdrop visible."""
    if translation_blocked_by_dialog(overlay):
        raise RuntimeError("请先关闭设置或文件选择窗口，再识屏翻译。")
    exclude_capture_windows(screenshots)
    return await asyncio.to_thread(screenshots.capture_for_text)


async def capture_observation(screenshots: ScreenshotService, overlay: OverlayWindow | None = None):
    """Keep Qt responsive and avoid hiding/showing windows in a capture loop."""
    if translation_blocked_by_dialog(overlay):
        raise RuntimeError("设置窗口打开时观察暂停，关闭后自动继续。")
    exclude_capture_windows(screenshots)
    return await asyncio.to_thread(screenshots.capture_frame)


def make_summary_worker(translator, overlay, cfg, context, autosave=None):
    def on_committed():
        if autosave is None:
            save_context_file(context, AUTOSAVE_PATH)
        else:
            autosave()
        overlay.update_context(context.summary, context.history)

    return BackgroundSummarizer(
        translator, context, on_committed,
        check_ready=lambda: check_provider_key(cfg, "summarizer"),
    )


async def input_loop(translator, overlay, hooker, screenshots, cfg, context, requests,
                     summaries=None, observer=None, autosave=None, manual=None):
    owns_worker = summaries is None
    summaries = summaries or make_summary_worker(translator, overlay, cfg, context, autosave)
    if autosave is None:
        def autosave():
            save_context_file(context, AUTOSAVE_PATH)
    try:
        summaries.request()  # Loaded memory may already meet the token threshold.
        await _process_inputs(translator, overlay, hooker, screenshots, cfg, context, requests,
                              summaries, observer, autosave, manual)
    finally:
        if owns_worker:
            await summaries.aclose()


async def _process_inputs(translator, overlay, hooker, screenshots, cfg, context, requests,
                          summaries, observer, autosave, manual):
    clipboard = QApplication.clipboard()
    cached_screen = manual.screen_cache if manual is not None else ScreenCache()
    last_clipboard = clipboard.text().strip()
    while True:
        command, text = "", ""
        try:
            command, text = requests.get_nowait()
        except asyncio.QueueEmpty:
            if hooker.is_attached:
                try:
                    hook_epoch = context.epoch
                    hook_generation = getattr(screenshots, "generation", None)
                    text = hooker.text_queue.get_nowait()
                    await asyncio.sleep(cfg.line_batch_window_ms / 1000)
                    if hook_epoch != context.epoch or hook_generation != getattr(screenshots, "generation", None):
                        continue
                    items = [text]
                    while not hooker.text_queue.empty():
                        items.append(hooker.text_queue.get_nowait())
                    text = "\n".join(items)
                    command = "hook"
                except asyncio.QueueEmpty:
                    pass
            if not command and cfg.clipboard_enabled:
                current = clipboard.text().strip()
                if current and current != last_clipboard and not overlay.memory_clipboard:
                    command, text = "text", current
                last_clipboard = current
        if not command:
            try:
                # A newly queued key press wakes us directly. The timeout only
                # polls legacy hook/clipboard sources; it never gates a press.
                command, text = await asyncio.wait_for(requests.get(), timeout=0.1)
            except TimeoutError:
                continue

        if command == "compact":
            summaries.request(force=True)
            continue

        if command == "screen" and observer is not None and cfg.observation_enabled:
            observer.request_display()
            continue

        if command == "screen":
            overlay.hide_retry_button()
        overlay.set_busy(True)
        operation_started = time.monotonic()
        logger.info("Translation operation started: command=%s", command)
        prepared = None
        operation_epoch = context.epoch
        operation_target = getattr(screenshots, "generation", None)

        def operation_current():
            return (context.epoch == operation_epoch
                    and getattr(screenshots, "generation", None) == operation_target)

        try:
            check_provider_key(cfg, "translator")
            if command == "screen":
                check_provider_key(cfg, "descriptor")
                logger.info("Translation stage: capture")
                image = await capture_game(screenshots, overlay)
                if not operation_current():
                    continue
                overlay.show()
                # An exact repeat can reuse the last committed result. A retry,
                # new target, changed settings or reloaded route must bypass it.
                screen_key = (operation_epoch, operation_target, hashlib.sha256(image.encode()).digest())
                last = context.history[-1] if context.history else None
                same_frame = cached_screen.matches(screen_key, last)
                if same_frame and last.en:
                    logger.info("Screen cache hit")
                    overlay.update_text(last.jp, last.en, replace_last=True)
                    overlay.show_retry_button(lambda t=last.jp: enqueue(requests, "retry", t),
                                              observation_id=last.observation_id)
                    continue
                cached_screen.bind(None, None)
                overlay.show_loading("正在识别日文与画面…")
                logger.info("Translation stage: read_screen")
                if same_frame:
                    # A corrected source was saved with the translation cleared.
                    text, scene = last.jp, last.scene_description
                elif manual is not None:
                    text, scene, prepared = await manual.read(image, operation_current)
                else:
                    text, scene = await translator.read_screen(image)
                if not operation_current():
                    continue
                if not text.strip():
                    overlay.show_error_text("", "当前画面没有识别到台词。请等待文字显示完整后重试。")
                    overlay.show_retry_button(lambda: enqueue(requests, "screen"), is_error=True)
                    continue
                context.current_scene_description = scene or None
            elif (cfg.screenshot_enabled and screenshots.is_attached and command != "retry"
                  and (command != "hook" or hooker.attached_pid == screenshots.selected_pid)):
                check_provider_key(cfg, "descriptor")
                logger.info("Translation stage: capture_context")
                image = await capture_game(screenshots, overlay)
                if not operation_current():
                    continue
                overlay.show_loading("正在读取场景…")
                logger.info("Translation stage: describe_scene")
                scene = await translator.describe_scene(image, text)
                if not operation_current():
                    continue
                context.current_scene_description = scene

            text = text.strip()
            if not text:
                continue
            # Repeating the same visible line replaces the previous translation.
            old_line = context.history[-1] if context.history and context.history[-1].jp == text else None
            replaced = old_line is not None
            overlay.show_loading()
            logger.info("Translation stage: translate")
            if prepared and prepared.strip():
                translated = prepared.strip()
                previous = (old_line.observation_id, old_line.revision) if old_line else None
                if not context.commit_manual(text, translated, context.current_scene_description, previous):
                    continue
            else:
                translated = await translator.translate(text, replace_last=replaced)
            if not operation_current():
                continue
            if not translated:
                raise RuntimeError("模型没有返回译文，请重试。")
            if observer is not None:
                observer.external_display()
            overlay.update_text(text, translated, replace_last=replaced)
            overlay.update_context(context.summary, context.history)
            autosave()
            last = context.history[-1] if context.history else None
            if command == "screen" and last:
                cached_screen.bind(screen_key, last)
            else:
                cached_screen.bind(None, None)
            overlay.show_retry_button(lambda t=text: enqueue(requests, "retry", t),
                                      observation_id=last.observation_id if last else None)
            summaries.request()
        except Exception as exc:
            if not operation_current():
                continue
            logger.warning("Translation operation failed: %s (HTTP %s)",
                           type(exc).__name__, getattr(exc, "status_code", None))
            overlay.show()
            overlay.show_error_text(text or "", friendly_error(exc))
            if text:
                overlay.show_retry_button(lambda t=text: enqueue(requests, "retry", t), is_error=True)
            elif command == "screen":
                overlay.show_retry_button(lambda: enqueue(requests, "screen"), is_error=True)
        finally:
            overlay.set_busy(False)
            logger.info("Translation operation finished: command=%s elapsed=%.3fs",
                        command, time.monotonic() - operation_started)


def enqueue(requests, command: str, text: str = "") -> None:
    # One pending command is enough; key repeat must not create a paid backlog.
    if requests.empty():
        requests.put_nowait((command, text))
        logger.info("Input queued: command=%s", command)


def clear_requests(requests):
    while not requests.empty():
        requests.get_nowait()


async def main() -> None:
    app = QApplication.instance()
    app.setQuitOnLastWindowClosed(False)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    instance_lock = QLockFile(str(DATA_DIR / "vntl.lock"))
    if not instance_lock.tryLock(0):
        QMessageBox.information(None, "VNTL 已启动", "程序已经在运行。可按 Ctrl+Alt+H 显示浮窗。")
        return
    try:
        cfg = load_config(strict=True)
    except ValueError:
        QMessageBox.warning(None, "无法读取 VNTL 设置", "请检查配置文件 config.json。为保留原设置，本次已停止启动。")
        instance_lock.unlock()
        return
    initialize_fonts(app, cfg)
    for provider, env_name in [("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY"),
                               ("google", "GOOGLE_API_KEY"), ("deepseek", "DEEPSEEK_API_KEY")]:
        if hasattr(cfg, provider + "_api_key") and not getattr(cfg, provider + "_api_key"):
            setattr(cfg, provider + "_api_key", os.environ.get(env_name, ""))
    if not cfg.google_api_key:
        cfg.google_api_key = os.environ.get("GEMINI_API_KEY", "")

    context = ContextManager(cfg.context_summarize_tokens, cfg.context_min_recent_lines)
    try:
        stories = StoryLibrary(context, cfg, AUTOSAVE_PATH.parent)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        logger.error("Failed to open story library: %s", type(exc).__name__)
        QMessageBox.warning(None, "无法载入剧情记忆", "请检查配置目录中的记忆文件。为保留原存档，这次没有启动翻译。")
        instance_lock.unlock()
        return
    translator = Translator(cfg, context)
    requests = asyncio.Queue(maxsize=1)
    hooker = HookerService()
    hooker.set_debounce(cfg.debounce_ms)
    hooker.start_server()
    screenshots = ScreenshotService()
    screenshots.threshold = cfg.scene_change_threshold
    screenshots.cooldown = cfg.scene_change_cooldown
    def request_screen():
        if translation_blocked_by_dialog(overlay):
            logger.info("Screen request skipped: dialog open")
        elif not cfg.observation_enabled and overlay.is_busy:
            logger.info("Screen request deferred: translation operation in progress")
        else:
            enqueue(requests, "screen")

    def request_controller_screen():
        if cfg.controller_enabled and not translation_blocked_by_dialog(overlay):
            logger.info("Controller translation requested: %s", binding_label(cfg.controller_binding))
            request_screen()

    def reset_route():
        overlay.stop_voice()
        clear_requests(requests)
        clear_requests(hooker.text_queue)
        observer.reset()
        overlay.reset_story_display()
        overlay.update_context(context.summary, context.history)

    def on_save(updated):
        summaries.cancel()
        if stories.title != updated.game_title:
            try:
                stories.switch(updated.game_title)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                logger.warning("Unable to switch story: %s", type(exc).__name__)
                updated.game_title = stories.title
                previous = updated.profiles.get(stories.title, {})
                updated.game_notes = previous.get("notes", "")
                updated.glossary = previous.get("terms", "")
                overlay.show_error_text("", "无法切换游戏，请检查目标记忆文件。已保留原作品。")
            else:
                # Do not let an old game's window or text stream populate the new title.
                screenshots.set_pid(None)
                hooker.set_enabled_streams([])
                if hooker.is_attached:
                    hooker.detach()
                reset_route()
                overlay.set_observation_status("等待选择游戏窗口")
        save_config(updated)
        translator.rebuild_clients()
        context.update_thresholds(updated.context_summarize_tokens, updated.context_min_recent_lines)
        overlay.update_game_title()
        overlay.update_shortcut_hints()
        overlay.set_screenshot_enabled(updated.screenshot_enabled)
        overlay.update_observation_controls()
        controller.configure(updated.controller_enabled, binding=updated.controller_binding)
        observer.configure()
        summaries.request()

    def export_context(path):
        try:
            stories.export(path)
        except (ValueError, OSError):
            overlay.show_error_text("", "导出失败，请选择「作品」自动存档目录以外的可写位置。")

    def load_context(path=None):
        try:
            stories.replace(path)
        except (ValueError, KeyError, TypeError, OSError):
            overlay.show_error_text("", "操作失败，已保留当前记忆。切换作品请使用游戏设置。")
            return False
        summaries.cancel()
        reset_route()
        summaries.request()
        return True

    def story_edited(original):
        # The edit is already on disk. Rebind the active page without resetting
        # the game, clearing the backlog, stopping voice, or starting a new call.
        summaries.cancel()
        clear_requests(requests)
        manual.memory_edited()
        observer.memory_edited()
        if original is not None and original.observation_id == overlay.retry_observation_id:
            updated = context.get_observation(original.observation_id)
            if updated is None or not updated.jp:
                overlay.hide_retry_button()
            else:
                if updated.en:
                    overlay.update_text(updated.jp, updated.en, replace_last=True)
                else:
                    overlay.show_error_text(updated.jp, "原文待译")
                overlay.show_retry_button(
                    lambda: observer.request_display(retry=True)
                    if cfg.observation_enabled and observer.current_id == updated.observation_id
                    else enqueue(requests, "retry", updated.jp), observation_id=updated.observation_id)

    overlay = OverlayWindow(
        cfg, on_save, export_context, load_context,
        load_context, lambda: enqueue(requests, "compact"), hooker, screenshots,
        stories=stories, on_story_edited=story_edited,
        request_screen_fn=request_screen, translator=translator,
    )
    summaries = make_summary_worker(translator, overlay, cfg, context, stories.save)

    def memory_changed():
        stories.save()
        overlay.update_context(context.summary, context.history)
        summaries.request()

    def display_observation(jp, zh, replace):
        overlay.show()
        overlay.update_text(jp, zh, replace_last=replace)
        overlay.show_retry_button(lambda t=jp: observer.request_display(retry=True)
                                  if cfg.observation_enabled else enqueue(requests, "retry", t),
                                  observation_id=observer.current_id)

    observer = ObservationService(
        cfg, context, translator,
        capture=lambda: capture_observation(screenshots, overlay),
        target_key=lambda: screenshots.generation if screenshots.is_attached else None,
        on_display=display_observation, on_memory=memory_changed,
        on_status=overlay.set_observation_status,
        can_display=lambda: not overlay.is_busy and not translation_blocked_by_dialog(overlay),
    )

    manual = ManualReader(cfg, context, translator, observer.inspect_manual)

    def target_changed():
        manual.reset()
        overlay.hide_retry_button()
        clear_requests(hooker.text_queue)
        overlay.voice_target_changed()
        observer.reset()
        clear_requests(requests)
        summaries.cancel()
        if screenshots.is_attached:
            if manual.enabled():
                observer.warm_manual()
            summaries.request()

    screenshots.on_target_changed = target_changed
    overlay.update_context(context.summary, context.history)
    overlay.show()
    hotkeys = GlobalHotkeys(app, request_screen, overlay.toggle_visible, overlay.translate_voice,
                            screen=cfg.screen_hotkey, voice=cfg.voice_hotkey)
    overlay.try_set_hotkeys = hotkeys.try_set_hotkeys
    controller = ControllerService(app, request_controller_screen,
                                   enabled=cfg.controller_enabled, binding=cfg.controller_binding)
    overlay.controller_status_fn = lambda: controller.status
    overlay.controller_service = controller
    if hotkeys.failed:
        overlay.show_error_text("", "快捷键被占用：" + "、".join(hotkeys.failed) + "。可使用浮窗按钮，翻译键可在设置中更改。")

    def on_exit():
        overlay.stop_voice(shutdown=True)
        observer.stop()
        summaries.stop()
        overlay.save_geometry_to_config()
        save_config(cfg)
        stories.save()
        hotkeys.close()
        controller.close()
        hooker.detach()
        instance_lock.unlock()

    app.aboutToQuit.connect(on_exit)
    logger.info("VNTL 日译中启动，模型 %s/%s", cfg.translator_provider, cfg.translator_model)
    try:
        observer.start()
        await input_loop(translator, overlay, hooker, screenshots, cfg, context, requests,
                         summaries, observer, stories.save, manual)
    finally:
        await observer.aclose()
        await summaries.aclose()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check-scheduler"]:
        from diagnostics import check_scheduler
        raise SystemExit(check_scheduler(sys.argv[2:]))
    if sys.argv[1:2] == ["--check-controller"]:
        from diagnostics import check_controller
        raise SystemExit(check_controller(sys.argv[2:]))
    if sys.argv[1:2] == ["--check-ocr"]:
        from diagnostics import check_ocr
        raise SystemExit(check_ocr(sys.argv[2:]))
    _setup_logging()
    app = QApplication(sys.argv)
    loop = create_event_loop(app)
    asyncio.set_event_loop(loop)
    with loop:
        try:
            loop.run_until_complete(main())
        except RuntimeError as exc:
            if "Event loop stopped before Future completed" not in str(exc):
                logger.exception("Startup failed")
                raise
