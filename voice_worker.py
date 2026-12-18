"""Isolated Japanese speech worker. JSON lines on stdout, stop on stdin.

Run as a child process so the speech wheel's ONNX Runtime never collides
with the OCR runtime. The worker loads no game profiles or API credentials.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request


RATE = 16000
WINDOW = 512
BASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
BUNDLE = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
MODEL_DIR = Path.home() / ".config" / "vntl" / "models" / "speech"


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    digest: str

    def valid(self, path: Path) -> bool:
        if not path.is_file() or path.stat().st_size != self.size:
            return False
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest() == self.digest


ARCHIVE = Asset(BUNDLE + ".tar.bz2", 163002883,
                "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e")
MODEL = Asset("model.int8.onnx", 239233841,
              "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51")
TOKENS = Asset("tokens.txt", 315894,
               "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc")
SILERO = Asset("silero_vad.onnx", 643854,
               "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6")


class SpeechError(Exception):
    """Only these fixed messages are shown, never raw exception text."""


class Cancelled(Exception):
    pass


def _copy_verified(source, asset, destination, stop, emit):
    path = destination / asset.name
    total = 0
    next_update = 0
    with path.open("wb") as out:
        while True:
            if stop.is_set():
                raise Cancelled
            chunk = source.read(256 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > asset.size:
                raise SpeechError("语音模型大小异常，已取消安装。")
            out.write(chunk)
            if total >= next_update and asset.size > 1000000:
                action = "下载" if asset == ARCHIVE else "解压"
                emit("status", text=f"正在{action}日语语音模型  {total * 100 // asset.size}%")
                next_update = total + 2 * 1024 * 1024
    if not asset.valid(path):
        raise SpeechError("语音模型校验失败，未使用该文件。请检查网络后重试。")
    return path


def _download(asset, folder, stop, emit):
    if stop.is_set():
        raise Cancelled
    emit("status", text=f"正在连接 GitHub 下载 {asset.name}…")
    with urllib.request.urlopen(BASE_URL + asset.name, timeout=30) as response:
        return _copy_verified(response, asset, folder, stop, emit)


def ensure_models(directory, stop, emit):
    """Install verified model files atomically, never extract arbitrary paths."""
    directory.mkdir(parents=True, exist_ok=True)
    if all(asset.valid(directory / asset.name) for asset in (MODEL, TOKENS, SILERO)):
        return
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        folder = Path(temp)
        if not SILERO.valid(directory / SILERO.name):
            _download(SILERO, folder, stop, emit).replace(directory / SILERO.name)
        if not all(asset.valid(directory / asset.name) for asset in (MODEL, TOKENS)):
            archive = _download(ARCHIVE, folder, stop, emit)
            emit("status", text="语音模型校验通过，正在解压…")
            missing = {f"{BUNDLE}/{a.name}": a for a in (MODEL, TOKENS)}
            with tarfile.open(archive, "r|bz2", bufsize=256 * 1024) as tar:
                for member in tar:
                    if stop.is_set():
                        raise Cancelled
                    asset = missing.pop(member.name, None)
                    if asset:
                        if not member.isfile() or member.size != asset.size:
                            raise SpeechError("语音模型包文件异常，请重新下载。")
                        with tar.extractfile(member) as source:
                            _copy_verified(source, asset, folder, stop, emit)
                    if not missing:
                        break
            if missing:
                raise SpeechError("语音模型包缺少必要文件。")
            for asset in (MODEL, TOKENS):
                (folder / asset.name).replace(directory / asset.name)


def create_engine(directory, emit):
    import sherpa_onnx as sherpa

    config = sherpa.VadModelConfig()
    config.silero_vad.model = str(directory / SILERO.name)
    config.silero_vad.min_silence_duration = .38
    config.silero_vad.min_speech_duration = .18
    config.silero_vad.max_speech_duration = 5.
    config.silero_vad.window_size = WINDOW
    config.sample_rate = RATE
    vad = sherpa.VoiceActivityDetector(config, buffer_size_in_seconds=30)
    recognizer = sherpa.OfflineRecognizer.from_sense_voice(
        model=str(directory / MODEL.name), tokens=str(directory / TOKENS.name),
        language="ja", use_itn=True, num_threads=4)
    return SpeechEngine(vad, recognizer, emit)


class SpeechEngine:
    def __init__(self, vad, recognizer, emit):
        self.vad = vad
        self.recognizer = recognizer
        self.emit = emit
        self.origin = None
        self.position = 0
        self.voiced = 0
        self.last_end = 0

    def feed(self, samples, pts=None):
        """Consume 16 kHz mono resampler output, preserving discontinuities."""
        if self.origin is None or (pts is not None and abs(pts - self.position) > RATE // 10):
            if self.origin is not None:
                self.finish()
                self.vad.reset()
            self.origin = self.position = pts or 0
        self.position += len(samples)
        self.vad.accept_waveform(samples)
        self.voiced = self.voiced + len(samples) if self.vad.is_speech_detected() else 0
        # Silence-based VAD can otherwise wait indefinitely during music.
        if self.voiced >= RATE * 7:
            self.vad.flush()
            self.voiced = 0
        self._drain()

    def finish(self):
        self.vad.flush()
        self.voiced = 0
        self._drain()

    def _drain(self):
        while not self.vad.empty():
            segment = self.vad.front
            samples = segment.samples
            begin = self.origin + segment.start
            self.vad.pop()
            start = max(self.last_end, round(begin * 1000 / RATE))
            end = round((begin + len(samples)) * 1000 / RATE)
            if end - start < 150:
                continue
            stream = self.recognizer.create_stream()
            stream.accept_waveform(RATE, samples)
            self.recognizer.decode_stream(stream)
            result = stream.result
            text = re.sub(r"<\|[^|]*\|>", "", result.text).strip()
            if text and result.event in ("", "<|Speech|>") and any(c.isalnum() for c in text):
                self.emit("cue", start=start, end=end, text=text)
                self.last_end = end


def _resampler():
    import av
    return av.AudioResampler(format="flt", layout="mono", rate=RATE, frame_size=WINDOW)


def _feed(engine, resampler, frame, offset=0):
    for converted in resampler.resample(frame):
        pts = converted.pts
        if pts is not None:
            pts = round(pts * converted.time_base * RATE) - offset
        engine.feed(converted.to_ndarray().ravel(), pts)


def transcribe_file(path, engine, stop, emit):
    import av
    if not path.is_file():
        raise SpeechError("找不到音视频文件。")
    with av.open(path, options={"protocol_whitelist": "file"}) as container:
        if not container.streams.audio:
            raise SpeechError("文件中没有可用的音轨。")
        offset = round((container.start_time or 0) * RATE / av.time_base)
        resampler = _resampler()
        next_update = 0
        for frame in container.decode(audio=0):
            if stop.is_set():
                break
            _feed(engine, resampler, frame, offset)
            if engine.position >= next_update:
                seconds = engine.position // RATE
                emit("status", text=f"正在识别音轨  {seconds // 60:02}:{seconds % 60:02}")
                next_update = engine.position + RATE * 10
        _feed(engine, resampler, None, offset)
    engine.finish()


class LoopbackQueue:
    """The PortAudio callback must never wait for ASR, Qt or stdout."""
    def __init__(self, audio, stop, limit=120):
        self.stop = stop
        self.audio = audio
        self.frames = Queue(maxsize=limit)
        self.skipped = False

    def callback(self, data, count, times, status):
        if status & self.audio.paInputOverflow:
            self.skipped = True
        if data and not self.stop.is_set():
            try:
                self.frames.put_nowait((time.monotonic(), data))
            except Full:
                self.skipped = True
        return None, self.audio.paContinue


def _consume_live(stream, queue, engine, rate, channels, stop, emit):
    import av
    import numpy as np
    resampler = _resampler()
    started = time.monotonic()
    cursor = 0
    paused = False
    while not stop.is_set() or not queue.frames.empty():
        try:
            stamp, data = queue.frames.get(timeout=.12)
        except Empty:
            if not stream.is_active() and not stop.is_set():
                raise SpeechError("系统播放设备已断开，请重新启动语音字幕。")
            # WASAPI may stop delivering callbacks when no application plays.
            if not paused and time.monotonic() - started - cursor / rate > .48:
                _feed(engine, resampler, None)
                engine.finish()
                resampler = _resampler()
                paused = True
            continue
        mono = np.frombuffer(data, dtype=np.int16).reshape(-1, channels).mean(axis=1, dtype=np.float32)
        mono /= 32768
        frame = av.AudioFrame.from_ndarray(mono.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = rate
        frame.time_base = Fraction(1, rate)
        actual = round((stamp - started) * rate) - len(mono)
        if actual > cursor + rate // 5:
            cursor = actual
        frame.pts = cursor
        cursor += len(mono)
        paused = False
        _feed(engine, resampler, frame)
        if queue.skipped:
            queue.skipped = False
            emit("status", text="识别负载较高，部分播放声音已跳过。")
    _feed(engine, resampler, None)
    engine.finish()


def transcribe_live(engine, stop, emit):
    import pyaudiowpatch as audio
    with audio.PyAudio() as api:
        device = api.get_default_wasapi_loopback()
        if not device or not device.get("isLoopbackDevice"):
            raise SpeechError("未找到默认播放设备的 WASAPI 回环。")
        rate = int(device["defaultSampleRate"])
        channels = int(device["maxInputChannels"])
        queue = LoopbackQueue(audio, stop)
        if stop.is_set():
            return
        with api.open(format=audio.paInt16, rate=rate, channels=channels, input=True,
                      input_device_index=device["index"], frames_per_buffer=rate // 50,
                      stream_callback=queue.callback) as stream:
            emit("status", text="正在识别默认播放设备的系统声音")
            _consume_live(stream, queue, engine, rate, channels, stop, emit)


def _pipe_fd(output):
    """Use inherited QProcess pipes even under pythonw and windowed PyInstaller."""
    fp = sys.stdout if output else sys.stdin
    if fp is not None:
        try:
            fd = fp.fileno()
            if fd >= 0:
                return fd
        except (ValueError, OSError):
            pass
    if sys.platform == "win32":
        import _winapi
        import msvcrt
        process = _winapi.GetCurrentProcess()
        handle = _winapi.GetStdHandle(-11 if output else -10)
        if handle:
            duplicate = _winapi.DuplicateHandle(process, handle, process, 0, False,
                                                 _winapi.DUPLICATE_SAME_ACCESS)
            flags = os.O_WRONLY if output else os.O_RDONLY
            return msvcrt.open_osfhandle(duplicate, flags | os.O_BINARY)
    return None


def _listen(fd, stop):
    # Avoid a buffered stdin lock in the daemon at interpreter shutdown.
    try:
        if sys.platform == "win32":
            # A blocking CRT read serializes other accesses to stdin (e.g.
            # library initialization) and can also deadlock interpreter exit.
            import _winapi
            import msvcrt
            pipe = msvcrt.get_osfhandle(fd)
            while not stop.wait(.05):
                available, _ = _winapi.PeekNamedPipe(pipe, 0)
                if available:
                    data, _ = _winapi.ReadFile(pipe, min(available, 256))
                    if not data or b"\n" in data:
                        break
        else:
            while True:
                data = os.read(fd, 256)
                if not data or b"\n" in data:
                    break
    except OSError:
        pass
    stop.set()


def run(args, stop, emit):
    live = args == ["--live"]
    if not live and (len(args) != 2 or args[0] != "--file"):
        raise SpeechError("用法为 --live 或 --file 文件路径。")
    if not live and not Path(args[1]).is_file():
        raise SpeechError("找不到音视频文件。")
    emit("status", text="正在检查本地语音模型…")
    try:
        ensure_models(MODEL_DIR, stop, emit)
    except (OSError, tarfile.TarError) as exc:
        raise SpeechError("无法安装语音模型，请检查 GitHub 网络连接和磁盘空间。") from exc
    if stop.is_set():
        return
    emit("status", text="正在加载本地语音识别…")
    engine = create_engine(MODEL_DIR, emit)
    if stop.is_set():
        return
    if live:
        try:
            transcribe_live(engine, stop, emit)
        except (LookupError, OSError) as exc:
            raise SpeechError("无法读取默认播放设备。请检查系统输出设备后重试。") from exc
    else:
        try:
            transcribe_file(Path(args[1]), engine, stop, emit)
        except (OSError, ValueError) as exc:
            raise SpeechError("音轨读取失败。请确认文件完好且格式受支持。") from exc


def main(args: list[str]) -> int:
    stop = threading.Event()
    stdout = _pipe_fd(True)
    if stdout is None:
        return 1

    def emit(kind, **fields):
        message = json.dumps({"type": kind, **fields}, ensure_ascii=False)
        line = (message + "\n").encode("utf-8")
        while line:
            line = line[os.write(stdout, line):]

    try:
        stdin = _pipe_fd(False)
        if stdin is not None and not os.isatty(stdin):
            threading.Thread(target=_listen, args=(stdin, stop), daemon=True).start()
        try:
            run(args, stop, emit)
        except Cancelled:
            pass
        except SpeechError as exc:
            emit("error", text=str(exc))
            return 1
        except Exception as exc:
            emit("error", text=f"本地语音识别失败（{type(exc).__name__}）。请检查依赖或重新启动字幕。")
            return 1
        emit("done")
        return 0
    except OSError:
        return 1
    finally:
        stop.set()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
