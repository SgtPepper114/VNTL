"""Deterministic tests for streaming ASR, Windows memory pressure and Qt geometry.

Only synthetic NumPy samples and simulated recognizers/window handles are used.
"""
from __future__ import annotations

import base64
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PyQt6.QtCore import QRect

import screenshot_service as screens
import voice_worker as worker
from voice_worker import RATE
import whisper_local


class AudioWindowTests(unittest.TestCase):
    def test_only_boost_quiet_live_audio_and_never_clip_transients(self):
        audio = worker._LiveAudio()
        normal = np.array([0., -.7, .4], dtype=np.float32)
        silent = np.zeros(RATE, dtype=np.float32)
        quiet = np.full(512, -.001, dtype=np.float32)
        self.assertIs(audio.vad_input(silent), silent)
        np.testing.assert_allclose(audio.vad_input(quiet), quiet * 16)
        self.assertIs(audio.vad_input(normal), normal)
        # No rapid jump in gain in the middle of a normal utterance.
        self.assertIs(audio.vad_input(quiet), quiet)
        # Even after a loud game effect, restore gain within a second of
        # continuous quiet speech, without requiring an all-zero buffer.
        for _ in range(RATE // 512):
            recovered = audio.vad_input(quiet)
        self.assertGreater(np.max(np.abs(recovered)), .01)
        self.assertIs(audio.vad_input(normal), normal)
        np.testing.assert_allclose(worker._LiveAudio.lift_quiet(quiet * 20), -.08)

    def test_owns_frame_views_and_limits_storage_to_ten_seconds(self):
        audio = worker._LiveAudio()
        values = np.zeros(RATE, dtype=np.float32)
        for i in range(16):
            values.fill(i)
            audio.append(i * RATE, values[:])
        values.fill(-1)
        self.assertIsNone(audio.span(0, 5 * RATE))
        self.assertEqual(sum(len(x) for _, x in audio.blocks), RATE * 10)
        np.testing.assert_array_equal(audio.span(15 * RATE, 16 * RATE)[-RATE:], 15)

    def test_replayed_region_never_returns_an_empty_array_or_rewinds_the_cache(self):
        audio = worker._LiveAudio()
        audio.append(0, np.ones(3 * RATE, dtype=np.float32))
        audio.span(RATE, 2 * RATE, commit=True)
        used = audio.used_until
        self.assertIsNone(audio.span(0, RATE, commit=True))
        self.assertIsNone(audio.span(RATE, used))
        self.assertEqual(audio.used_until, used)

    def test_draft_does_not_consume_samples_and_padding_never_replays_previous_cue(self):
        audio = worker._LiveAudio()
        ramp = np.arange(3 * RATE, dtype=np.float32)
        for at in range(0, len(ramp), 512):
            audio.append(at, ramp[at:at + 512])
        start, end = RATE, RATE * 3 // 2
        draft = audio.span(start, end)
        np.testing.assert_array_equal(draft, ramp[start - audio.BEFORE:end])
        self.assertEqual(audio.used_until, 0)
        final = audio.span(start, end, commit=True)
        np.testing.assert_array_equal(final, ramp[start - audio.BEFORE:end + audio.AFTER])
        following = audio.span(2 * RATE, 3 * RATE, commit=True)
        np.testing.assert_array_equal(following, ramp[end + audio.AFTER:])
        self.assertEqual(audio.used_until, len(ramp))  # Never wait for nonexistent lookahead.


class StreamingSpeechTests(unittest.TestCase):
    def setUp(self):
        self.vad = Mock(current_segment=SimpleNamespace(start=0))
        self.vad.empty.return_value = True
        self.vad.is_speech_detected.return_value = True
        self.recognizer = Mock()
        self.stream = self.recognizer.create_stream.return_value
        self.result = SimpleNamespace(event="", text="あの")
        self.stream.result = self.result
        self.gpu = Mock(silence_fingerprint="無音")
        self.events = []
        self.engine = worker.SpeechEngine(self.vad, self.recognizer, self.emit, whisper=self.gpu, live=True)

    def emit(self, kind, **fields):
        self.events.append(dict(type=kind, **fields))

    def test_low_signal_boosts_detector_preview_and_final_but_preserves_review_pcm(self):
        self.engine.review_buffer = True
        quiet = np.full(RATE, .002, dtype=np.float32)
        self.engine.feed(quiet)
        np.testing.assert_allclose(self.vad.accept_waveform.call_args.args[0], quiet * 16)
        np.testing.assert_allclose(self.stream.accept_waveform.call_args.args[1], quiet * 16)
        self.vad.empty.side_effect = [False, True]
        self.vad.front = SimpleNamespace(start=0, samples=quiet * 16)
        self.engine.finish()
        np.testing.assert_allclose(self.stream.accept_waveform.call_args.args[1], quiet * 16)
        cue = self.events[-1]
        self.assertEqual((cue["start"], cue["end"]), (0, 1000))
        self.assertEqual(base64.b64decode(cue["audio"]), np.rint(quiet * 32767).astype("<i2").tobytes())
        self.assertEqual(self.engine._live.peak, 0)

    def test_file_mode_leaves_quiet_samples_unchanged(self):
        file_engine = worker.SpeechEngine(self.vad, self.recognizer, self.emit)
        samples = np.full(512, .001, dtype=np.float32)
        file_engine.feed(samples)
        self.assertIs(self.vad.accept_waveform.call_args.args[0], samples)

    def test_draft_latency_frequency_and_duplicate_suppression(self):
        self.engine.feed(np.ones(RATE // 2))
        self.recognizer.decode_stream.assert_not_called()
        self.engine.feed(np.ones(RATE // 4))
        self.assertEqual(self.events, [dict(type="partial", text="あの")])
        for _ in range(4):
            self.engine.feed(np.ones(RATE // 4))
        self.assertEqual(len(self.events), 1)
        self.assertEqual(self.recognizer.decode_stream.call_count, 2)
        self.result.text = "あの、本当に"
        self.engine.feed(np.ones(RATE))
        self.assertEqual(self.events[-1], dict(type="partial", text=self.result.text))
        self.vad.is_speech_detected.return_value = False
        self.engine.feed(np.zeros(512))
        self.engine.feed(np.zeros(512))
        self.assertEqual(self.events[-1], dict(type="partial", text=""))
        self.assertEqual(len(self.events), 3)
        self.gpu.recognize.assert_not_called()

    def test_discontinuous_pts_discards_preview_and_cached_audio(self):
        self.engine.feed(np.ones(RATE), 0)
        self.engine.feed(np.full(RATE, .25), 4 * RATE)
        self.vad.reset.assert_called_once()
        self.assertEqual([x["text"] for x in self.events], ["あの", "", "あの"])
        np.testing.assert_array_equal(self.stream.accept_waveform.call_args.args[1], np.full(RATE, .25))
        self.engine.finish()
        self.assertEqual(self.events[-1]["text"], "")
        self.assertEqual(len(self.engine._live.blocks), 0)

    def test_padding_recovers_onset_without_changing_timestamps_or_enabling_short_gpu(self):
        ramp = np.arange(4 * RATE, dtype=np.float32)
        self.vad.is_speech_detected.return_value = False
        self.vad.empty.side_effect = [False, True]
        core_end = int(3.7 * RATE)
        self.vad.front = SimpleNamespace(start=RATE, samples=ramp[RATE:core_end])
        self.engine.feed(ramp, 2 * RATE)
        self.gpu.recognize.assert_not_called()
        np.testing.assert_array_equal(
            self.stream.accept_waveform.call_args.args[1],
            ramp[RATE - self.engine._live.BEFORE:core_end + self.engine._live.AFTER],
        )
        self.assertEqual(self.events, [dict(type="cue", text="あの", start=3000, end=5700)])

    def test_clip_review_buffer_encodes_only_the_confirmed_span(self):
        self.engine.review_buffer = True
        self.vad.is_speech_detected.return_value = False
        self.vad.empty.side_effect = [False, True]
        signal = np.linspace(-1.5, 1.5, 4 * RATE, dtype=np.float32)
        self.vad.front = SimpleNamespace(start=RATE, samples=signal[RATE:2 * RATE])
        self.engine.feed(signal)
        pcm = base64.b64decode(self.events[0]["audio"], validate=True)
        actual = np.frombuffer(pcm, dtype="<i2")
        span = signal[RATE - self.engine._live.BEFORE:2 * RATE + self.engine._live.AFTER]
        np.testing.assert_array_equal(actual, np.rint(np.clip(span, -1, 1) * 32767))

    def test_review_requires_an_authenticated_process_source(self):
        for args in (["--live"], ["--file", "movie.mkv"], [], ["--process", "1"]):
            with self.subTest(args=args), self.assertRaises(worker.SpeechError):
                worker.run(["--review-buffer", *args], Mock(), Mock())

    def test_completed_cue_replaces_preview_without_extra_empty_or_duplicate_events(self):
        speech = np.ones(RATE)
        self.engine.feed(speech)
        self.result.text = "あの、本当ですか？"
        self.vad.front = SimpleNamespace(start=0, samples=speech)
        self.vad.empty.side_effect = [False, True]
        self.engine.finish()
        self.assertEqual(self.events, [
            dict(type="partial", text="あの"),
            dict(type="cue", start=0, end=1000, text=self.result.text),
        ])

    def test_unusable_preview_or_non_speech_event_is_not_shown(self):
        self.result.text = "……"
        self.engine.feed(np.ones(RATE))
        self.result.text = "音楽"
        self.result.event = "<|BGM|>"
        self.engine.feed(np.ones(RATE))
        self.assertFalse(self.events)

    def test_file_mode_skips_live_cache_and_partial_decoding(self):
        engine = worker.SpeechEngine(self.vad, self.recognizer, self.emit, live=False)
        engine.feed(np.ones(RATE))
        self.assertIsNone(engine._live)
        self.recognizer.decode_stream.assert_not_called()
        self.assertEqual(self.events, [])

    def test_truncated_gpu_text_retries_the_unpadded_region_once(self):
        self.engine._partial = "まだ準備が終わっていません"
        full, core = np.zeros(4 * RATE), np.ones(3 * RATE)
        self.gpu.recognize.side_effect = ["字幕", "まだ準備が終わっていません。"]
        self.assertEqual(self.engine._recognize(full, core), "まだ準備が終わっていません。")
        self.assertEqual(self.gpu.recognize.call_count, 2)
        self.assertIs(self.gpu.recognize.call_args_list[0].args[0], full)
        self.assertIs(self.gpu.recognize.call_args_list[1].args[0], core)
        self.recognizer.decode_stream.assert_not_called()

    def test_both_gpu_attempts_rejected_recovers_with_cpu_on_padded_input(self):
        self.gpu.recognize.side_effect = ["無音", "繰り返し" * 5]
        full, core = np.zeros(4 * RATE), np.ones(3 * RATE)
        self.assertEqual(self.engine._recognize(full, core), "あの")
        self.assertIs(self.stream.accept_waveform.call_args.args[1], full)

    def test_runtime_gpu_failure_keeps_current_audio_and_disables_further_gpu_calls(self):
        for error in (RuntimeError, OSError, MemoryError):
            with self.subTest(reason=error.__name__):
                self.events.clear()
                gpu = Mock()
                gpu.recognize.side_effect = error()
                if error is MemoryError:
                    # Native teardown may fail under the same memory pressure.
                    gpu.close.side_effect = OSError()
                engine = worker.SpeechEngine(self.vad, self.recognizer, self.emit, whisper=gpu, live=True)
                for i in range(2):
                    full = np.full(4 * RATE, i)
                    self.assertEqual(engine._recognize(full), "あの")
                    self.assertIs(self.stream.accept_waveform.call_args.args[1], full)
                gpu.recognize.assert_called_once()
                self.assertEqual([(x["type"], x["stage"]) for x in self.events], [("status", "cpu_only")])
                self.assertIsNone(engine.whisper)
                gpu.close.assert_called_once()
                engine.close()
                gpu.close.assert_called_once()


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.sherpa = Mock()
        self.enterContext(patch.dict(sys.modules, sherpa_onnx=self.sherpa))
        self.reazon = self.enterContext(patch("speech_models.create_reazon"))
        self.gpu = self.enterContext(patch("whisper_local.create_whisper"))
        self.status = Mock()

    def test_low_commit_skips_native_load_and_uses_cpu_file_segmentation(self):
        with patch("whisper_local.low_commit_memory", return_value=True):
            engine = worker.create_engine(Path("models"), self.status, "whisper", live=False)
        self.reazon.assert_called_once()
        self.gpu.assert_not_called()
        self.assertIsNone(engine.whisper)
        self.assertIs(engine.recognizer, self.reazon.return_value)
        self.assertEqual(self.status.call_args.kwargs["stage"], "cpu_only")
        self.assertEqual(engine.max_seconds, 12)
        self.assertEqual(self.sherpa.VadModelConfig.return_value.silero_vad.max_speech_duration, 10.)

    def test_memory_is_checked_after_cpu_model_loading(self):
        def memory_probe():
            self.reazon.assert_called_once()
            self.gpu.assert_not_called()
            return False

        with patch("whisper_local.low_commit_memory", side_effect=memory_probe):
            engine = worker.create_engine(Path("models"), self.status, "whisper", live=True)
        self.assertIs(engine.whisper, self.gpu.return_value)
        self.assertEqual(self.sherpa.VadModelConfig.return_value.silero_vad.min_silence_duration, .58)
        self.assertIsNotNone(engine._live)
        self.assertEqual([s.kwargs["stage"] for s in self.status.call_args_list], ["gpu_init", "ready"])

    @unittest.skipUnless(sys.platform == "win32", "Windows commit accounting")
    def test_commit_threshold_uses_available_commit_not_free_physical_ram(self):
        gib = 1024 ** 3
        with patch.object(whisper_local.c, "WinDLL") as load:
            query = load.return_value.GlobalMemoryStatusEx

            def status(ptr):
                self.assertEqual(ptr._obj.size, 64)
                ptr._obj.avail_commit = free
                ptr._obj.avail_phys = physical
                return success

            query.side_effect = status
            for free, physical, success, expected in (
                    (3 * gib - 1, 8 * gib, 1, True),
                    (3 * gib, gib, 1, False),
                    (0, 0, 0, False)):
                self.assertEqual(whisper_local.low_commit_memory(), expected)


@unittest.skipUnless(sys.platform == "win32", "Windows application geometry")
class GameBoundsTests(unittest.TestCase):
    def setUp(self):
        self.target = self.enterContext(patch.object(screens, "process_target", return_value=(400, 1200)))
        self.find = self.enterContext(patch.object(screens, "_find_game_window", return_value=100))
        self.minimized = self.enterContext(patch.object(screens, "_window_is_minimized", return_value=False))
        self.rect = self.enterContext(patch.object(screens, "_client_screen_rect"))
        self.qt = self.enterContext(patch("PyQt6.QtGui.QGuiApplication"))
        self.grab = self.enterContext(patch.object(screens.ScreenshotService, "_capture_bound_image"))
        self.service = screens.ScreenshotService()
        self.service.set_pid(400)
        left = Mock()
        left.geometry.return_value = QRect(-1920, 0, 1280, 720)
        left.devicePixelRatio.return_value = 1.5
        right = Mock()
        right.geometry.return_value = QRect(0, 0, 1920, 1080)
        right.devicePixelRatio.return_value = 1.0
        self.qt.screens.return_value = [left, right]

    def test_mixed_dpi_preserves_native_negative_monitor_origin_and_scales_offsets(self):
        self.rect.return_value = (-1695, 270, 1200, 750)
        self.assertEqual(self.service.game_bounds(), QRect(-1770, 180, 800, 500))
        self.grab.assert_not_called()

    def test_spanning_window_uses_screen_with_largest_native_overlap(self):
        self.rect.return_value = (-100, 30, 900, 700)
        self.assertEqual(self.service.game_bounds(), QRect(-100, 30, 900, 700))
        self.rect.return_value = (3000, 3700, 640, 480)
        self.assertIsNone(self.service.game_bounds())

    def test_no_geometry_when_pid_recycled_or_window_is_minimized(self):
        self.target.return_value = (400, 1201)
        self.assertIsNone(self.service.game_bounds())
        self.find.assert_not_called()
        self.target.return_value = (400, 1200)
        self.minimized.return_value = True
        self.assertIsNone(self.service.game_bounds())
        self.rect.assert_not_called()
        self.grab.assert_not_called()


if __name__ == "__main__":
    unittest.main()
