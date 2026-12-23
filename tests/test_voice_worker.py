"""Local speech pipeline checks. No downloads, audio devices or API calls."""
from collections import deque
import hashlib
import io
import json
import os
from pathlib import Path
from queue import Empty
from types import SimpleNamespace
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch
import wave

import numpy as np

import voice_worker as voice


def asset(name, data):
    return voice.Asset(name, len(data), hashlib.sha256(data).hexdigest())


class SpeechModelsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "speech"
        tar = io.BytesIO()
        with tarfile.open(fileobj=tar, mode="w:bz2") as archive:
            for name, data in (("../escape", b"no"), ("tokens", b"words"), ("model", b"voice")):
                member = tarfile.TarInfo(voice.BUNDLE + "/" + name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        self.downloads = [b"vad", tar.getvalue()]
        self.enterContext(patch.multiple(
            voice, SILERO=asset("vad", b"vad"), TOKENS=asset("tokens", b"words"),
            MODEL=asset("model", b"voice"), ARCHIVE=asset("archive", tar.getvalue())))
        self.network = self.enterContext(patch.object(
            voice.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(self.downloads.pop(0))))
        self.stop = threading.Event()

    def install(self):
        voice.ensure_models(self.folder, self.stop, Mock())

    def test_pin_and_cache_and_extract_only_two_expected_files(self):
        self.install()
        self.install()
        self.assertEqual(self.network.call_count, 2)
        self.assertFalse((self.root / "escape").exists())
        self.assertEqual({f.name for f in self.folder.iterdir()}, {"model", "tokens", "vad"})
        self.assertTrue(voice.MODEL.valid(self.folder / "model"))

    def test_corrupt_archive_cannot_replace_cached_file(self):
        self.folder.mkdir()
        (self.folder / "model").write_bytes(b"voice")
        self.downloads[1] = self.downloads[1][::-1]
        with self.assertRaises(voice.SpeechError):
            self.install()
        self.assertEqual({f.name for f in self.folder.iterdir()}, {"model", "vad"})
        self.assertTrue(voice.MODEL.valid(self.folder / "model"))

    def test_cancellation_does_not_leave_partial_files(self):
        self.stop.set()
        with self.assertRaises(voice.Cancelled):
            self.install()
        self.assertEqual(list(self.folder.iterdir()), [])
        self.network.assert_not_called()


class FakeVad:
    def __init__(self):
        self.voices = deque()
        self.reset()

    def reset(self):
        self.size = 0

    def accept_waveform(self, samples):
        self.size += len(samples)

    def is_speech_detected(self):
        return self.size > 0

    def flush(self):
        if self.size:
            self.voices.append(SimpleNamespace(start=0, samples=[0.] * self.size))
            self.reset()

    def empty(self):
        return not self.voices

    @property
    def front(self):
        return self.voices[0]

    def pop(self):
        self.voices.popleft()


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.events = []
        self.result = SimpleNamespace(event="<|Speech|>", text="<|ja|> こんにちは。")
        self.rec = Mock()
        self.rec.create_stream.return_value.result = self.result
        self.engine = voice.SpeechEngine(FakeVad(), self.rec, self.emit)
        self.audio = SimpleNamespace(paInputOverflow=2, paContinue=0)

    def emit(self, kind, **data):
        self.events.append(dict(type=kind, **data))

    def cues(self):
        return [e for e in self.events if e["type"] == "cue"]

    def test_pts_gap_flush_and_eof(self):
        self.engine.feed(np.zeros(16000), 32000)
        self.engine.feed(np.zeros(8000), 80000)
        self.engine.finish()
        self.assertEqual(self.cues(), [
            dict(type="cue", start=2000, end=3000, text="こんにちは。"),
            dict(type="cue", start=5000, end=5500, text="こんにちは。"),
        ])

    def test_continuous_voice_is_split_without_waiting_forever(self):
        for i in range(230):
            self.engine.feed(np.zeros(512), 512 * i)
        self.assertEqual(len(self.cues()), 1)
        self.assertLess(self.cues()[0]["end"], 7100)

    def test_hybrid_uses_short_cpu_path_and_recovers_suspicious_whisper_text(self):
        self.result.event, self.result.text = "", "再認識"
        self.engine.whisper = Mock(silence_fingerprint="無音の出力")
        self.assertEqual(self.engine._recognize(np.zeros(voice.RATE)), "再認識")
        self.engine.whisper.recognize.assert_not_called()
        for output in ("", "……", "無音の出力", "繰り返す" * 4, "あ" * 100):
            self.engine.whisper.recognize.return_value = output
            self.assertEqual(self.engine._recognize(np.zeros(voice.RATE * 4)), "再認識")
        self.engine.whisper.recognize.return_value = "長いセリフ"
        self.assertEqual(self.engine._recognize(np.zeros(voice.RATE * 4)), "長いセリフ")
        gpu = self.engine.whisper
        self.engine.close()
        self.engine.close()
        gpu.close.assert_called_once()

    def test_ignore_event_tokens_music_and_empty_output(self):
        for event, text in [("<|BGM|>", "これは音楽"), ("<|Speech|>", "<|ja|> ……")]:
            self.result.event, self.result.text = event, text
            self.engine.feed(np.zeros(8000))
            self.engine.finish()
        self.assertFalse(self.cues())

    def test_file_decode_stereo_to_16khz_mono_and_flush_end(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "字幕.wav"
            with wave.open(str(path), "wb") as out:
                out.setnchannels(2)
                out.setsampwidth(2)
                out.setframerate(48000)
                out.writeframes(bytes(48000 * 4))
            voice.transcribe_file(path, self.engine, self.stop, self.emit)
        self.assertEqual(len(self.cues()), 1)
        self.assertEqual(self.cues()[0]["end"], 1000)
        self.assertEqual(self.rec.create_stream.return_value.accept_waveform.call_args.args[0], 16000)

    def test_never_fall_back_to_microphone(self):
        audio = MagicMock()
        api = audio.PyAudio.return_value.__enter__.return_value
        api.get_default_wasapi_loopback.return_value = {"isLoopbackDevice": False}
        with patch.dict(sys.modules, pyaudiowpatch=audio), self.assertRaises(voice.SpeechError):
            voice.transcribe_live(self.engine, self.stop, self.emit)
        api.open.assert_not_called()

    def test_loopback_is_bounded_and_stop_drains_existing_frames_only(self):
        q = voice.LoopbackQueue(self.audio, self.stop, limit=20)
        block = bytes(960 * 4)
        for i in range(21):
            with patch.object(voice.time, "monotonic", return_value=(i + 1) / 50):
                self.assertEqual(q.callback(block, 960, {}, 0), (None, self.audio.paContinue))
        self.assertTrue(q.skipped)
        self.stop.set()
        with patch.object(voice.time, "monotonic", return_value=0):
            voice._consume_live(Mock(), q, self.engine, 48000, 2, self.stop, self.emit)
        self.assertEqual(self.cues()[0]["end"], 400)
        q.callback(block, 960, {}, 0)
        self.assertTrue(q.frames.empty())

    def test_app_status_distinguishes_missing_silent_and_non_speech_audio(self):
        activity = voice._AppSignal(10)
        activity.update(12.9, self.emit)
        self.assertEqual(self.events, [])
        activity.update(13, self.emit)
        activity.update(15, self.emit)
        activity.update(16, self.emit, sound=False)
        activity.update(17, self.emit, sound=True)
        activity.update(18, self.emit, sound=True)
        activity.update(19, self.emit, sound=True, voiced=True)
        activity.update(20, self.emit, sound=True, voiced=True)
        self.assertEqual([e["text"] for e in self.events], [
            "未收到音频，请检查所选应用", "应用暂无声音，请检查游戏音量",
            "已收到声音，等待人声", "正在听写所选应用"])
        self.assertTrue(all(e["type"] == "status" and e["stage"] == "input" for e in self.events))

    def test_app_callback_pause_reports_once_and_resumes_in_the_same_session(self):
        q = voice.LoopbackQueue(None, self.stop)
        q.frames = Mock()
        q.frames.empty.return_value = True

        def packets():
            yield Empty
            yield Empty
            yield 5., b"\x10\x00" * 4800 * 2
            self.stop.set()
            yield Empty

        q.frames.get.side_effect = packets()
        with patch.object(voice.time, "monotonic", side_effect=[0., 3., 4., 5.1]):
            voice._consume_live(None, q, self.engine, 48000, 2, self.stop, self.emit)
        self.assertEqual([e["text"] for e in self.events if e["type"] == "status"],
                         ["未收到音频，请检查所选应用", "正在听写所选应用"])

    def test_silence_flush_and_disconnected_device(self):
        q = voice.LoopbackQueue(self.audio, self.stop)
        q.frames = Mock()
        q.frames.get.side_effect = [Empty, Empty]
        stream = Mock()
        stream.is_active.side_effect = [True, False]
        self.engine.feed(np.zeros(16000))
        with patch.object(voice.time, "monotonic", side_effect=[0, 2]), self.assertRaises(voice.SpeechError):
            voice._consume_live(stream, q, self.engine, 48000, 2, self.stop, self.emit)
        self.assertEqual(self.cues()[0]["end"], 1000)

    def test_no_network_for_invalid_input(self):
        with patch.object(voice, "ensure_models") as models:
            for args in ([], ["--file"], ["--file", "https://example.invalid/sound.wav"]):
                with self.assertRaises(voice.SpeechError):
                    voice.run(args, self.stop, self.emit)
            models.assert_not_called()

    def test_command_pipe_stop_or_eof(self):
        for content in (b"stop\n", b""):
            with self.subTest(content=content):
                stop = threading.Event()
                read, write = os.pipe()
                try:
                    listen = threading.Thread(target=voice._listen, args=(read, stop), daemon=True)
                    listen.start()
                    if content:
                        os.write(write, content)
                    else:
                        os.close(write)
                        write = None
                    self.assertTrue(stop.wait(1))
                    listen.join(1)
                    self.assertFalse(listen.is_alive())
                finally:
                    if write is not None:
                        os.close(write)
                    os.close(read)

    def test_json_protocol_sanitizes_internal_errors(self):
        def fail(args, stop, emit):
            emit("status", text="开始")
            raise RuntimeError("sensitive details")
        read, write = os.pipe()
        with patch.object(voice, "_pipe_fd", side_effect=[write, None]), patch.object(voice, "run", fail):
            try:
                self.assertEqual(voice.main(["--live"]), 1)
            finally:
                os.close(write)
        with os.fdopen(read, "rb") as result:
            lines = [json.loads(line) for line in result]
        self.assertEqual([item["type"] for item in lines], ["status", "error"])
        self.assertNotIn("sensitive details", str(lines))


if __name__ == "__main__":
    unittest.main()
