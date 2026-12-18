"""Exercise identity fences and routing without opening any audio endpoints."""
import os
import sys
import threading
import unittest
from unittest.mock import Mock, patch

import voice_worker as worker

if sys.platform == "win32":
    import process_audio as audio
    import screenshot_service


@unittest.skipUnless(sys.platform == "win32", "WASAPI")
class ProcessAudioTests(unittest.TestCase):
    def setUp(self):
        self.target = audio.process_target(os.getpid())
        self.stop = threading.Event()
        self.events = []

    def emit(self, kind, **data):
        self.events.append((kind, data))

    def test_process_identity_includes_actual_filetime(self):
        pid, created = self.target
        self.assertEqual(pid, os.getpid())
        self.assertGreater(created, 10**17)
        with patch.object(audio, "_activate") as activate, self.assertRaises(audio.ProcessEnded):
            audio.capture((pid, created + 1), self.stop, Mock(), Mock())
        activate.assert_not_called()

    def test_same_pid_cannot_follow_a_recycled_process(self):
        service = screenshot_service.ScreenshotService()
        service.on_target_changed = Mock()
        with patch.object(screenshot_service, "process_target", return_value=(20, 10)) as resolve:
            service.set_pid(20)
            self.assertEqual(service.audio_target(), (20, 10))
            service.set_pid(20)
            resolve.return_value = (20, 15)
            self.assertIsNone(service.audio_target())
            service.set_pid(20)
            self.assertEqual(service.audio_target(), (20, 15))
            self.assertEqual(service.on_target_changed.call_count, 2)
            service.set_pid(None)
            self.assertIsNone(service.audio_target())

    def test_activation_is_process_tree_inclusion_only(self):
        handler = audio._Handler(123)
        try:
            self.assertEqual((handler.params.type, handler.params.pid, handler.params.mode), (1, 123, 0))
            self.assertEqual((handler.blob.vt, handler.blob.size), (65, 12))
            self.assertEqual(audio.ct.sizeof(handler.blob), 24 if sys.maxsize > 2**32 else 16)
        finally:
            audio._drop_ref(handler.address)
        self.assertNotIn(handler.address, audio._handlers)

    def test_invalid_or_stale_process_never_activates_any_source(self):
        pid, created = self.target
        with patch.object(worker, "ensure_models") as prepare, patch.object(worker, "transcribe_live") as live:
            for fields in ([], ["0", "12"], ["1", "-2"], ["1", "x"], ["4294967297", "10"],
                           [str(pid), str(created + 1)], ["1", "2", "3"]):
                with self.subTest(fields=fields), self.assertRaises(worker.SpeechError):
                    worker.run(["--process", *fields], self.stop, self.emit)
            prepare.assert_not_called()
            live.assert_not_called()

    def test_worker_never_opens_system_on_failure(self):
        args = ["--process", *map(str, self.target)]
        with patch.object(worker, "ensure_models"), patch.object(worker, "create_engine"), \
                patch.object(worker, "transcribe_live") as live, \
                patch.object(audio, "capture", side_effect=OSError("private error")) as capture:
            with self.assertRaisesRegex(worker.SpeechError, "无法采集所选应用"):
                worker.run(args, self.stop, self.emit)
        self.assertEqual(capture.call_args.args[0], self.target)
        self.assertTrue(self.stop.is_set())
        live.assert_not_called()
        self.assertNotIn("private error", str(self.events))

    def test_app_exit_drains_only_queued_packets_and_releases_capture(self):
        def capture(target, stop, push, ready):
            ready()
            for _ in range(10):
                push(bytes(480 * 4))
            raise audio.ProcessEnded()

        engine = Mock()
        with patch.object(audio, "capture", side_effect=capture), \
                self.assertRaisesRegex(worker.SpeechError, "所选应用已退出"):
            worker.transcribe_process(self.target, engine, self.stop, self.emit)
        self.assertEqual(sum(len(c.args[0]) for c in engine.feed.call_args_list), 1600)
        engine.finish.assert_called_once()
        self.assertTrue(self.stop.is_set())
