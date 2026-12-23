import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from tools import game_speech_benchmark as bench


class GameSpeechBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.manifest, self.audio = root / "manifest.json", root / "local.wav"
        self.make_audio(bench.RATE)
        self.item = dict(id="one", path=self.audio.name, text="秘密。", speaker="private-name")
        self.argv = [str(self.manifest), "--out", str(root / "out.json"), "--model", "reazon"]
        self.enterContext(patch.object(bench.worker, "ensure_models", side_effect=AssertionError))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError))

    def make_audio(self, frames):
        with wave.open(str(self.audio), "wb") as audio:
            audio.setparams((1, 2, bench.RATE, 0, "NONE", ""))
            audio.writeframes(b"\x00\x20" * frames)

    def items(self, *entries):
        self.manifest.write_text(json.dumps(entries), encoding="utf8")
        return list(bench.clips(self.manifest))

    def test_check_manifest_and_hash(self):
        checked = dict(self.item, sha256=bench.digest(self.audio).upper())
        self.assertEqual(self.items(checked), [("one", self.audio, "秘密")])
        for fields in (dict(sha256="0" * 64), dict(id=False), dict(text="!?")):
            with self.assertRaises(ValueError):
                self.items(dict(self.item, **fields))
        with self.assertRaises(ValueError):
            self.items(self.item, self.item)

    def test_reject_remote_absolute_and_traversal(self):
        for path in ("../local.wav", r"..\local.wav", str(self.audio), "https://site/file.wav",
                     r"\\server\share\file.wav", "local.wav:stream"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.items(dict(self.item, path=path))
        for name in ("https://site/file.wav", r"\\server\share\file.wav"):
            with self.assertRaises(ValueError):
                bench.local(Path(name))

    def test_duration_limits(self):
        self.make_audio(30 * bench.RATE)
        self.assertEqual(len(bench.decode(self.audio)), 30 * bench.RATE)
        self.make_audio(30 * bench.RATE + 1)
        with self.assertRaisesRegex(ValueError, "30 seconds"):
            bench.decode(self.audio)
        self.assertEqual(len(bench.decode(self.audio, background=True)), 20 * bench.RATE)

    def test_float_decode_padding_mix_and_quantization(self):
        audio = bench.decode(self.audio)
        np.testing.assert_array_equal(audio, .25)
        clean = bench.prepare(audio)
        self.assertEqual(clean.dtype, np.dtype("<i2"))
        np.testing.assert_array_equal(clean, np.pad(np.full(bench.RATE, 8192), (9600, 16000)))
        self.assertEqual(bench.prepare(audio, gain=.005)[9600], 41)
        mixed = bench.prepare(audio, audio[:100])
        music = int(np.rint(.25 * 32767 / 10**.4))
        self.assertEqual(mixed[0], music)
        self.assertEqual(mixed[-1], music)
        self.assertEqual(mixed[9600], round(32767 * (.25 + .25 / 10**.4)))
        with self.assertRaisesRegex(ValueError, "Silent"):
            bench.prepare(audio, np.zeros(10))

    def test_live_scoring_has_weighted_cer_and_no_transcripts(self):
        self.items(self.item, dict(self.item, id=2, text="テスト"))
        base = Mock(max_seconds=7, whisper=None)

        def replay(vad, recognizer, emit, *, live, **kwargs):
            self.assertTrue(live)
            engine = Mock(position=0)

            def feed(samples, offset):
                self.assertEqual(offset, engine.position)
                self.assertLessEqual(len(samples), bench.worker.WINDOW)
                engine.position += len(samples)
                if vad.reset.call_count == 1 and offset == 30 * bench.worker.WINDOW:
                    emit("partial", text="仮")
                    emit("partial", text="")
                    emit("cue", start=600, text="秘蜜", audio="raw-data")
            engine.feed = feed
            return engine

        with patch.object(bench.worker.Asset, "valid", return_value=True), \
                patch.object(bench.worker, "create_engine", return_value=base) as create, \
                patch.object(bench.worker, "SpeechEngine", side_effect=replay), \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            bench.main(self.argv + ["--gain", ".015"])
        create.assert_called_once_with(bench.worker.MODEL_DIR, bench.check_status, "reazon", live=True)
        base.close.assert_called_once()
        report = json.loads(Path(self.argv[2]).read_text(encoding="utf8"))
        self.assertEqual(report["gain"], .015)
        totals = report["totals"]
        self.assertEqual(json.loads(stdout.getvalue()), totals)
        self.assertEqual(totals["cer"], 4 / 5)
        self.assertEqual((totals["sub"], totals["deleted"], totals["empty"]), (1, 3, 1))
        self.assertEqual((totals["cues"], totals["previews"], totals["median_first_preview_s"]), (1, 1, .392))
        self.assertIsNone(report["samples"][1]["first_final_s"])
        for secret in ("秘密", "テスト", "秘蜜", "仮", "private-name", "raw-data", "local.wav"):
            self.assertNotIn(secret, json.dumps(report, ensure_ascii=False))

    def test_fail_closed_on_missing_models_or_fallback(self):
        self.items(self.item)
        with patch.object(bench.worker.Asset, "valid", return_value=False), \
                patch.object(bench.worker, "create_engine") as create, \
                patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            bench.main(self.argv)
        create.assert_not_called()
        self.assertFalse(Path(self.argv[2]).exists())
        with self.assertRaises(RuntimeError):
            bench.check_status("status", stage="cpu_only")

    def test_refuse_existing_output_and_bad_snr_before_loading_models(self):
        self.items(self.item)
        for args in ([str(self.manifest), "--out", str(self.audio)], self.argv + ["--snr-db", "31"],
                     self.argv + ["--gain", "0"], self.argv + ["--gain", "nan"], self.argv + ["--gain", "1.1"]):
            with patch.object(bench, "evaluate") as evaluate, patch("sys.stderr", new_callable=io.StringIO), \
                    self.assertRaises(SystemExit):
                bench.main(args)
            evaluate.assert_not_called()
