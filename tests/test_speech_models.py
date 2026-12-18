"""Pinned model installation and ReazonSpeech padding, entirely offline."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

import speech_models as models
from voice_worker import Asset, Cancelled, SpeechError


class ReazonTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stop = threading.Event()
        self.status = Mock()
        self.asset = Asset("model", 4, hashlib.sha256(b"good").hexdigest())

    def test_mixed_precision_set_is_complete(self):
        self.assertEqual(len({a.name for a in models.REAZON_ASSETS}), 4)
        self.assertEqual(sum(a.size for a in models.REAZON_ASSETS), 169180699)
        for asset in models.REAZON_ASSETS:
            self.assertEqual(len(bytes.fromhex(asset.digest)), 32)
        self.assertRegex(models.REVISION, r"^[0-9a-f]{40}$")
        self.assertIn(models.REVISION, models.BASE_URL)

    def test_cached_files_not_downloaded(self):
        other = Asset("existing", 4, self.asset.digest)
        (self.directory / other.name).write_bytes(b"good")
        with patch.object(models, "REAZON_ASSETS", (other, self.asset)), patch.object(
                models.urllib.request, "urlopen", return_value=io.BytesIO(b"good")) as get:
            for _ in range(2):
                models.ensure_reazon(self.directory, self.stop, self.status)
            get.assert_called_once_with(models.BASE_URL + self.asset.name, timeout=30)
        self.assertEqual({p.name for p in self.directory.iterdir()}, {self.asset.name, other.name})
        self.assertTrue(self.asset.valid(self.directory / self.asset.name))

    def test_failed_integrity_check_preserves_prior_data(self):
        path = self.directory / self.asset.name
        path.write_bytes(b"previous")
        with patch.object(models, "REAZON_ASSETS", (self.asset,)), patch.object(
                models.urllib.request, "urlopen", return_value=io.BytesIO(b"oops")):
            with self.assertRaises(SpeechError):
                models.ensure_reazon(self.directory, self.stop, self.status)
        self.assertEqual(path.read_bytes(), b"previous")
        self.assertEqual(list(self.directory.iterdir()), [path])

    def test_cancel_before_download_and_during_retry(self):
        with patch.object(models.urllib.request, "urlopen", side_effect=OSError) as get:
            self.stop.set()
            with self.assertRaises(Cancelled):
                models.ensure_reazon(self.directory, self.stop, self.status)
            get.assert_not_called()
            waiting = Mock()
            waiting.is_set.return_value = False
            waiting.wait.return_value = True
            with self.assertRaises(Cancelled):
                models.ensure_reazon(self.directory, waiting, self.status)
            get.assert_called_once()
        self.assertFalse(list(self.directory.iterdir()))

    def test_reference_silence_padding_preserves_original_samples_and_result(self):
        sherpa = Mock()
        with patch.dict(sys.modules, sherpa_onnx=sherpa):
            rec = models.create_reazon(self.directory)
        constructor = sherpa.OfflineRecognizer.from_transducer
        self.assertEqual(constructor.call_args.kwargs["encoder"], str(self.directory / models.ENCODER.name))
        self.assertEqual(constructor.call_args.kwargs["provider"], "cpu")
        raw = constructor.return_value.create_stream.return_value
        stream = rec.create_stream()
        stream.accept_waveform(16000, [.1, -.5, .25])
        rate, padded = raw.accept_waveform.call_args.args
        self.assertEqual(rate, 16000)
        self.assertEqual(padded.dtype, np.float32)
        self.assertEqual(len(padded), 2 * 14400 + 3)
        self.assertEqual(np.count_nonzero(padded), 3)
        np.testing.assert_allclose(padded[14400:-14400], [.1, -.5, .25])
        rec.decode_stream(stream)
        constructor.return_value.decode_stream.assert_called_once_with(raw)
        self.assertIs(stream.result, raw.result)


if __name__ == "__main__":
    unittest.main()
