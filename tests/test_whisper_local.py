"""Test the optional Whisper installer and ABI without GPU, network or real DLLs."""
import ctypes
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

import whisper_local as whisper
from tools import install_whisper as setup


def digest(data):
    return len(data), hashlib.sha256(data).hexdigest()


class WhisperInstallTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.base / "模型" / "whisper"
        self.cache = self.base / "cache"
        self.cache.mkdir()
        self.enterContext(patch.dict(os.environ, VNTL_WHISPER_DIR=str(self.root)))
        self.network = self.enterContext(patch.object(setup.urllib.request, "urlopen"))
        files = {"whisper.dll": b"fake whisper", "cublas64_11.dll": b"fake cuBLAS", whisper.MODEL: b"model"}
        self.enterContext(patch.object(whisper, "FILES", {k: digest(v) for k, v in files.items()}))
        for package, member, dll in [(setup.CUDA, "Release/", "whisper.dll"),
                                     (setup.CUBLAS, "nvidia/cublas/bin/", "cublas64_11.dll")]:
            with zipfile.ZipFile(self.cache / package, "w") as archive:
                archive.writestr(member + dll, files[dll])
                archive.writestr(member + "untrusted.dll", b"unexpected")
                archive.writestr("../../escape", b"unexpected")
        (self.cache / whisper.MODEL).write_bytes(files[whisper.MODEL])
        self.enterContext(patch.object(setup, "SOURCES", {
            p.name: ("https://example.invalid/" + p.name, digest(p.read_bytes()))
            for p in self.cache.iterdir()
        }))

    def install(self):
        setup.install(self.root, self.cache, offline=True)

    def test_offline_install_verifies_pins_and_extracts_only_required_files(self):
        self.assertFalse(whisper.available())
        self.install()
        self.assertEqual(whisper.model_dir(), self.root)
        self.assertTrue(whisper.installed(self.root, check_hash=True))
        self.assertFalse((self.root.parent / "escape").exists())
        self.assertFalse((self.base / "escape").exists())
        self.assertEqual({f.name for f in self.root.iterdir()}, set(whisper.FILES))
        setup.install(self.root)
        self.network.assert_not_called()

    def test_missing_archive_never_downloads_in_offline_mode(self):
        (self.cache / setup.CUDA).unlink()
        with self.assertRaises(FileNotFoundError):
            self.install()
        self.network.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_untrusted_cache_cannot_replace_existing_files(self):
        self.root.mkdir(parents=True)
        existing = self.root / "whisper.dll"
        existing.write_bytes(b"previous")
        (self.cache / setup.CUBLAS).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.install()
        self.assertEqual(existing.read_bytes(), b"previous")
        self.network.assert_not_called()

    def test_download_bounded_and_individual_manifest_pinned(self):
        with self.assertRaises(ValueError):
            setup._copy(io.BytesIO(b"overlong"), self.base / "tmp", digest(b"short"))
        with patch.dict(whisper.FILES, {"whisper.dll": digest(b"unexpected")}), self.assertRaises(ValueError):
            self.install()
        self.assertFalse(self.root.exists())

    def test_corrupt_or_extra_files_rejected_before_native_load(self):
        self.install()
        with patch.object(whisper, "_libraries") as load:
            dll = self.root / "whisper.dll"
            dll.write_bytes(b"X" * dll.stat().st_size)
            with patch.object(whisper, "verified", side_effect=AssertionError("UI must not hash models")):
                self.assertTrue(whisper.installed(self.root, check_hash=False))
            self.assertFalse(whisper.installed(self.root, check_hash=True))
            with self.assertRaises(RuntimeError):
                whisper.create_whisper()
            self.install()
            (self.root / "extra.dll").write_bytes(b"unlisted")
            self.assertFalse(whisper.installed(self.root, check_hash=False))
            with self.assertRaises(RuntimeError):
                whisper.create_whisper()
            with self.assertRaises(ValueError):
                self.install()
            load.assert_not_called()

    def test_frozen_install_uses_nearest_parent_unless_overridden(self):
        exe = self.base / "dist" / "VNTL" / "VNTL.exe"
        (self.base / ".models").mkdir()
        (exe.parent.parent / ".models").mkdir(parents=True)
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", str(exe)):
            self.assertEqual(whisper.model_dir(), self.root)
            with patch.dict(os.environ, VNTL_WHISPER_DIR=""):
                self.assertEqual(whisper.model_dir(), exe.parent.parent / ".models" / "whisper")


class WhisperDecodeTests(unittest.TestCase):
    def setUp(self):
        self.engine = whisper._Whisper.__new__(whisper._Whisper)
        self.engine.ctx = 1
        self.engine.params = whisper.FullParams()
        self.engine.api = Mock()
        self.engine.api.whisper_full.return_value = 0

    def test_bounds_and_close(self):
        self.assertEqual(self.engine.recognize([]), "")
        for bad in ([[1., 2.]], [np.inf], [np.nan], np.zeros(30 * 16000 + 1)):
            with self.assertRaises(ValueError):
                self.engine.recognize(bad)
        self.engine.api.whisper_full.assert_not_called()
        self.engine.close()
        self.engine.close()
        self.engine.api.whisper_free.assert_called_once_with(1)
        with self.assertRaises(RuntimeError):
            self.engine.recognize([0.0])

    def test_segments_and_failures(self):
        api = self.engine.api
        api.whisper_full_n_segments.return_value = 2
        api.whisper_full_get_segment_text.side_effect = [" 行く".encode(), "よ。".encode()]
        self.assertEqual(self.engine.recognize(np.zeros(1000)[::2]), "行くよ。")
        self.assertEqual(api.whisper_full.call_args.args[-1], 500)
        api.whisper_full.return_value = -1
        with self.assertRaises(RuntimeError):
            self.engine.recognize([0.0])

    @unittest.skipUnless(ctypes.sizeof(ctypes.c_void_p) == 8, "Whisper ABI is x64")
    def test_pinned_abi_layout(self):
        self.assertEqual(ctypes.sizeof(whisper.ContextParams), 48)
        self.assertEqual(ctypes.sizeof(whisper.FullParams), 304)


if __name__ == "__main__":
    unittest.main()
