import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import translator


class RoleLogTests(unittest.TestCase):
    def test_rolling_window_counts_complete_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "role.log"
            with patch.object(translator, "_TRANSLATE_LOG", log):
                for index in range(8):
                    translator.Translator._log_call(
                        None, "TRANSLATE", "test", "model", "═" * 72,
                        [{"role": "user", "content": f"input-{index}"}], f"answer-{index}")
            data = log.read_text(encoding="utf-8")
            self.assertEqual(data.count("  TRANSLATE  ·"), 5)
            for i in range(8):
                self.assertEqual(data.count(f"input-{i}"), int(i >= 3))
                self.assertEqual(data.count(f"answer-{i}"), int(i >= 3))
