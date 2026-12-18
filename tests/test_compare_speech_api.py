import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import av
import httpx

from tools import compare_speech_api as bench


def reply(text, *, status="completed", usage=True):
    data = dict(status=status, output=[dict(type="message", content=[dict(type="output_text", text=text)])])
    if usage:
        data["usage"] = dict(input_tokens=68, output_tokens=32, output_tokens_details={"reasoning_tokens": 24})
    return httpx.Response(200, json=data)


class CompareSpeechAPITests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "manifest.json"
        self.out = self.root / "out.json"
        self.make_audio("local.wav")
        self.items = [dict(id="one", path="local.wav", text="秘密。", speaker="private-name"),
                      dict(id=2, path="local.wav", text="テストです。")]
        mock_http = self.enterContext(patch("httpx.Client"))
        self.post = mock_http.return_value.__enter__.return_value.post
        self.post.side_effect = [reply("秘蜜"), reply("ﾃｽﾄです")]
        self.secret = self.enterContext(patch.object(bench, "os")).environ
        self.secret.get.return_value = "mock-credential"

    def make_audio(self, name, frames=8000):
        with wave.open(str(self.root / name), "wb") as audio:
            audio.setparams((2, 2, 8000, 0, "NONE", ""))
            audio.writeframes(b"\x01\x00" * (frames * 2))

    def evaluate(self, *args, code=0):
        self.manifest.write_text(json.dumps(self.items), encoding="utf-8")
        argv = [str(self.manifest), "--out", str(self.out), *args]
        with patch("sys.stdout", new_callable=io.StringIO) as stdout:
            self.assertEqual(bench.main(argv), code)
        self.assertNotIn("mock-credential", stdout.getvalue())
        return json.loads(self.out.read_text(encoding="utf-8"))

    def test_default_offline_reservation_does_not_access_key_or_network(self):
        report = self.evaluate()
        self.secret.get.assert_not_called()
        self.post.assert_not_called()
        self.assertEqual(report["planned_seconds"], 2)
        self.assertEqual(report["reserved_usd"], 2 * ((256 + 20) * 8 + 384 * 40) / 1_000_000)
        self.assertEqual(report["totals"]["planned_audio_input_usd"], 0.00032)
        self.assertIsNone(report["totals"]["cer"])
        self.assertEqual(report["totals"]["status"]["planned"], 2)

    def test_weighted_cer_usage_and_no_label_leak(self):
        report = self.evaluate("--live")
        self.secret.get.assert_called_once_with("OPENAI_API_KEY")
        self.assertEqual(self.post.call_count, 2)
        call = self.post.call_args
        self.assertEqual(call.args, ("https://api.openai.com/v1/responses",))
        body = call.kwargs["json"]
        self.assertEqual(body["model"], "gpt-6.3-astra")
        self.assertEqual(body["reasoning"], {"effort": "low"})
        self.assertFalse(body["store"])
        self.assertEqual(body["max_output_tokens"], 384)
        part = body["input"][0]["content"][0]
        self.assertEqual(part["format"], {"type": "audio/pcm", "sample_rate": 16000})
        data, payload = part["audio_url"].split(",")
        self.assertEqual(data, "data:audio/pcm;base64")
        self.assertEqual(len(base64.b64decode(payload)), 32000)
        for private in ("秘密", "テスト", "private-name", "local.wav", "mock-credential", "秘蜜"):
            self.assertNotIn(private, json.dumps([report, body], ensure_ascii=False))
        totals = report["totals"]
        self.assertEqual(totals["cer"], 1 / 7)
        self.assertEqual(totals["exact"], 1)
        self.assertEqual(totals["usage"]["reasoning_tokens"], 48)
        self.assertEqual(totals["known_input_usd"], 136 * 8 / 1_000_000)
        self.assertEqual(totals["known_output_usd"], 64 * 40 / 1_000_000)
        self.assertEqual(totals["estimated_total_usd"], (136 * 8 + 64 * 40) / 1_000_000)

    def test_translate_only_scores_japanese_and_local_opt_in(self):
        self.post.side_effect = [reply("秘密。\r\n秘密。"), reply("テストです。\n这是测试。")]
        report = self.evaluate("--live", "--translate", "--show-text")
        self.assertEqual(report["totals"]["cer"], 0)
        self.assertEqual(report["samples"][1]["ja"], "テストです。")
        self.assertEqual(report["samples"][1]["zh"], "这是测试。")
        prompt = self.post.call_args.kwargs["json"]["input"][0]["content"][1]["text"]
        self.assertEqual(prompt, "FGO 日语游戏台词。只输出两行，第一行忠实日语听写（保留语气和专名），第二行自然的简体中文翻译。不要标签、注释或补写。")

    def test_original_mp3_and_pcm_comparison(self):
        data = io.BytesIO()
        with av.open(data, "w", format="mp3", options={"id3v2_version": "0", "write_xing": "0"}) as out:
            stream = out.add_stream("mp3", rate=16000)
            stream.codec_context.layout = "mono"
            frame = av.AudioFrame(format="s16", layout="mono", samples=16000)
            frame.sample_rate = 16000
            frame.planes[0].update(bytes(32000))
            out.mux(stream.encode(frame))
            out.mux(stream.encode())
        raw = data.getvalue()
        tagged = b"ID3\x04\x00\x00\x00\x00\x00\x07private" + raw + b"TAG" + b"x" * 125
        self.assertEqual(bench.mp3_frames(tagged), raw)
        self.assertIsNone(bench.mp3_frames(raw + b"private"))
        (self.root / "local.mp3").write_bytes(tagged)
        self.items = [dict(self.items[0], path="local.mp3")]
        original = self.evaluate("--live")
        part = self.post.call_args.kwargs["json"]["input"][0]["content"][0]
        self.assertNotIn("format", part)
        self.assertEqual(part["audio_url"], "data:audio/mpeg;base64," + base64.b64encode(data.getvalue()).decode())
        self.out = self.root / "pcm.json"
        pcm = self.evaluate("--live", "--audio-format", "pcm")
        part = self.post.call_args.kwargs["json"]["input"][0]["content"][0]
        self.assertIn("data:audio/pcm;base64,", part["audio_url"])
        self.assertEqual(original["reserved_usd"], pcm["reserved_usd"])

    def test_bad_format_not_silently_scored(self):
        self.post.side_effect = [reply("one line only")]
        stats = self.evaluate("--live", "--translate", code=1)["totals"]
        self.assertEqual(stats["status"]["invalid_bilingual_format"], 1)
        self.assertIsNone(stats["cer"])

    def test_limit_budget_exact_microdollars(self):
        report = self.evaluate("--live", "--budget-usd", "0.012448", "--max-output-tokens", "256")
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(report["reserved_usd"], 0.012448)
        self.assertEqual(report["totals"]["status"]["budget_limit"], 1)

    def test_total_seconds_and_clip_limit(self):
        self.items.append(dict(self.items[0], id=3))
        stats = self.evaluate("--live", "--max-clips", "2", "--max-seconds", "1")["totals"]
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(stats["status"], {"scored": 1, "clip_limit": 1, "seconds_limit": 1})

    def test_skips_missing_bad_unsafe_duplicate_and_oversize(self):
        self.make_audio("long.wav", frames=31 * 8000)
        (self.root / "bad.wav").write_bytes(b"invalid")
        (self.root / "bad.mp3").write_bytes(b"not audio" * 50)
        paths = ["missing.wav", "../local.wav", "https://example.com/f.wav", "bad.wav", "long.wav", "bad.mp3"]
        self.items = [dict(id=n, path=path, text="声") for n, path in enumerate(paths)]
        self.items += [dict(id=0, path="local.wav", text="声"), None]
        stats = self.evaluate("--live", "--max-clips", "10", code=1)["totals"]
        self.post.assert_not_called()
        self.assertEqual(stats["status"]["missing"], 1)
        self.assertEqual(stats["status"]["invalid_audio"], 4)
        self.assertEqual(stats["status"]["clip_over_30_seconds"], 1)
        self.assertEqual(stats["status"]["invalid_manifest_entry"], 2)

    def test_http_error_private_and_stops_without_retry(self):
        self.post.side_effect = [httpx.Response(429, text="mock-credential")]
        report = self.evaluate("--live", code=1)
        self.assertNotIn("mock-credential", json.dumps(report))
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(report["totals"]["failed"], 1)
        self.assertEqual(report["totals"]["status"]["stopped"], 1)
        self.assertEqual(report["totals"]["missing_usage"], 1)
        self.assertIsNone(report["totals"]["cer"])

    def test_incomplete_counts_billed_tokens_but_not_cer(self):
        self.post.side_effect = [reply("partial", status="incomplete")]
        stats = self.evaluate("--live", code=1)["totals"]
        self.assertEqual(stats["status"]["incomplete"], 1)
        self.assertEqual(stats["usage"]["output_tokens"], 32)
        self.assertIsNone(stats["cer"])

    def test_missing_usage_stops_further_requests(self):
        self.post.side_effect = [reply("", usage=False)]
        stats = self.evaluate("--live", code=1)["totals"]
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(stats["missing_usage"], 1)
        self.assertIsNone(stats["estimated_total_usd"])
        self.assertEqual(stats["cer"], 1)
        self.assertEqual(stats["empty"], 1)

    def test_bad_limits_abbreviation_and_existing_output_never_call(self):
        with patch("sys.stderr", new_callable=io.StringIO):
            for flags in (("--liv",), ("--budget-usd", "NaN"), ("--budget-usd", "1.01"),
                          ("--max-output-tokens", "513"), ("--max-clips", "51"),
                          ("--max-seconds", "301"), ("--live", "--dry-run")):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    self.evaluate(*flags)
            self.out.write_text("keep", encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.evaluate("--live")
            self.assertEqual(self.out.read_text(encoding="utf-8"), "keep")
            self.secret.get.return_value = None
            with self.assertRaises(SystemExit):
                self.evaluate("--live")
        self.post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
