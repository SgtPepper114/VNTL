"""Estimate or score Japanese clips with GPT-6.3 Astra at low reasoning effort.

The manifest is a JSON array of {id, path, text} records. Use non-sensitive
IDs and paths relative to the manifest directory. Only --live sends data
(audio and a fixed prompt). It requires OPENAI_API_KEY and incurs
charges. The budget caps local reservations, not the provider's invoice.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import io
import json
import os
from pathlib import Path
import sys
import time

import av

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speech_review import MAX_OUTPUT_TOKENS, MODEL, RATE, URL, request_body
from tools.speech_benchmark import error_counts, normalize

FORMATS = {".wav": "wav", ".mp3": "mp3", ".flac": "flac", ".ogg": "ogg",
           ".opus": "ogg", ".m4a": "mov", ".aac": "aac"}
# Standard short-context rates, microdollars per token. The 2x audio
# multiplier is already included. https://developers.openai.com/api/docs/pricing
INPUT_PRICE, OUTPUT_PRICE = 8, 40
AUDIO_TOKENS_PER_SECOND = 20
PROMPT_RESERVE = 256  # Fixed instruction plus message framing.
MICROS = 1_000_000


def mp3_frames(data):
    """Strip ID3 and only pass through a contiguous stream of Layer III frames."""
    if data.startswith(b"ID3"):
        size = sum((b & 127) << shift for b, shift in zip(data[6:10], (21, 14, 7, 0)))
        data = data[10 + size:]
    if data[-128:-125] == b"TAG":
        data = data[:-128]
    # A decoder may skip non-audio junk. Fall back to PCM if any bytes are
    # unaccounted for, including free-format frames and unfamiliar tags.
    pos = 0
    while pos + 4 <= len(data):
        sync, header, info = data[pos:pos + 3]
        version = (header >> 3) & 3
        index, freq, padding = info >> 4, (info >> 2) & 3, (info >> 1) & 1
        if (sync != 255 or header & 0xe6 != 0xe2 or version == 1
                or index in (0, 15) or freq == 3):
            return None
        rates = ((32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
                 if version == 3 else (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160))
        hz = (44100, 48000, 32000)[freq] // {3: 1, 2: 2, 0: 4}[version]
        pos += (144000 if version == 3 else 72000) * rates[index - 1] // hz + padding
    return data if pos == len(data) else None


def decode(root, relative, audio_format):
    """Measure all audio locally. Never send filenames, container tags or covers."""
    name = Path(relative)
    if name.anchor or ".." in name.parts or ":" in relative or name.suffix.lower() not in FORMATS:
        raise ValueError
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError
    raw = path.read_bytes()
    fmt = FORMATS[name.suffix.lower()]
    pcm = bytearray()
    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    with av.open(io.BytesIO(raw), format=fmt, options={"protocol_whitelist": ""}) as stream:
        if len(stream.streams) != 1 or len(stream.streams.audio) != 1:
            raise ValueError
        for frame in stream.decode(audio=0):
            for chunk in resampler.resample(frame):
                pcm.extend(chunk.to_ndarray().astype("<i2", copy=False).tobytes())
            if len(pcm) > 30 * RATE * 2:
                raise OverflowError
        for chunk in resampler.resample(None):
            pcm.extend(chunk.to_ndarray().astype("<i2", copy=False).tobytes())
    if not pcm:
        raise ValueError
    if len(pcm) > 30 * RATE * 2:
        raise OverflowError
    if audio_format == "auto" and fmt == "mp3" and len(raw) <= 2 * 1024**2:
        frames = mp3_frames(raw)
        if frames:
            return len(pcm) // 2, frames, "mp3"
    return len(pcm) // 2, pcm, "pcm"


def plan(args, records):
    rows, queue = [], []
    samples = reserved = 0
    ids = set()
    root = args.manifest.resolve().parent
    for index, item in enumerate(records[:args.max_clips]):
        row = {"index": index, "status": "invalid_manifest_entry"}
        rows.append(row)
        if not isinstance(item, dict):
            continue
        identifier, text, path = (item.get(k) for k in ("id", "text", "path"))
        if (type(identifier) not in (int, str) or not str(identifier).strip()
                or len(str(identifier)) > 128 or identifier in ids):
            continue
        ids.add(identifier)
        row["id"] = identifier
        if not isinstance(text, str) or not isinstance(path, str):
            continue
        ref = normalize(text)
        if not 1 <= len(ref) <= 1024:
            continue
        try:
            n, audio, encoding = decode(root, path, args.audio_format)
        except FileNotFoundError:
            row["status"] = "missing"
            continue
        except OverflowError:
            row["status"] = "clip_over_30_seconds"
            continue
        except (OSError, ValueError, IndexError, av.FFmpegError):
            row["status"] = "invalid_audio"
            continue
        audio_tokens = (n * AUDIO_TOKENS_PER_SECOND + RATE - 1) // RATE
        charge = (PROMPT_RESERVE + audio_tokens) * INPUT_PRICE + args.max_output_tokens * OUTPUT_PRICE
        row.update(seconds=n / RATE, encoding=encoding, audio_input_tokens=audio_tokens,
                   audio_input_usd=audio_tokens * INPUT_PRICE / MICROS,
                   reservation_usd=charge / MICROS)
        if samples + n > args.max_seconds * RATE:
            row["status"] = "seconds_limit"
        elif reserved + charge > args.budget_usd * MICROS:
            row["status"] = "budget_limit"
        else:
            samples += n
            reserved += charge
            row["status"] = "planned"
            queue.append((row, audio, ref))
    return rows, queue, samples / RATE, reserved / MICROS


def score(row, response, ref, args):
    """Keep text only on explicit opt-in. Never log raw API replies."""
    usage = response.get("usage") or {}
    counts = {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
              "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens")}
    row["usage"] = {k: v for k, v in counts.items() if type(v) is int and v >= 0}
    if response.get("status") != "completed":
        row["status"] = "incomplete" if response.get("status") == "incomplete" else "api_failure"
        return
    parts = [part for obj in response["output"] if obj["type"] == "message" for part in obj["content"]]
    if not parts or any(part["type"] != "output_text" for part in parts):
        row["status"] = "no_transcript"
        return
    text = "".join(part["text"] for part in parts).strip()
    if args.translate:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) != 2:
            row["status"] = "invalid_bilingual_format"
            return
        text, translation = lines
        if args.show_text:
            row["zh"] = translation
    if args.show_text:
        row["ja"] = text
    hyp = normalize(text)
    if len(hyp) > 2048:
        raise ValueError
    sub, deleted, inserted = error_counts(ref, hyp)
    row.update(status="scored", chars=len(ref), sub=sub, deleted=deleted, inserted=inserted,
               errors=sub + deleted + inserted, empty=not hyp)
    # Stop even on a good transcript if subsequent spending is uncertain.
    if ("input_tokens" not in row["usage"] or "output_tokens" not in row["usage"]
            or row["usage"]["output_tokens"] > args.max_output_tokens
            or row["usage"]["input_tokens"] > PROMPT_RESERVE + row["audio_input_tokens"]):
        row["usage_warning"] = True


def run_live(queue, args, key):
    import httpx

    from tls_client import tls_verification

    # Same proxy and TLS behavior as in-app review. No provider overrides or retries.
    with httpx.Client(timeout=60, verify=tls_verification(), follow_redirects=False) as client:
        stopped = False
        for row, audio, ref in queue:
            if stopped:
                row["status"] = "stopped"
                continue
            start = time.perf_counter()
            try:
                body = request_body(audio, encoding=row["encoding"], translate=args.translate,
                                    max_output_tokens=args.max_output_tokens)
                reply = client.post(URL, headers={"Authorization": "Bearer " + key}, json=body)
                if reply.status_code != 200:
                    row.update(status="http_error", http_status=reply.status_code)
                else:
                    score(row, reply.json(), ref, args)
            except httpx.HTTPError:
                row["status"] = "transport_error"
            except (ValueError, KeyError, TypeError, AttributeError):
                row["status"] = "invalid_response"
            row["elapsed_s"] = round(time.perf_counter() - start, 4)
            stopped = row["status"] != "scored" or row.get("usage_warning", False)


def summarize(rows, count):
    status = Counter(row["status"] for row in rows)
    status["clip_limit"] = count - len(rows)
    sent = [row for row in rows if "elapsed_s" in row]
    scored = [row for row in sent if row["status"] == "scored"]
    totals = {k: sum(row[k] for row in scored) for k in ("chars", "sub", "deleted", "inserted", "errors", "empty")}
    usage = Counter()
    for row in sent:
        usage.update(row.get("usage", {}))
    # Estimate from reported usage at standard rates. Do not add the separate
    # duration-based audio estimate or reasoning_tokens a second time.
    input_cost = usage["input_tokens"] * INPUT_PRICE
    output_cost = usage["output_tokens"] * OUTPUT_PRICE
    missing = sum(not {"input_tokens", "output_tokens"} <= row.get("usage", {}).keys() for row in sent)
    totals.update(records=count, status=dict(status), attempted=len(sent), scored=len(scored),
                  failed=len(sent) - len(scored), exact=sum(not row["errors"] for row in scored),
                  cer=totals["errors"] / totals["chars"] if scored else None,
                  usage=dict(usage), missing_usage=missing,
                  known_input_usd=input_cost / MICROS, known_output_usd=output_cost / MICROS,
                  estimated_total_usd=(input_cost + output_cost) / MICROS if sent and not missing else None,
                  planned_audio_input_usd=round(sum(row["audio_input_usd"] for row in rows
                                                    if row["status"] in ("planned", "stopped") or "elapsed_s" in row), 6))
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New JSON report, never overwritten")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Send audio to OpenAI and incur charges")
    mode.add_argument("--dry-run", action="store_true", help="Offline preflight (default)")
    parser.add_argument("--translate", action="store_true", help="Also request Chinese, score only Japanese")
    parser.add_argument("--audio-format", choices=("auto", "pcm"), default="auto",
                        help="auto prefers original MP3 frames without ID3, pcm always resamples to mono 16 kHz")
    parser.add_argument("--show-text", action="store_true", help="Save generated text in the local report")
    parser.add_argument("--max-clips", type=int, default=5, help="First N records, 1 to 50")
    parser.add_argument("--max-seconds", type=int, default=60, help="Total audio, 1 to 300 seconds")
    parser.add_argument("--max-output-tokens", type=int, default=MAX_OUTPUT_TOKENS, help="Per call including reasoning, 16 to 512")
    parser.add_argument("--budget-usd", default="0.10", help="Reservation limit in USD, up to 1")
    args = parser.parse_args(argv)
    try:
        args.budget_usd = Decimal(args.budget_usd)
        if not args.budget_usd.is_finite() or not 0 < args.budget_usd <= 1:
            raise InvalidOperation
    except InvalidOperation:
        parser.error("Expected 0 < --budget-usd <= 1")
    if not (1 <= args.max_clips <= 50 and 1 <= args.max_seconds <= 300 and 16 <= args.max_output_tokens <= 512):
        parser.error("Out of range limit, see --help")
    try:
        records = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        parser.error("Unreadable manifest")
    if not isinstance(records, list) or not records:
        parser.error("Expected a nonempty array of {id, path, text}")
    rows, queue, seconds, reserve = plan(args, records)
    key = os.environ.get("OPENAI_API_KEY") if args.live and queue else None
    if args.live and queue and not key:
        parser.error("--live requires OPENAI_API_KEY")
    try:
        output = args.out.open("x", encoding="utf8")
    except OSError:
        parser.error("Choose a writable, unused --out path")
    with output:
        if args.live and queue:
            run_live(queue, args, key)
        totals = summarize(rows, len(records))
        report = dict(model=MODEL, effort="low", live=args.live, translate=args.translate, audio_format=args.audio_format,
                      max_output_tokens=args.max_output_tokens,
                      budget_usd=float(args.budget_usd), planned_seconds=seconds, reserved_usd=reserve,
                      prices=dict(usd_per_million_input=INPUT_PRICE, usd_per_million_output=OUTPUT_PRICE,
                                  audio_tokens_per_second=AUDIO_TOKENS_PER_SECOND, prompt_reserve_tokens=PROMPT_RESERVE),
                      totals=totals, samples=rows)
        json.dump(report, output, ensure_ascii=False, indent=2)
    print(json.dumps(totals))
    return int(not queue or totals["failed"] or totals["missing_usage"] or any(row.get("usage_warning") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
