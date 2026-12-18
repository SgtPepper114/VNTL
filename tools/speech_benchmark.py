"""Evaluate the installed VNTL speech worker on a fixed Japanese FLEURS subset.

The first 45 MB of test.tar.gz cover 50 utterances (90 MB for --holdout). To fetch
those bytes and the reference file, pass --fetch once. Subsequent runs can be
fully offline. No game state, system audio, API keys or paid services are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import tarfile
import tempfile
import threading
import time
import unicodedata
import urllib.request

URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/ja_jp/"
INPUTS = {
    "test.tsv": ("test.tsv", 361174, "5dd9643511437414681ad3f23508596c621cdf78978724a09f1f06fefe9d300b"),
    "test-prefix.tar.gz": ("audio/test.tar.gz", 45000000, "3b5af12d97ebd1f30bf5aa2b793089c7ef2f330f61510e7944aef912a864713e"),
}


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def prepare(cache, fetch, holdout):
    for filename, (suffix, size, expected) in INPUTS.items():
        if holdout and filename == "test-prefix.tar.gz":
            size = 90000000
            expected = "482c832a5c680cfc8af8b2c450a31b9be7736375db7c0381dc081c181fcb3491"
        path = cache / filename
        if fetch and not path.exists():
            request = urllib.request.Request(URL + suffix, headers={"Range": f"bytes=0-{size - 1}"})
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                download = Path(temp) / filename
                with urllib.request.urlopen(request, timeout=45) as response, download.open("wb") as dst:
                    while (remaining := size - dst.tell()) > 0:
                        block = response.read(min(256 * 1024, remaining))
                        if not block:
                            break
                        dst.write(block)
                if digest(download) != expected:
                    raise ValueError(f"Unexpected SHA-256 for {filename}. Check the corpus revision.")
                download.replace(path)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or incorrect {filename}. Supply a fresh --cache with --fetch.")


def normalize(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in folded if unicodedata.category(c)[0] in "LNM")


def error_counts(reference, hypothesis):
    """Character Levenshtein distance with ties resolved diagonal, delete, insert."""
    dp = [list(range(len(hypothesis) + 1))]
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(dp[i-1][j-1] + (a != b), dp[i-1][j] + 1, row[j-1] + 1))
        dp.append(row)
    i, j = len(reference), len(hypothesis)
    sub = delete = insert = 0
    while i or j:
        if i and j and dp[i][j] == dp[i-1][j-1] + (reference[i-1] != hypothesis[j-1]):
            sub += reference[i-1] != hypothesis[j-1]
            i, j = i-1, j-1
        elif i and dp[i][j] == dp[i-1][j] + 1:
            delete += 1
            i -= 1
        else:
            insert += 1
            j -= 1
    assert sub + delete + insert == dp[-1][-1]
    return sub, delete, insert


def fixtures(cache, number, audio_path, *, skip=0):
    refs = {}
    for line in (cache / "test.tsv").read_text(encoding="utf8").splitlines():
        identifier, filename, sentence, *_ = line.split("\t")
        refs[filename] = int(identifier), sentence
    seen = set()
    with tarfile.open(cache / "test-prefix.tar.gz", mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            filename = Path(member.name).name
            identifier, sentence = refs[filename]
            if identifier in seen:
                continue
            seen.add(identifier)
            if len(seen) <= skip:
                continue
            with archive.extractfile(member) as fp:
                audio_path.write_bytes(fp.read())
            yield identifier, filename, sentence
            if len(seen) == number + skip:
                return
    raise ValueError("Too few unique samples")


def add_backing(path, identifier, snr):
    """Deterministic instrumental interference. Scale over the entire clip, including pauses."""
    import av
    import numpy as np
    import wave

    with av.open(path) as src:
        audio = src.streams.audio[0].codec_context
        rate = audio.rate
        if len(audio.layout.channels) != 1:
            raise ValueError("Expected mono reference")
        x = np.concatenate([f.to_ndarray().ravel() for f in src.decode(audio=0)]).astype(np.float64)
    t = np.arange(len(x)) / rate + (identifier % 16) * .25
    phase = t % .5
    chord = (t // 2).astype(int) % 4
    notes = np.array([[48, 52, 55], [45, 48, 52], [41, 45, 48], [43, 47, 50]])[chord]
    backing = 0.
    for n in notes.T:
        cycles = 2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t
        backing += np.sin(cycles) + .3 * np.sin(2 * cycles)
    backing *= np.minimum(1, phase * 100) * np.exp(-3 * phase)
    backing += np.exp(-35 * phase) * (2 * np.sin(2 * np.pi * 70 * phase)
                                      + .6 * np.random.default_rng(identifier).normal(size=len(x)))
    mixed = x + backing * (np.sqrt(np.sum(x * x) / np.sum(backing * backing))) * 10 ** (-snr / 20)
    pcm = np.rint(mixed * (30000 / np.max(np.abs(mixed)))).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(pcm.tobytes())


def evaluate(args):
    import av
    import sherpa_onnx
    import voice_worker as worker

    stop = threading.Event()
    assets = (worker.MODEL, worker.TOKENS)
    directory = worker.MODEL_DIR
    if args.model in ("reazon", "whisper"):
        from speech_models import REAZON_ASSETS
        assets = REAZON_ASSETS
        directory = directory / "reazon-k2-v2"
    if not worker.SILERO.valid(worker.MODEL_DIR / worker.SILERO.name) or not all(
            asset.valid(directory / asset.name) for asset in assets):
        raise ValueError("Install the VNTL speech models before running this test.")
    cues = []

    def emit(kind, **fields):
        if kind == "status" and fields.get("stage") == "cpu_only":
            raise RuntimeError("Whisper switched to CPU; refusing to report results for the wrong model.")
        if kind == "cue":
            cues.append(fields)

    t = time.perf_counter()
    base = worker.create_engine(worker.MODEL_DIR, emit, args.model, live=args.live_vad)
    init_s = time.perf_counter() - t
    records = []
    t = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=args.cache) as temp:
        wav = Path(temp) / "sample.wav"
        for identifier, filename, text in fixtures(args.cache, args.count, wav, skip=50 if args.holdout else 0):
            cues.clear()
            if args.backing_db is not None:
                add_backing(wav, identifier, args.backing_db)
            with av.open(wav) as source:
                audio_s = source.duration / av.time_base
            # Reuse the loaded recognizer. VAD and timing are independent per file.
            base.vad.reset()
            engine = worker.SpeechEngine(base.vad, base.recognizer, emit, max_seconds=base.max_seconds,
                                         whisper=base.whisper, live=args.live_vad)
            start = time.perf_counter()
            worker.transcribe_file(wav, engine, stop, emit)
            elapsed_s = time.perf_counter() - start
            ref = normalize(text)
            hyp = normalize("".join(c["text"] for c in cues))
            s, d, i = error_counts(ref, hyp)
            invalid = any(c["start"] < 0 or c["end"] <= c["start"] or c["end"] > audio_s * 1000 + 50
                          or (j and c["start"] < cues[j-1]["end"]) for j, c in enumerate(cues))
            records.append(dict(id=identifier, audio=filename, seconds=audio_s, elapsed=round(elapsed_s, 6),
                                has_ascii_alnum=any(c.isascii() and c.isalnum() for c in text),
                                cues=len(cues), chars=len(ref), sub=s, deleted=d, inserted=i,
                                errors=s+d+i, empty=not hyp, invalid_time=invalid))
            if args.show_errors and ref != hyp:
                print(identifier, ref, hyp, sep="\t")
            if len(records) % 10 == 0:
                print("Processed", len(records), file=sys.stderr, flush=True)
    wall = time.perf_counter() - t
    base.close()
    totals = {k: sum(r[k] for r in records) for k in (
        "seconds", "elapsed", "cues", "chars", "sub", "deleted", "inserted", "errors", "empty", "invalid_time"
    )}
    totals.update(count=len(records), exact=sum(not r["errors"] for r in records),
                  cer=totals["errors"]/totals["chars"], rtf=totals["elapsed"]/totals["seconds"],
                  init_s=init_s, loop_s=wall)
    totals["at_most_two"] = sum(r["errors"] <= 2 for r in records)
    for group in (False, True):
        subset = [r for r in records if r["has_ascii_alnum"] == group]
        errors = sum(r["errors"] for r in subset)
        chars = sum(r["chars"] for r in subset)
        totals["with_ascii_alnum" if group else "without_ascii_alnum"] = dict(
            count=len(subset), errors=errors, chars=chars, cer=errors/chars if chars else None)
    return dict(model=args.model, live_vad=args.live_vad, holdout=args.holdout,
                backing_db=args.backing_db, totals=totals, samples=records,
                versions={"sherpa_onnx": sherpa_onnx.__version__, "av": av.__version__,
                          "python": platform.python_version(), "voice_worker_sha256": digest(Path(worker.__file__))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--holdout", action="store_true", help="Use next 50 unique IDs (separate 90 MB cache)")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--model", choices=("sensevoice", "reazon", "whisper"), default="reazon")
    parser.add_argument("--live-vad", action="store_true", help="Apply the shorter live speech limit to files")
    parser.add_argument("--backing-db", type=int, choices=range(0, 31), metavar="0..30",
                        help="Add synthetic background at this speech-to-background ratio in dB.")
    parser.add_argument("--show-errors", action="store_true", help="Print mismatched texts locally for review")
    args = parser.parse_args()
    if not 1 <= args.count <= 50:
        parser.error("Expected --count 1..50")
    if not (args.checkout / "voice_worker.py").is_file():
        parser.error("Specify a VNTL checkout with voice_worker.py")
    if args.out.exists():
        parser.error("Choose an unused output name.")
    args.cache.mkdir(parents=True, exist_ok=True)
    prepare(args.cache, args.fetch, args.holdout)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.checkout.resolve()))
    report = evaluate(args)
    with args.out.open("x", encoding="utf8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    print(json.dumps(report["totals"]))


if __name__ == "__main__":
    main()
