"""Offline scoring for local Japanese voice clips with production live segmentation.

Use the same JSON array of {id, path, text} as compare_speech_api.py. Paths are
relative to the manifest. Each clip may be up to 30 seconds and 16 MiB.
Optional sha256 values pin the original files. Only
IDs, counts and timings enter the report. Clip timing is audio time relative to
the first final cue's VAD onset, excluding inference. No model downloads or network calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PureWindowsPath
import statistics
import sys
import time

import av
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import voice_worker as worker
from speech_models import REAZON_ASSETS
from tools.speech_benchmark import digest, error_counts, normalize

RATE = worker.RATE
FORMATS = {".wav": "wav", ".mp3": "mp3", ".flac": "flac", ".ogg": "ogg",
           ".opus": "ogg", ".m4a": "mov", ".aac": "aac"}


def local(path):
    if str(path).startswith(("//", "\\\\")) or ":" in str(path)[len(path.drive):]:
        raise ValueError("Only local files are supported.")
    resolved = path.resolve()
    if str(resolved).startswith(("//", "\\\\")):
        raise ValueError("Remote paths are not allowed.")
    return resolved


def clips(manifest):
    root = manifest.parent
    entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty array of {id, path, text}.")
    seen = set()
    for i, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid entry {i}.")
        key, name, text = (entry.get(k) for k in ("id", "path", "text"))
        if (type(key) not in (int, str) or not str(key).strip() or len(str(key)) > 128 or key in seen
                or not isinstance(text, str) or not 1 <= len(normalize(text)) <= 1024
                or not isinstance(name, str) or PureWindowsPath(name).anchor or ":" in name
                or ".." in PureWindowsPath(name).parts):
            raise ValueError(f"Invalid entry {i} or duplicate ID.")
        seen.add(key)
        path = local(root / name)
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 16 * 1024**2:
            raise ValueError(f"Expected a file inside the manifest directory, up to 16 MiB, at entry {i}.")
        if "sha256" in entry and str(entry["sha256"]).lower() != digest(path):
            raise ValueError(f"SHA-256 mismatch at entry {i}.")
        yield key, path, normalize(text)


def decode(path, *, background=False):
    """Use the worker's float resampler, never let a container open other files."""
    fmt = FORMATS.get(path.suffix.lower())
    if not fmt or not path.is_file():
        raise ValueError("Expected a supported local audio file.")
    resampler = worker._resampler()
    chunks, n = [], 0
    limit = (20 if background else 30) * RATE
    with path.open("rb") as src, av.open(src, format=fmt, options={"protocol_whitelist": ""}) as stream:
        if len(stream.streams) != 1 or not stream.streams.audio:
            raise ValueError("Expected one audio stream.")
        for frame in stream.decode(audio=0):
            for part in resampler.resample(frame):
                chunks.append(part.to_ndarray().ravel())
                n += part.samples
            if background and n >= limit:
                break
            if n > limit:
                raise ValueError("Clip over 30 seconds.")
        chunks.extend(f.to_ndarray().ravel() for f in resampler.resample(None))
    if not chunks:
        raise ValueError("Empty audio.")
    x = np.concatenate(chunks)
    if not background and len(x) > limit:
        raise ValueError("Clip over 30 seconds.")
    if not np.isfinite(x).all():
        raise ValueError("Invalid audio samples.")
    return x[:limit]


def prepare(audio, backing=None, snr_db=8, gain=1.):
    """Reference RMS excludes added padding. Repeat short backing as needed."""
    signal = np.pad(audio, (int(.6 * RATE), RATE))
    if backing is not None:
        music = np.resize(backing, len(signal))
        rms = np.sqrt(np.mean(music * music, dtype=np.float64))
        if rms == 0:
            raise ValueError("Silent background.")
        signal = signal + music * (np.sqrt(np.mean(audio * audio, dtype=np.float64)) / (rms * 10**(snr_db / 20)))
    # Apply loopback attenuation to the complete mix before s16 quantization.
    scale = 32767 / max(1, float(np.abs(signal).max()))
    return np.rint(signal * gain * scale).astype("<i2")


def check_status(kind, **fields):
    if kind == "status" and fields.get("stage") == "cpu_only":
        raise RuntimeError("Whisper switched to CPU. Rerun with --model reazon.")


def score(base, key, ref, audio, backing, snr_db, gain=1.):
    cues, previews, final = [], [], []

    def emit(kind, **fields):
        check_status(kind, **fields)
        if kind == "cue":
            cues.append(fields)
            final.append(engine.position / RATE)
        elif kind == "partial" and fields.get("text"):
            previews.append(engine.position / RATE)

    base.vad.reset()
    engine = worker.SpeechEngine(base.vad, base.recognizer, emit, max_seconds=base.max_seconds,
                                 whisper=base.whisper, live=True)
    # Replay the quantized mono PCM in live frame sizes without writing audio to disk.
    samples = prepare(audio, backing, snr_db, gain).astype(np.float32) / 32768
    start, cpu = time.perf_counter(), time.process_time()
    for i in range(0, len(samples), worker.WINDOW):
        engine.feed(samples[i:i + worker.WINDOW], i)
    engine.finish()
    elapsed, cpu = time.perf_counter() - start, time.process_time() - cpu
    hyp = normalize("".join(c["text"] for c in cues))
    if len(hyp) > 2048:
        raise ValueError("Transcript too long.")
    s, d, i = error_counts(ref, hyp)
    onset = cues[0]["start"] / 1000 if cues else None
    return dict(id=key, chars=len(ref), sub=s, deleted=d, inserted=i, errors=s + d + i, empty=not hyp,
                seconds=len(audio) / RATE, elapsed=elapsed, cpu_seconds=cpu, previews=len(previews), cues=len(cues),
                short_cues=sum(len(normalize(c["text"])) <= 4 for c in cues),
                first_preview_s=round(previews[0] - onset, 3) if previews and cues and previews[0] >= onset else None,
                first_final_s=round(final[0] - onset, 3) if cues else None)


def evaluate(args):
    entries = list(clips(local(args.manifest)))
    backing = decode(local(args.background), background=True) if args.background else None
    folder = worker.MODEL_DIR
    if not worker.SILERO.valid(folder / worker.SILERO.name) or not all(
            m.valid(folder / "reazon-k2-v2" / m.name) for m in REAZON_ASSETS):
        raise ValueError("Install the ReazonSpeech and Silero models first.")
    base = worker.create_engine(folder, check_status, args.model, live=True)
    try:
        rows = [score(base, key, ref, decode(path), backing, args.snr_db, args.gain) for key, path, ref in entries]
    finally:
        base.close()
    totals = {k: sum(r[k] for r in rows) for k in (
        "chars", "sub", "deleted", "inserted", "errors", "empty", "cues", "short_cues",
        "previews", "seconds", "elapsed", "cpu_seconds")}
    totals.update(count=len(rows), exact=sum(not r["errors"] for r in rows), cer=totals["errors"] / totals["chars"])
    for key in ("first_preview_s", "first_final_s"):
        values = [r[key] for r in rows if r[key] is not None]
        totals["median_" + key] = statistics.median(values) if values else None
    return dict(model=args.model, gain=args.gain, snr_db=args.snr_db if backing is not None else None,
                worker_sha256=digest(Path(worker.__file__)), totals=totals, samples=rows)


def main(argv=None):
    from whisper_local import available

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New, unused local JSON file")
    parser.add_argument("--model", choices=("reazon", "whisper"), default="whisper" if available() else "reazon",
                        help="Installed live model (default: %(default)s). Whisper also uses Reazon for short cues.")
    parser.add_argument("--background", type=Path, help="Loop up to the first 20 seconds of local audio")
    parser.add_argument("--snr-db", type=int, choices=range(31), default=8, metavar="0..30")
    parser.add_argument("--gain", type=float, default=1., help="Linear input amplitude, e.g. 0.005 for 0.5%%")
    args = parser.parse_args(argv)
    if not 0 < args.gain <= 1:
        parser.error("--gain must be greater than 0 and at most 1.")
    try:
        output = local(args.out)
        if output.exists():
            parser.error("Choose an unused --out path.")
        report = evaluate(args)
        with output.open("x", encoding="utf8") as fp:
            json.dump(report, fp, ensure_ascii=False, indent=2)
    except (OSError, av.FFmpegError):
        parser.error("Check local input files, output directory and audio formats.")
    except (ValueError, RuntimeError, worker.SpeechError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["totals"]))


if __name__ == "__main__":
    main()
