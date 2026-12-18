"""ReazonSpeech k2-v2 Japanese Zipformer, local sherpa-onnx CPU inference.

Model and license (Apache-2.0): https://huggingface.co/reazon-research/reazonspeech-k2-v2
No model binaries are packaged. The VAD model is shared with SenseVoice.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import urllib.request

from voice_worker import Asset, Cancelled, _copy_verified


REVISION = "291488c8151be24d7da4bf7af26e533fad96e407"
BASE_URL = f"https://huggingface.co/reazon-research/reazonspeech-k2-v2/resolve/{REVISION}/"

# The mixed-precision recipe used by sherpa-onnx keeps the small decoder FP32.
ENCODER = Asset("encoder-epoch-99-avg-1.int8.onnx", 154670139,
                "2c7bd08a8a99f9ddd0d9e458456577b1f6279214e51426f114f9eced44c54e1d")
DECODER = Asset("decoder-epoch-99-avg-1.onnx", 11767836,
                "58b18211ae06265466bfa17172dab574df94f76c8bcb61a3640c28ba860e4124")
JOINER = Asset("joiner-epoch-99-avg-1.int8.onnx", 2696970,
               "49cc7ea1d3d35a40a27442db5e89996da64bf0e683a903dce76e99e57a12e4de")
TOKENS = Asset("tokens.txt", 45754,
               "2c3ac659818a48a0c04010e0593bbc4d7c8a24a054340b01131499c05fd52def")
REAZON_ASSETS = (TOKENS, DECODER, JOINER, ENCODER)


def ensure_reazon(directory: Path, stop, emit):
    """Fetch only missing or corrupt components into a dedicated cache."""
    directory.mkdir(parents=True, exist_ok=True)
    for index, asset in enumerate(REAZON_ASSETS, 1):
        if stop.is_set():
            raise Cancelled
        path = directory / asset.name
        if asset.valid(path):
            continue
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            for attempt in range(3):
                if stop.is_set():
                    raise Cancelled
                emit("status", text=f"下载 ReazonSpeech  {index}/{len(REAZON_ASSETS)}  {asset.name}")
                try:
                    with urllib.request.urlopen(BASE_URL + asset.name, timeout=30) as source:
                        verified = _copy_verified(source, asset, Path(tmp), stop, emit)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    if stop.wait(1 << attempt):
                        raise Cancelled
            verified.replace(path)


class _PaddedStream:
    def __init__(self, stream):
        self.stream = stream

    def accept_waveform(self, sample_rate, samples):
        # The ReazonSpeech reference transcriber pads both sides by 0.9s.
        # Padding protects the initial syllables of short VAD segments. It adds
        # no real-time wait, and the subtitle clock still comes from the VAD.
        import numpy as np
        signal = np.asarray(samples, dtype=np.float32)
        self.stream.accept_waveform(sample_rate, np.pad(signal, int(.9 * sample_rate)))

    @property
    def result(self):
        return self.stream.result


class _ReazonRecognizer:
    def __init__(self, recognizer):
        self.recognizer = recognizer

    def create_stream(self):
        return _PaddedStream(self.recognizer.create_stream())

    def decode_stream(self, stream):
        self.recognizer.decode_stream(stream.stream)


def create_reazon(directory: Path):
    """Use a verified model directory. The caller owns VAD and audio clocks."""
    import sherpa_onnx
    return _ReazonRecognizer(sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(directory / ENCODER.name), decoder=str(directory / DECODER.name),
        joiner=str(directory / JOINER.name), tokens=str(directory / TOKENS.name),
        decoding_method="greedy_search", provider="cpu", num_threads=4,
    ))
