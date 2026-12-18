"""Manually install the optional local Whisper recognizer on Windows x64.

Run from the source checkout. Use --cache DIR --offline for a local, verified
install from the official ZIP, wheel and GGML model. No pip or system install.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import whisper_local as whisper


# Archive digests from the official whisper.cpp GitHub release and PyPI.
CUDA = "whisper-cublas-11.8.0-bin-x64.zip"
CUBLAS = "nvidia_cublas_cu11-11.11.3.6-py3-none-win_amd64.whl"
MODEL = whisper.MODEL
SOURCES = {
    CUDA: ("https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.2/" + CUDA,
           (269446789, "1776668730f5594a0b15f930225779e863dd8280397f9ee7c6e47ccf82bbb203")),
    CUBLAS: ("https://files.pythonhosted.org/packages/0b/1d/"
             "7a78cd36fd5e3da4021b3ac2c2c8b2651dd72345b7c3ecc0d3e051884f50/" + CUBLAS,
             (427234740, "6ab12b1302bef8ac1ff4414edd1c059e57f4833abef9151683fb8f4de25900be")),
    MODEL: ("https://huggingface.co/ggerganov/whisper.cpp/resolve/"
            "5359861c739e955e79d9a303bcbc70fb988958b1/" + MODEL, whisper.FILES[MODEL]),
}


def _copy(source, target: Path, expected):
    size, _ = expected
    with target.open("xb") as dest:
        while block := source.read(1024 * 1024):
            if dest.tell() + len(block) > size:
                raise ValueError(f"文件超出预期大小 {target.name}")
            dest.write(block)
    if not whisper.verified(target, expected):
        raise ValueError(f"校验失败 {target.name}")


def _source(name, work: Path, cache: Path | None, offline: bool):
    url, expected = SOURCES[name]
    if cache is not None and (cache / name).is_file():
        path = cache / name
        if not whisper.verified(path, expected):
            raise ValueError(f"缓存文件校验失败 {name}")
        return path
    if offline:
        raise FileNotFoundError(f"离线缓存缺少 {name}")
    print(f"下载 {name}  ({expected[0] / 1e6:.0f} MB)", flush=True)
    path = work / name
    with urllib.request.urlopen(url, timeout=60) as response:
        _copy(response, path, expected)
    return path


def install(root: Path, cache: Path | None = None, offline=False):
    if whisper.installed(root, check_hash=True):
        return
    if root.exists() and (not whisper._regular(root, directory=True)
                          or any(p.name not in whisper.FILES or not whisper._regular(p) for p in root.iterdir())):
        raise ValueError(f"目录含额外文件或链接，已保留原文件，请检查 {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        work = Path(temp)
        stage = work / "install"
        stage.mkdir()
        for name, prefix in ((CUDA, "Release/"), (CUBLAS, "nvidia/cublas/bin/")):
            archive = _source(name, work, cache, offline)
            with zipfile.ZipFile(archive) as bundle:
                for dll, expected in whisper.FILES.items():
                    if dll == MODEL or dll.startswith("cublas") != (name == CUBLAS):
                        continue
                    with bundle.open(prefix + dll) as source:
                        _copy(source, stage / dll, expected)
        model = _source(MODEL, work, cache, offline)
        if model.parent == work:
            model.replace(stage / MODEL)
        else:
            with model.open("rb") as source:
                _copy(source, stage / MODEL, whisper.FILES[MODEL])
        if root.exists():
            for name in whisper.FILES:
                (stage / name).replace(root / name)
        else:
            stage.rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="从这里读取官方 ZIP、cuBLAS wheel 和模型文件")
    parser.add_argument("--offline", action="store_true", help="缺文件时直接报错，不联网")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        parser.error("仅支持 Windows x64 和 NVIDIA 显卡。")
    root = whisper.model_dir()
    print(f"准备 Whisper 组件至 {root}", flush=True)
    try:
        install(root, args.cache, args.offline)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"安装失败，{exc}\n")
    print("Whisper 本地文件已就绪。")


if __name__ == "__main__":
    main()
