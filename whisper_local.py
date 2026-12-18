"""Optional offline Whisper large-v3-turbo Q5_0, Windows x64, CUDA 11.8.

Only tools/install_whisper.py provisions the files. No native dependency is
loaded until the speech worker explicitly asks for this model.
"""
from __future__ import annotations

import ctypes as c
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import stat
import sys


MODEL = "ggml-large-v3-turbo-q5_0.bin"
# Pin the installed contents as well as the upstream archives. The DLLs are
# ordered so dependencies are loaded explicitly before the libraries using them.
FILES = {
    "cudart64_110.dll": (526848, "ba5c2fb526c4ee4bb218ceb3fa5e8bfde89ce474f38711fdcce802549bf9fc6f"),
    "cublasLt64_11.dll": (544070144, "3d06ca4e4893adb7a153ecd23a540e92817c967312b44646d8c3f91b089196e6"),
    "cublas64_11.dll": (88668160, "8ca516b96b29c2fba2344909a896bc1cd7951f6cd11fe595a8a3929c02cccbed"),
    "ggml-base.dll": (650752, "75abdb3a406ce010dcff57cd7cc2d1d88222b36ca166cb1f07ba692dc45fb67b"),
    "ggml.dll": (66560, "174fb3ef155b6e9854dd9f5d2bdc5f0a6439343d90e32366f43e230c4c73aa94"),
    "ggml-cpu-x64.dll": (769024, "80e34e90d4782fc33c2e2afbc45a00f3f7a5cc6b761cc440d6cd98284ee53cfd"),
    "ggml-cuda.dll": (536345088, "ebae99dd939d60c291dd0895fb7a43765d124b77a8c053a45313013dc90ee087"),
    "whisper.dll": (1310208, "09c3ac78895532667b493c84c64da5109819e902ec500a87c34a86c359a58339"),
    MODEL: (574041195, "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"),
}


def model_dir() -> Path:
    override = os.getenv("VNTL_WHISPER_DIR")
    if override:
        return Path(override).expanduser().absolute()
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve()
        for parent in base.parents:
            if (parent / ".models").is_dir():
                return parent / ".models" / "whisper"
    else:
        base = Path(__file__).resolve()
    return base.parent / ".models" / "whisper"


def _regular(path: Path, *, directory=False) -> bool:
    info = path.lstat()
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    return stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)


def verified(path: Path, expected: tuple[int, str]) -> bool:
    size, digest = expected
    if not _regular(path) or path.stat().st_size != size:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == digest


def installed(root: Path, *, check_hash: bool) -> bool:
    try:
        if not _regular(root, directory=True) or {p.name for p in root.iterdir()} != FILES.keys():
            return False
        for name, expected in FILES.items():
            path = root / name
            if check_hash:
                if not verified(path, expected):
                    return False
            elif not _regular(path) or path.stat().st_size != expected[0]:
                return False
        return True
    except OSError:
        return False


def available() -> bool:
    """Cheap UI probe. The worker verifies hashes again before loading."""
    return os.name == "nt" and c.sizeof(c.c_void_p) == 8 and installed(model_dir(), check_hash=False)


def low_commit_memory() -> bool:
    """Avoid exhausting Windows commit while a large game/emulator is loaded.

    Check after CPU ASR loads. The CUDA path needed about 1.7 GiB more commit
    in testing. Leave some headroom for the game and native decoding buffers.
    """
    if os.name != "nt":
        return False

    class MemoryStatus(c.Structure):
        _fields_ = [("size", c.c_uint32), ("load", c.c_uint32),
                    ("total_phys", c.c_uint64), ("avail_phys", c.c_uint64),
                    ("total_commit", c.c_uint64), ("avail_commit", c.c_uint64),
                    ("total_vm", c.c_uint64), ("avail_vm", c.c_uint64), ("extended", c.c_uint64)]

    status = MemoryStatus(size=c.sizeof(MemoryStatus))
    query = c.WinDLL("kernel32").GlobalMemoryStatusEx
    query.argtypes = [c.POINTER(MemoryStatus)]
    query.restype = c.c_int
    return bool(query(c.byref(status))) and status.avail_commit < 3 * 1024 ** 3


# By-value structs from ggml-org/whisper.cpp v1.9.2 include/whisper.h.
# Keep the version, DLL hashes and layout checks in sync when upgrading.
I, P, B, F, S, Z = c.c_int, c.c_void_p, c.c_bool, c.c_float, c.c_char_p, c.c_size_t


def fields(kind, names):
    return [(name, kind) for name in names.split()]


class ContextParams(c.Structure):
    _fields_ = (fields(B, 'use_gpu flash_attn') + [('gpu_device', I), ('dtw', B)]
                + fields(I, 'preset n_top') + [('n_heads', Z), ('heads', P), ('mem_size', Z)])


class FullParams(c.Structure):
    _fields_ = (fields(I, 'strategy n_threads n_max_text_ctx offset_ms duration_ms')
                + fields(B, 'translate no_context no_timestamps single_segment print_special print_progress '
                            'print_realtime print_timestamps token_timestamps')
                + fields(F, 'thold_pt thold_ptsum')
                + [('max_len', I), ('split_on_word', B), ('max_tokens', I), ('debug_mode', B), ('audio_ctx', I),
                   ('tdrz_enable', B), ('suppress_regex', S), ('initial_prompt', S), ('carry_initial_prompt', B),
                   ('prompt_tokens', P), ('prompt_n_tokens', I), ('language', S)]
                + fields(B, 'detect_language suppress_blank suppress_nst')
                + fields(F, 'temperature max_initial_ts length_penalty temperature_inc entropy_thold '
                            'logprob_thold no_speech_thold')
                + [('best_of', I), ('beam_size', I), ('patience', F)]
                + fields(P, 'new_segment new_data progress progress_data encoder encoder_data abort abort_data '
                            'logits logits_data grammar_rules')
                + [('n_rules', Z), ('start_rule', Z), ('penalty', F), ('vad', B), ('vad_path', S),
                   ('threshold', F), ('min_speech', I), ('min_silence', I), ('max_speech', F),
                   ('pad', I), ('overlap', F)])


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = args
    return fn


@lru_cache(maxsize=1)
def _libraries(root: Path):
    # LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32.
    # Do not scan PATH, the working directory or other ggml plugins.
    libs = {name: c.CDLL(str(root / name), winmode=0x900)
            for name in FILES if name.endswith(".dll")}
    api = libs["whisper.dll"]
    if (bind(api, "whisper_version", S)() != b"1.9.2" or c.sizeof(ContextParams) != 48
            or c.sizeof(FullParams) != 304):
        raise RuntimeError("Whisper 版本或接口不兼容。")
    register = bind(libs["ggml.dll"], "ggml_backend_register", None, P)
    count = bind(libs["ggml-base.dll"], "ggml_backend_reg_dev_count", Z, P)
    for name in ("ggml-cpu-x64.dll", "ggml-cuda.dll"):
        backend = bind(libs[name], "ggml_backend_init", P)()
        if not backend or not count(backend):
            raise RuntimeError(f"无法启用 Whisper 后端 {name}，请检查 NVIDIA 显卡和驱动。")
        register(backend)
    bind(api, "whisper_free", None, P)
    bind(api, "whisper_full_n_segments", I, P)
    bind(api, "whisper_full_get_segment_text", S, P, I)
    bind(api, "whisper_full", I, P, FullParams, P, I)
    return libs


class _Whisper:
    """Single-threaded recognizer. The caller owns VAD and caption timing."""

    def __init__(self, root: Path):
        import numpy as np

        self.libs = _libraries(root)
        self.api = api = self.libs["whisper.dll"]
        cp = bind(api, "whisper_context_default_params", ContextParams)()
        cp.use_gpu = cp.flash_attn = True
        params = bind(api, "whisper_full_default_params", FullParams, I)(0)
        if params.language != b"en" or not 0.5 < params.no_speech_thold < 0.9:
            raise RuntimeError("Whisper 默认参数异常。")
        params.n_threads = 4
        params.language = b"ja"
        params.no_context = params.no_timestamps = params.single_segment = True
        params.print_progress = params.print_realtime = params.print_special = params.print_timestamps = False
        params.temperature_inc = params.temperature = 0
        params.suppress_nst = True
        params.best_of = 1
        self.params = params
        self.ctx = bind(api, "whisper_init_from_file_with_params", P, S, ContextParams)(
            os.fsencode(root / MODEL), cp)
        if not self.ctx:
            raise RuntimeError("无法加载 Whisper 模型，请检查显存和模型文件。")
        try:
            self.silence_fingerprint = self.recognize(np.zeros(6 * 16000, dtype=np.float32))
        except BaseException:
            self.close()
            raise

    def recognize(self, samples_float32) -> str:
        import numpy as np

        if not self.ctx:
            raise RuntimeError("Whisper 已关闭。")
        audio = np.ascontiguousarray(samples_float32, dtype=np.float32)
        if audio.ndim != 1 or len(audio) > 30 * 16000 or not np.isfinite(audio).all():
            raise ValueError("Whisper 需要至多 30 秒的 16 kHz 单声道音频。")
        if not len(audio):
            return ""
        if self.api.whisper_full(self.ctx, self.params, audio.ctypes.data, len(audio)):
            raise RuntimeError("Whisper 识别失败。")
        segments = self.api.whisper_full_n_segments(self.ctx)
        return "".join(self.api.whisper_full_get_segment_text(self.ctx, i).decode("utf8", "replace")
                       for i in range(segments)).strip()

    def close(self):
        if self.ctx:
            self.api.whisper_free(self.ctx)
            self.ctx = None


def create_whisper():
    root = model_dir()
    if os.name != "nt" or c.sizeof(P) != 8 or not installed(root, check_hash=True):
        raise RuntimeError("Whisper 仅支持 Windows x64，模型或运行库缺失、被修改或含多余文件。")
    return _Whisper(root)
