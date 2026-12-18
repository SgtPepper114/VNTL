"""Windows WASAPI process-tree loopback. Never opens the default audio endpoint.

The GUI remembers the selected process's creation time. The worker checks it
again and holds a process handle for the whole capture. All audio COM calls
run in a single MTA; the activation callback only signals a threading.Event.
"""
from __future__ import annotations

import _winapi as win
from contextlib import ExitStack
import ctypes as ct
from ctypes import POINTER, WINFUNCTYPE, byref, c_long, c_uint16, c_uint32, c_uint64, c_void_p
import threading
from uuid import UUID


RATE = 48000
CHANNELS = 2
_BLOCK = CHANNELS * 2                  # PCM 16-bit
_AUDIO_CLIENT = UUID("1cb9ad4c-dbfa-4c32-b178-c2f568a703b2").bytes_le
_CAPTURE_CLIENT = UUID("c8adbd64-e71e-48a0-a4de-185c395cd317").bytes_le
_HANDLER_IIDS = {
    UUID("00000000-0000-0000-C000-000000000046").bytes_le,  # IUnknown
    UUID("94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90").bytes_le,  # IAgileObject
    UUID("41D949AB-9862-444A-80F6-C261334DA5EB").bytes_le,  # CompletionHandler
}

_kernel = ct.WinDLL("kernel32", use_last_error=True)
_kernel.GetProcessTimes.argtypes = [c_void_p] + [POINTER(c_uint64)] * 4
_kernel.GetProcessTimes.restype = ct.c_int
_kernel.CreateEventW.argtypes = [c_void_p, ct.c_int, ct.c_int, ct.c_wchar_p]
_kernel.CreateEventW.restype = c_void_p


class ProcessEnded(Exception):
    """The original process is missing, has exited, or its PID was recycled."""


def _open(pid: int) -> int:
    # SYNCHRONIZE + PROCESS_QUERY_LIMITED_INFORMATION. No access to process memory.
    return win.OpenProcess(0x100000 | 0x1000, False, pid)


def _created(handle: int) -> int:
    created, exited, kernel, user = (c_uint64() for _ in range(4))
    if not _kernel.GetProcessTimes(handle, byref(created), byref(exited), byref(kernel), byref(user)):
        raise ct.WinError(ct.get_last_error())
    if win.WaitForSingleObject(handle, 0) != win.WAIT_TIMEOUT:
        raise ProcessEnded()
    return created.value


def process_target(pid: int) -> tuple[int, int] | None:
    """Resolve a live selection without retaining a Windows handle in the GUI."""
    try:
        handle = _open(pid)
        try:
            return pid, _created(handle)
        finally:
            win.CloseHandle(handle)
    except (ProcessEnded, OSError, OverflowError, ValueError):
        return None


class _Activation(ct.Structure):
    _fields_ = [("type", c_uint32), ("pid", c_uint32), ("mode", c_uint32)]


class _BlobVariant(ct.Structure):
    # PROPVARIANT with VT_BLOB, including pointer alignment on both Windows ABIs.
    _fields_ = [("vt", c_uint16), ("reserved", c_uint16 * 3),
                ("size", c_uint32), ("data", c_void_p)]


class _WaveFormat(ct.Structure):
    _pack_ = 1
    _fields_ = [("format", c_uint16), ("channels", c_uint16), ("rate", c_uint32),
                ("bytes_sec", c_uint32), ("align", c_uint16), ("bits", c_uint16),
                ("extra", c_uint16)]


def _check(hr):
    if hr < 0:
        raise OSError(f"WASAPI HRESULT 0x{hr & 0xffffffff:08X}")


def _method(obj, slot, *types):
    table = ct.cast(obj, POINTER(POINTER(c_void_p)))[0]
    return WINFUNCTYPE(c_long, c_void_p, *types)(table[slot])


def _release(obj):
    _method(obj, 2)(obj)


# Pin each COM handler until both Python and the asynchronous operation let go.
# Callbacks acquire the GIL. They access no UI or audio state.
_handlers = {}


@WINFUNCTYPE(c_uint32, c_void_p)
def _add_ref(this):
    handler = _handlers[this]
    handler.refs += 1
    return handler.refs


@WINFUNCTYPE(c_uint32, c_void_p)
def _drop_ref(this):
    handler = _handlers[this]
    handler.refs -= 1
    if not handler.refs:
        del _handlers[this]
    return handler.refs


@WINFUNCTYPE(c_long, c_void_p, c_void_p, POINTER(c_void_p))
def _query(this, iid, result):
    if ct.string_at(iid, 16) not in _HANDLER_IIDS:
        result[0] = None
        return -2147467262  # E_NOINTERFACE
    result[0] = this
    _add_ref(this)
    return 0


@WINFUNCTYPE(c_long, c_void_p, c_void_p)
def _completed(this, operation):
    _handlers[this].done.set()
    return 0


_VTABLE = (c_void_p * 4)(*(ct.cast(method, c_void_p) for method in
                           (_query, _add_ref, _drop_ref, _completed)))


class _Handler:
    def __init__(self, pid):
        self.done = threading.Event()
        self.refs = 1
        self.vtable = c_void_p(ct.addressof(_VTABLE))
        self.address = ct.addressof(self.vtable)
        # AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK, INCLUDE_TARGET_PROCESS_TREE
        self.params = _Activation(1, pid, 0)
        self.blob = _BlobVariant(vt=65, size=ct.sizeof(self.params), data=ct.addressof(self.params))
        _handlers[self.address] = self


def _activate(pid):
    activate = ct.WinDLL("mmdevapi").ActivateAudioInterfaceAsync
    activate.argtypes = [ct.c_wchar_p, c_void_p, POINTER(_BlobVariant), c_void_p, POINTER(c_void_p)]
    activate.restype = c_long
    handler = _Handler(pid)
    op = c_void_p()
    try:
        _check(activate(r"VAD\Process_Loopback", _AUDIO_CLIENT, byref(handler.blob),
                        handler.address, byref(op)))
        if not handler.done.wait(5):
            raise TimeoutError("WASAPI activation timed out")
        client = c_void_p()
        result = c_long()
        # IActivateAudioInterfaceAsyncOperation::GetActivateResult
        _check(_method(op, 3, POINTER(c_long), POINTER(c_void_p))(op, byref(result), byref(client)))
        _check(result.value)
        if not client:
            raise OSError("WASAPI activation returned no client")
        return client
    finally:
        if op:
            _release(op)
        _drop_ref(handler.address)


def _read_packets(capture, push, stop):
    # IAudioCaptureClient::GetBuffer / ReleaseBuffer / GetNextPacketSize.
    u32p = POINTER(c_uint32)
    get = _method(capture, 3, POINTER(c_void_p), u32p, u32p, c_void_p, c_void_p)
    release = _method(capture, 4, c_uint32)
    next_size = _method(capture, 5, u32p)
    data = c_void_p()
    frames, flags = c_uint32(), c_uint32()

    def drain():
        while not stop.is_set():
            _check(next_size(capture, byref(frames)))
            if not frames.value:
                return
            _check(get(capture, byref(data), byref(frames), byref(flags), None, None))
            if not frames.value:
                return
            try:
                size = frames.value * _BLOCK
                # AUDCLNT_BUFFERFLAGS_SILENT packets may carry a null pointer.
                silent = flags.value & 2 or not data.value
                push(bytes(size) if silent else ct.string_at(data, size))
            finally:
                _check(release(capture, frames.value))
    return drain


def capture(target: tuple[int, int], stop: threading.Event, push, ready):
    """Write 48 kHz stereo s16 packets to a non-blocking sink until stopped."""
    pid, created = target
    with ExitStack() as stack:
        handle = _open(pid)
        stack.callback(win.CloseHandle, handle)
        if _created(handle) != created:
            raise ProcessEnded()
        ole = ct.WinDLL("ole32")
        _check(ole.CoInitializeEx(None, 0))  # COINIT_MULTITHREADED
        stack.callback(ole.CoUninitialize)
        client = _activate(pid)
        stack.callback(_release, client)
        if stop.is_set():
            return
        if _created(handle) != created:
            raise ProcessEnded()
        fmt = _WaveFormat(1, CHANNELS, RATE, RATE * _BLOCK, _BLOCK, 16, 0)
        # IAudioClient::Initialize, shared LOOPBACK | EVENTCALLBACK | AUTOCONVERTPCM.
        initialize = _method(client, 3, c_uint32, c_uint32, c_uint64, c_uint64,
                             POINTER(_WaveFormat), c_void_p)
        _check(initialize(client, 0, 0x00020000 | 0x00040000 | 0x80000000,
                          200_000, 0, byref(fmt), None))
        event = _kernel.CreateEventW(None, False, False, None)
        if not event:
            raise ct.WinError(ct.get_last_error())
        stack.callback(win.CloseHandle, event)
        _check(_method(client, 13, c_void_p)(client, event))  # SetEventHandle
        reader = c_void_p()
        _check(_method(client, 14, c_void_p, POINTER(c_void_p))(
            client, _CAPTURE_CLIENT, byref(reader)))  # GetService
        stack.callback(_release, reader)
        drain = _read_packets(reader, push, stop)
        _check(_method(client, 10)(client))  # Start
        stack.callback(_method(client, 11), client)  # Stop
        ready()
        while not stop.is_set():
            signal = win.WaitForMultipleObjects([handle, event], False, 100)
            if signal == win.WAIT_OBJECT_0:
                raise ProcessEnded()
            if signal == win.WAIT_OBJECT_0 + 1:
                drain()
