"""Opt-in Windows integration test, playing two quiet synthetic tones.

Run from the project root with: python tools/verify_process_audio.py --play-test-audio
Only the two short-lived test process trees are captured. No audio is saved.
"""
import argparse
import io
from pathlib import Path
import subprocess
import sys
import threading
import time
import wave

import numpy as np


def play(hz):
    import winsound

    rate = 48000
    pcm = np.sin(np.arange(rate) * (2 * np.pi * hz / rate)) * 128  # about -48 dBFS
    ramp = np.linspace(0, 1, 1200)
    pcm[:len(ramp)] *= ramp
    pcm[-len(ramp):] *= ramp[::-1]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.astype("<i2").tobytes())
    print("ready", flush=True)
    if sys.stdin.readline().strip() == "play":
        winsound.PlaySound(buf.getvalue(), winsound.SND_MEMORY)
        print("done", flush=True)
    sys.stdin.readline()


def verify():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import process_audio as audio

    stop = threading.Event()
    sources, threads, buffers, events = [], [], [], []
    tones = (523, 947)
    try:
        for hz in tones:
            proc = subprocess.Popen([sys.executable, __file__, "--tone", str(hz)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            sources.append(proc)
            if proc.stdout.readline().strip() != "ready":
                raise RuntimeError("player failed")
            buffers.append([])
            events.append(threading.Event())
            target = audio.process_target(proc.pid)
            thread = threading.Thread(target=audio.capture, daemon=True,
                                      args=(target, stop, buffers[-1].append, events[-1].set))
            threads.append(thread)
            thread.start()
        if not all(e.wait(8) for e in events):
            raise RuntimeError("capture failed")
        time.sleep(.15)
        for proc in sources:
            proc.stdin.write("play\n")
            proc.stdin.flush()
        for proc in sources:
            if proc.stdout.readline().strip() != "done":
                raise RuntimeError("playback failed")
        time.sleep(.15)
    finally:
        stop.set()
        for thread in threads:
            thread.join(2)
        for proc in sources:
            proc.stdin.close()
            proc.wait(timeout=5)
    for i, blocks in enumerate(buffers):
        mono = np.frombuffer(b"".join(blocks), dtype="<i2").reshape(-1, audio.CHANNELS).mean(axis=1)
        # Measure each frequency over the loudest contiguous 0.5 seconds.
        n = audio.RATE // 2
        power = np.cumsum(mono ** 2)
        start = np.argmax(power[n:] - power[:-n])
        spectrum = np.abs(np.fft.rfft(mono[start:start+n] * np.hanning(n))) * 4 / n

        def level(hz):
            offset = round(hz * n / audio.RATE)
            return spectrum[offset-3:offset+4].max()

        own, other = level(tones[i]), level(tones[1-i])
        print(f"{tones[i]} Hz: selected={own:.4f}, unrelated={other:.4f} (PCM16 peak units)")
        if own < 1 or other >= own / 100:
            raise RuntimeError("no selected signal or less than 40 dB of isolation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--play-test-audio", action="store_true")
    mode.add_argument("--tone", type=int, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if opts.play_test_audio:
        verify()
    else:
        play(opts.tone)
