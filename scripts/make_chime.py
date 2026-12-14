"""Generate the soft alert chime (noacne/assets/chime.wav). Run once; the output is committed."""
import wave
from pathlib import Path

import numpy as np

RATE = 44100


def tone(freq, dur, start, total):
    t = np.arange(int(total * RATE)) / RATE
    env = np.where(t >= start, np.exp(-(t - start) * 5.0) * np.clip((t - start) * 200, 0, 1), 0)
    return env * (np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * 2 * freq * t))


total = 1.2
sig = 0.5 * tone(659.25, 1.0, 0.0, total) + 0.45 * tone(987.77, 1.0, 0.16, total)  # E5, B5
sig = sig / np.abs(sig).max() * 0.35
out = Path(__file__).resolve().parent.parent / "noacne" / "assets" / "chime.wav"
with wave.open(str(out), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(RATE)
    w.writeframes((sig * 32767).astype("<i2").tobytes())
print("wrote", out)
