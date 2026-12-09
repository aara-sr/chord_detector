"""
Checks the PyTorch model against the original Python detector (../../main.py).

main.py is only imported, never modified. For each test chord the script runs
both pipelines and reports:
    - top-1 chord from each
    - cosine similarity between their 12-note profiles
    - margin between best and runner-up score (how decisive the call is)

Synthetic guitar chords are generated at 48 kHz (a typical iPhone mic rate),
then resampled to each pipeline's rate, just like the app will do.

Run:  python test_model.py
"""

import sys
from pathlib import Path

import numpy as np
import librosa
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import main as reference  # noqa: E402  (the untouched Python detector)

from chord_model import (  # noqa: E402
    CHORD_LABELS, SAMPLE_RATE, WINDOW_SAMPLES, build_model,
)

MIC_RATE = 48000

# Open-position guitar voicings (MIDI note numbers).
VOICINGS = {
    "C major": [48, 52, 55, 60, 64],
    "E major": [40, 47, 52, 56, 59, 64],
    "G major": [43, 47, 50, 55, 59, 67],
    "D major": [50, 57, 62, 66],
    "E minor": [40, 47, 52, 55, 59, 64],
}


def guitar_chord(name, cents=0.0, noise=0.0, strum_ms=0.0, seed=0, sr=MIC_RATE, seconds=1.0):
    rng = np.random.default_rng(seed)
    n = int(sr * seconds)
    t = np.arange(n) / sr
    y = np.zeros(n)
    for i, midi in enumerate(VOICINGS[name]):
        f = 440.0 * 2 ** ((midi - 69 + cents / 100.0) / 12)
        start = int(i * strum_ms / 1000 * sr)
        tt = t[: n - start]
        string = sum((0.6 ** (h - 1)) * np.sin(2 * np.pi * f * h * tt + rng.uniform(0, 6.28))
                     for h in range(1, 8))
        y[start:] += string * np.exp(-tt * rng.uniform(1.0, 2.5))
    y = y / np.max(np.abs(y)) * 0.1
    y += rng.normal(0, noise, n)
    return y.astype(np.float32)


def reference_scores(y48):
    y = librosa.resample(y48, orig_sr=MIC_RATE, target_sr=reference.SR)
    y = y / np.max(np.abs(y))
    mask, _ = reference.get_active_frames(y)
    profile, _ = reference.compute_chroma(y, reference.SR, mask)
    scores = reference.calculate_chord_scores(profile)
    return np.array([scores[c] for c in CHORD_LABELS]), profile


def model_scores(model, y48):
    y = librosa.resample(y48, orig_sr=MIC_RATE, target_sr=SAMPLE_RATE)
    y = np.pad(y, (0, max(0, WINDOW_SAMPLES - len(y))))[:WINDOW_SAMPLES]
    with torch.no_grad():
        scores, profile = model(torch.from_numpy(y[None, :].astype(np.float32)))
    return scores[0].numpy(), profile[0].numpy()


def margin(scores):
    s = np.sort(scores)[::-1]
    return s[0] - s[1]


CONDITIONS = {
    "clean": dict(),
    "noisy (~20 dB SNR)": dict(noise=0.007),
    "detuned +25 cents": dict(cents=25),
    "detuned -25 cents": dict(cents=-25),
    "strummed (30 ms/string)": dict(strum_ms=30),
    "noisy+detuned+strummed": dict(noise=0.007, cents=-20, strum_ms=25),
}


def main():
    model = build_model()
    failures = 0
    cosines = []

    for cond, kwargs in CONDITIONS.items():
        print(f"\n== {cond}")
        print(f"   {'played':<9} {'main.py':<17} {'model':<17} {'profile cos':>11}")
        for name in VOICINGS:
            for seed in range(3):
                y = guitar_chord(name, seed=seed, **kwargs)
                rs, rp = reference_scores(y)
                ms, mp = model_scores(model, y)
                cos = float(np.dot(rp, mp))
                cosines.append(cos)
                r_top, m_top = CHORD_LABELS[rs.argmax()], CHORD_LABELS[ms.argmax()]
                ok = m_top == name
                failures += not ok
                if seed == 0 or not ok:
                    print(f"   {name:<9} {r_top:<8}({margin(rs):4.1f}) "
                          f"{m_top:<8}({margin(ms):4.1f})  {cos:11.3f}"
                          + ("" if ok else "   <-- MODEL WRONG"))

    print("\n(numbers in brackets = best score minus runner-up)")
    print(f"profile cosine vs main.py: mean {np.mean(cosines):.3f}, min {np.min(cosines):.3f}")
    total = len(CONDITIONS) * len(VOICINGS) * 3
    print(f"model correct: {total - failures}/{total}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
