"""
Convert the PyTorch chord model to a Core ML package.

    python convert.py                 # writes ../ChordDetector/ChordModel.mlpackage
    python convert.py --out X.mlpackage

Saving an .mlpackage needs macOS or Linux (coremltools has no Windows build of
its weight writer). On macOS the script also loads the package with Core ML,
runs it on test chords and checks it against PyTorch.
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import coremltools as ct

from chord_model import (
    CHORD_LABELS, INPUT_NAME, OUTPUT_CHROMA, OUTPUT_SCORES,
    SAMPLE_RATE, WINDOW_SAMPLES, build_model,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "ChordDetector" / "ChordModel.mlpackage"


def convert(convert_to="mlprogram"):
    model = build_model()
    example = torch.zeros(1, WINDOW_SAMPLES)
    traced = torch.jit.trace(model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name=INPUT_NAME, shape=(1, WINDOW_SAMPLES), dtype=np.float32)],
        outputs=[ct.TensorType(name=OUTPUT_SCORES), ct.TensorType(name=OUTPUT_CHROMA)],
        convert_to=convert_to,
        # The CQT sums thousands of taps per bin; keep full precision.
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS16,
    )
    if convert_to != "mlprogram":
        return mlmodel, model

    mlmodel.short_description = (
        "Guitar chord detector. Input: 1 s of mono audio at "
        f"{SAMPLE_RATE} Hz. Output: similarity score (0-100) per chord."
    )
    mlmodel.input_description[INPUT_NAME] = (
        f"Mono audio, {WINDOW_SAMPLES} samples at {SAMPLE_RATE} Hz, range -1..1"
    )
    mlmodel.output_description[OUTPUT_SCORES] = "Similarity 0-100, order: " + ", ".join(CHORD_LABELS)
    mlmodel.output_description[OUTPUT_CHROMA] = "12-note profile C..B, L2-normalized"
    mlmodel.user_defined_metadata["labels"] = json.dumps(CHORD_LABELS)
    mlmodel.user_defined_metadata["sample_rate"] = str(SAMPLE_RATE)
    mlmodel.user_defined_metadata["window_samples"] = str(WINDOW_SAMPLES)
    return mlmodel, model


def verify_on_mac(mlmodel, torch_model):
    """Run Core ML and PyTorch on the same chords; they should agree."""
    from test_model import VOICINGS, guitar_chord
    import librosa

    worst = 0.0
    for name in VOICINGS:
        y = guitar_chord(name, noise=0.005, strum_ms=20)
        y = librosa.resample(y, orig_sr=48000, target_sr=SAMPLE_RATE)[:WINDOW_SAMPLES]
        y = np.pad(y, (0, WINDOW_SAMPLES - len(y)))[None, :].astype(np.float32)

        cm = mlmodel.predict({INPUT_NAME: y})[OUTPUT_SCORES].reshape(-1)
        with torch.no_grad():
            pt = torch_model(torch.from_numpy(y))[0].numpy().reshape(-1)
        worst = max(worst, float(np.max(np.abs(cm - pt))))
        top = CHORD_LABELS[int(cm.argmax())]
        print(f"  {name:<8} -> Core ML: {top:<8} {cm.max():5.1f}%   "
              f"(max diff vs PyTorch {np.max(np.abs(cm - pt)):.3f})")

    print(f"Largest score difference Core ML vs PyTorch: {worst:.3f} points")
    if worst > 0.5:
        sys.exit("Core ML output differs from PyTorch more than expected.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    mlmodel, torch_model = convert()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(args.out))
    print(f"Saved {args.out}")

    if platform.system() == "Darwin":
        print("Verifying with Core ML...")
        verify_on_mac(mlmodel, torch_model)
    else:
        print("Not on macOS: skipped running the model with Core ML.")


if __name__ == "__main__":
    main()
