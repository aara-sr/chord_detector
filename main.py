"""
Guitar Major Chord Detector - Version 2

Detects these major chords from an audio file:
    C = C, E, G
    E = E, G#, B
    G = G, B, D
    D = D, F#, A

This version uses DSP only:
    audio -> CQT/chroma -> chord-template similarity -> result

No training data or machine-learning model is required.

Change AUDIO_FILE below to test another recording.
"""

from pathlib import Path
import numpy as np
import librosa
import matplotlib.pyplot as plt


# ============================================================
# CHANGE THIS PATH
# ============================================================
AUDIO_FILE = "audio/cc.wav"

# Minimum similarity score required to call a chord confidently.
CHORD_THRESHOLD = 65.0

# Audio analysis settings.
SR = 22050
HOP_LENGTH = 1024
FRAME_LENGTH = 4096
MIN_ACTIVE_RMS = 0.01

PITCH_CLASSES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

# Major chord definitions.
CHORDS = {
    "C major": ["C", "E", "G"],
    "E major": ["E", "G#", "B"],
    "G major": ["G", "B", "D"],
    "D major": ["D", "F#", "A"],
}


def load_audio(path: str):
    """Load an audio file as mono at the chosen sample rate."""
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(
            f"Audio file not found: {p}\n"
            "Put your recording in the audio folder or change AUDIO_FILE in main.py."
        )

    try:
        y, sr = librosa.load(p, sr=SR, mono=True)
    except Exception as exc:
        raise RuntimeError(f"Could not read audio file '{p}': {exc}") from exc

    if y.size == 0:
        raise ValueError("The audio file contains no samples.")

    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    return y, sr


def get_active_frames(y: np.ndarray):
    """Find frames containing enough audio energy."""
    rms = librosa.feature.rms(
        y=y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        center=True,
    )[0]

    return rms > MIN_ACTIVE_RMS, rms


def compute_chroma(y: np.ndarray, sr: int, active_mask: np.ndarray):
    """
    Calculate a 12-bin CQT chroma representation.

    Order:
        C C# D D# E F F# G G# A A# B
    """
    chroma = librosa.feature.chroma_cqt(
        y=y,
        sr=sr,
        hop_length=HOP_LENGTH,
        bins_per_octave=36,
    )

    n = min(chroma.shape[1], active_mask.shape[0])
    chroma = chroma[:, :n]
    active_mask = active_mask[:n]

    if not np.any(active_mask):
        raise ValueError(
            "No sufficiently loud audio frames were found. "
            "The recording may be silent or too quiet."
        )

    active_chroma = chroma[:, active_mask]

    # Average the active frames.
    profile = np.mean(active_chroma, axis=1)

    # Normalize volume away.
    norm = np.linalg.norm(profile)
    if norm == 0:
        raise ValueError("Could not extract usable pitch information.")

    profile = profile / norm

    return profile, active_mask


def make_chord_template(notes):
    """
    Create a normalized chroma template for a major chord.

    Chord tones receive weight 1.
    A small amount of tolerance is added to nearby/non-chord pitch
    classes because real guitar recordings contain harmonics and noise.
    """
    template = np.zeros(12, dtype=np.float64)

    for note in notes:
        template[PITCH_CLASSES.index(note)] = 1.0

    # Normalize.
    template /= np.linalg.norm(template)

    return template


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity."""
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def calculate_chord_scores(profile):
    """Calculate similarity to every supported chord."""
    scores = {}

    for chord_name, notes in CHORDS.items():
        template = make_chord_template(notes)
        similarity = cosine_similarity(profile, template)

        # Convert to 0-100.
        score = np.clip(similarity * 100.0, 0.0, 100.0)
        scores[chord_name] = float(score)

    return scores


def make_plot(profile, scores, output_path: Path):
    """Save a simple chroma plot with detected chord scores."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    axes[0].bar(PITCH_CLASSES, profile)
    axes[0].set_xlabel("Pitch class")
    axes[0].set_ylabel("Normalized energy")
    axes[0].set_title("Average Chroma Profile")

    chord_names = list(scores.keys())
    chord_scores = [scores[name] for name in chord_names]

    axes[1].bar(chord_names, chord_scores)
    axes[1].set_ylabel("Similarity score (%)")
    axes[1].set_title("Chord Similarity")
    axes[1].set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    print("=" * 56)
    print("             GUITAR MAJOR CHORD DETECTOR")
    print("=" * 56)

    try:
        y, sr = load_audio(AUDIO_FILE)

        duration = len(y) / sr
        print(f"Audio file:        {AUDIO_FILE}")
        print(f"Duration:          {duration:.2f} seconds")
        print(f"Sample rate:       {sr} Hz")

        active_mask, _ = get_active_frames(y)

        profile, active_mask = compute_chroma(
            y,
            sr,
            active_mask,
        )

        scores = calculate_chord_scores(profile)

        # Sort chords from most similar to least similar.
        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        print(f"Active frames:     {int(np.sum(active_mask))}")
        print()
        print("Chord scores:")

        for chord_name, score in ranked:
            print(f"  {chord_name:<10} {score:6.1f}%")

        best_chord, best_score = ranked[0]

        print()
        print(f"Best match:        {best_chord}")
        print(f"Confidence score:  {best_score:.1f}%")

        if best_score >= CHORD_THRESHOLD:
            print(f"Verdict:            {best_chord}")
        else:
            print("Verdict:            UNCERTAIN / NOT ONE OF THE 4 CHORDS")

        print()
        print("Strongest pitch classes:")

        pitch_ranked = np.argsort(profile)[::-1]

        for idx in pitch_ranked[:6]:
            print(f"  {PITCH_CLASSES[idx]:>2}: {profile[idx]:.3f}")

        print("=" * 56)

        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)

        plot_path = output_dir / "chroma_analysis.png"
        make_plot(profile, scores, plot_path)

        print(f"\nAnalysis plot saved to: {plot_path}")

    except Exception as exc:
        print("\nERROR:")
        print(exc)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
