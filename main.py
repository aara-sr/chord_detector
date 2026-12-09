"""
Guitar Chord Detector - Version 3

Detects these chords:
    C major = C, E, G
    E major = E, G#, B
    G major = G, B, D
    D major = D, F#, A
    E minor = E, G, B

This version uses DSP only:
    audio -> CQT/chroma -> chord-template similarity -> result

No training data or machine-learning model is required.

Usage:
    python main.py                      # listen to the microphone (live)
    python main.py --file audio/c.wav   # analyze a recording instead
    python main.py --list-devices       # show available input devices
    python main.py --device 2           # use a specific input device
"""

import argparse
import queue
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import librosa

# The short live window makes librosa's CQT warn about its lowest octaves; harmless.
warnings.filterwarnings("ignore", message=r"n_fft=\d+ is too large")


# ============================================================
# SETTINGS
# ============================================================

# Minimum similarity score required to call a chord confidently.
CHORD_THRESHOLD = 65.0

# Audio analysis settings.
SR = 22050
HOP_LENGTH = 1024
FRAME_LENGTH = 4096
MIN_ACTIVE_RMS = 0.01

# Live (microphone) settings.
LIVE_WINDOW_SECONDS = 1.0     # how much recent audio each analysis looks at
LIVE_UPDATE_SECONDS = 0.25    # how often the display refreshes
LIVE_MIN_RMS = 0.005          # below this, the input is treated as silence
LIVE_SILENCE_HINT_SECONDS = 5.0

PITCH_CLASSES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

# Chord definitions.
CHORDS = {
    "C major": ["C", "E", "G"],
    "E major": ["E", "G#", "B"],
    "G major": ["G", "B", "D"],
    "D major": ["D", "F#", "A"],
    "E minor": ["E", "G", "B"],
}


# ============================================================
# ANALYSIS
# ============================================================

def load_audio(path: str):
    """Load an audio file as mono at the chosen sample rate."""
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(
            f"Audio file not found: {p}\n"
            "Put your recording in the audio folder or pass --file <path>."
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
    """Create a normalized chroma template: chord tones get weight 1."""
    template = np.zeros(12, dtype=np.float64)

    for note in notes:
        template[PITCH_CLASSES.index(note)] = 1.0

    template /= np.linalg.norm(template)

    return template


CHORD_TEMPLATES = {name: make_chord_template(notes) for name, notes in CHORDS.items()}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity."""
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def calculate_chord_scores(profile):
    """Calculate similarity (0-100) to every supported chord."""
    scores = {}

    for chord_name, template in CHORD_TEMPLATES.items():
        similarity = cosine_similarity(profile, template)
        scores[chord_name] = float(np.clip(similarity * 100.0, 0.0, 100.0))

    return scores


def rank_scores(scores):
    """Sort chords from most similar to least similar."""
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# ============================================================
# FILE MODE
# ============================================================

def make_plot(profile, scores, output_path: Path):
    """Save a simple chroma plot with detected chord scores."""
    import matplotlib.pyplot as plt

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


def run_file(audio_file: str):
    print("=" * 56)
    print("                GUITAR CHORD DETECTOR")
    print("=" * 56)

    y, sr = load_audio(audio_file)

    duration = len(y) / sr
    print(f"Audio file:        {audio_file}")
    print(f"Duration:          {duration:.2f} seconds")
    print(f"Sample rate:       {sr} Hz")

    active_mask, _ = get_active_frames(y)
    profile, active_mask = compute_chroma(y, sr, active_mask)
    ranked = rank_scores(calculate_chord_scores(profile))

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
        print(f"Verdict:           {best_chord}")
    else:
        print("Verdict:           UNCERTAIN / NOT ONE OF THE SUPPORTED CHORDS")

    print()
    print("Strongest pitch classes:")

    for idx in np.argsort(profile)[::-1][:6]:
        print(f"  {PITCH_CLASSES[idx]:>2}: {profile[idx]:.3f}")

    print("=" * 56)

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    plot_path = output_dir / "chroma_analysis.png"
    make_plot(profile, dict(ranked), plot_path)

    print(f"\nAnalysis plot saved to: {plot_path}")


# ============================================================
# LIVE MODE
# ============================================================

def import_sounddevice():
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "Live mode needs the 'sounddevice' package.\n"
            "Install it with:  pip install -r requirements.txt"
        ) from exc
    except OSError as exc:
        # sounddevice imports fine but PortAudio itself is missing (Linux).
        raise RuntimeError(
            f"Could not load the PortAudio library: {exc}\n"
            "On Linux install it with:  sudo apt install libportaudio2"
        ) from exc
    return sd


def mic_permission_hint():
    if sys.platform == "darwin":
        return (
            "macOS: open System Settings > Privacy & Security > Microphone and\n"
            "enable it for the app you're running this from (Terminal, iTerm,\n"
            "VS Code, ...). Then quit and reopen that app."
        )
    if sys.platform.startswith("win"):
        return (
            "Windows: open Settings > Privacy & security > Microphone and turn on\n"
            "'Microphone access' and 'Let desktop apps access your microphone'."
        )
    return "Check that your microphone is connected and not muted."


def analyze_live_window(y: np.ndarray, sr: int):
    """Return (ranked scores, rms) for a window of raw mic audio, or (None, rms) if silent."""
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms < LIVE_MIN_RMS:
        return None, rms

    # Normalize so the per-frame activity gate works regardless of mic gain.
    y = y / np.max(np.abs(y))

    active_mask, _ = get_active_frames(y)
    try:
        profile, _ = compute_chroma(y, sr, active_mask)
    except ValueError:
        return None, rms

    return rank_scores(calculate_chord_scores(profile)), rms


def level_bar(rms: float, width: int = 12) -> str:
    # Map roughly -60 dB..0 dB onto the bar.
    db = 20 * np.log10(max(rms, 1e-6))
    filled = int(np.clip((db + 60) / 60, 0, 1) * width)
    return "#" * filled + "-" * (width - filled)


def push_samples(buffer: np.ndarray, chunk: np.ndarray) -> np.ndarray:
    """Append samples to a fixed-length rolling window, dropping the oldest."""
    n = len(chunk)
    if n >= len(buffer):
        return chunk[-len(buffer):].copy()
    buffer = np.roll(buffer, -n)
    buffer[-n:] = chunk
    return buffer


def run_live(device=None):
    sd = import_sounddevice()

    audio_queue: "queue.Queue[np.ndarray]" = queue.Queue()

    def callback(indata, frames, time_info, status):
        # Runs on PortAudio's thread: just hand the samples to the main loop.
        audio_queue.put(indata[:, 0].copy())

    print("=" * 56)
    print("           GUITAR CHORD DETECTOR  (live mic)")
    print("=" * 56)
    print("Chords: " + ", ".join(CHORDS))

    try:
        # Use the device's native rate: not every mic supports 22050 Hz.
        sr = int(sd.query_devices(device, "input")["default_samplerate"])
        stream = sd.InputStream(
            samplerate=sr,
            channels=1,
            dtype="float32",
            device=device,
            blocksize=int(sr * 0.05),
            callback=callback,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not open the microphone: {exc}\n\n{mic_permission_hint()}\n\n"
            "Run 'python main.py --list-devices' to see the available inputs."
        ) from exc

    with stream:
        dev_info = sd.query_devices(stream.device, "input")
        print(f"Input device: {dev_info['name']} ({sr} Hz)")
        print("Listening... play a chord. Press Ctrl+C to stop.")
        print("-" * 56)

        window_len = int(LIVE_WINDOW_SECONDS * sr)
        buffer = np.zeros(window_len, dtype=np.float32)
        filled = 0

        last_update = 0.0
        last_sound_time = time.monotonic()
        hint_shown = False

        while True:
            try:
                chunk = audio_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            buffer = push_samples(buffer, chunk)
            filled = min(window_len, filled + len(chunk))

            now = time.monotonic()
            if now - last_update < LIVE_UPDATE_SECONDS or filled < window_len:
                continue
            last_update = now

            # Drop any backlog so the display doesn't lag behind the guitar.
            while not audio_queue.empty():
                buffer = push_samples(buffer, audio_queue.get_nowait())

            ranked, rms = analyze_live_window(buffer.copy(), sr)
            meter = level_bar(rms)

            if ranked is None:
                line = f"[{meter}]  (listening...)"
                if not hint_shown and now - last_sound_time > LIVE_SILENCE_HINT_SECONDS:
                    hint_shown = True
                    sys.stdout.write("\r" + " " * 78 + "\r")
                    print("No sound detected yet. If you are playing, the mic may be")
                    print("muted or blocked.\n" + mic_permission_hint())
                    print("-" * 56)
            else:
                last_sound_time = now
                best_chord, best_score = ranked[0]
                runner_up, runner_score = ranked[1]
                if best_score >= CHORD_THRESHOLD:
                    verdict = f"{best_chord:<8} {best_score:5.1f}%"
                else:
                    verdict = f"{'?':<8} {best_score:5.1f}%  (closest: {best_chord})"
                line = f"[{meter}]  {verdict}   next: {runner_up} {runner_score:.0f}%"

            sys.stdout.write("\r" + line.ljust(78)[:78])
            sys.stdout.flush()


# ============================================================
# ENTRY POINT
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Guitar chord detector (DSP, no ML).")
    parser.add_argument("--file", help="analyze an audio file instead of the microphone")
    parser.add_argument("--device", help="input device index or name substring (live mode)")
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        if args.list_devices:
            print(import_sounddevice().query_devices())
        elif args.file:
            run_file(args.file)
        else:
            device = args.device
            if device is not None and device.isdigit():
                device = int(device)
            run_live(device)
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as exc:
        print("\nERROR:")
        print(exc)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
