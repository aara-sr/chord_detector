"""
PyTorch version of the chord detector, built so it can be converted to Core ML.

The whole DSP pipeline from ../../main.py lives inside the model as fixed
(untrained) weights, so the iOS app only has to feed raw audio:

    audio (1 s, mono, 11025 Hz)
        -> peak normalize
        -> constant-Q transform (conv1d with fixed complex kernels)
        -> fold 36 bins/octave into 12 pitch classes (chroma)
        -> per-frame max-normalize, average the loud frames, L2-normalize
        -> cosine similarity with the chord templates  -> scores 0..100

Nothing here is learned. The weights are computed from music theory.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------
# Contract shared with convert.py and the Swift app. Change together.
# ------------------------------------------------------------------
SAMPLE_RATE = 11025          # Hz. Swift resamples the mic to this.
WINDOW_SAMPLES = 11025       # 1.0 s of audio per prediction.
INPUT_NAME = "audio"         # shape (1, WINDOW_SAMPLES), float32, -1..1
OUTPUT_SCORES = "scores"     # shape (1, len(CHORDS)), 0..100
OUTPUT_CHROMA = "chroma"     # shape (1, 12), L2-normalized

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F",
                 "F#", "G", "G#", "A", "A#", "B"]

CHORDS = {
    "C major": ["C", "E", "G"],
    "E major": ["E", "G#", "B"],
    "G major": ["G", "B", "D"],
    "D major": ["D", "F#", "A"],
    "E minor": ["E", "G", "B"],
}
CHORD_LABELS = list(CHORDS)

# ------------------------------------------------------------------
# Analysis settings (mirroring main.py where possible).
# ------------------------------------------------------------------
FMIN = 65.40639              # C2. Guitar's lowest note is E2 (82 Hz).
BINS_PER_OCTAVE = 36
N_OCTAVES = 5                # C2 .. B6 (~2 kHz): fundamentals + harmonics
N_BINS = BINS_PER_OCTAVE * N_OCTAVES
HOP = 512                    # ~46 ms between frames
RMS_FRAME = 2048             # ~186 ms, same duration as main.py's 4096 @ 22050
MIN_ACTIVE_RMS = 0.01        # relative to the window's peak, as in main.py


def cqt_kernels():
    """
    Complex constant-Q kernels, one per bin, all centred in a common length.

    Each kernel is a Hann-windowed complex exponential whose length is
    Q * sr / f, so every bin spans one "constant-Q" bandwidth. Kernels are
    scaled so a sine of amplitude 1 at the bin's centre frequency gives a
    magnitude of 1.
    """
    q = 1.0 / (2.0 ** (1.0 / BINS_PER_OCTAVE) - 1.0)
    freqs = FMIN * 2.0 ** (np.arange(N_BINS) / BINS_PER_OCTAVE)
    lengths = np.ceil(q * SAMPLE_RATE / freqs).astype(int)
    max_len = int(lengths.max())
    max_len += max_len % 2  # even, so "centre" is unambiguous

    real = np.zeros((N_BINS, max_len), dtype=np.float32)
    imag = np.zeros((N_BINS, max_len), dtype=np.float32)

    for k, (f, n) in enumerate(zip(freqs, lengths)):
        t = np.arange(n) - (n - 1) / 2.0
        window = np.hanning(n)
        phase = 2.0 * np.pi * f * t / SAMPLE_RATE
        scale = 2.0 / window.sum()
        start = (max_len - n) // 2
        real[k, start:start + n] = window * np.cos(phase) * scale
        imag[k, start:start + n] = window * np.sin(phase) * scale

    return real, imag, freqs


def cq_to_chroma_matrix(freqs):
    """
    Map each CQT bin to its nearest pitch class (12 x N_BINS).

    With 36 bins/octave each semitone gets 3 bins: the one on the note and
    one either side (+-33 cents), which also absorbs small tuning errors.
    """
    midi = 69.0 + 12.0 * np.log2(freqs / 440.0)
    pitch_class = np.round(midi).astype(int) % 12
    m = np.zeros((12, len(freqs)), dtype=np.float32)
    m[pitch_class, np.arange(len(freqs))] = 1.0
    return m


def chord_templates():
    t = np.zeros((len(CHORDS), 12), dtype=np.float32)
    for i, notes in enumerate(CHORDS.values()):
        for note in notes:
            t[i, PITCH_CLASSES.index(note)] = 1.0
    return t / np.linalg.norm(t, axis=1, keepdims=True)


class ChordNet(nn.Module):
    def __init__(self):
        super().__init__()
        real, imag, freqs = cqt_kernels()
        kernels = np.concatenate([real, imag])[:, None, :]       # (2B, 1, L)
        self.kernel_len = kernels.shape[-1]
        self.register_buffer("cqt", torch.from_numpy(kernels))
        self.register_buffer("to_chroma", torch.from_numpy(cq_to_chroma_matrix(freqs)))
        self.register_buffer("templates", torch.from_numpy(chord_templates()))
        self.register_buffer("rms_kernel", torch.full((1, 1, RMS_FRAME), 1.0 / RMS_FRAME))

    def forward(self, audio):
        # audio: (1, WINDOW_SAMPLES)
        x = audio - audio.mean(dim=1, keepdim=True)
        x = x / (x.abs().amax(dim=1, keepdim=True) + 1e-8)
        x = x.unsqueeze(1)                                           # (1, 1, N)

        # Constant-Q magnitudes, frames centred on 0, HOP, 2*HOP, ...
        half = self.kernel_len // 2
        xp = F.pad(x, (half, half - 1))
        c = F.conv1d(xp, self.cqt, stride=HOP)                       # (1, 2B, T)
        re, im = c[:, :N_BINS], c[:, N_BINS:]
        mag = torch.sqrt(re * re + im * im + 1e-12)                  # (1, B, T)

        # Chroma per frame, max-normalized (librosa's default for chroma_cqt).
        chroma = torch.matmul(self.to_chroma, mag)                   # (1, 12, T)
        chroma = chroma / (chroma.amax(dim=1, keepdim=True) + 1e-8)

        # Keep only frames loud enough to matter (main.py's active-frame mask).
        r = RMS_FRAME // 2
        power = F.conv1d(F.pad(x * x, (r, r - 1)), self.rms_kernel, stride=HOP)
        active = (torch.sqrt(power) > MIN_ACTIVE_RMS).float()        # (1, 1, T)
        n = min(chroma.shape[-1], active.shape[-1])
        chroma, active = chroma[..., :n], active[..., :n]

        profile = (chroma * active).sum(dim=2) / (active.sum(dim=2) + 1e-8)  # (1, 12)
        profile = profile / (torch.sqrt((profile * profile).sum(dim=1, keepdim=True)) + 1e-8)

        scores = torch.clamp(torch.matmul(profile, self.templates.t()) * 100.0, 0.0, 100.0)
        return scores, profile


def build_model():
    return ChordNet().eval()
