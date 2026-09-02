# Guitar Major Chord Detector

This version detects four major chords from one audio file:

- C major = C + E + G
- E major = E + G# + B
- G major = G + B + D
- D major = D + F# + A

It uses no machine learning and requires no training dataset.

## How it works

```text
guitar audio
    ↓
CQT
    ↓
12-note chroma profile
    ↓
compare against C / E / G / D templates
    ↓
highest similarity
    ↓
detected chord
```

## Run

Install:

```bash
pip install -r requirements.txt
```

Put your recording in `audio/`, then edit:

```python
AUDIO_FILE = "audio/c_chord.wav"
```

Run:

```bash
python main.py
```

Example output:

```text
Chord scores:
  C major      91.4%
  G major      38.2%
  E major      31.7%
  D major      25.1%

Best match:        C major
Confidence score:  91.4%
Verdict:           C major
```

The score is a **similarity score**, not an ML probability.

## Test recordings

Try separate recordings of:

```text
c_chord.wav
e_chord.wav
g_chord.wav
d_chord.wav
```

Also test non-chord/random guitar recordings.

The next improvement should be evaluated on your real recordings before adding more chords.
