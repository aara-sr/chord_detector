# Guitar Chord Detector

Detects five guitar chords live from your microphone, or from an audio file:

- C major = C + E + G
- E major = E + G# + B
- G major = G + B + D
- D major = D + F# + A
- E minor = E + G + B

It uses no machine learning and requires no training dataset.

## How it works

```text
microphone / audio file
    ↓
CQT
    ↓
12-note chroma profile
    ↓
compare against chord templates
    ↓
highest similarity
    ↓
detected chord
```

In live mode the detector looks at the most recent ~1 second of audio and
refreshes about 4 times per second.

## Install

```bash
pip install -r requirements.txt
```

On Linux you may also need PortAudio: `sudo apt install libportaudio2`.

## Run (live microphone)

```bash
python main.py
```

Play a chord and the detected chord updates on a single line:

```text
[#########---]  E minor   88.2%   next: G major 71%
```

Press `Ctrl+C` to stop.

### Microphone permission

- **macOS:** the first time you run it, macOS asks whether your terminal app
  (Terminal, iTerm, VS Code, ...) may use the microphone. Click **Allow**. If you
  clicked Don't Allow earlier, turn it on in System Settings → Privacy & Security →
  Microphone, then restart the terminal app.
- **Windows:** Settings → Privacy & security → Microphone → turn on
  *Microphone access* and *Let desktop apps access your microphone*.

If the level meter stays empty while you play, the mic is muted, blocked, or the
wrong input is selected. List inputs and pick one:

```bash
python main.py --list-devices
python main.py --device 2
```

## Run (audio file)

```bash
python main.py --file audio/c_chord.wav
```

Example output:

```text
Chord scores:
  C major      91.4%
  E minor      45.0%
  G major      38.2%
  E major      31.7%
  D major      25.1%

Best match:        C major
Confidence score:  91.4%
Verdict:           C major
```

File mode also saves a plot to `output/chroma_analysis.png`.

The score is a **similarity score**, not an ML probability.

## Notes

E major and E minor differ by one note (G# vs G), and E minor shares two notes
with G major, so these are the pairs most likely to be confused. Strum all the
strings cleanly for the best results.
