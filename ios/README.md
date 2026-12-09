# Chord Detector for iOS (Core ML)

An iOS version of the Python chord detector in the repo root. The Python app
(`../main.py`) is unchanged; everything here is separate.

Detects C major, E major, G major, D major and E minor live from the iPhone mic.

## How it works

The whole signal-processing pipeline from `main.py` lives **inside the Core ML
model** as fixed weights (nothing is trained):

```text
iPhone mic (48 kHz)
   ↓  AVAudioEngine + AVAudioConverter (Swift)
1 s of mono audio @ 11025 Hz
   ↓  ChordModel.mlpackage
constant-Q transform → 12-note chroma → loud-frame average
   ↓
cosine similarity with chord templates → score 0–100 per chord
```

Swift only captures audio, resamples it, skips silent windows and shows the
result. There's no FFT or chroma code in Swift.

## Folder layout

```text
ios/
├── model/                        Python: builds the Core ML model
│   ├── chord_model.py            PyTorch model (CQT + chroma + templates)
│   ├── test_model.py             checks it against ../../main.py
│   ├── convert.py                → ChordDetector/ChordModel.mlpackage
│   └── requirements.txt
├── ChordDetector/                Swift app sources + the model package
│   ├── ChordModel.mlpackage
│   ├── ChordDetectorApp.swift
│   ├── ContentView.swift         UI
│   ├── AudioCapture.swift        mic → 11025 Hz mono
│   └── ChordRecognizer.swift     rolling 1 s window → Core ML
└── ChordDetectorTests/
    └── ChordRecognizerTests.swift
```

## Model contract

| | name | shape | notes |
|---|---|---|---|
| input | `audio` | `[1, 11025]` float32 | 1 s mono at 11025 Hz, -1…1 |
| output | `scores` | `[1, 5]` | 0–100, order: C major, E major, G major, D major, E minor |
| output | `chroma` | `[1, 12]` | note profile C…B |

These values are defined in `model/chord_model.py` and repeated in
`AudioCapture.swift` / `ChordRecognizer.swift`. If you change one, change all.

## 1. (Re)build the model — optional

`ChordDetector/ChordModel.mlpackage` is already built. Rebuild it only after
changing `chord_model.py` (e.g. adding a chord).

Needs **macOS or Linux** with **Python 3.12** (coremltools can't save packages
on Windows; WSL works).

```bash
cd ios/model
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python test_model.py     # compares with main.py, should print 90/90
python convert.py        # writes ../ChordDetector/ChordModel.mlpackage
```

On a Mac, `convert.py` also runs the package with Core ML and checks it
matches PyTorch.

To add a chord: add it to `CHORDS` in `chord_model.py`, add its voicing to
`VOICINGS` in `test_model.py`, rebuild, and add the name to `labels` in
`ChordRecognizer.swift`, in the same position.

## 2. Create the Xcode project (Xcode 16.3 or newer)

1. **File → New → Project → iOS → App**. Product name `ChordDetector`,
   interface **SwiftUI**, language **Swift**, and tick **Include Tests**.
2. Delete the `ContentView.swift` and `ChordDetectorApp.swift` Xcode created.
3. Drag everything in `ios/ChordDetector/` (the four `.swift` files and
   `ChordModel.mlpackage`) into the app group. Tick **Copy items if needed** and
   the **ChordDetector** app target.
4. Drag `ios/ChordDetectorTests/ChordRecognizerTests.swift` into the test group
   (test target only).
5. Target **ChordDetector → Info** tab, add the key
   **Privacy - Microphone Usage Description** (`NSMicrophoneUsageDescription`)
   with text like *"Listens to your guitar to detect chords."*. iOS shows
   this text in the permission prompt and crashes the app without it.
6. **Deployment target:** iOS 16.0 or later.
7. Run on a **real iPhone**, since the simulator's microphone isn't a good test.

The first time you press **Start listening**, iOS asks for microphone access.
If it was denied, the app shows a button to open Settings.

Run the tests with **⌘U**. They feed synthetic chords through the bundled model.

## Notes

- **Tuning:** the model assumes A = 440 Hz. It tolerates about ±30 cents
  (tested at ±25). Tune the guitar first.
- **E minor vs E major / G major** are the closest pairs, as in the Python app.
- The model runs in full float32 precision so results match the Python version.
  It's about 12.5 MB.
