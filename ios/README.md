# Chord Detector for iOS (Core ML)

An iOS version of the Python chord detector in the repo root. The Python app
(`../main.py`) is unchanged; everything here is separate.

Detects **C major, E major, G major, D major and E minor** live from the iPhone
microphone.

---

## Quick start

1. Copy this `ios/` folder to a Mac with **Xcode 16.3 or newer**. Cloning the
   repo works too.
2. Double-click **`ChordDetector.xcodeproj`**.
3. Do the [manual setup](#manual-setup-required) below. It takes about 2 minutes
   and is mostly choosing your signing team.
4. Plug in your iPhone, select it at the top of Xcode, and press **⌘R**.
5. Tap **Start listening**, allow microphone access, and play a chord.

---

## Manual setup (required)

These steps can't be pre-filled, because they depend on your Apple account.

### 1. Signing team
Xcode needs your Apple ID to install the app on a phone.

1. **Xcode → Settings → Accounts** → **+** → add your Apple ID. A free account
   is fine.
2. Click the blue **ChordDetector** project icon at the top of the file list.
3. Select the **ChordDetector** target → **Signing & Capabilities** tab.
4. Leave **Automatically manage signing** on, and pick your **Team**.
5. Do the same for the **ChordDetectorTests** target.

### 2. Bundle identifier
The project uses the placeholder `com.example.ChordDetector`. Apple requires
a unique one, so on the same **Signing & Capabilities** tab change it to
something like `com.yourname.ChordDetector`. Use
`com.yourname.ChordDetectorTests` for the test target.

If the "Failed to register bundle identifier" error appears, the identifier is
taken. Choose another.

### 3. Trust the developer on your iPhone (free accounts only)
The first time you run, iOS may refuse to open the app. On the phone, go to
**Settings → General → VPN & Device Management → your Apple ID → Trust**.

### 4. Developer Mode (iOS 16+)
If Xcode says the device needs Developer Mode, turn it on in **Settings →
Privacy & Security → Developer Mode** on the iPhone, then restart the phone.

Everything else is already configured:

| Setting | Value |
|---|---|
| Microphone permission text (`NSMicrophoneUsageDescription`) | set in build settings |
| Minimum iOS | 16.0 |
| Devices | iPhone and iPad |
| Model | `ChordModel.mlpackage`, compiled into the app automatically |
| App icon | included |
| Shared scheme | `ChordDetector` (Run + Test) |

To change the permission text, go to **target → Build Settings**, search for
`Microphone Usage`, and edit **Privacy - Microphone Usage Description**.

---

## Running the tests

Press **⌘U**. `ChordRecognizerTests` generates guitar chords in code, runs them
through the bundled Core ML model and checks each one is named correctly.
The tests run on the simulator or a device. The *app* should be tried on a
real iPhone, because the simulator's microphone isn't a good test.

---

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

Swift captures audio, resamples it, skips silent windows (RMS < 0.005), runs
the model 4× per second on the last 1 s of audio, and shows the result. A chord
is shown when its score is ≥ 65, the same threshold as `main.py`.

The audio session uses `.measurement` mode, which turns off iOS's voice
processing and automatic gain so the guitar's sound isn't altered.

### Folder layout

```text
ios/
├── ChordDetector.xcodeproj       open this
├── ChordDetector/                app sources (Xcode picks up files in this folder automatically)
│   ├── ChordDetectorApp.swift
│   ├── ContentView.swift         UI + permission handling
│   ├── AudioCapture.swift        mic → 11025 Hz mono
│   ├── ChordRecognizer.swift     rolling 1 s window → Core ML
│   ├── ChordModel.mlpackage      the model
│   └── Assets.xcassets           app icon, accent colour
├── ChordDetectorTests/
│   └── ChordRecognizerTests.swift
└── model/                        Python that builds the model
    ├── chord_model.py            PyTorch model (CQT + chroma + templates)
    ├── test_model.py             checks it against ../../main.py
    ├── convert.py                → ChordDetector/ChordModel.mlpackage
    └── requirements.txt
```

The project uses Xcode 16's *folder-synced groups*: any file you add to
`ChordDetector/` or `ChordDetectorTests/` in Finder appears in Xcode and is
built automatically. You don't need to add files to the project by hand.

### Model contract

| | name | shape | notes |
|---|---|---|---|
| input | `audio` | `[1, 11025]` float32 | 1 s mono at 11025 Hz, -1…1 |
| output | `scores` | `[1, 5]` | 0–100, order: C major, E major, G major, D major, E minor |
| output | `chroma` | `[1, 12]` | note profile C…B |

These are defined in `model/chord_model.py` and repeated in
`AudioCapture.swift` (`sampleRate`) and `ChordRecognizer.swift`
(`windowSamples`, `labels`, feature names). If you change one, change all.

---

## Rebuilding the model (optional)

`ChordDetector/ChordModel.mlpackage` is already built. Rebuild it only after
changing `model/chord_model.py`, for example to add a chord.

This needs **macOS or Linux** (or WSL) with **Python 3.12**, because
coremltools can't save packages on Windows.

```bash
cd ios/model
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python test_model.py     # compares with main.py; should print 90/90
python convert.py        # overwrites ../ChordDetector/ChordModel.mlpackage
```

On a Mac, `convert.py` also runs the new package with Core ML and checks it
against PyTorch.

**To add a chord:**
1. Add it to `CHORDS` in `model/chord_model.py`.
2. Add a guitar voicing to `VOICINGS` in `model/test_model.py` and to `voicings`
   in `ChordDetectorTests/ChordRecognizerTests.swift`.
3. Run `test_model.py`, then `convert.py`.
4. Add the name to `labels` in `ChordRecognizer.swift`, **in the same position**
   as in `CHORDS`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Signing for ChordDetector requires a development team" | Pick a Team, see [step 1](#1-signing-team) |
| "Failed to register bundle identifier" | Change the bundle ID, see [step 2](#2-bundle-identifier) |
| "Untrusted Developer" on the phone | Trust it, see [step 3](#3-trust-the-developer-on-your-iphone-free-accounts-only) |
| App says microphone access is off | Tap **Open Settings** in the app, or Settings → Privacy & Security → Microphone → Chord Detector |
| "ChordModel.mlpackage is not in the app bundle" | Check `ChordModel.mlpackage` is in `ios/ChordDetector/`. Select it in Xcode, and in the File Inspector (right panel) make sure **Target Membership → ChordDetector** is ticked |
| Level bar moves but always shows "?" | The chord isn't one of the five, or the guitar is out of tune. Tune to A = 440 Hz |
| Level bar never moves | Mic blocked or another app is using it. Close other audio apps |
| Project won't open / "future Xcode version" | Update to Xcode 16.3 or newer |

## Notes

- **Tuning:** the model assumes A = 440 Hz. It tolerates about ±30 cents
  (tested at ±25).
- **E minor vs E major / G major** are the closest pairs, as in the Python app.
- The model runs in full float32 precision so results match the Python version.
  It's about 12.5 MB.
