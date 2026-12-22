# NoAcne

NoAcne is a Windows desktop app that uses your webcam to notice, in real time, when your hands go to your face for **skin picking, nail biting, or hair pulling/twirling**. It also has an **"any face touching" mode** for skin care. It sends a gentle, private nudge ("Hands check 👋") and keeps a log of when and where it happens, so you can spot your patterns.

People with body-focused repetitive behaviors (BFRBs) are often treated with **habit reversal training**, which starts with *awareness training*: learning to notice the behavior while it's happening. NoAcne automates that step.

> **Not a medical device.** NoAcne doesn't diagnose or treat anything. It supports awareness and doesn't replace professional help. For real support, see the **TLC Foundation for BFRBs: https://www.bfrb.org**.

## Privacy

- **Everything runs on your computer.** Hand and face tracking (MediaPipe) and the classifier run locally.
- **No video or photos are saved or uploaded.** The camera image is used only to find hand and face landmark positions, then discarded.
- **What is stored:** for each moment NoAcne noticed, the start and end time, the behavior type, the face region, the confidence, whether a nudge fired, and your feedback. False-alarm feedback also stores that moment's numeric feature vector, so NoAcne can learn from it. If you turn on the opt-in setting, NoAcne also records the name of the app that was in front (for example `chrome.exe`). It never records window titles.
- **Network:** The only network access is the one-time model download in `scripts/get_models.py`. The Windows build bundles the models, so the app itself never goes online.
- **Delete everything:** Settings → Privacy → *Delete all my data*.
- Data and settings live in `%LOCALAPPDATA%\NoAcne\`. Settings → Privacy → *Open data folder* opens it.

> **Submitting to the Presidential SI Challenge?** See [docs/SUBMISSION.md](docs/SUBMISSION.md): the checklist, proposal outline, video script and test plan.

## Download and run (easiest, no Python needed)

1. Download **[NoAcne-windows.zip](https://github.com/Zeos908/NoAcne/releases/latest/download/NoAcne-windows.zip)** (from the [latest release](https://github.com/Zeos908/NoAcne/releases/latest)).
2. Right-click the ZIP → **Extract All** → **Extract**.
3. Open the extracted **NoAcne** folder and double-click **NoAcne.exe**. If Windows shows "Windows protected your PC", click **More info** → **Run anyway** (the app isn't signed with a paid certificate).

Keep the whole folder together: `NoAcne.exe` needs the `_internal` folder next to it. GitHub Actions builds this download automatically from the code on every change (`.github/workflows/windows-build.yml`), after running the tests and the built app's self-check on Windows.

## Install from source on a new computer (Windows 10/11)

Use this to run the latest code or change it.


About 15 minutes the first time, most of it waiting for downloads. You need a webcam and an internet connection for setup; after setup NoAcne works offline.

1. **Install Python.** Download **Python 3.14 (64-bit)** from [python.org/downloads/windows](https://www.python.org/downloads/windows/) (the "Windows installer (64-bit)" link). Run it, tick **"Add python.exe to PATH"** on the first screen, and click **Install Now**.
2. **Download NoAcne.** On [github.com/Zeos908/NoAcne](https://github.com/Zeos908/NoAcne), click the green **Code** button, then **Download ZIP**.
3. **Unzip it.** In Downloads, right-click the ZIP → **Extract All** → **Extract**. Open the extracted folder until you see `setup_windows.bat`, `README.md` and the `noacne` folder.
4. **Run setup.** Double-click **`setup_windows.bat`**. If Windows shows "Windows protected your PC", click **More info** → **Run anyway**. A black window shows 5 steps: environment, packages, models, starter model, self-check. When it finishes, it adds a **NoAcne** shortcut to the desktop and starts NoAcne.
5. **First launch.** A short welcome walks through privacy, what you want help with, a 10-second camera check, and the alert style. Then NoAcne sits in the system tray as a hand icon. It may be hidden under the **^** arrow next to the clock.

**Every time after that:** double-click the **NoAcne** desktop shortcut, or `start_noacne.bat` in the folder.

**To try it:** right-click the tray icon → **Demo mode**. It shows the camera with the detected hand and face points and live scores. Rest your chin on your hand (no alert), then touch your fingertips to your lips for 2 seconds (nail-biting alert) or put a hand in your hair for 3 seconds (hair alert).

**If something goes wrong**

| What you see | What to do |
| --- | --- |
| "Python was not found" | Install Python (step 1) with "Add python.exe to PATH" ticked, then run setup again |
| "DLL load failed" | Turn off Smart App Control: Windows Security → App & browser control → Smart App Control → Off. Run setup again |
| The camera doesn't open | Windows Settings → Privacy & security → Camera: turn on *Camera access* and *Let desktop apps access your camera*. Close Teams, Zoom or the Camera app |
| Wrong camera | Tray icon → Settings → Detection → *Camera* |
| Setup stopped partway | Run it again; it continues where it left off |

Running setup again is always safe. To uninstall, quit NoAcne from the tray, delete the folder, and delete `%LOCALAPPDATA%\NoAcne` (your data).

## Manual setup (developers, Windows 10/11)

`setup_windows.bat` runs these same steps.


Use **64-bit Python 3.14 or 3.15** from python.org. Tick "Add python.exe to PATH" and keep the "py launcher" option. Tested on 3.12, 3.13, 3.14 and 3.15 (beta 4); every dependency has Windows wheels for 3.14 and 3.15. If you use 3.15, write `py -3.15` below instead of `py -3.14`.

```bash
py -3.14 -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
python -m pip install -r requirements-dev.txt
```

```bash
python scripts/get_models.py
```

```bash
python -m noacne.train --synthetic-only --fast
```

```bash
python -m noacne.main
```

The first launch opens onboarding: what NoAcne does, the privacy promise, what you want help with, a 10-second camera check, and alert style. After that NoAcne lives in the system tray (it may be under the **^** arrow). Right-click the hand icon for **Pause**, **Dashboard**, **Demo mode**, **Settings**, **That wasn't me picking (false alarm)**, and **Quit**.

**If the camera doesn't open:** go to Windows Settings → Privacy & security → Camera and turn on both *Camera access* and *Let desktop apps access your camera*. Also close Teams, Zoom, or the Camera app. NoAcne tries the DirectShow backend first and falls back to the default backend.

**Choosing a camera:** Settings → Detection → *Camera* lists your cameras by name (e.g. *Integrated Webcam*, *Logitech C920*); the camera check in onboarding has the same picker when there's more than one. Press **Find cameras** after plugging one in. Command-line tools that take `--camera N` use the position in that list, counting from 0.

### Other entry points

| Command | What it does |
|---|---|
| `python -m noacne.main` | Tray app |
| `python -m noacne.main --onboarding` | Show the first-run wizard again |
| `python -m noacne.main --selftest` | Check models + detection without a camera |
| `python -m noacne.debug_view` | Live camera view with landmarks, face regions and scores (M0) |
| `python -m noacne.debug_view --synthetic-demo` | The same view, replaying synthetic landmarks (no camera needed) |
| `python -m noacne.collect -p p01` | Record labeled landmark clips |
| `python -m noacne.train` | Train + evaluate the classifier |
| `python -m noacne.replay data/` | Replay clips through the full detector |
| `python scripts/seed_demo_data.py` | Create a separate sample week for the dashboard |
| `python scripts/benchmark.py --camera 0` | Measure CPU use |
| `python -m pytest` | Tests |

## Build the Windows app

GitHub Actions does this automatically and publishes the result as the latest release (see *Download and run*). To build it yourself:

```bash
build_windows.bat
```

This downloads the models if needed, trains the bootstrap model if there isn't one, runs PyInstaller in **one-folder** mode (`noacne.spec`), and then runs `dist\NoAcne\NoAcne.exe --selftest`. To share the app, zip the whole `dist\NoAcne` folder. The GitHub Actions build runs the tests and the built exe's self-test on Windows Server; **still try the download once on a normal Windows 10/11 laptop with a webcam before the demo.**

## How detection works

```
camera (5 fps idle / 15 fps when a hand is near the face)
  → MediaPipe HandLandmarker (2 hands) + FaceLandmarker (478 points), VIDEO mode
  → occlusion fallback: keep the last face for ≤ 2 s if a hand covers it
  → per-frame geometry in a face-local frame (nose origin, eye-line rotation, face-width scale)
  → 2 s sliding windows every 0.5 s → 36 features
  → picking: classifier (or heuristic rules if no model)
  → nail biting / hair pulling: contact rules (lips / hair contact, timed)
  → alert state machine (3 windows ≥ threshold, cooldown, one escalation, episode logging)
```

- **Face frame** (`noacne/geometry.py`): Landmark indices were checked against a real FaceLandmarker detection: 1 nose tip, 10 forehead top, 152 chin, 13/14 inner lips, 33/263 outer eye corners, 234/454 face edges. Regions (forehead, eyebrows, left/right cheek, nose, mouth, chin, jaw, hairline/scalp) are defined geometrically in face-local units, so they stay put when you tilt your head or lean in. A scalp ellipse above the mesh lets fingers in your hair count as "near".
- **Features** (`noacne/features.py`): `near_frac`, distances, `dwell_s`, pinch (thumb tip to index/middle tip ÷ hand size), hand openness, `jitter` (fingertip speed while near), `jitter_hf` (2–7.5 Hz motion energy), region histogram, `region_repeat`, `spot_spread`, `mouth_frac`, `hairline_frac`, fingertips touching, hand scale (a weak depth cue), wrist position, and the glasses zone. Live inference and training use exactly the same code.
- **Picking** (`noacne/detector.py`): A HistGradientBoosting classifier (`models/behavior_clf.joblib`) decides skin picking. If no model file exists, the heuristic rules from the spec are used instead.
- **Nail biting and hair pulling** use direct contact rules instead of the classifier:
  - *Nail biting:* any fingertip on or within 0.06 face widths of the lips, or any knuckle (finger and thumb joints) within 0.08 face widths of the upper lip.
  - *Hair pulling/twirling:* any of the 21 hand points in the hair area (top of the head above the forehead, or the sides of the head above the ears), up to 0.35 face widths outside the head outline above the ears (thick or curly hair sticks out past it).
  - Contact must last about 1 s (nail) or 2 s (hair) to cross the threshold, and an alert needs 3 windows above it, so about 2 s (nail) or 3 s (hair) in all. Nail biting starts at a higher sensitivity than the others (slider at 75 instead of 50). The Sensitivity slider changes how long it waits, and each *False alarm* makes it wait a little longer. Thresholds live in `Tuning` in `noacne/config.py`.
  - Expect false alarms when your hand sits on your mouth for a while (chin on hand with fingers over the lips, eating with your fingers) or your head leans into your hand with fingers in your hair. NoAcne only sees 2D positions, so a hand *in front of* the mouth looks the same as one *on* it.
- **Alerts:** An alert fires after 3 consecutive windows at or above the threshold (~1.5 s). Then come a 30 s cooldown (10 s for face touching), one gentle escalation if the behavior is still going 10 s later, and an episode log entry.
- **Knuckles in between:** a curled fingertip doesn't count as touching when one of its own knuckles sits between it and the face, either closer to the face in the picture or further from the camera (the tip curls toward the camera in front of the face). This keeps a fist under the chin from counting as fingertip contact, and a thumb next to a curled index finger from counting as a pinch. Straight and slightly bent fingers count as before. The thumb at the lips is the exception and always counts: biting a thumbnail bends the thumb with its base deep in the palm, so its knuckles sit behind and below the tip, often hidden behind the hand.
- **Face-touch mode:** Any fingertip contact for ≥ 1 s triggers an alert, except for adjusting glasses (nose bridge/temple, < 1.5 s) and drinking (closed grip at the lower face, < 3 s). These are logged as `face_touch`. In "Both" mode, if a touch turns out to be picking, you get one more specific alert.
- **Personalization:** Each *False alarm* raises that behavior's threshold by 0.02, up to 0.9. After 3 days without a false alarm, the threshold drifts back down by 0.01/day. Once you've given ≥ 20 feedback samples, NoAcne retrains in a background thread on the base data plus your samples (weighted ×5) and saves a personal model in your data folder. *Delete all my data* removes that model too.

## Data collection and retraining (do this before the competition)

The model that ships today is trained on **synthetic** landmark data (`noacne/synth.py`): a real face-mesh template plus a simple animated 21-point hand acting out each label. Synthetic data proves the pipeline works end to end. **It doesn't prove the model works on real people.** Replace it with real data:

1. Record clips. Aim for **at least 5 people**, **~15 × 10 s clips per label each**, with varied lighting, glasses on and off, and both hands:
   ```bash
   python -m noacne.collect -p p01
   ```
   Pick a label → **Space** → act it out (there's a 3 s countdown and recording stops by itself). Labels: `picking, nail_biting, hair, resting_chin, scratch, glasses, drinking, eating, other_near_face, none`. Only landmarks are saved, to `data/<participant>/<label>/<clip>.npz`. The dev-only `--save-video` flag also writes video; it's off by default and prints a warning. Simulated picking is fine for a first version.
2. Train and evaluate. GroupKFold by participant means nobody appears in both train and test:
   ```bash
   python -m noacne.train --clip-eval --report docs/RESULTS.md
   ```
   To keep synthetic clips as extra data, add `--synthetic`. The command prints per-class precision and recall plus confusion matrices for a RandomForest baseline and the shipped HistGradientBoosting model. It reports them **at the 0.7 alert threshold**, because false alarms are what make people uninstall.
3. Keep a few people's clips out of training as a held-out set in `data/test/<participant>/<label>/`. `pytest` then replays them through the full alert pipeline (`tests/test_replay.py::test_real_clips`). `train.py` skips `data/test/` automatically.
4. Tune thresholds without a camera:
   ```bash
   python -m noacne.replay data/ -v
   ```

## Results

Full tables are in [`docs/RESULTS.md`](docs/RESULTS.md), regenerated by `python -m noacne.train … --report docs/RESULTS.md`.

> ⚠️ **Current numbers are from synthetic data only. Don't cite them as real-world accuracy.** They will be replaced once real clips are collected.

Synthetic results: 8 simulated participants, GroupKFold, threshold 0.7. These are window-level numbers for the shipped HistGradientBoosting model:

| class | precision | recall |
|---|---|---|
| picking | 0.999 | 0.971 |
| nail_biting | 0.971 | 0.998 |
| hair | 1.000 | 0.999 |
| benign | 0.999 | 1.000 |

Held-out clip replay through the full alert pipeline: an alert fired in 98–100% of picking, nail-biting and hair clips, and in 0% of resting-chin, scratch, glasses, drinking, eating, other and none clips. The main confusion is picking near the mouth being labeled nail biting, which is plausible. Synthetic behavior is much cleaner than real behavior, so **expect real-data numbers to be noticeably lower**.

## Resource use

`python scripts/benchmark.py --camera 0` (or `--image face.jpg`) prints process CPU (% of one core) and per-frame latency at 5 and 15 fps.

| Machine | Idle (5 fps) | Active (15 fps) | Latency |
|---|---|---|---|
| 4-vCPU Linux cloud VM, still image, no GPU | 28% of one core (~7% of total) | 71% of one core (~18% of total) | ~39 ms median |
| *Team laptop (Windows), webcam* | *TODO: measure* | | |

MediaPipe's palm detector costs the most when no hand is visible (~24 ms per frame). When NoAcne is paused or outside focus hours, the camera is released (the light turns off) and CPU use drops to about zero.

## Demo script (competition)

1. Before the demo, run `python scripts/seed_demo_data.py` and turn on Settings → Privacy → *Show sample data*. The dashboard then shows a labeled **SAMPLE DATA** week. Turn the setting off afterwards. Sample data lives in its own database and never mixes with real data.
2. In Settings, set *What do you want help with?* to **Picking / biting / pulling habits**. In "Both" or skin-care mode, resting your chin on your hand correctly counts as *face touching*, which spoils the contrast.
3. Tray → **Demo mode** opens the live camera with the face regions, the detected region, and live probability bars. A black tick on each bar marks the alert threshold.
4. **The side-by-side moment:** rest your chin in your hand for ~20 s (the benign bar stays high and no alert fires), then pick at your cheek (the picking bar rises, then come the glow, the chime and the card). Rehearse this exact sequence on the demo laptop, in the demo room's lighting.
5. Tap **False alarm** on the card to show that the app learns.
6. Backup if the camera fails: Tray → More → **Demo without camera (synthetic replay)** plays the same sequence from synthetic landmarks.
7. Show the dashboard and the CSV export, then the Privacy tab.

**Check the competition rules** for demo video length, submission format, and any limits on third-party libraries or pretrained models. NoAcne uses Google's pretrained MediaPipe hand and face landmark models (Apache 2.0) and open-source Python libraries (PySide6 is LGPL; scikit-learn, OpenCV and pyqtgraph use BSD/MIT/Apache-style licenses). The bundled GNU FreeFont files (FreeSerif, FreeSans) are GPL with the font exception, which allows embedding them in any app; the license is in `noacne/assets/fonts/`.

## Manual test checklist

Run these with `python -m noacne.debug_view` and in the tray app:

- [ ] Bright, dim, and backlit lighting
- [ ] With and without glasses (adjusting glasses shouldn't alert)
- [ ] Left hand, right hand, and both hands at once
- [ ] Leaning back and leaning forward (regions stay on the face)
- [ ] Touching a cheek: regions don't disappear (occlusion fallback; the mesh dims while it's held)
- [ ] Chin resting in a hand for 30 s: no alert in BFRB mode
- [ ] Simulated cheek picking for ~4 s: glow alert fires
- [ ] Cooldown: no second alert within 30 s; one stronger nudge if picking continues 10 s
- [ ] Drinking from a mug: no alert
- [ ] Typing: no alert, idle frame rate (tooltip shows ~5 fps)
- [ ] Phone call with a hand at the ear: no alert (BFRB mode)
- [ ] Pause 15 min: the camera light turns off; Resume works
- [ ] Focus hours: the camera is off outside the schedule
- [ ] Quit and restart: episodes are still on the dashboard; CSV export opens in Excel
- [ ] *Delete all my data* empties the dashboard
- [ ] Windows build on a clean user account: `NoAcne.exe --selftest`, then a normal launch

## Known limitations

- 2D webcam tracking can't tell a hand **in front of** the face from a hand **touching** it. Dwell time, hand scale, and the classifier reduce this but can't remove it.
- Contact is measured at the **fingertips**. A fist under the chin (knuckles touching, fingertips curled away) may not count as face touching.
- It only works while you're in front of the camera. It doesn't cover picking on the phone or away from the desk.
- The shipped model is trained on **synthetic** motion. Real accuracy depends on collecting real clips, and even then the first models will come from simulated behavior by a small group, so accuracy will vary across people.
- The overlay glow covers the primary screen only.
- Not a medical device. It supports awareness and doesn't replace professional help: https://www.bfrb.org

## Look and feel

The UI uses the **Forest Canopy** theme: forest green `#2d4a2b`, sage `#7d8471`, olive `#a4ac86` and ivory `#faf9f6`, with FreeSerif Bold headings and FreeSans body text (bundled, so it looks the same on every PC). For readability, small grey text uses a deeper sage (`#646b5a`), olive is used only for fills, and the tray icon uses a lighter green with an ivory ring so it shows on dark taskbars. All colors live in `noacne/ui_common.py`.

## Project layout

```
noacne/
  main.py          tray app, event handling, personalization, --selftest
  camera.py        QThread worker: capture, adaptive fps, pause/focus hours, camera help
  tracker.py       MediaPipe hand + face landmarkers -> FrameData
  geometry.py      face-local frame, regions, per-frame measurements
  features.py      2 s sliding-window features
  pipeline.py      occlusion fallback + featurizer + scorer + alert engine (shared live/replay/train)
  detector.py      heuristic + classifier scoring, face-touch rule, alert state machine
  alerts.py        screen-edge glow, chime, notification, feedback card, competing response
  storage.py       SQLite (episodes, feedback_samples, sessions), CSV export
  stats.py         dashboard numbers (pure functions)
  dashboard.py     stats window (pyqtgraph)
  settings_ui.py   settings window + onboarding wizard
  debug_view.py    live/replay view; also the tray's Demo mode
  collect.py       labeled landmark recording
  train.py         training, grouped CV, held-out clip replay, background retrain
  replay.py        run clips through the detector without a camera
  synth.py         synthetic landmark clips (bootstrap/tests/offline demo)
  platform_win.py  active app name (opt-in), start with Windows, camera names
  ui_common.py     Forest Canopy theme (colors, fonts, stylesheet) and tray icon
  assets/          fonts, icon, chime, checkbox images, face template
scripts/           get_models, seed_demo_data, benchmark, make_chime
tests/             pytest: geometry, features, alert timing, storage/stats, replay
noacne.spec, build_windows.bat   PyInstaller one-folder build
```
