# NoAcne showcase clips: what to film

A shot list of short clips (5–20 seconds each) showing NoAcne working for real. Your teammate covers the explanations, so these clips are the proof. Film the **Must-have** clips first; each one sells a different strength.

---

## Already made: synthetic replay videos and screenshots

These are in [`docs/media/`](media/), ready to drop into the video. They are the real Demo mode window and the real detection pipeline, fed computer-generated hand and face landmarks instead of a camera. Use them for the "how the AI works" part, under narration.

| File | Length | What it shows |
| --- | --- | --- |
| [`00_synthetic_reel.mp4`](media/00_synthetic_reel.mp4) | 75 s | All five scenes back to back |
| [`01_chin_rest_then_picking.mp4`](media/01_chin_rest_then_picking.mp4) | 24 s | 12 s chin rest, quiet, with Benign at 1.00; then cheek picking: the Skin picking bar fills and "Alert: Skin picking" appears |
| [`01s_chin_rest_then_picking_short.mp4`](media/01s_chin_rest_then_picking_short.mp4) | 10 s | Short cut of the same: 4 s chin rest, quiet; picking from 4 s; the alert shows from about 6.4 s to the end |
| [`02_nail_biting.mp4`](media/02_nail_biting.mp4) | 11 s | Fingertips reach the lips: "contact: lips", the nail-biting bar crosses its tick, then the alert |
| [`03_hair_pulling.mp4`](media/03_hair_pulling.mp4) | 12 s | Hand at the hairline: "contact: hair", then the hair-pulling alert |
| [`04_glasses_and_eating.mp4`](media/04_glasses_and_eating.mp4) | 18 s | Adjusting glasses, then eating: hands near the face, no alerts |
| [`05_skin_care_face_touch.mp4`](media/05_skin_care_face_touch.mp4) | 11 s | Skin-care mode: fingertips on the cheek give a face-touch alert |

The stills (`.png`) are frames from the same videos: each `_alert1.png` is taken just after the alert fires, and each `_quiet.png` mid-way through a look-alike that doesn't alert. They suit slides or the proposal.

**Use them honestly:**
- Each video has a caption bar reading "Synthetic replay: computer-generated landmarks, no camera". Keep it visible, or say "synthetic" in the narration.
- These clips show *how* NoAcne decides. They are not evidence of real-world accuracy; your own clips below are the proof that it works on a real person.

**To make more,** run `python scripts/make_showcase_media.py` from the project folder (source install, needs ffmpeg; edit `scenes()` in the script to pick other clips). In the app, tray icon → **More → Demo without camera (synthetic replay)** plays the chin-rest-then-picking demo live, which you can screen-record.

---

## "How NoAcne sees you": your footage turning into the AI's view

`scripts/ai_view_video.py` takes a clip of you and, halfway through, fades your footage into what NoAcne's models measured on it: the face mesh, regions, your hand's skeleton and body-pose arms. It's computed from *your* video by the app's own models and pipeline, so it is your real movements as the AI sees them, not a synthetic stand-in.

| You have | Command |
| --- | --- |
| A plain webcam or phone video (cleanest: Windows **Camera** app, whole head and hands in frame) | `python scripts/ai_view_video.py clip.mp4` |
| The same, but show the moment twice: real, then AI view | `python scripts/ai_view_video.py clip.mp4 --replay` |
| A screen recording of Demo mode | `python scripts/ai_view_video.py screen.mp4 --region X,Y,W,H --hand-confidence 0.15` (the camera picture's rectangle; the sidebar keeps playing as recorded) |

Options: `--switch-at 5.5` picks the switch time, `--mode skin|bfrb|both` picks which scores are shown, and `--no-panel` hides them. It needs ffmpeg and runs on your computer; nothing is uploaded.

**Filming tips:** keep your whole head in frame (the face model loses a face cut off at the top), use good light, and touch your face *across* the halfway point, so the movement starts on real footage and finishes in the AI's view.

---

## Before you film (10 minutes)

### Recording setup

- **Screen recording:**
  - **OBS Studio** (free): Display Capture records the whole screen, including the screen-edge glow.
  - **Snipping Tool** (Windows 11, `Win + Shift + R`): also records the whole screen.
  - **Avoid Xbox Game Bar** (`Win + G`): it records a single app window, so it misses the glow, the tray and the pop-up cards.
- **Phone camera:** film over your shoulder, or from the side so the person *and* the laptop screen are both in frame. This shot is the most convincing because judges see a real person and a real reaction. Record the screen at the same time for close-ups.
- **Horizontal only,** for both the screen and the phone.
- **Light:** a window or lamp *in front* of you, not behind you. NoAcne needs to see your face and hands.
- **Background:** plain and tidy. Close other apps and notifications (Focus assist / Do not disturb on).

### App settings (tray icon → Settings)

- **Detection** tab → *What do you want help with?* → **Picking / biting / pulling** (you'll switch to skin care for one clip).
- **Detection** tab → *Also look for hands on top of my head* → **on**.
- **Alerts** tab → turn **all** of these on so every alert is visible and audible:
  - *Soft glow around the screen edges*
  - *Gentle chime* (turn the volume up)
  - *Small card with a "False alarm" button*
  - *Suggest a 60-second competing response* (only for clip 9; turn it off again after, because it adds a card to every alert)

### Timing rules (important)

| Rule | What it means while filming |
| --- | --- |
| **Cooldown: 30 s after any alert** (10 s in skin-care mode) | After an alert fires, **wait 30 seconds** before the next take, or nothing will fire. Hands down, count to 30. |
| Nail biting alerts after **about 2 s** of contact | Hold fingertips at the lips for 3 s |
| Picking alerts after **2–3 s** | Pick for 4–5 s |
| Hair alerts after **about 3 s** | Keep a hand in your hair for 4–5 s |
| Follow-up reminder **10 s after** an alert if you keep going | Use it in clip 8 |

### Keep it honest

Film real detections only. If a take doesn't fire, do it again; don't fake an alert in editing. A miss you mention honestly is fine (your teammate can use it in "what we learned"). The rules also say the people on camera and the content must come from your team.

---

## Must-have clips

### 1. The hero shot: picking → gentle alert (10–15 s)

The most important clip: real behavior, real alert, real reaction.

- **Camera:** phone, over the shoulder, showing you and the screen. Also record the screen.
- **Action:**
  1. Sit typing or reading normally for 3 s.
  2. Let your hand drift up and pick at your cheek or chin for about 4 s.
- **On screen:**
  - The screen edges glow a soft green and the chime plays.
  - A card appears: **"Hands check 👋 — Your hands found your face. Maybe give them something else to do?"**
- **End:** you notice, lower your hand, click **Thanks**.
- **Tip:** do 3 takes and keep the most natural one. Look surprised, not posed.

### 2. "It knows the difference": chin rest vs. picking (20 s)

This answers the judges' first question: won't it go off all the time?

- **Open:** tray icon → **Demo mode** (window "What the AI sees").
- **Camera:** screen recording of Demo mode, with your phone shot alongside if you can.
- **Action:**
  1. Rest your chin on your fist for **10 seconds**. The score bars stay low and no alert fires.
  2. Without changing anything else, start picking at your cheek. The **picking** bar climbs past the black tick (the alert threshold), then the glow and chime arrive.
- **Tip:** hold the chin rest for the full 10 seconds. The long quiet stretch is what makes the point.
- **Variation:** cheek resting on your palm, then picking.

### 3. Nail biting (10 s)

- **Demo mode** on screen.
- **Action:** bring your fingertips to your lips and hold for about 3 s, as if biting your nails.
- **On screen:**
  - The status line on the video reads **"contact: lips"**.
  - The nail-biting bar rises, then the alert: **"Fingers near your mouth. A fidget or a sip of water might help."**

### 4. Thumbnail biting behind the hand (10 s)

This shows the AI handling a hard case, where the camera can't even see the thumb.

- **Action:** curl your fingers in front of your mouth and bite your thumbnail behind them, for about 3 s.
- **On screen:** "contact: lips", then the nail-biting alert.
- **Why it's impressive:** the thumb is hidden behind the hand, yet NoAcne still catches it. Your teammate can explain the thumb fix over this clip.

### 5. Hair pulling and twirling (10–15 s)

- **Action:** twirl or tug a strand of hair at the side or top of your head for about 4 s.
- **On screen:** "contact: hair", then **"Hands in your hair. Want to rest them for a moment?"**
- **Bonus take:** put **both hands on top of your head**, buried in your hair. The status line reads **"contact: hair (body pose)"**, and lines and circles appear on your arms, turning from grey to green when they count. This shows the body-pose backup model finding hands the hand model lost.

### 6. "What the AI sees" (10–15 s, slow and cinematic)

The visual centerpiece for the "how it works" part of the video.

- **Demo mode**, full screen. Record the screen only.
- **Action:** slowly move one hand around your face: cheek → nose → chin → lips → hairline.
- **On screen:**
  - The landmark dots on your face and hand.
  - The face regions, and the **Region** label changing (left cheek, nose, chin, mouth, hairline/scalp).
  - The live score bars, and the fingertip distance in face widths.
- **Tip:** move slowly. This clip will be played under narration, maybe slowed down.

### 7. It learns: "False alarm" (10 s)

- **Action:**
  1. Trigger an alert with a harmless touch, like scratching your chin for a few seconds.
  2. When the card appears, click **False alarm**.
- **On screen:** the card closes. Your teammate can explain that NoAcne saves that moment's measurements (never images) and retrains itself on the laptop.
- **Alternative:** tray icon → **That wasn't me picking (false alarm)**.

### 8. Gentle follow-up, never nagging (15 s)

- **Action:** trigger a picking alert, then **keep picking** for another 10 s.
- **On screen:** one follow-up card: **"Still there? 🌿 — That's okay. Try a slow breath and set your hands down for a minute."** That's the only follow-up; it won't keep nagging.

### 9. Competing response, from habit reversal therapy (15 s)

- **Settings:** Alerts → turn on *Suggest a 60-second competing response*.
- **Action:** trigger an alert.
- **On screen:** a card titled **"Try this for a minute"** with a countdown, suggesting you clench your fists or hold a pen or stress ball. Film a few seconds of the countdown, then cut to the end showing **"Nice 🌿"** (or click **Done**).

### 10. Privacy proof: works with the internet off (15 s)

The strongest privacy shot: no one has to take your word for it.

- **Action:**
  1. Open Windows quick settings and turn on **Airplane mode** (or turn Wi-Fi off) on camera.
  2. Pick at your cheek. NoAcne still alerts.
- **Then:** tray icon → **Settings → Privacy** tab. Slowly pan over **"Your camera never leaves your computer"** and the **Delete all my data…** button. Don't confirm the delete.

---

## Nice-to-have clips

### 11. Skin-care mode: any face touch (15 s)

- **Settings → Detection** → *What do you want help with?* → **Touching my face less (skin care)**.
- **Action:**
  1. Rest your fingertips on your cheek for 2 s → **"Face check 👋 — Hands near your face. Your skin says thanks for a break."**
  2. Wait 10 s (the skin-care cooldown), adjust your glasses quickly → nothing.
  3. Take a sip from a mug → nothing.
- **Switch back** to Picking / biting / pulling afterwards.

### 12. The dashboard (10 s)

- **Do this last,** after filming the other clips, so the dashboard is full of real moments.
- **Open:** tray icon → **Dashboard** ("Your patterns").
- **Pan slowly over:**
  - **Today:** moments noticed and minutes in total.
  - **Trend:** moments per day.
  - **When:** an hour-by-day heat map.
  - **Where:** which face region.
  - **What:** which behavior.
- **Optional:** click **Export CSV…** to show it can be shared with a therapist.

### 13. Pause: the camera really turns off (10 s)

- **Phone camera** on the laptop's webcam light.
- **Action:** tray icon → **Pause → 15 minutes**. The webcam light turns off. Then **Resume**, and the light comes back on.

### 14. Download to running in one double-click (20 s, sped up)

- **Action:**
  1. Download `NoAcne-windows.zip` from the GitHub release page.
  2. Extract it and double-click **NoAcne.exe**.
  3. The welcome screens appear: privacy promise → what you want help with → 10-second camera check → alert style.
- **Speed up** the download and extraction. Show the camera check working in real time.
- **Fresh start:** to show the welcome screens again on your own laptop, rename or delete `%LOCALAPPDATA%\NoAcne\settings.json`. That resets your settings, so only do it if you don't mind.

### 15. Lightweight (5 s)

- **Action:** open **Task Manager** while NoAcne is watching, and point to NoAcne's CPU %.
- **Only use this clip if the number looks low** on your laptop.

### 16. The tray icon (3 s)

- **Action:** close-up of the hand icon in the system tray, then right-click to show the menu with **"Watching gently"** at the top.

---

## Handing off to your teammate

- **Name the files** by clip number and content, for example `01_hero_picking.mp4`, `04_thumbnail.mp4`, `10_airplane_mode.mp4`.
- **Note the best take** of each in a short list. Also note anything that didn't work, which they can use in "what we learned".
- **Suggested order in the video:**
  - **Problem:** 1, the hero shot.
  - **Demo:** 2, 3, 4, 5.
  - **How it works:** 6.
  - **Supportive design:** 7, 8, 9.
  - **Privacy and safety:** 10, 13.
  - **Impact:** 12, 14.

---

## If a clip won't work

| Problem | Fix |
| --- | --- |
| Nothing fires at all | Was there an alert in the last 30 s? Wait out the cooldown. Check that the tray menu says "Watching gently", not "Paused". |
| Demo mode says "No face found" | More light on your face, face the camera, move a little closer |
| Picking doesn't fire | Pick for 4–5 s with small, repeated finger movements. Raise **Settings → Detection → Sensitivity**. |
| Nail biting doesn't fire | Fingertips right on the lips, between the corners of your mouth, held for 3 s |
| Hair doesn't fire | Keep the hand in the hair (not just near it) for 4–5 s. Check that the body-pose option is on. |
| The glow isn't in the recording | You're using a window recorder: switch to OBS Display Capture or Snipping Tool |
| No chime | Settings → Alerts → Gentle chime on, volume up; check the laptop isn't muted |
