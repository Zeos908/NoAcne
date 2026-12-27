# Submitting NoAcne to the Presidential SI Challenge

Everything your team needs to do to submit NoAcne, in order. The deadline is **Wednesday, December 23, 2026 at 5:00 pm Eastern (2:00 pm Pacific)**. Aim to upload by noon Eastern, so a slow upload or a broken link doesn't cost you the entry.

Sources: the [official rules](https://orise.orau.gov/si-challenge/complete-the-challenge/rules.html) and [scoring guides](https://orise.orau.gov/si-challenge/resources/scoring-guides.html), read December 22, 2026. Check them once more before you submit. Questions go to **SI.Challenge@doe.gov**.

---

## 1. The checklist

### Right now (before anything else)

- [ ] **Confirm your team is registered.** Registration closed **December 18 at 5:00 pm Eastern**, and the rules say teams must register before they submit. If you didn't register, email SI.Challenge@doe.gov today and ask whether a late entry is possible. Don't spend the night on the rest until you know.
- [ ] **Confirm your Team Leader.** They must be 21 or older and a full-time teacher, a leader of an approved community group, or an NSF-grant PI. They must also be a U.S. citizen, national or permanent resident.
- [ ] **Confirm consent forms are uploaded.** The Team Leader uploads a signed *Parental and Legal Guardian Consent and Media Release for Youth Participants* form (PDF) for every student, and their own *Adult Consent and Media Release* form.
- [ ] **Confirm eligibility.** Each student is in grades 9–12 and is a U.S. citizen, national or permanent resident. Teams have 1–4 students. A one-student team also needs a teacher from the Team Leader's school.

### Tonight (December 22)

- [ ] **Run the real-world test** in section 4 (about 45 minutes). It gives you real accuracy numbers, which are worth more to judges than anything else you can add tonight.
- [ ] **Write the proposal** from the outline in section 2, in your own words. Start from the draft: [NoAcne: Presidential SI Challenge proposal (draft)](https://claude.ai/artifact/3FGAV7aadaUsgD9TurQPYk).
- [ ] **Film the video** using the script in section 3.

### Tomorrow morning (December 23)

- [ ] **Edit the video** to **4:00 or less**, in one file of at most 300 MB, filmed horizontally. Judges stop watching at 4:00, and credits count toward the time.
- [ ] **Upload the video** to YouTube (Unlisted), Google Drive ("Anyone with the link") or Vimeo. **Open the link in a private/incognito window on two different devices.** It must play with no sign-in and no password.
- [ ] **Paste the video link on the title page.**
- [ ] **Export the proposal as one PDF:** 12-point font or larger, at most **10 pages plus a title page** (11 total), at most **30 MB**.
- [ ] **Final read-through** against the rules in section 5.
- [ ] **Upload the PDF** through the registration portal at [wdts.orau.gov/aichallenge](https://wdts.orau.gov/aichallenge), by noon Eastern if you can.
- [ ] **Download NoAcne one more time** from [the release](https://github.com/Zeos908/NoAcne/releases/latest/download/NoAcne-windows.zip) on a different laptop and check it starts. Judges may click the link in your proposal.

### What you are submitting

| Item | Format | Limit |
| --- | --- | --- |
| Proposal | One PDF, 12 pt font or larger | 10 pages + title page, 30 MB |
| Video | Link on the title page, no password | 4:00, 300 MB, horizontal |
| Code or working demo | Not required | Optional: the GitHub link and download in References |

**Track: Standard.** It's for SI solutions to "a challenge impacting students, their families, or their communities", which is exactly NoAcne. Trailblazer requires *nationwide* impact and a novel approach, backed by an extra research section. It isn't worth the risk with one day left.

---

## 2. Proposal outline (PDF)

The rules require these sections **in this order, with these names**. Points are from the Standard Track rubric (100 total). Spend your words where the points are.

| # | Section | Rubric categories it feeds | Points | Suggested length |
| --- | --- | --- | --- | --- |
| – | Title page | – | – | 1 page (doesn't count toward 10) |
| 1 | Summary | Originality and Creativity, first impressions | 10 | 1 page max (rule) |
| 2 | The Objective | Objective Definition and Relevance; Research and Accuracy | 10 + part of 15 | 1 page |
| 3 | The Solution | SI Solution; Use and Validation of SI Concepts; Originality | 20 + 10 + part of 10 | 3 pages |
| 4 | Safety | Safety | 10 | 1 page |
| 5 | Learning Achievements | Process and Learning; Research and Accuracy | 15 + part of 15 | 2.5 pages |
| 6 | Next Steps | – (shows ambition) | – | 0.5 page |
| 7 | References and Acknowledgements | Required; cites tools and sources | – | 1 page |
| – | Video | Video Quality | 10 | 4:00 |

**Tie-breaks:** Originality and Creativity is the first tie-break and SI Solution the second. Make both impossible to miss.

### The one-sentence pitch (use it everywhere)

> **NoAcne is a free, private AI coach that watches for skin picking, nail biting and hair pulling through any laptop webcam and gently interrupts them in the moment, without a single frame of video ever leaving the computer.**

### Title page

- Project title: **NoAcne: an on-device AI coach that notices skin picking, nail biting and hair pulling, and gently interrupts them**
- "Presidential SI Challenge 2026–27 · High School Student Category · Standard Track"
- Each student's name, school (or homeschool) and grade; the Team Leader's name and school or community group
- **Video link** (required, no password)
- Download link: https://github.com/Zeos908/NoAcne/releases/latest/download/NoAcne-windows.zip
- Source code: https://github.com/Zeos908/NoAcne

### 1. Summary (one page maximum)

Lead with the problem and the moment, then the AI, then why it's different. Judges read this first and may only skim the rest.

1. **Hook:** millions of people pick, bite and pull without noticing, and the first step of the main behavioral treatment (habit reversal training) is simply *noticing*. Nobody is there to point it out at 11 pm during homework. NoAcne is.
2. **What it does:** it runs quietly in the system tray, watches through the webcam, and when a hand starts picking, biting or pulling it shows a soft glow at the screen edge and a kind message. It logs each episode so users can see their own patterns.
3. **The AI, in one breath:** three computer-vision models track 21 points per hand, 478 on the face and 33 on the body. Custom face-relative geometry turns them into measurements. A trained classifier recognizes picking, and precise contact rules catch biting and pulling.
4. **What makes it different** (pick 3):
    - **Private by design:** no video is saved or uploaded, and it makes no network calls while running.
    - **Built to avoid false alarms:** it can tell picking from resting your chin on your fist.
    - **It learns from you:** each "That wasn't me" click retrains it on your computer.
    - **Free, with no hardware:** any laptop webcam works, and there's nothing to wear or charge.
    - **Kind:** it never shames; it was designed around how BFRB therapy actually works.
5. **Your best real result** from section 4, in one sentence: "In N trials, it caught X of Y episodes and alerted in only Z of W chin rests."
6. **Proof it's real:** "Download it and try it: one double-click on Windows."

### 2. The Objective

The judges score how clearly you define the problem and why it matters, so be specific and cite sources.

- **The problem:** body-focused repetitive behaviors (BFRBs): skin picking (excoriation), nail biting (onychophagia) and hair pulling (trichotillomania). Consequences: scarring, infections, acne flare-ups, damaged nails, hair loss, and shame, which keeps people from seeking help.
- **How common it is:** find and cite 1–2 sources with numbers. Search for: *"skin picking disorder prevalence"*, *"trichotillomania prevalence"*, *"nail biting prevalence adolescents"*. Good sources: peer-reviewed review articles, the DSM-5-TR, and the [TLC Foundation for BFRBs](https://www.bfrb.org). Don't quote a number you can't cite.
- **Why students:** hours a day at a laptop for homework, classes and games, with hands idle and attention elsewhere. That's exactly when BFRBs happen.
- **Why existing help falls short** (cite what you can):
    - Therapy (habit reversal training) starts with awareness training, but the therapist isn't there between sessions.
    - Wearables that buzz near the face cost money, must be worn and charged, and can't tell picking from resting your chin.
    - Timer reminders aren't tied to the behavior at all.
- **Your personal connection** (optional but powerful): why your team picked this problem. One or two honest sentences beat a paragraph of statistics.
- **Success criteria** (judges like measurable goals):
    - Alert within about 2–3 seconds of real picking, biting or pulling.
    - Stay quiet for chin resting, drinking, glasses, scratching and eating.
    - Light enough to run all day; never shaming.

### 3. The Solution (the biggest section: 20 + 10 points)

Show that you understand the AI, not only that you have an app. Include the pipeline diagram from the draft doc.

1. **The experience first** (a short story): Maya is studying; her hand drifts to her cheek; two seconds later the screen edge glows softly and a card says, "Your hands found your face. Maybe give them something else to do?" Her dashboard later shows she picks most between 10 and 11 pm, on her left cheek.
2. **Pipeline diagram** (from the draft doc): webcam frame → MediaPipe landmarks → face-relative features → behavior scoring → alert engine → gentle nudge, all inside an "on this computer only" boundary.
3. **Computer vision:** Google MediaPipe hand (21 points × 2 hands), face mesh (478 points) and body pose (33 points, used when hands vanish into hair). Adaptive frame rate: 5 fps when hands are away, 15 fps when they come close, to save battery.
4. **Our geometry** (this is your originality): every point is converted to face-relative coordinates, with the nose tip as the origin and the face's width as one unit, so it works at any distance from the camera and any head tilt. The face is split into regions (cheek, chin, lips, nose, forehead, hairline/scalp), with a scalp zone added above the face mesh.
5. **Hybrid AI: learned plus explainable.** Present this as a deliberate design choice:

    | Behavior | Method | Why |
    | --- | --- | --- |
    | Skin picking | Gradient-boosted tree classifier on 2-second windows of 32 features, scored every 0.5 s | Picking looks like many harmless touches; it needs patterns learned from examples |
    | Nail biting | Contact rule: fingertips at the lips or knuckles at the upper lip, between the mouth corners, about 1 s | Clear geometry, so a rule is more accurate, explainable and testable |
    | Hair pulling | Contact rule: any part of the hand in the hair or scalp zone, about 2 s; body-pose fallback | Hands in the hair are often hidden from the hand model |
    | Face touching (skin-care mode) | Any fingertip contact ≥ 1 s, except glasses and drinking | For acne-prone users who want to stop touching their face |

6. **Engineering against false alarms** (a strong "Use and Validation" point):
    - **Knuckles-in-between check:** a curled fingertip doesn't count when its own knuckle sits between it and the face, in the picture or in depth. Resting your chin on your fist is not picking.
    - **The thumb exception:** biting a thumbnail bends the thumb with its base deep in the palm, so its knuckles sit *behind* the tip. The thumb at the lips always counts. Found by testing, fixed, and covered by a test.
    - **One behavior per alert:** priority rules mean a finger on the lips is nail biting, not also picking.
    - **Confirmation:** 3 windows in a row above the threshold, a 30 s cooldown and at most one follow-up reminder.
7. **Personalization:** "That wasn't me" saves that moment's measurements (never images), and NoAcne retrains in the background on the computer itself. A per-behavior sensitivity slider is in Settings.
8. **The supportive nudge:** the screen-edge glow, an optional chime or notification, and a competing-response suggestion from habit reversal training (for example, gently clench your fists or hold a pen for 60 seconds).
9. **Dashboard:** episodes by day, hour and face region, plus streaks and an export to a spreadsheet to share with a therapist.
10. **What is original:** list 3–4 bullets in your own words, for example: face-relative coordinates with a scalp zone; the knuckles-in-between check with the thumb exception; a hybrid classifier-plus-rules design; on-device personalization from feedback; and privacy by design.

### 4. Safety (10 points)

The rules ask for physical safety, emotional safety and data security. Address all three by name.

- **Data security and privacy:**
    - No video is saved or uploaded. Frames are processed in memory and discarded, and NoAcne makes no network calls while running.
    - Only numbers are stored, locally: episode times, behavior, face region and duration. Training clips hold landmark coordinates only.
    - Automated tests check that no saved file contains image data.
    - Active-app logging is opt-in and stores the program name only (for example `chrome.exe`), never window titles or websites.
    - The user is in control: pause, focus hours (the camera turns off outside them) and "Delete all my data".
- **Emotional safety:** a shame-free tone; the words "bad", "caught" and "failed" are never used. Gentle alerts are the default, with no nagging (cooldown, at most one follow-up). It shows a clear "not a medical device" notice and links to the [TLC Foundation for BFRBs](https://www.bfrb.org).
- **Physical safety:** no wearable, no hardware beyond the laptop's own webcam. Low CPU, with the camera released when paused.
- **Honest limits:** lighting, camera angle and hands out of frame can cause misses or false alerts. It's not a medical device and doesn't diagnose or treat.

### 5. Learning Achievements (15 points; this is where honesty wins)

Judges score your *process*. Specific stories of what broke and how you fixed it beat claims of perfection.

- **Team roles:** who did what (research, testing, design decisions, video, writing).
- **How we built it, and the AI tools we used:** say plainly that you built NoAcne with Claude Code, an AI coding assistant, and describe your part. For example: defining the problem; deciding what should and shouldn't alert; testing on yourselves and diagnosing failures; directing every fix; choosing the privacy rules; and making the video. Using AI to build an AI project is itself a good story, *if it's told honestly*. The rules require citing tools and forbid presenting someone else's work as your own.
- **Challenges, and what we changed** (all real, from your own testing):
    1. Hair pulling never triggered, because the hand model loses hands in hair. We widened the hair zone and added the body-pose fallback.
    2. A "shh" finger at the lips scored as picking *and* nail biting. We made each alert name a single behavior.
    3. Resting the chin on a fist caused alerts. We added the knuckles-in-between check.
    4. Thumbnail biting behind the hand was missed, because of that same check. We found that the thumb's anatomy is different and added the thumb exception.
    5. Nail biting was slow to alert. We cut it to about 1 second and raised its default sensitivity.
    6. Setup needed many terminal commands. We built a one-double-click Windows download, rebuilt and self-tested automatically on every change.
- **How we tested accuracy:**
    - **Real-world trials** (section 4): your table of results, including the failures.
    - **Automated tests:** 87 tests of the geometry, features, alert timing, storage and privacy rules.
    - **Cross-validation grouped by person** on synthetic data (8 simulated people × 12 clips per behavior), so the model is never tested on someone it trained on. Held-out replay alerted in 98–100% of picking, biting and pulling clips and 0% of look-alike clips. Say clearly that synthetic people are tidier than real ones, so this shows the pipeline works end to end and real-world accuracy comes from the trials.
- **Team Leader support:** what they helped with.
- **What we learned:** how landmarks and classifiers work; why false alarms matter more than misses for an app people keep running; person-grouped validation; designing for privacy; and testing on real people changes everything.

### 6. Next Steps ("if given three more weeks")

1. **Real training data:** record 10–15 volunteers with consent (landmarks only), retrain the picking model, and report precision and recall per person.
2. **A two-week pilot:** 5–10 students run NoAcne while studying. Compare episode counts in week 1 and week 2, and survey how helpful and how annoying the alerts felt.
3. **A signed installer and automatic updates,** so Windows stops warning about an unknown publisher.
4. **Faster personalization** from fewer feedback clicks.
5. **Mac support.**

### 7. References and Acknowledgements

- **Tools:**
    - Claude Code (Anthropic), the AI coding assistant; say how you used it.
    - Any AI used on the proposal or video script.
    - Google MediaPipe; scikit-learn; Python, NumPy, OpenCV, PySide6 (Qt), pyqtgraph, SQLite, PyInstaller; GitHub Actions.
- **Sources:** your prevalence and habit-reversal-training citations; the TLC Foundation for BFRBs; the challenge rules.
- **Try it:** the download link and the GitHub link.
- **Thanks:** your Team Leader, the testers and anyone who helped.

---

## 3. Video script (4:00 maximum, worth 10 points)

The rules: one file, **at most 4:00** (judges stop at 4:00, and credits count), at most 300 MB, **filmed horizontally**, and the link must work with no password. Someone else may film or edit, but **the people on screen and the content must be your team's**.

**Setup:**
- Screen recording plus a webcam or phone camera on the presenter. OBS Studio (free) can record both, or use the Xbox Game Bar (Win + G) for the screen and a phone for the person.
- A bright, even light on your face (a window in front of you, not behind).
- Settings → Alerts → turn on the chime so the alert is audible.
- **Rehearse the demo twice before recording.**

| Time | Scene | What to say or show |
| --- | --- | --- |
| 0:00–0:20 | **Hook.** Close-up: a student doing homework, hand drifting to their face | "Right now, millions of students are picking their skin, biting their nails or pulling their hair, and most of them don't even notice." |
| 0:20–0:50 | **The problem.** Face to camera, one or two statistics on screen with citations | What BFRBs are, the harm (scars, acne, hair loss, shame), and why noticing is the first step of treatment. Your personal reason, if you have one. |
| 0:50–1:00 | **The pitch.** NoAcne logo or title card | The one-sentence pitch. |
| 1:00–2:00 | **Live demo, the centerpiece.** Split screen: you plus Demo mode | 1) Rest your chin on your fist for 10 s: the bars stay low and nothing fires. Say: "It knows the difference." 2) Pick at your cheek: the picking bar rises, then the glow, the chime and the kind card. 3) Bite your thumbnail behind your hand: a nail-biting alert. 4) Put a hand in your hair: a hair alert. 5) Click "That wasn't me" once and explain that it learns. |
| 2:00–2:45 | **How the AI works.** The pipeline diagram, plus Demo mode's landmark overlay | The three MediaPipe models, face-relative geometry, the classifier for picking plus rules for biting and pulling, and the knuckles-in-between check. Keep it visual. |
| 2:45–3:10 | **Privacy and safety.** Settings → Privacy screen | "No video is ever saved or sent. Everything runs on your laptop." Supportive wording, Delete all my data, and the not-a-medical-device notice. |
| 3:10–3:35 | **Testing and learning.** Your results table, quick cuts of bugs you fixed | Real-trial numbers; one failure you found and fixed (the thumbnail story is perfect). |
| 3:35–3:55 | **Impact.** The dashboard, then the download page | "It's free, works on any laptop, and you can download it today." Next steps in one line. |
| 3:55–4:00 | **End card** | Project name, team names, "Presidential SI Challenge 2026–27". |

**Tips:**
- Talk to the camera, not the screen.
- Cut every pause.
- Add captions; many judges watch muted.
- Check the final length is under 4:00 in the uploaded version, not just the editor.

---

## 4. Real-world test (about 45 minutes, do it tonight)

Real numbers turn "it works in theory" into "we measured it", which feeds Research and Accuracy (15 points) and Process and Learning (15 points).

1. Use the downloaded NoAcne.exe, default settings, mode "Picking / biting / pulling".
2. Each team member (and family members who agree) does each action **10 times**, about 5 seconds each, with a few seconds of hands-down between tries. Use normal room lighting.
3. Watch Demo mode or listen for the chime. Write down whether an alert fired and which behavior it named.
4. Fill in the table. **Report failures too**; honest results score better than suspiciously perfect ones.

| Action | Should alert? | Tries | Alerts (correct behavior) | Alerts (wrong behavior) | Notes |
| --- | --- | --- | --- | --- | --- |
| Picking at cheek | Yes, picking | 10 | | | |
| Picking at chin or jaw | Yes, picking | 10 | | | |
| Biting fingernails | Yes, nail biting | 10 | | | |
| Biting thumbnail behind the hand | Yes, nail biting | 10 | | | |
| Hand in hair, twirling or pulling | Yes, hair | 10 | | | |
| Chin resting on fist | No | 10 | | | |
| Cheek resting on palm | No | 10 | | | |
| Drinking from a mug | No | 10 | | | |
| Adjusting glasses | No | 10 | | | |
| Scratching nose briefly | No | 10 | | | |

From the table, report two numbers:
- **Detection rate:** correct alerts ÷ tries, over the "Yes" rows.
- **False-alarm rate:** alerts ÷ tries, over the "No" rows.

If a "No" row alerts often, say so in Learning Achievements and in Next Steps, and what you'd change. Judges reward that.

**Ethics:** test only on people who agree. If you include minors other than yourselves, get a parent's OK. No video is recorded by NoAcne. If you film testers for the video, they must be team members or have media consent.

---

## 5. Final check before upload

- [ ] One PDF, at most 30 MB, at most 10 pages plus the title page, every page 12 pt font or larger (including tables and captions).
- [ ] Sections in order: Title page, Summary (≤ 1 page), The Objective, The Solution, Safety, Learning Achievements, Next Steps, References and Acknowledgements.
- [ ] The title page has the project title, every student's school and grade, the Team Leader's school or group, and the **video link**.
- [ ] The video link plays in a private window on a second device, with no sign-in, and it's at most 4:00.
- [ ] Every [bracketed] placeholder from the draft is gone.
- [ ] Every statistic has a citation; every tool (including AI assistants) is cited.
- [ ] Everything is written in your own words, and nothing claims work you didn't do.
- [ ] All content was created for this challenge after August 1, 2026 (NoAcne's first commit was December 14, 2026).
- [ ] The download link in References works: https://github.com/Zeos908/NoAcne/releases/latest/download/NoAcne-windows.zip
- [ ] Submitted through [wdts.orau.gov/aichallenge](https://wdts.orau.gov/aichallenge), and you saw the confirmation. Take a screenshot of it.

---

## 6. Facts you can quote (checked against the code)

| Fact | Value |
| --- | --- |
| Landmarks per frame | 21 per hand (up to 2), 478 on the face, 33 body-pose points (fallback) |
| Frame rate | 5 fps with hands away, up to 15 fps near the face |
| Picking classifier | HistGradientBoosting, 32 features, 2 s windows scored every 0.5 s |
| Time to alert | About 2 s for nail biting, 2–3 s for picking, about 3 s for hair pulling |
| Alert cooldown | 30 s (10 s in face-touch mode), at most one follow-up |
| Automated tests | 87 |
| Synthetic held-out replay | 98–100% of picking, biting and pulling clips alerted; 0% of look-alikes (synthetic data, not real-world accuracy) |
| CPU (benchmark, 4-core cloud VM at 5 fps) | About 28% of one core, about 7% of the whole computer. Measure your own laptop with `scripts/benchmark.py` and use that number instead |
| Download | About 243 MB ZIP, Windows 10/11, no Python needed |
| Data stored | Numbers only, on the computer; no video, no network calls while running |
| Project start | First commit December 14, 2026 (after the August 1, 2026 originality date) |
