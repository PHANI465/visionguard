# Video data plan

## Why we record our own clips (and still use public data)

Public datasets can't replace a few clips recorded on *this* laptop:
* The perception thresholds, the gaze baseline and the GRU all depend on **camera angle, distance and lighting**. A model tuned on someone else's setup drifts on ours.
* No public dataset uses our 10 activity labels with per-second timing, so our acceptance tests need clips whose ground truth we control.

Public data is still useful as an **extra evaluation set** (does it generalize?) and later for training the object detector:

| Source | What it is | Use for | Access |
|---|---|---|---|
| OEP (Online Exam Proctoring, Atoum et al., MSU), Kaggle mirror `raajanwankhade/oep-dataset` | Webcam (+ wearcam) exam videos per subject, with ground-truth cheating time intervals | Anomaly evaluation (AUC on the cheating intervals) in W2 | Needs a Kaggle API token. Academic/research use only; verify the license on the page before use |
| Students Attention Detection (Mendeley Data) | Webcam online-learning study with phone / head pose / gaze / hand signals | Cross-check phone + gaze signals | Free download; check whether raw video is included |
| Roboflow Universe "person using cellphone" style projects | Labeled **images** (not video) | YOLO fine-tune for phone/earbuds in W2 | Free account; per-project license |
| Pexels / Pixabay stock video | Free-license clips (phone use, reading, people entering) | Extra smoke tests only (cinematic angles, not webcam) | Free; manual download |

Downloaded data is untrusted: it goes into its own folder `data/external/<name>/` (git-ignored) and is never executed.

## Clips to record now (blocking for stream A acceptance tests)

**Setup, the same for every clip.** Laptop built-in webcam at its normal position. Sit where you normally work. Head, shoulders, both hands and the desk edge in view. Light in front of you (no window behind). Windows **Camera** app → Video, **720p 30 fps** (MP4). One take per file, no editing. **Start every clip with ≥10 s of normal focused work**, because the session baseline learns from it.

Save as `data\sample_videos\<name>.mp4`. The lead copies them into the worktrees.

| File | Length | Script (seconds) | Labels exercised |
|---|---|---|---|
| `focused.mp4` | 60 s | 0–60 look at the screen and type normally | focused_work |
| `phone.mp4` | 50 s | 0–20 focused · 20–35 pick up the phone and text, holding it at chest height · 35–45 phone held to the ear (call) · 45–50 put it away, focused | phone_use, phone rules |
| `look_away.mp4` | 60 s | 0–10 focused · 10–16 turn your head clearly left (>30°) · 16–26 focused · 26–32 turn right · 32–42 focused · 42–48 look down and away to the side · 48–60 focused | looking_away, gaze off-screen |
| `second_person.mp4` | 40 s | 0–15 focused · 15–25 a second person walks in and leans next to you · 25–40 alone, focused | multiple_people, second_person rule |
| `absent.mp4` | 45 s | 0–10 focused · 10–25 leave the frame completely · 25–45 come back, focused | absent |
| `book.mp4` | 45 s | 0–10 focused · 10–30 read a book or notes held up at chest height · 30–35 put it down · 35–45 write with a pen on paper on the desk | reading, writing, book rule |
| `talking.mp4` *(optional)* | 30 s | 0–10 focused · 10–25 talk to someone off-camera · 25–30 focused | talking |
| `idle.mp4` *(optional)* | 40 s | 0–10 focused · 10–30 slouch, eyes closed or half-closed · 30–40 sit up, focused | idle, eyes_closed |

`data/sample_videos/labels.csv` holds the ground truth.

### Recorded clips (2026-12-03): labeling rules

The clips were recorded with timings that differ from the scripts below. The lead relabeled them from 1-second contact sheets. `labels.csv` is the source of truth; the scripts below are only the original plan.

* **Gaps are transitions and are not scored.** Example: picking up the phone, or putting the book down.
* **Rows may overlap.** In `talking.mp4` 7–33 s the person talks *and* a second person is visible. A prediction counts as correct if it matches **any** label covering that time.
* `idle.mp4` was improvised. It contains phone use (6–21 s), reaching for objects (40–52 s) and stretching (52–55 s). During 21–34 s the subject walks around the room while still in frame; this span is left unlabeled because it is neither seated work nor `absent`.
* `look_away.mp4`, `talking.mp4` and `idle.mp4` start with less than 10 s of focused work. Session baseline calibration fails on them by design, and the pipeline falls back to rule-only scoring. Use `focused.mp4`, `phone.mp4`, `second_person.mp4` and `book.mp4` for baseline/anomaly tests.
* `absent.mp4` (recorded 2026-12-03, 52.2 s): focused 0–13 s, leaves 13–16 s (partly in frame, unscored), frame empty 16–33.5 s, returns and settles 33.5–37 s (unscored), focused 37–52.2 s.

Original planned timings:

```csv
file,start_s,end_s,label
focused.mp4,0,60,focused_work
phone.mp4,0,20,focused_work
phone.mp4,20,45,phone_use
phone.mp4,45,50,focused_work
look_away.mp4,0,10,focused_work
look_away.mp4,10,16,looking_away
look_away.mp4,16,26,focused_work
look_away.mp4,26,32,looking_away
look_away.mp4,32,42,focused_work
look_away.mp4,42,48,looking_away
look_away.mp4,48,60,focused_work
second_person.mp4,0,15,focused_work
second_person.mp4,15,25,multiple_people
second_person.mp4,25,40,focused_work
absent.mp4,0,10,focused_work
absent.mp4,10,25,absent
absent.mp4,25,45,focused_work
book.mp4,0,10,focused_work
book.mp4,10,30,reading
book.mp4,35,45,writing
talking.mp4,0,10,focused_work
talking.mp4,10,25,talking
talking.mp4,25,30,focused_work
idle.mp4,0,10,focused_work
idle.mp4,10,30,idle
idle.mp4,30,40,focused_work
```

## Later (wave 2): training data for the activity GRU

≥ 2 hours of labeled sessions recorded with `scripts/collect_training_data.py`: you plus 1–2 consenting volunteers, varied clothing, lighting and seating, and all 10 labels represented (≥ 5 min each). The collector shows the live overlay and lets you set the current label with keys 1–0.

## Wave 3: people and phone-episode ground truth

The lead labels these from 1-second contact sheets, in the same way as `labels.csv`. Gaps are transitions and are not scored. Persons are letters (`A` is the enrolled subject), so the predicted `person_id` numbers can be matched to them.

`data/sample_videos/people.csv`: who is where, and when.

```csv
file,start_s,end_s,person,seat,state
absent.mp4,0,13,A,1,present
absent.mp4,16,33.5,A,,absent
absent.mp4,37,52.2,A,1,present
```

`state` is `present` (in own seat), `away` (visible, outside the seat) or `absent` (not visible). `seat` is empty when absent.

`data/sample_videos/phone_episodes.csv`: one row per interaction segment. Consecutive rows for the same person with no gap form one episode.

```csv
file,start_s,end_s,person,interaction
phone.mp4,27,35,A,texting
phone.mp4,35,45,A,calling
```

(The rows above show the format. The real values come from the contact sheets.)

### New clips for B3 (record when a volunteer is available)

Same setup as above, except that **both seats must fit in the frame**: move the laptop back, or use a wider angle. 720p, 30 fps, one take, no editing.

| File | Length | Script (seconds) | Exercises |
|---|---|---|---|
| `two_seats.mp4` | ~100 s | 0–20 A (left) and B (right) both focused · 20–35 B leaves the frame completely · 35–40 B comes back to the right seat · 40–55 focused · 55–65 A texts on a phone held at chest height · 65–73 A takes a call (phone at ear) · 73–80 both focused · 80–90 A and B swap seats · 90–100 both focused | re-entry relink, presence, phone episodes for a non-centred person, `seat_changed` |
| `swap_subject.mp4` | ~70 s | 0–20 A focused · 20–30 A leaves · 30–35 B sits down in A's seat · 35–70 B works as if they were the subject | `subject_mismatch`; B must never be linked to A |

Consent: both people agree to the recording and know it stays local (`data/sample_videos/` is git-ignored).
