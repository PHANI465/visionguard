# W4 plan: fixes from the first live tests, then M3 (lead builds everything)

Written 2026-12-06 after two live browser-camera sessions (`d919b657` 519 s, `2cead134` 108 s, both exam_strict, user wore spectacles in both).
From W4 on, the lead (Claude) builds everything directly on `main`; Codex/Cursor worktrees were removed after all W1–W3 branches merged.
The project is personal for now. Non-commercial datasets are fine; revisit licences before any commercial use. Kaggle is OK for training.

## What the live tests showed
| Observation | Cause found in the data/code |
|---|---|
| Phone held up to the camera reads as "calling" | `tracking/phone.py` `interaction()` returns CALLING when the phone box is level with the face and off to one side. Holding it up to show matches. |
| Writing reads as phone use; labels flicker | 140 activity segments in 519 s, mostly 1–2 s, cycling focused_work / phone_use / looking_away. Looking down feeds `phone_sustained`/`away`. No minimum-duration smoothing. |
| A handwritten page reads as a second person | 19 `second_person` alerts 402–460 s, plus `multiple_faces` at 417 s. Only one person was in the room. The page triggered the person and face detectors. |
| Walking or standing reads as "unusual behaviour" | That is the baseline deviation score (11 events), learned from the first minute of sitting. |
| Background noise and voices aren't detected | No audio pipeline exists yet. "talking" is MAR (mouth movement) only. |
| The middle finger isn't recognised | Pose has only wrist/thumb/index/pinky points per hand; there are no finger joints. |
| The user couldn't mark most lines live | Only 21 marks in 519 s (20 "correct"). Live marking alone can't produce ground truth. |

## Decisions (user, 2026-12-06)
1. At most 2 people matter; the paper false positive must go.
2. Spectacles: compare detection with vs without glasses (the human records the same routine twice).
3. Standing is **labelled, not flagged**. Out of seat > 10 s = medium; out of frame > 30 s = high.
4. Suspicious glancing: ≥ 3 looks down within 60 s, each **≥ 2 s**, hands still (not writing). Medium. It is never phone use unless a phone is seen.
5. Gestures: the common hand gestures (start from HaGRIDv2's classes), **both hands**. Rude ones (middle finger) are medium.
6. Sound: **exams and serious profiles require a quiet room.** Sustained background noise is flagged in exam_strict/security_strict. Alerts also cover speech, a second voice, whispering and phone ringing.
7. Severity table (apply to the profiles):
   * **High:** phone call (phone at the ear, or holding the phone *and* talking); a second person present; out of frame > 30 s.
   * **Medium:** phone visible in hand; suspicious glancing; talking with no phone; a second voice; a rude gesture; out of seat > 10 s; background noise (exam/serious profiles).
   * **Low:** a single look away; unusual behaviour (deviation); a brief absence.
8. Session recording + an offline review/labelling screen: yes.
9. Delete old unused files: done 2026-12-06 (four worktrees and merged branches, about 28 GB; stale clip caches). The A3 run zip was kept at `models/finetunes/a3-v1-visionguard-phone-run.zip`.

## Build order
Each phase: tests first where practical; ruff, mypy, pytest (+ `-m models` when perception changes), and the frontend checks green; commit on `main`.

### P1: fix what the live tests exposed (no new data)
1. **Calling rule:** CALLING only if (a) the phone box or a hand is within ear range of a visible ear, or (b) the phone is held and talking (MAR now, audio speech once P4 lands) for ≥ N s. Otherwise HOLDING/TEXTING.
2. **Label smoothing:** hysteresis/minimum dwell before switching label (named thresholds), so 1–2 s flicker disappears. Phone_use requires a phone seen in the window, never only "looking down".
3. **Suspicious glancing:** a new signal (count of ≥ 2 s down-glances in a 60 s window with low wrist motion) and an exam_strict/security_strict rule at medium. Decide between an activity label and a rule flag. A flag avoids a GRU class change; an activity label needs a feature-schema/contract change.
4. **Standing/out-of-seat:** a posture label in the feed/overlay; rules for out of seat > 10 s (medium) and out of frame > 30 s (high). Stop deviation-only events from firing on posture changes (or cap them at low).
5. **Paper ≠ person:** a second person needs body evidence (pose or person box of a plausible size and aspect) persisting ≥ X s. A face without a body or with low landmark quality doesn't count. Re-test with a handwritten page.
6. **Severity table** applied to the profiles. Profile validation tests cover the new signals.

**P1 status (2026-12-06): built** (commits 00f9342, ba90b32, 864b34c, 3ed4275, a10edef).
* The live sessions ran on a stale 3 Dec `exam_strict`. Built-in profile rows are seeded once and never updated, and these had never been edited. All five dev-DB built-ins were reset to the shipped files. Use `POST /config/profiles/{name}/reset` after future profile changes.
* Calling: needs a visible ear, a box beside the face (not over it), and a box no larger than 0.8 face areas, or a held phone plus 3 s of MAR speech. phone.mp4 still scores calling 6.69/7.00 s.
* Smoothing: 2.5 s minimum dwell (`DwellSmoother` in `build_classifier`). heuristic-v3: a hand at the ear needs a phone seen; writing beats region-only phone evidence.
* Glancing is a rule flag (`down_glances >= 3`), not an activity label. Presence (`present`/`away`/`absent`) and `standing` posture come from the tracker. Deviation is muted while away or standing.
* People: bodies (two shoulders) plus confident, tall boxes outside the first body. Real-clip second-person recall is 96% offline (bar 90%).
* **Needs the human:** re-test with a handwritten page held up, standing up / walking away for > 10 s and > 30 s, three 2 s looks down with still hands, and the phone held up to the camera vs at the ear. P2 recording would make these replayable.

**P1 live re-test (session bc074b7f, 5b8c1388), user findings and decisions, 2026-12-06:**
* Standing up took the subject out of the frame top in about 1 s (away 103 s, absent 104 s). The legs-visible standing test never fires on a desk webcam.
* On return at 109 s, re-ID made the subject P2. P1 stayed "absent", so out_of_frame fired high at 134 s and 216 s and subject_mismatch at 185 s. **Decision: seat-first identity.** Whoever retakes the subject's seat while no other person is present is P1 again. subject_changed fires only when appearance is clearly different.
* A paper page still showed as P2 on the overlay (a tracker box, not person_count).
* A phone held straight down along the face at the ear was missed; at an angle it was caught.
* Raised hand with moving fingers read as a phone. The phone detector needs hand / sign-language negatives.
* **Looking down decision:** flag when (a) a phone or device is seen in the desk/lap area while the head is down, (b) both hands are hidden below the desk while the head is down, (c) finger motion looks like thumb-scrolling or typing rather than pen strokes, (d) weakly (low), repeated still looks down. Writing is fine. Hand movement needs deeper study: P2 recordings + hand landmarks.
* **Camera decision:** a framing gate at start (face centred, shoulders, both hands / desk edge visible), guided step by step ("move the camera down", "tilt up"). If the camera moves mid-session, monitoring pauses, an event is logged, and the same guidance runs until it is back.
* **Ear devices decision:** any in-ear or over-ear device is medium. The proctor can mark "approved hearing aid" at session start, which disables that flag for the session. This needs a trained ear-device detector.
* Training: look for public cheating-behaviour and phone-in-hand / earbud data; train on Kaggle (non-commercial OK).

### P2: session recording + review screen
**P2a status (2026-12-06): built.** "Record this session" on New session; `backend/pipeline/recording.py` writes a constant-rate H.264 MP4 (Windows Media Foundation; FFMPEG/mp4v fallback) on frame time, repeating the last frame through stalls and cutting gaps over 30 s. A recording failure stops the recording, not the session. Session Detail plays it, and event pins and snapshots seek it.
**P2b built:** finished sessions show a "Review labels" panel beside the video: Y / N / digits mark the line at the playhead, and clicking a time seeks. Lines come from stored segments, anomalies and phone episodes with the live keys.
**P2c built:** `uv run python scripts/export_recording.py <session-id> --name <clip>` copies the MP4 to `data/recorded_clips/` (git-ignored) and writes `labels.csv`, `phone_episodes.csv` (sample_videos formats, video time) and `anomalies.csv` (every marked alert with its verdict; the wrong ones are false positives to mine). Evaluate with `scripts/evaluate_pipeline.py --videos data/recorded_clips`.
* Opt-in per session: record the processed frames (or the browser stream) to `data/recordings/<session>.mp4`; purged by retention with the session.
* Review page: video + predicted timeline + feedback rows; label at your own pace (same `label_feedback` API, keys by time).
* Recorded sessions + labels export into the training/eval clip format (`data/sample_videos`-style CSV), so user sessions become regression clips and GRU training data.

### P3: hands and gestures
* MediaPipe Hand Landmarker (21 points, up to 2 hands) on CPU; benchmark the p95 cost and run it at a reduced rate if needed.
* Gesture classifier on hand landmarks (small MLP/GRU), trained on **HaGRIDv2** (33 gesture classes + no_gesture, including `middle_finger`). Train on Kaggle, export to ONNX/OpenVINO.
* Signals: `gesture_left`, `gesture_right`, `rude_gesture`; rule at medium. The overlay draws both hands.
* Bonus: finger landmarks improve the writing vs texting vs holding decision.

**P3a status (2026-12-06): built.** MediaPipe Hand Landmarker (up to 4 hands) runs as a fourth perception branch: p50 21-68 ms, p95 40-87 ms on the sample clips, in parallel with pose/face/objects. `backend/hands/`: gestures from finger joint angles on the world landmarks (open palm, fist, point, peace, thumb, middle finger, pinch, other; no training needed for these), and hand activity from motion (thumb-scrolling = the thumb moves relative to the knuckles while the hand stays put; writing = a moving pen grip). `backend/perception/hands.py`:
* Primary's hands: inside their box, near a wrist when the pose placed both (talking.mp4: the pose put a hidden wrist on the other person's hand).
* Face filter: a "hand" ≥ 90% inside a face box is the face (look_away.mp4 read a nose and mouth as a fist at 0.99).
* Open-hand phone veto: a phone box < 0.7 confident mostly inside a hand with ≥ 3 straight fingers is dropped; raised open hands also void the region phone score (the live "raised hand flicking fingers = phone" finding).
* Signals: `hands_visible`, `hand_gesture`, `rude_gesture`, `hand_activity`, `hands_hidden_down` (only once the hands have been seen this session), `ear_grip` (a curled hand reaching ear height: the call in phone.mp4 is 41.5-48.5 s exactly; chin rests stay below the ear).
* exam_strict rules, all medium: `phone_hidden_at_ear` (3 s), `thumb_scrolling` (3 s), `hands_hidden_down` (8 s), `rude_gesture` (1 s); security_strict gets `rude_gesture`. The overlay draws both hands, with a gesture chip.
* Still to do: a real-session check of scrolling and the veto (the sample clips have neither).

**P3b status (2026-12-06): gesture model trained.** A 62-feature MLP on HaGRIDv2's MediaPipe hand landmarks (1.37M hands, CC BY-SA 4.0; no images needed), trained on CPU in about 10 minutes. On HaGRID's held-out test subjects (233k hands): 94.4% over the 31 classes and 99.0% on the 8 gestures VisionGuard uses; middle finger precision 0.995, recall 0.968. On the sample clips, where nobody gestures, it labels hands `other` where the rules invented thumbs, fists and pinches. Details: [reports/P3-gesture-model.md](reports/P3-gesture-model.md). Sign-language negatives: HaGRID's 33 gestures and `no_gesture` already cover most hand shapes a signer makes; a dedicated sign-language set was not needed for the phone veto, which uses the hand shape, not the gesture name.

**Ear devices (2026-12-06): needs data.** Nothing produces `earbuds_visible`: COCO has no earbud class, and zero-shot CLIP on ear crops (face-mesh ear points) scores "earbuds" above 0.5 on 30% of bare ears in the sample clips. The rule is now medium (0.7) as decided. The detector (a small ear-crop classifier) and the per-session hearing-aid exemption wait for positives: recorded sessions wearing earbuds / a hearing aid, plus public sets (P5).

**Camera framing gate (2026-12-06): built.** Live sources only (`framing_gate_enabled`). Start check: face centred and sized, both shoulders in view, held 2 s; hands advisory. New `framing` pipeline state; the status message carries the guidance, and the monitor shows it. A camera move (background shift or mismatch with people masked, for 1.5 s) pauses monitoring and raises `camera_moved` (medium in exam_strict and security_strict). It resumes when the view is back, or after 5 s of good framing in the new spot, or after 120 s regardless. Paused frames neither teach nor score the baseline.

**Camera setup step + one range (2026-12-06, user: "first we adjust the camera, then we start"; "if they cross the range, ask to readjust").** Setup is now an explicit step: the monitor shows "Set up your camera" with a checklist (face, inside the box, distance, shoulders; hands and desk recommended), one instruction at a time over the video, a dashed box on the video where the face centre must stay with a dot on the face, and a hold bar. Monitoring starts only after every required check holds 2 s; there is no auto-start. The same range applies for the whole session: 3 s outside it with the face in view → "Please readjust" (`framing_off`, rule `framing_readjust`, low). Monitoring continues during a readjust so leaning out cannot switch it off; a camera move still pauses. A face not seen at all is absence/looking away, handled by those rules.
**Earbuds: on hold (user, 2026-12-06).**

### P4: audio (M3 audio branch)
* Browser ingest carries mic audio (consent text updated); server webcam/file sources read audio where available.
* VAD + **YAMNet** (AudioSet 521 classes: Speech, Whispering, Telephone bell ringing, Ringtone, appliances...). CPU, ~1 Hz.
* Signals: `speech`, `whisper`, `second_voice` (speaker-change heuristic), `phone_ring`, `background_noise_db`/`noise_class`. Rules per the severity table; exam_strict/security_strict flag sustained background noise.
* "Talking" fuses mouth movement + speech audio; "phone call" can use held phone + speech.

**P4 status (2026-12-06): built.** Opt-in per session ("Listen for sound"). The browser sends the raw microphone (noise suppression, echo cancellation and gain control off, so background noise and whispers stay audible) as 16 kHz PCM on the ingest socket; file sessions use the video's own sound. YAMNet (MediaPipe audio classifier, about 5 ms per second of sound) labels each second; `backend/audio/monitor.py` turns the seconds into signals. Second voice = speech while the subject's face is seen and the mouth stays still (MAR standard deviation under 0.03, against 0.08 for talking). Sample clips: talking.mp4 speech in 32 of 40 s; phone.mp4 speech only at 47-49 s, inside the labelled call; the other six are silent. A failing audio branch is switched off, not fatal. Not done: server webcam/RTSP sound (needs a capture library and a device choice) and fusing speech into the calling rule (held phone + speech).

### P5: data and training
* Phone detector: fine-tune on Kaggle with frames from recorded user sessions (P2) + Roboflow hand-phone sets (CC BY 4.0; check each licence). The A3 lesson was that generic phone images don't transfer, so domain-matched webcam frames come first.
* Behaviour eval: OEP (already in `data/external/oep`, research only) + Mendeley "Cheating Scenario Dataset in Online Exam" (13 classes, including looked-down).
* GRU retrain on the user's labelled recordings.

### P6: spectacles study
The human records the same 2-minute routine with and without glasses. Compare face presence, EAR/blink, gaze region and head pose between the two, and write the result to `docs/plan/reports/spectacles.md`.

### Then
D3 leftovers: **done 2026-12-07** (retention scheduler + dry run + clean-up panel, docs, Node 22). Still to do: the VLM second opinion via the Claude API, and fatigue UI (PERCLOS/EAR/MAR).

## Dataset leads (verify licence and content before use)
* HaGRIDv2 (hand gestures, 1M images, includes middle_finger): https://arxiv.org/abs/2412.01508, github.com/hukenovs/hagrid
* YAMNet class map (AudioSet): https://www.tensorflow.org/hub/tutorials/yamnet
* Roboflow hand-phone sets, e.g. https://universe.roboflow.com/carols-work/hand-phone-detection (CC BY 4.0)
* Cheating Scenario Dataset in Online Exam: https://data.mendeley.com/datasets/mjrfmvsh7d
* Students suspicious behaviors (tabular): https://data.mendeley.com/datasets/39xs8th543
* OEP: kaggle.com/datasets/raajanwankhade/oep-dataset (have it locally)
