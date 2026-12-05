# Webcam shot list

Record these MP4 clips with the laptop webcam at about 720p in normal room light. Use the exact filenames below and keep the camera fixed. Start look-away clips facing the screen so the first frames establish the neutral direction.

| File | Action |
| --- | --- |
| `focused.mp4` | Type and look at the screen for 60 seconds. |
| `phone.mp4` | Work for 20 seconds, text for 15 seconds, then hold the phone to your ear for 10 seconds. |
| `look_away.mp4` | Turn your head more than 30 degrees for 6 seconds, three times. Face the screen between turns. |
| `second_person.mp4` | Have a second person enter the frame for 10 seconds. |
| `absent.mp4` | Leave the frame for 15 seconds, then return. |
| `book.mp4` | Hold a book or notes in view and read for 20 seconds. |

Run `uv run pytest -m models -rs` to see which recorded scenarios ran.

## Ground truth (committed; the clips are not)

* `labels.csv`: activity segments.
* `people.csv`, `phone_episodes.csv`: W3 people/presence and phone episodes, labelled by the lead on 2026-12-04 from 1 s contact sheets (format in `docs/plan/03-DATA.md`).

Labelling notes:

* Transitions (getting up, walking out of frame, sitting down) are left unlabelled, and the evaluator scores labelled seconds only.
* `second_person.mp4`: B leans in beside A without taking a seat, so B is `away` while visible. B walks out between 35 and 38 s.
* `talking.mp4`: A moves from the centre to the left edge (1–3 s) and back (34–35 s). B sits in a background chair from about 8 s and is hidden behind A after 35 s. Only the unambiguous spans are labelled.
* `idle.mp4`: A walks around the room from 24 to 30 s (`away`). When A sits back down from 33 s, it's in the same chair but nearer the camera.
* Phone `browsing` vs `texting`: thumbs aren't visible in `phone.mp4` (27–38.5 s) or `idle.mp4` (6.5–20 s). The phone is held in one hand with the screen towards the user, who is looking at it, so both are labelled `browsing`. Treat the per-type numbers on these two spans as low confidence. The episode boundaries are firm.
