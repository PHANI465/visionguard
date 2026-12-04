# Privacy and compliance

VisionGuard watches people. That makes it a system whose defaults matter more than
its features, and whose legal footing you need to establish before you turn it on,
not after.

This page describes what the software does and the defaults it ships with. **It is
not legal advice.** Behavioural and biometric monitoring is regulated differently
in nearly every jurisdiction, and whether your specific deployment is lawful
depends on where you are, who you are watching, and why.

## What is and is not stored

| | Stored? |
|---|---|
| Video frames | **No.** Frames are processed in memory and discarded. |
| Snapshots of flagged moments | Only if `SAVE_FLAGGED_FRAMES=true` — **off by default**. One JPEG per anomaly event, every detected face blurred. |
| Pose landmarks, head angles, eye/mouth ratios | As part of a 114-float feature vector, one row per activity classification (1 Hz), averaged over the window. |
| Activity labels and anomaly events | Yes. This is the product. |
| Face embeddings, face recognition, identity matching | **No.** There is no face recognition anywhere in this system. Faces are used for head pose, gaze and blinking, and the landmarks themselves are never serialised. |
| Audio | **No.** There is no audio path at all. |
| Session metadata you supply | Yes, as you supply it — `{"exam_name": "...", "student_id": "..."}`. This is usually the only directly identifying data in the database, so choose what you put there. |

Uploaded videos are the exception worth stating plainly: if you upload a file to
analyse it, that file is stored in the `appdata` volume so the session detail page
can play it back. It is deleted with the session, and by the retention purge.

## The defaults

| Default | Setting |
|---|---|
| No stored frames | `SAVE_FLAGGED_FRAMES=false` |
| Faces blurred when frames are stored | `BLUR_FACES_IN_SNAPSHOTS=true` |
| 30-day retention, purged nightly | `RETENTION_DAYS=30` |
| No public sign-up | `ALLOW_PUBLIC_REGISTRATION=false` |
| No outbound data | No webhooks configured |
| No emotion or stress inference | Not implemented; see below |

If you change the first one, you have changed what this system *is*. Think about
it deliberately.

## Face blurring, and the case it refuses

When a snapshot is saved, every detected face box is blurred — not only the
subject's. The snapshot store checks that it has a box for **every** face
perception counted, and if it does not, it **skips saving the snapshot entirely**
rather than writing one with an unblurred bystander in it:

```python
# backend/pipeline/runner.py
can_blur = len(boxes) >= max(fused.gaze.face_count, fused.signals.face_count)
```

The guarantee is "no snapshot with an unblurred face", not "a snapshot for every
event". Setting `BLUR_FACES_IN_SNAPSHOTS=false` removes both the blurring and the
guard.

Snapshot delivery is authenticated: `GET /api/v1/events/{id}/snapshot` requires a
bearer token, and the path is resolved against the snapshot directory so a crafted
id cannot read files elsewhere.

## No emotion recognition — and why that is not a gap

VisionGuard does not infer emotion, stress, engagement, deception or personality.
This was a deliberate exclusion, for two independent reasons:

1. **It cannot work here.** Micro-expression analysis needs 60 FPS or more. This
   pipeline runs at 5. Running it anyway would produce confident-looking numbers
   with no basis.
2. **It is prohibited where this software is aimed.** The EU AI Act bans emotion
   inference in the workplace and in education — Article 5(1)(f) — and that
   prohibition has applied since February 2025. Workplace and exam monitoring are
   exactly the two settings this project targets.

Related exclusions, for the same reasons: no speech transcription (there is no
audio path), no "deception detection", and no standalone productivity score for
the workplace profile. The focus score that does exist is an explicit, auditable
ratio of labelled seconds — `100 × seconds(focused_work + reading + writing) /
seconds(all labels except absent)` — not a judgement about a person.

## Consent

The dashboard shows a consent banner when a session starts. That is a user
interface affordance, not compliance. Before deploying, settle at least:

- **Whose lawful basis is this?** Biometric and behavioural monitoring of
  employees or students rarely rests on consent, because consent given to an
  employer or an institution is not freely given in the GDPR sense. Most
  deployments need a different basis and a documented assessment.
- **A DPIA is likely mandatory.** Systematic monitoring of individuals is a
  textbook trigger under GDPR Article 35.
- **Tell people, specifically.** What is captured (no video stored, these signals
  derived), for how long, who can see it, and how to object or request deletion.
- **Check local biometric law.** Illinois' BIPA and comparable statutes impose
  written-consent and retention-schedule requirements, and private rights of
  action, regardless of what the GDPR says.
- **Exams and minors** attract additional protections almost everywhere.

Relevant frames for the European context: GDPR Article 9 (special-category data),
Article 35 (DPIA), and the EU AI Act — remote biometric and
education/employment-related systems are high-risk categories even where they are
not prohibited outright.

## Retention

The retention period is a runtime setting, not just an environment variable:

```bash
curl -H "Authorization: Bearer $TOKEN" http://localhost:8080/api/v1/config/retention
# {"retention_days": 30, "save_flagged_frames": false, "blur_faces": true}

curl -X PUT -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"retention_days": 7, "save_flagged_frames": false, "blur_faces": true}' \
  http://localhost:8080/api/v1/config/retention
```

`RETENTION_DAYS` seeds the value on a fresh install; after that the database
(`app_settings`) is authoritative, and `PUT /config/retention` changes it live.

The nightly Celery job at 03:15 UTC then deletes, for everything older than the
cutoff:

- sessions, and by cascade their activity logs, anomaly events and summaries;
- the snapshot directory of each deleted session;
- uploaded videos not referenced by a still-active session.

Active sessions are never purged mid-run. Run it on demand with:

```bash
docker compose -f docker-compose.prod.yml exec worker \
  celery -A backend.workers.celery_app call backend.workers.celery_app.purge_expired
```

!!! warning "Retention needs the worker and beat running"
    If you deploy without the `worker` and `beat` services, **nothing is ever
    purged** and your stated retention period is fiction. Check that both are up.

## Deleting a person's data

```bash
curl -X DELETE -H "Authorization: Bearer $TOKEN" \
  http://localhost:8080/api/v1/sessions/{session_id}
```

Admin only, returns 204. It deletes the session row — activity logs, anomaly
events and the summary cascade — and removes the session's snapshot directory
from disk.

To find every session belonging to a person, filter by whatever identifier you
chose to put in session metadata (`GET /sessions?q=stu_12345`) or by `user_id` if
sessions are created per account. There is no identity index beyond that,
deliberately: there is no face recognition, so the system cannot find "all
sessions containing this person" by itself.

Two caveats to be honest about:

- **Database backups are not covered.** A `DELETE` does not reach into
  yesterday's `pg_dump`. If you promise erasure, your backup rotation has to be
  short enough to honour it, or you need a documented process for backups.
- **Delivered webhooks are not covered.** Anything you forwarded to another system
  is that system's problem now.

## Hardening checklist

Before a deployment anyone outside your laptop can reach:

- [ ] TLS in front of port 8080 — mandatory for browser-camera sessions, which
      need a secure origin.
- [ ] `JWT_SECRET` is 32+ random characters and not shared with any other
      environment.
- [ ] `POSTGRES_PASSWORD` changed from the default.
- [ ] The first account registered immediately, before anyone else can reach the
      URL, since **the first registered user becomes an administrator**.
- [ ] `ALLOW_PUBLIC_REGISTRATION=false`.
- [ ] `ACCESS_TOKEN_EXPIRE_MINUTES` short; users are granted the least role that
      works (`viewer` reads everything, `monitor` runs sessions, `admin` changes
      configuration).
- [ ] `WEBHOOK_ALLOW_PRIVATE_TARGETS=false` unless the network is isolated.
- [ ] Postgres and Redis unpublished — the production compose file keeps them
      that way; check any override you added.
- [ ] `worker` and `beat` running, so retention actually happens.
- [ ] `SAVE_FLAGGED_FRAMES` considered rather than inherited.
- [ ] Backups of Postgres and the `appdata` volume, with a rotation period you can
      reconcile with your retention promise.
