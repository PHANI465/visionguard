# Gesture runtime audit (VG-01)

Audited at `c5246305a2c075248fa2156bb787990b9585b6f3` (main, 2026-12-11). Read-only: VG-01 changes no runtime code.

## How a new session gets its gesture classifier

```
POST /sessions                     backend/api/routers/sessions.py:255  create_session
  -> PipelineManager.start          backend/pipeline/manager.py:73       (also scripts' file replay: backend/pipeline/worker.py:55)
       settings = self.settings.model_copy(...)                          manager.py:93
       perceptor = self.perceptor_factory(settings)                      manager.py:100   <- injectable factory
         -> DefaultPerceptor.__init__                                    backend/perception/perceptor.py:126
              self._hands = _Branch("hands", lambda: MediaPipeHandBackend(settings))   perceptor.py:136-140
              (nothing is loaded yet)
  -> SessionRunner.start()  ... first frame ...
       DefaultPerceptor.process -> _submit_hands -> _Branch.infer -> _Branch.get     perceptor.py:92-98, 193-197
         -> MediaPipeHandBackend.__init__                                backend/hands/backend.py:18
              HandLandmarker from models/hand_landmarker.task (CPU)      backend.py:19-27
              path = settings.models_dir / "hand_gestures.npz"           backend.py:29
              GestureModel.load(path) if settings.hand_gesture_model and path.is_file() else None   backend.py:30
       per hand: GestureModel.predict(points, width/height).gesture, or classify(fingers(world)) (rules)   backend.py:45-49
```

## Findings

| # | Finding | Consequence for a release workflow |
|---|---|---|
| F1 | **Lazy load on the first frame, not at perceptor construction.** `DefaultPerceptor.__init__` only stores a factory; the `.npz` is opened inside `MediaPipeHandBackend.__init__`, which `_Branch.get()` calls when the first frame reaches the hands branch. | Whatever file sits at `models/hand_gestures.npz` *when the first frame arrives* is what the session uses, not what was there when the session was created. A release must resolve the artifact before or at construction and hand the factory bytes or a pinned, verified path. |
| F2 | **Recovery reloads from disk mid-session.** After 10 consecutive branch failures (`RecoveryLimits`, perceptor.py:70) `_Branch.close()` drops the backend; the next frame calls the factory again, which re-reads `hand_gestures.npz`. | Replacing the file in place can change the model inside a running session. Release artifacts must be immutable (content-addressed) and the factory must bind to that identity, so a reload gets the same bytes. |
| F3 | **Silent fallback to rules.** A missing file or `HAND_GESTURE_MODEL=false` gives `self._gestures = None` and the joint-angle rules classify, with no log line, metric or session field saying which classifier ran. | Staging must surface the loaded version and fail loudly (readiness error) when the selected artifact is missing or corrupt, instead of attributing rule output to the selected model. |
| F4 | **The path is hardcoded.** There is no setting for the gesture artifact path or version, only the on/off flag `hand_gesture_model` (backend/config.py:63). `models/` is git-ignored and the file is writable by the local user (not read-only). | Release selection needs a new opt-in seam. The injectable `PipelineManager.perceptor_factory` (manager.py:58) and `DefaultPerceptor`'s existing keyword-only constructor parameters are the narrowest one; no `backend/core` change is needed for it. |
| F5 | **Loader format and validation.** `GestureModel.load` reads `layers`, `w{i}`, `b{i}`, `mean`, `std`, `classes`, `temperature` with `allow_pickle=False`, checks only that the last layer has one output per class. Thresholds come from the `LearnedGestureThresholds` defaults (0.6, 0.8 for `middle_finger`), not from the file. | A manifest has to bind the threshold config separately from the artifact bytes. Feature-width, `mean`/`std` shape and finite-value checks are not done by the loader; the release validator (VG-02) must add them. |
| F6 | **Sessions record no model identity.** The session row keeps `profile_snapshot` and `metadata_`, but nothing about the gesture classifier. | "Which version did a new session actually use" is unanswerable today. VG-03 needs an observed-version record (log and/or diagnostics) from the loaded backend itself. |
| F7 | **The browser demo has its own copy.** `frontend/public/models/hand_gestures.web.json` (from `scripts/export_gesture_web.py`) is bit-identical to the arrays in the local `hand_gestures.npz` (checked in VG-01). | Public evidence of the baseline weights exists in git. The demo stays outside the release workflow (project plan); a released server model does not change it. |
| F8 | **The activity GRU is a separate path** (`backend/activity/hybrid.py:build_classifier`), already gated on stored metrics. | Out of scope; untouched. |

## Training, CI and benchmark context

* `scripts/train_gestures.py` trains on HaGRIDv2 landmarks (CC BY-SA 4.0) with HaGRID's own train/val/test split, picks the epoch and temperature on val and scores test once. VG-01 found **2 subject ids (24 test hands) shared between train and test** in the local cache; the frozen held-out cohort excludes them.
* CI (`.github/workflows/ci.yml`): the `backend` job runs ruff, `ruff format --check`, `mypy backend scripts` and `pytest -m "not models and not camera"` with `--cov-fail-under=85` against Postgres and Redis service containers; `models` runs nightly or on dispatch; `frontend`, `docker`, `docs` (`mkdocs build --strict`) on every push. No gesture weights are downloaded in CI; `hand_gestures.npz` is not produced by `download_models.py`.
* `scripts/benchmark_pipeline.py` measures full-pipeline per-frame latency (p50/p95 of `latency_ms` per branch over a live/file source). It is not comparable with the gesture-only timing boundary in the eval spec and is kept separate.

## Release boundary decision

The release unit is the **server-side learned gesture artifact plus its threshold config**, bound at new-session/perceptor construction. Reasons: it is the only model in the hands path with a training script, a real labelled held-out source and a single critical label (`middle_finger` → `rude_gesture`); the joint-angle rules are a versioned reference arm (`rules:joint-angle` + source hash), not a release candidate; the browser demo and activity GRU stay out (project plan). This is the project plan's choice, recorded by the agent; the owner has not separately re-confirmed it in this phase.
