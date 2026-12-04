# Contract change requests

Agents: append entries below (newest last). The lead reviews them at each merge.

Template:
## YYYY-MM-DD · stream X · short title
- **What:** file/type/field
- **Why:**
- **Proposed change:**
- **Workaround in place:**

## 2026-12-03 · Stream A · Type the vector argument of make_fused

- **What** — `backend/core/testing.py:49` uses bare `np.ndarray`.
- **Why** — With the resolved ML extra, repository-wide strict mypy reports a missing generic type argument.
- **Proposed change** — Annotate the parameter as `vector: np.ndarray[Any, Any] | None = None`. The helper already imports `Any` and converts the input to float32.
- **Workaround in place** — Stream A checks its packages, scripts, and tests directly with strict mypy. All runtime tests can use the existing helper.
