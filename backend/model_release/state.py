"""Staging release state (VG-03): which release new sessions in one staging environment get.

One directory per staging environment, never shared with the default runtime:

    <state-dir>/.gitignore       "*", so the directory never enters git wherever it lives
    <state-dir>/releases/        this environment's ReleaseStore (immutable manifests, artifacts)
    <state-dir>/state.sqlite3    pointer, events, refusals, loads

``pointer`` is a single row: the active and previous release (ref plus manifest digest) and a
generation that grows by one with every applied transition. ``events`` is the append-only
log of applied transitions (bootstrap, activate, rollback). ``refusals`` records mutations
that were refused; a refusal never touches the pointer or the events. ``loads`` records what
each new staging session actually bound, and the first prediction it made with it.

Every mutation is one ``BEGIN IMMEDIATE`` transaction: the pointer moves only if the caller's
expected generation is still current (compare-and-set), and the pointer update commits
together with its event or not at all. An operation id names each mutation: repeating a
completed operation returns its event and changes nothing; reusing the id for a different
request is refused. Keep the directory on a local disk: SQLite locking is not reliable on
network shares.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast, get_args

from backend.model_release.spec import canonical_digest
from backend.model_release.store import ReleaseStore

SCHEMA_ID = "vg-staging-state/1"
STATE_FILE = "state.sqlite3"
Namespace = Literal["fixture-staging", "staging"]  # the values gate_v1 "authorizes"
NAMESPACES: tuple[str, ...] = get_args(Namespace)
Action = Literal["bootstrap", "activate", "rollback"]
LoadStatus = Literal["loaded", "failed"]


@dataclass(frozen=True)
class StateLimits:
    lock_timeout_s: float = 10.0  # how long a writer waits for another writer's transaction


_SCHEMA = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    operation_id TEXT NOT NULL UNIQUE,
    request_sha256 TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('bootstrap', 'activate', 'rollback')),
    generation_before INTEGER NOT NULL,
    generation_after INTEGER NOT NULL CHECK (generation_after = generation_before + 1),
    from_ref TEXT,
    from_manifest_sha256 TEXT,
    to_ref TEXT NOT NULL,
    to_manifest_sha256 TEXT NOT NULL,
    evidence TEXT NOT NULL,
    created_utc TEXT NOT NULL
)""",
    """CREATE TABLE pointer (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    generation INTEGER NOT NULL CHECK (generation >= 0),
    active_ref TEXT,
    active_manifest_sha256 TEXT,
    previous_ref TEXT,
    previous_manifest_sha256 TEXT,
    last_event_id INTEGER REFERENCES events (event_id)
)""",
    """CREATE TABLE refusals (
    refusal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    operation_id TEXT NOT NULL,
    action TEXT NOT NULL,
    target_ref TEXT,
    expected_generation INTEGER,
    generation_seen INTEGER NOT NULL,
    reason TEXT NOT NULL,
    created_utc TEXT NOT NULL
)""",
    """CREATE TABLE loads (
    load_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    generation INTEGER NOT NULL,
    ref TEXT,
    manifest_sha256 TEXT,
    artifact_sha256 TEXT,
    status TEXT NOT NULL CHECK (status IN ('loaded', 'failed')),
    detail TEXT,
    created_utc TEXT NOT NULL,
    observed TEXT,
    observed_utc TEXT
)""",
    "INSERT INTO pointer (singleton, generation) VALUES (1, 0)",
)


class StateError(RuntimeError):
    """The staging state directory is missing, unreadable or of another schema."""


class RefusedError(StateError):
    """A mutation was refused. The pointer and the event log are unchanged."""


class ReleaseNotReadyError(RuntimeError):
    """Staging release control is on, but no verified release can be bound to a new session.
    A new staging session fails with this error instead of falling back to another model."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class Pointer:
    generation: int
    active_ref: str | None
    active_manifest_sha256: str | None
    previous_ref: str | None
    previous_manifest_sha256: str | None
    last_event_id: int | None


@dataclass(frozen=True)
class Event:
    event_id: int
    operation_id: str
    request_sha256: str
    action: Action
    generation_before: int
    generation_after: int
    from_ref: str | None
    from_manifest_sha256: str | None
    to_ref: str
    to_manifest_sha256: str
    evidence: dict[str, Any]
    created_utc: str


@dataclass(frozen=True)
class Refusal:
    refusal_id: int
    operation_id: str
    action: Action
    target_ref: str | None
    expected_generation: int | None
    generation_seen: int
    reason: str
    created_utc: str


@dataclass(frozen=True)
class Load:
    load_id: int
    session_id: str | None
    generation: int
    ref: str | None
    manifest_sha256: str | None
    artifact_sha256: str | None
    status: LoadStatus
    detail: str | None
    created_utc: str
    observed: dict[str, Any] | None
    observed_utc: str | None


@dataclass(frozen=True)
class Request:
    """One requested mutation. Its digest (everything but the operation id) tells a repeat of
    a completed operation from a different request that reuses the id."""

    action: Action
    operation_id: str
    namespace: str
    target_ref: str | None
    expected_generation: int
    evidence_sha256: str | None

    @property
    def digest(self) -> str:
        fields = asdict(self)
        del fields["operation_id"]
        return canonical_digest(fields)


@dataclass(frozen=True)
class Planned:
    """What a checked mutation will write: the new active release and the new previous one."""

    to_ref: str
    to_manifest_sha256: str
    previous_ref: str | None
    previous_manifest_sha256: str | None
    evidence: dict[str, Any]


Check = Callable[[Pointer], Planned]


def _pointer(row: sqlite3.Row) -> Pointer:
    return Pointer(
        row["generation"],
        row["active_ref"],
        row["active_manifest_sha256"],
        row["previous_ref"],
        row["previous_manifest_sha256"],
        row["last_event_id"],
    )


def _event(row: sqlite3.Row) -> Event:
    return Event(
        row["event_id"],
        row["operation_id"],
        row["request_sha256"],
        cast(Action, row["action"]),
        row["generation_before"],
        row["generation_after"],
        row["from_ref"],
        row["from_manifest_sha256"],
        row["to_ref"],
        row["to_manifest_sha256"],
        json.loads(row["evidence"]),
        row["created_utc"],
    )


def _refusal(row: sqlite3.Row) -> Refusal:
    return Refusal(
        row["refusal_id"],
        row["operation_id"],
        cast(Action, row["action"]),
        row["target_ref"],
        row["expected_generation"],
        row["generation_seen"],
        row["reason"],
        row["created_utc"],
    )


def _load(row: sqlite3.Row) -> Load:
    return Load(
        row["load_id"],
        row["session_id"],
        row["generation"],
        row["ref"],
        row["manifest_sha256"],
        row["artifact_sha256"],
        cast(LoadStatus, row["status"]),
        row["detail"],
        row["created_utc"],
        json.loads(row["observed"]) if row["observed"] is not None else None,
        row["observed_utc"],
    )


def ignore_in_git(directory: Path) -> None:
    """Create a staging directory that ignores itself in git ("*" matches this file too).

    Call it before the first write into the directory: git sees an untracked file the moment it
    exists, and anything that records ``git status`` (gate evidence, reports) would say +dirty.
    """
    directory.mkdir(parents=True, exist_ok=True)
    ignore = directory / ".gitignore"
    if not ignore.exists():
        ignore.write_bytes(b"*\n")


class ReleaseState:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / STATE_FILE
        self.store = ReleaseStore(directory / "releases")

    # --- lifecycle -----------------------------------------------------------------------

    @classmethod
    def create(cls, directory: Path, namespace: str) -> ReleaseState:
        """A new, empty state (generation 0, nothing active). Refuses an existing one."""
        if namespace not in NAMESPACES:
            raise StateError(f"namespace must be one of {', '.join(NAMESPACES)}, not {namespace!r}")
        state = cls(directory)
        if state.path.exists():
            raise StateError(f"{directory.name} already holds a staging state")
        ignore_in_git(directory)
        with state._connection() as con:  # one transaction: no half-created state on a crash
            con.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA:
                con.execute(statement)
            con.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [("schema_id", SCHEMA_ID), ("namespace", namespace), ("created_utc", utc_now())],
            )
        return state

    @classmethod
    def open(cls, directory: Path) -> ReleaseState:
        state = cls(directory)
        if not state.path.is_file():
            raise StateError(f"no staging state in {directory.name} (run bootstrap first)")
        try:
            schema = state.meta().get("schema_id")
        except sqlite3.DatabaseError as exc:
            raise StateError(f"{directory.name}/{STATE_FILE} is not a readable staging state: {exc}") from exc
        if schema != SCHEMA_ID:
            raise StateError(f"{directory.name}/{STATE_FILE} has schema {schema!r}, expected {SCHEMA_ID}")
        return state

    @classmethod
    def open_or_create(cls, directory: Path, namespace: str) -> ReleaseState:
        if (directory / STATE_FILE).exists():
            return cls.open(directory)
        return cls.create(directory, namespace)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """A short-lived connection in autocommit mode: transactions are explicit."""
        with closing(
            sqlite3.connect(self.path, timeout=StateLimits().lock_timeout_s, isolation_level=None)
        ) as con:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys = ON")
            con.execute("PRAGMA synchronous = FULL")
            try:
                yield con
                if con.in_transaction:
                    con.execute("COMMIT")
            except BaseException:
                if con.in_transaction:
                    con.execute("ROLLBACK")
                raise

    # --- reads ---------------------------------------------------------------------------

    def meta(self) -> dict[str, str]:
        with self._connection() as con:
            return {row["key"]: row["value"] for row in con.execute("SELECT key, value FROM meta")}

    @property
    def namespace(self) -> str:
        return self.meta()["namespace"]

    def pointer(self) -> Pointer:
        with self._connection() as con:
            return _pointer(con.execute("SELECT * FROM pointer").fetchone())

    def events(self) -> list[Event]:
        with self._connection() as con:
            return [_event(r) for r in con.execute("SELECT * FROM events ORDER BY event_id")]

    def refusals(self) -> list[Refusal]:
        with self._connection() as con:
            return [_refusal(r) for r in con.execute("SELECT * FROM refusals ORDER BY refusal_id")]

    def loads(self) -> list[Load]:
        with self._connection() as con:
            return [_load(r) for r in con.execute("SELECT * FROM loads ORDER BY load_id")]

    def load(self, load_id: int) -> Load:
        with self._connection() as con:
            row = con.execute("SELECT * FROM loads WHERE load_id = ?", (load_id,)).fetchone()
        if row is None:
            raise StateError(f"no load {load_id}")
        return _load(row)

    # --- mutations -----------------------------------------------------------------------

    def transition(self, request: Request, check: Check) -> tuple[Event, bool]:
        """Apply one checked transition atomically. Returns the event and whether it is the
        earlier event of an identical, already completed operation (nothing changed then).
        ``check`` sees the pointer inside the write transaction and raises RefusedError to stop."""
        refused: RefusedError | None = None
        seen = -1
        with self._connection() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT * FROM events WHERE operation_id = ?", (request.operation_id,)
            ).fetchone()
            pointer = _pointer(con.execute("SELECT * FROM pointer").fetchone())
            seen = pointer.generation
            try:
                if row is not None:
                    earlier = _event(row)
                    if earlier.request_sha256 == request.digest:
                        return earlier, True
                    raise RefusedError(
                        f"operation id {request.operation_id!r} was already used by event"
                        f" {earlier.event_id} for a different request"
                    )
                if request.namespace != self._namespace(con):
                    raise RefusedError(f"this state is {self._namespace(con)!r}, not {request.namespace!r}")
                if request.action == "bootstrap" and pointer.generation != 0:
                    raise RefusedError(
                        f"bootstrap needs an empty state; generation is {pointer.generation}"
                        f" with {pointer.active_ref} active"
                    )
                if pointer.generation != request.expected_generation:
                    raise RefusedError(
                        f"stale generation: expected {request.expected_generation},"
                        f" current is {pointer.generation}"
                    )
                planned = check(pointer)
            except RefusedError as exc:
                refused = exc
                con.execute("ROLLBACK")
            else:
                return self._apply(con, request, pointer, planned), False
        self._record_refusal(request, seen, refused)
        raise refused

    @staticmethod
    def _namespace(con: sqlite3.Connection) -> str:
        return str(con.execute("SELECT value FROM meta WHERE key = 'namespace'").fetchone()["value"])

    @staticmethod
    def _apply(con: sqlite3.Connection, request: Request, pointer: Pointer, planned: Planned) -> Event:
        after = pointer.generation + 1
        cursor = con.execute(
            "INSERT INTO events (operation_id, request_sha256, action, generation_before,"
            " generation_after, from_ref, from_manifest_sha256, to_ref, to_manifest_sha256,"
            " evidence, created_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                request.operation_id,
                request.digest,
                request.action,
                pointer.generation,
                after,
                pointer.active_ref,
                pointer.active_manifest_sha256,
                planned.to_ref,
                planned.to_manifest_sha256,
                json.dumps(planned.evidence, sort_keys=True),
                utc_now(),
            ),
        )
        event_id = cursor.lastrowid
        moved = con.execute(
            "UPDATE pointer SET generation = ?, active_ref = ?, active_manifest_sha256 = ?,"
            " previous_ref = ?, previous_manifest_sha256 = ?, last_event_id = ?"
            " WHERE singleton = 1 AND generation = ?",
            (
                after,
                planned.to_ref,
                planned.to_manifest_sha256,
                planned.previous_ref,
                planned.previous_manifest_sha256,
                event_id,
                pointer.generation,
            ),
        ).rowcount
        if moved != 1:  # the write lock makes this unreachable; never commit a lost update
            raise StateError("the pointer changed inside the write transaction")
        con.execute("COMMIT")
        return _event(con.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone())

    def _record_refusal(self, request: Request, generation_seen: int, refused: RefusedError) -> None:
        with self._connection() as con:
            con.execute(
                "INSERT INTO refusals (operation_id, action, target_ref, expected_generation,"
                " generation_seen, reason, created_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    request.operation_id,
                    request.action,
                    request.target_ref,
                    request.expected_generation,
                    generation_seen,
                    str(refused),
                    utc_now(),
                ),
            )

    def record_load(
        self,
        pointer: Pointer,
        status: LoadStatus,
        *,
        artifact_sha256: str | None = None,
        detail: str | None = None,
    ) -> int:
        with self._connection() as con:
            cursor = con.execute(
                "INSERT INTO loads (generation, ref, manifest_sha256, artifact_sha256, status,"
                " detail, created_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    pointer.generation,
                    pointer.active_ref,
                    pointer.active_manifest_sha256,
                    artifact_sha256,
                    status,
                    detail,
                    utc_now(),
                ),
            )
            load_id = cursor.lastrowid
        if load_id is None:  # sqlite3 always sets it after an INSERT
            raise StateError("the load record has no id")
        return load_id

    def attach_session(self, load_id: int, session_id: str) -> None:
        with self._connection() as con:
            con.execute("UPDATE loads SET session_id = ? WHERE load_id = ?", (session_id, load_id))

    def record_observation(self, load_id: int, observed: dict[str, Any]) -> None:
        """The first prediction a session made with its bound release; later calls keep it."""
        with self._connection() as con:
            con.execute(
                "UPDATE loads SET observed = ?, observed_utc = ? WHERE load_id = ? AND observed IS NULL",
                (json.dumps(observed, sort_keys=True), utc_now(), load_id),
            )
