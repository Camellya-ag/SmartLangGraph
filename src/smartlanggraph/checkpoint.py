"""Checkpoint stores for explicitly identified graph runs."""

import json
import sqlite3
from copy import deepcopy
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Protocol


@dataclass(frozen=True)
class Checkpoint:
    state: dict[str, Any]
    next_node: str
    version: int


class CheckpointConflictError(RuntimeError):
    """A thread already exists or was modified by another execution."""


class Checkpointer(Protocol):
    def get(self, thread_id: str) -> Checkpoint | None: ...
    def put(self, thread_id: str, state: dict[str, Any], next_node: str,
            expected_version: int | None) -> Checkpoint: ...


def _validate_history_args(limit: int, before_version: int | None) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError("limit must be an integer between 1 and 1000")
    if before_version is not None and (isinstance(before_version, bool)
                                       or not isinstance(before_version, int) or before_version < 1):
        raise ValueError("before_version must be a positive integer")


def _validate_keep(keep: int) -> None:
    if isinstance(keep, bool) or not isinstance(keep, int) or not 1 <= keep <= 1_000_000:
        raise ValueError("keep must be an integer between 1 and 1000000")


class MemorySaver:
    """Thread-safe, process-local snapshots with optimistic version checks."""

    def __init__(self) -> None:
        self._data: dict[str, Checkpoint] = {}
        self._history: dict[str, list[Checkpoint]] = {}
        self._last_versions: dict[str, int] = {}
        self._lock = Lock()

    def get(self, thread_id: str) -> Checkpoint | None:
        with self._lock:
            return deepcopy(self._data.get(thread_id))

    def history(self, thread_id: str, *, limit: int = 20,
                before_version: int | None = None) -> list[Checkpoint]:
        _validate_history_args(limit, before_version)
        with self._lock:
            snapshots = self._history.get(thread_id, [])
            matches = (cp for cp in reversed(snapshots) if before_version is None or cp.version < before_version)
            result = []
            for checkpoint in matches:
                if len(result) >= limit:
                    break
                result.append(checkpoint)
            return deepcopy(result)

    def prune_history(self, thread_id: str, *, keep: int) -> int:
        """Remove older snapshots while keeping at least the latest version."""
        _validate_keep(keep)
        with self._lock:
            snapshots = self._history.get(thread_id)
            if snapshots is None or len(snapshots) <= keep:
                return 0
            removed = len(snapshots) - keep
            del snapshots[:removed]
            return removed

    def delete_thread(self, thread_id: str) -> bool:
        """Delete a thread's state and history while retaining its version counter."""
        with self._lock:
            existed = self._data.pop(thread_id, None) is not None
            self._history.pop(thread_id, None)
            return existed

    def put(self, thread_id: str, state: dict[str, Any], next_node: str,
            expected_version: int | None) -> Checkpoint:
        with self._lock:
            previous = self._data.get(thread_id)
            if (previous.version if previous else None) != expected_version:
                raise CheckpointConflictError(f"checkpoint conflict for {thread_id!r}")
            version = self._last_versions.get(thread_id, 0) + 1
            checkpoint = Checkpoint(deepcopy(state), next_node, version)
            self._data[thread_id] = checkpoint
            self._history.setdefault(thread_id, []).append(checkpoint)
            self._last_versions[thread_id] = version
            return deepcopy(checkpoint)


class SQLiteSaver:
    """Persistent JSON state snapshots; one database connection per operation."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path == ":memory:":
            raise ValueError("use MemorySaver for an in-memory database")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS checkpoints ("
                       "thread_id TEXT PRIMARY KEY, state TEXT NOT NULL, "
                       "next_node TEXT NOT NULL, version INTEGER NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS checkpoint_history ("
                       "thread_id TEXT NOT NULL, state TEXT NOT NULL, next_node TEXT NOT NULL, "
                       "version INTEGER NOT NULL, PRIMARY KEY (thread_id, version))")
            # Older databases only held their latest snapshot; preserve that available boundary.
            db.execute("INSERT OR IGNORE INTO checkpoint_history (thread_id, state, next_node, version) "
                       "SELECT thread_id, state, next_node, version FROM checkpoints")
            db.execute("CREATE TABLE IF NOT EXISTS checkpoint_versions ("
                       "thread_id TEXT PRIMARY KEY, last_version INTEGER NOT NULL)")
            db.execute("INSERT OR IGNORE INTO checkpoint_versions (thread_id, last_version) "
                       "SELECT thread_id, version FROM checkpoints")
            db.execute("UPDATE checkpoint_versions SET last_version = MAX(last_version, "
                       "COALESCE((SELECT version FROM checkpoints WHERE checkpoints.thread_id = "
                       "checkpoint_versions.thread_id), last_version))")

    def get(self, thread_id: str) -> Checkpoint | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state, next_node, version FROM checkpoints WHERE thread_id = ?",
                             (thread_id,)).fetchone()
        return None if row is None else Checkpoint(json.loads(row[0]), row[1], row[2])

    def history(self, thread_id: str, *, limit: int = 20,
                before_version: int | None = None) -> list[Checkpoint]:
        _validate_history_args(limit, before_version)
        with closing(sqlite3.connect(self.path)) as db:
            if before_version is None:
                rows = db.execute("SELECT state, next_node, version FROM checkpoint_history "
                                  "WHERE thread_id = ? ORDER BY version DESC LIMIT ?", (thread_id, limit)).fetchall()
            else:
                rows = db.execute("SELECT state, next_node, version FROM checkpoint_history "
                                  "WHERE thread_id = ? AND version < ? ORDER BY version DESC LIMIT ?",
                                  (thread_id, before_version, limit)).fetchall()
        return [Checkpoint(json.loads(state), node, version) for state, node, version in rows]

    def prune_history(self, thread_id: str, *, keep: int) -> int:
        """Atomically prune old history for one thread without deleting its current state."""
        _validate_keep(keep)
        with closing(sqlite3.connect(self.path)) as db, db:
            result = db.execute(
                "DELETE FROM checkpoint_history WHERE thread_id = ? "
                "AND version NOT IN (SELECT version FROM checkpoint_history WHERE thread_id = ? "
                "ORDER BY version DESC LIMIT ?) "
                "AND version != COALESCE((SELECT version FROM checkpoints WHERE thread_id = ?), -1)",
                (thread_id, thread_id, keep, thread_id))
            return result.rowcount

    def delete_thread(self, thread_id: str) -> bool:
        """Atomically delete current state and history, retaining a version tombstone."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT version FROM checkpoints WHERE thread_id = ?", (thread_id,)).fetchone()
            if row is not None:
                db.execute("INSERT OR IGNORE INTO checkpoint_versions VALUES (?, ?)", (thread_id, row[0]))
                db.execute("UPDATE checkpoint_versions SET last_version = MAX(last_version, ?) WHERE thread_id = ?",
                           (row[0], thread_id))
            db.execute("DELETE FROM checkpoint_history WHERE thread_id = ?", (thread_id,))
            db.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            return row is not None

    def put(self, thread_id: str, state: dict[str, Any], next_node: str,
            expected_version: int | None) -> Checkpoint:
        # Round-trip validation rejects unsupported values and normalizes a detached snapshot.
        encoded = json.dumps(state, ensure_ascii=False, allow_nan=False)
        decoded = json.loads(encoded)
        if decoded != state:
            raise ValueError("SQLiteSaver requires state that round-trips as JSON")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if expected_version is None:
                previous = db.execute("SELECT last_version FROM checkpoint_versions WHERE thread_id = ?",
                                      (thread_id,)).fetchone()
                version = (previous[0] if previous else 0) + 1
                try:
                    db.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?)",
                               (thread_id, encoded, next_node, version))
                except sqlite3.IntegrityError as exc:
                    raise CheckpointConflictError(f"checkpoint conflict for {thread_id!r}") from exc
            else:
                version = expected_version + 1
                previous = db.execute("SELECT last_version FROM checkpoint_versions WHERE thread_id = ?",
                                      (thread_id,)).fetchone()
                if previous is not None and previous[0] != expected_version:
                    raise CheckpointConflictError(f"checkpoint conflict for {thread_id!r}")
                result = db.execute("UPDATE checkpoints SET state = ?, next_node = ?, version = ? "
                                    "WHERE thread_id = ? AND version = ?",
                                    (encoded, next_node, version, thread_id, expected_version))
                if result.rowcount != 1:
                    raise CheckpointConflictError(f"checkpoint conflict for {thread_id!r}")
            db.execute("INSERT INTO checkpoint_versions (thread_id, last_version) VALUES (?, ?) "
                       "ON CONFLICT(thread_id) DO UPDATE SET last_version = excluded.last_version",
                       (thread_id, version))
            db.execute("INSERT INTO checkpoint_history (thread_id, state, next_node, version) VALUES (?, ?, ?, ?)",
                       (thread_id, encoded, next_node, version))
        return Checkpoint(decoded, next_node, version)
