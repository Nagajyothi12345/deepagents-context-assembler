"""Scoped, digest-verified originals and audit receipts in a local SQLite file."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from deepagents.context_assembly.models import AssemblyReport

MAX_RECOVERY_LINES = 100


class ArtifactUnavailableError(LookupError):
    """Artifact is absent, expired, or outside this store's scope."""


class ArtifactIntegrityError(ValueError):
    """Stored content no longer matches its digest."""


class ContextArtifactStore:
    """Persist originals before releasing excerpts.

    Args:
        path: Explicit local database path; do not use a shared untrusted directory.
        scope: Caller-selected tenant/session namespace.
        ttl_seconds: Lifetime of originals; repeated writes renew their lifetime.
        clock: Wall clock, injectable for deterministic expiry checks.
    """

    def __init__(self, path: str | Path, *, scope: str = "local", ttl_seconds: int = 86400, clock: Callable[[], float] = time.time) -> None:
        """Create a scoped store with private permissions for newly created files."""
        if not isinstance(scope, str) or not scope or type(ttl_seconds) is not int or ttl_seconds <= 0:
            msg = "A nonempty scope and positive integer artifact lifetime are required"
            raise ValueError(msg)
        self.path = Path(path).expanduser().resolve()
        self.scope, self.ttl_seconds, self.clock = scope, ttl_seconds, clock
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        with closing(self._connect()) as connection, connection:
            connection.executescript(
                "CREATE TABLE IF NOT EXISTS artifacts (scope TEXT, id TEXT, content TEXT, expires REAL, PRIMARY KEY(scope,id));"
                "CREATE TABLE IF NOT EXISTS reports (scope TEXT, id TEXT, body TEXT, PRIMARY KEY(scope,id));"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def put(self, content: str) -> str:
        """Commit an original and return its digest.

        Args:
            content: Complete original text.

        Returns:
            SHA-256 artifact identifier.
        """
        return self.put_many((content,))[0]

    def put_many(self, contents: Sequence[str]) -> list[str]:
        """Commit multiple originals in a single SQLite transaction.

        Args:
            contents: Complete original texts.

        Returns:
            SHA-256 artifact identifiers in input order.
        """
        if not contents:
            return []
        expires = self.clock() + self.ttl_seconds
        rows: list[tuple[str, str, str, float]] = []
        ids: list[str] = []
        for content in contents:
            artifact_id = hashlib.sha256(content.encode()).hexdigest()
            ids.append(artifact_id)
            rows.append((self.scope, artifact_id, content, expires))
        with closing(self._connect()) as connection, connection:
            connection.executemany("INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?)", rows)
        return ids

    def get(self, artifact_id: str) -> str:
        """Read an unexpired original and verify its digest.

        Args:
            artifact_id: Digest returned by `put`.

        Raises:
            ArtifactUnavailableError: Artifact cannot be read in this scope.
            ArtifactIntegrityError: Stored bytes fail digest verification.
        """
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT content, expires FROM artifacts WHERE scope=? AND id=?", (self.scope, artifact_id)).fetchone()
        if row is None or row[1] <= self.clock():
            msg = "Artifact is unavailable or expired in this scope"
            raise ArtifactUnavailableError(msg)
        content = str(row[0])
        if hashlib.sha256(content.encode()).hexdigest() != artifact_id:
            msg = "Artifact digest verification failed"
            raise ArtifactIntegrityError(msg)
        return content

    def slice(self, artifact_id: str, *, start_line: int = 1, lines: int = 20, max_bytes: int = 4096) -> str:
        """Recover a bounded line range, rejecting rather than silently clipping it.

        Args:
            artifact_id: Original artifact digest.
            start_line: One-based first line.
            lines: Requested line count.
            max_bytes: Maximum returned UTF-8 bytes.
        """
        if (
            any(type(value) is not int for value in (start_line, lines, max_bytes))
            or start_line < 1
            or not 1 <= lines <= MAX_RECOVERY_LINES
            or max_bytes < 1
        ):
            msg = "Use a positive start line, 1..100 lines, and positive max_bytes; all must be integers"
            raise ValueError(msg)
        result = "\n".join(self.get(artifact_id).splitlines()[start_line - 1 : start_line - 1 + lines])
        if len(result.encode()) > max_bytes:
            msg = "Recovery range exceeds its byte limit; request fewer lines"
            raise ValueError(msg)
        return result

    def save_report(self, report: AssemblyReport) -> None:
        """Commit a report without embedding original content.

        Args:
            report: Report whose scope must match this store.
        """
        if report.scope != self.scope:
            msg = "Report scope does not match this store"
            raise ValueError(msg)
        with closing(self._connect()) as connection, connection:
            connection.execute("INSERT INTO reports VALUES (?,?,?)", (self.scope, report.id, json.dumps(asdict(report), sort_keys=True)))

    def report(self, report_id: str) -> dict[str, object]:
        """Read a receipt in the current scope.

        Args:
            report_id: Assembly report identifier.
        """
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT body FROM reports WHERE scope=? AND id=?", (self.scope, report_id)).fetchone()
        if row is None:
            msg = "Report is unavailable in this scope"
            raise ArtifactUnavailableError(msg)
        return json.loads(row[0])

    def prune(self) -> int:
        """Delete expired originals in this scope; retain content-free audit receipts."""
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute("DELETE FROM artifacts WHERE scope=? AND expires<=?", (self.scope, self.clock()))
            return cursor.rowcount

    def reports(self, *, limit: int = 20) -> list[dict[str, object]]:
        """Read recent reports in this scope, including rejected attempts.

        Args:
            limit: Positive maximum number of receipts.
        """
        if limit < 1:
            msg = "Report limit must be positive"
            raise ValueError(msg)
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT body FROM reports WHERE scope=? ORDER BY rowid DESC LIMIT ?", (self.scope, limit)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def last_prefix_hash(self) -> str | None:
        """Return the prefix hash of the most recent admitted report in this scope."""
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT body FROM reports WHERE scope=? ORDER BY rowid DESC LIMIT 20", (self.scope,)).fetchall()
        for (body,) in rows:
            data = json.loads(body)
            if data.get("status") == "admitted" and isinstance(data.get("prefix_hash"), str) and data["prefix_hash"]:
                return data["prefix_hash"]
        return None
