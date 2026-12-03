import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from deepagents.context_assembly import ArtifactIntegrityError, ArtifactUnavailableError, ContextArtifactStore, ContextMaterial


def test_recovery_after_restart(tmp_path):
    path = tmp_path / "persistent.sqlite"
    artifact = ContextArtifactStore(path).put("original\nsecond line")
    assert ContextArtifactStore(path).get(artifact) == "original\nsecond line"


def test_expiry_enforced(tmp_path):
    now = [10.0]
    store = ContextArtifactStore(tmp_path / "expired.sqlite", ttl_seconds=5, clock=lambda: now[0])
    artifact = store.put("original")
    now[0] = 15.0
    with pytest.raises(ArtifactUnavailableError):
        store.get(artifact)


def test_cross_scope_read_denied(tmp_path):
    path = tmp_path / "scopes.sqlite"
    artifact = ContextArtifactStore(path, scope="alice").put("private original")
    with pytest.raises(ArtifactUnavailableError):
        ContextArtifactStore(path, scope="bob").get(artifact)


def test_corruption_detected(store):
    artifact = store.put("original")
    with sqlite3.connect(store.path) as connection:
        connection.execute("UPDATE artifacts SET content='corrupted' WHERE id=?", (artifact,))
    with pytest.raises(ArtifactIntegrityError):
        store.get(artifact)


def test_concurrent_writes_are_readable(store):
    values = [f"evidence {index}" for index in range(20)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        artifacts = list(executor.map(store.put, values))
    assert [store.get(artifact) for artifact in artifacts] == values


def test_recovery_range_is_bounded(store):
    artifact = store.put("one\ntwo\n" + "x" * 5000)
    assert store.slice(artifact, start_line=2, lines=1) == "two"
    with pytest.raises(ValueError, match="fewer lines"):
        store.slice(artifact)
    with pytest.raises(ValueError, match="positive start line"):
        store.slice(artifact, start_line=0)


def test_reports_omit_source_content(make_middleware, make_request, store):
    private_value = "a-private-unpublished-value"
    _, report = make_middleware(materials=[ContextMaterial("doc", private_value, "source-id")]).prepare(make_request())
    body = store.report(report.id)
    assert private_value not in json.dumps(body)
    assert body["id"] == report.id


def test_prune_keeps_other_scope(tmp_path):
    path = tmp_path / "prune.sqlite"
    a = ContextArtifactStore(path, scope="a", ttl_seconds=1, clock=lambda: 1)
    a.put("expired")
    b = ContextArtifactStore(path, scope="b", ttl_seconds=10, clock=lambda: 1)
    artifact = b.put("retained")
    later = ContextArtifactStore(path, scope="a", clock=lambda: 5)
    assert later.prune() == 1
    assert b.get(artifact) == "retained"
