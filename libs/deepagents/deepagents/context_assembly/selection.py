"""Deterministic allocation, BM25-lite ranking, and order-preserving extractive compression."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

from deepagents.context_assembly.models import KINDS, AssemblyPolicy, ContextMaterial, Kind, Task

Scorer = Callable[[ContextMaterial, str], float]

_WEIGHTS: dict[Task, tuple[int, int, int, int]] = {
    "research": (60, 15, 10, 15),
    "conversation": (10, 30, 45, 15),
    "debugging": (20, 10, 20, 50),
    "balanced": (35, 20, 25, 20),
}
_TERM_RE = re.compile(r"\w{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def term_list(text: str) -> list[str]:
    """Extract ordered normalized lexical terms for frequency-aware scoring."""
    return _TERM_RE.findall(text.casefold())


def terms(text: str) -> set[str]:
    """Extract normalized lexical terms for deterministic relevance scoring."""
    return set(term_list(text))


def task_for(query: str, policy: AssemblyPolicy) -> Task:
    """Select the configured profile or infer one from explicit question terms."""
    if policy.task != "auto":
        return policy.task
    words = terms(query)
    if words & {"debug", "error", "traceback", "exception", "failing"}:
        return "debugging"
    if words & {"paper", "papers", "compare", "research", "sources", "document"}:
        return "research"
    if words & {"remember", "earlier", "previous", "preference", "conversation"}:
        return "conversation"
    return "balanced"


def quotas_for(task: Task, available: int) -> dict[Kind, int]:
    """Allocate first-pass quotas; unspent capacity may later be borrowed."""
    return {kind: available * weight // 100 for kind, weight in zip(KINDS, _WEIGHTS[task], strict=True)}


def rank(material: ContextMaterial, query: str) -> float:
    """Combine caller priority and query-term overlap without a model call."""
    query_terms = terms(query)
    overlap = len(query_terms & terms(material.content)) / max(len(query_terms), 1)
    return material.priority + overlap


def rank_materials(materials: Sequence[ContextMaterial], query: str, *, scorer: Scorer | None = None) -> dict[str, float]:
    """Score all candidates using a custom scorer or deterministic BM25-lite.

    BM25-lite weights rare query terms higher across the candidate corpus while
    preserving caller `priority` as the base weight. Normalized lexical scores
    remain in `[0.0, 1.0]` so caller priority stays comparable across corpora.
    """
    if not materials:
        return {}
    if scorer is not None:
        return {item.id: float(scorer(item, query)) for item in materials}
    query_terms = terms(query)
    if not query_terms:
        return {item.id: item.priority for item in materials}

    doc_tokens = [term_list(item.content) for item in materials]
    doc_freqs: Counter[str] = Counter()
    for tokens in doc_tokens:
        for token in set(tokens) & query_terms:
            doc_freqs[token] += 1

    total_docs = len(materials)
    avg_len = sum(len(tokens) for tokens in doc_tokens) / max(total_docs, 1) or 1.0
    k1, b = 1.2, 0.75

    raw_scores: list[float] = []
    for tokens in doc_tokens:
        if not tokens:
            raw_scores.append(0.0)
            continue
        tf = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0
        for token in query_terms:
            freq = tf.get(token, 0)
            if freq == 0:
                continue
            df = doc_freqs[token]
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / avg_len))
            score += idf * (freq * (k1 + 1.0)) / denom
        raw_scores.append(score)

    max_raw = max(raw_scores, default=0.0)
    return {item.id: item.priority + (raw / max_raw if max_raw > 0 else 0.0) for item, raw in zip(materials, raw_scores, strict=True)}


def _render_spans(pieces: list[str], indices: set[int], extra_protected: list[str]) -> str:
    """Render selected pieces in original document order with ellipsis markers between gaps."""
    ordered = sorted(indices)
    parts: list[str] = []
    previous: int | None = None
    for index in ordered:
        if previous is not None and index > previous + 1:
            parts.append("[...]")
        parts.append(pieces[index])
        previous = index
    for value in extra_protected:
        if not any(value in part for part in parts):
            parts.append(value)
    return "\n".join(parts)


def _seed_protected(
    pieces: list[str],
    protected: tuple[str, ...],
    count: Callable[[str], int],
    target: int,
) -> tuple[set[int], list[str]]:
    """Map protected strings to containing sentences when they fit `target`, else keep exact strings."""
    protected_indices: set[int] = set()
    extra_protected: list[str] = []
    for value in protected:
        matched = [idx for idx, piece in enumerate(pieces) if value in piece]
        if matched:
            protected_indices.add(matched[0])
        else:
            extra_protected.append(value)
    if not protected_indices:
        return set(), extra_protected
    candidate = _render_spans(pieces, protected_indices, extra_protected)
    if count(candidate) <= target:
        return protected_indices, extra_protected
    return set(), list(protected)


def _expand_neighbors(center: int, neighbor_window: int, try_add: Callable[[int], bool]) -> None:
    """Attempt to include adjacent sentences within `±neighbor_window` of `center`."""
    for offset in range(1, neighbor_window + 1):
        try_add(center - offset)
        try_add(center + offset)


def excerpt(
    material: ContextMaterial,
    query: str,
    count: Callable[[str], int],
    target: int,
    *,
    neighbor_window: int = 1,
) -> str:
    """Select original sentences in document order while retaining every protected string.

    When `target == 0` and `material.protected` is nonempty, returns the minimal
    protected strings so tight mandatory seeding never fails unnecessarily.
    Otherwise, retains sentences containing protected strings plus top
    query-matching sentences and their `±neighbor_window` neighbors in original
    document order (separated by `[...]` across non-contiguous gaps).

    Args:
        material: Original evidence and its preservation contract.
        query: Current task text.
        count: Caller-supplied local text counter.
        target: Text-only target; final request accounting still happens separately.
        neighbor_window: Adjacent sentences around selected spans to include when space allows.
    """
    if target == 0 and material.protected:
        return "\n".join(material.protected)

    pieces = [piece.strip() for piece in _SENTENCE_SPLIT_RE.split(material.content) if piece.strip()]
    if not pieces:
        return "\n".join(material.protected)

    selected, extra_protected = _seed_protected(pieces, material.protected, count, target)
    query_terms = terms(query)
    scored = sorted(enumerate(pieces), key=lambda pair: (-len(terms(pair[1]) & query_terms), pair[0]))

    def _try_add(index: int) -> bool:
        if index < 0 or index >= len(pieces) or index in selected:
            return False
        proposed = _render_spans(pieces, selected | {index}, extra_protected)
        if count(proposed) <= target:
            selected.add(index)
            return True
        return False

    if neighbor_window > 0:
        for base in sorted(selected):
            _expand_neighbors(base, neighbor_window, _try_add)

    for idx, _ in scored:
        if _try_add(idx) and neighbor_window > 0:
            _expand_neighbors(idx, neighbor_window, _try_add)

    return _render_spans(pieces, selected, extra_protected)
