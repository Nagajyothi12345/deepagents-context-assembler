"""Deterministic allocation, ranking, and extractive evidence compression."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from deepagents.context_assembly.models import KINDS, AssemblyPolicy, ContextMaterial, Kind, Task

if TYPE_CHECKING:
    from collections.abc import Callable

_WEIGHTS: dict[Task, tuple[int, int, int, int]] = {
    "research": (60, 15, 10, 15),
    "conversation": (10, 30, 45, 15),
    "debugging": (20, 10, 20, 50),
    "balanced": (35, 20, 25, 20),
}


def terms(text: str) -> set[str]:
    """Extract normalized lexical terms for deterministic relevance scoring."""
    return set(re.findall(r"\w{3,}", text.casefold()))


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


def excerpt(material: ContextMaterial, query: str, count: Callable[[str], int], target: int) -> str:
    """Select original sentences while retaining every protected exact string.

    Args:
        material: Original evidence and its preservation contract.
        query: Current task text.
        count: Caller-supplied local text counter.
        target: Text-only target; final request accounting still happens separately.
    """
    pieces = [piece.strip() for piece in re.split(r"(?<=[.!?])\s+|\n+", material.content) if piece.strip()]
    chosen = list(material.protected)
    query_terms = terms(query)
    ordered = sorted(enumerate(pieces), key=lambda pair: (-len(terms(pair[1]) & query_terms), pair[0]))
    for _, sentence in ordered:
        if sentence in chosen or any(sentence in value for value in chosen):
            continue
        proposed = "\n".join([*chosen, sentence])
        if count(proposed) <= target:
            chosen.append(sentence)
    return "\n".join(chosen)
