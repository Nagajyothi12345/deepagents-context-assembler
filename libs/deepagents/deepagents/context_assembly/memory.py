"""Structured working memory for carrying verified facts across agent turns."""

from __future__ import annotations

from dataclasses import dataclass

from deepagents.context_assembly.models import ContextMaterial


@dataclass(frozen=True)
class MemoryFact:
    """One verified fact with provenance and optional exact protected strings.

    Args:
        id: Unique identifier within the working memory scratchpad.
        statement: Concise factual statement to inject as memory evidence.
        source: Provenance reference (document, tool run, or turn).
        protected: Exact substrings inside `statement` that must survive excerpting.
        priority: Caller importance weight in `[0.0, 1.0]`.
        required: Whether a representation of this fact must be retained.
    """

    id: str
    statement: str
    source: str
    protected: tuple[str, ...] = ()
    priority: float = 0.85
    required: bool = True

    def to_material(self) -> ContextMaterial:
        """Convert this fact into a validated `ContextMaterial` of kind `memory`."""
        return ContextMaterial(
            id=f"memory/{self.id}",
            content=self.statement,
            source=self.source,
            kind="memory",
            priority=self.priority,
            required=self.required,
            protected=self.protected,
        )


class WorkingMemory:
    """Lightweight structured scratchpad of verified facts that survives compaction.

    Unlike raw chat history or lossy LLM summaries, facts recorded here stay
    explicitly addressable, source-attributed, and convertible into
    `ContextMaterial` evidence on every turn.
    """

    def __init__(self) -> None:
        """Initialize an empty ordered fact store."""
        self._facts: dict[str, MemoryFact] = {}

    def add(
        self,
        statement: str,
        *,
        source: str,
        fact_id: str | None = None,
        protected: tuple[str, ...] = (),
        priority: float = 0.85,
        required: bool = True,
    ) -> MemoryFact:
        """Record or update a verified fact and validate it immediately."""
        identifier = fact_id or f"fact-{len(self._facts) + 1}"
        fact = MemoryFact(
            id=identifier,
            statement=statement,
            source=source,
            protected=tuple(protected),
            priority=priority,
            required=required,
        )
        # Validate eagerly against ContextMaterial constraints.
        fact.to_material()
        self._facts[identifier] = fact
        return fact

    def remove(self, fact_id: str) -> bool:
        """Delete a fact by ID; return `True` if it existed."""
        return self._facts.pop(fact_id, None) is not None

    def clear(self) -> None:
        """Remove all recorded facts."""
        self._facts.clear()

    def facts(self) -> tuple[MemoryFact, ...]:
        """Return all recorded facts in insertion order."""
        return tuple(self._facts.values())

    def to_materials(self) -> tuple[ContextMaterial, ...]:
        """Export recorded facts as `ContextMaterial` items for assembly."""
        return tuple(fact.to_material() for fact in self._facts.values())

    def __len__(self) -> int:
        """Return the number of recorded facts."""
        return len(self._facts)
