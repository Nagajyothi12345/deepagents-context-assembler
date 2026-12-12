"""Experimental, opt-in local context assembly contracts and storage."""

from deepagents.context_assembly.counting import RequestCounter, canonical_json
from deepagents.context_assembly.memory import MemoryFact, WorkingMemory
from deepagents.context_assembly.models import AssemblyPolicy, AssemblyReport, ContextBudgetError, ContextMaterial
from deepagents.context_assembly.planner import AssemblyResult, ContextAssembler, Selection
from deepagents.context_assembly.selection import Scorer, rank_materials
from deepagents.context_assembly.storage import ArtifactIntegrityError, ArtifactUnavailableError, ContextArtifactStore

__all__ = [
    "ArtifactIntegrityError",
    "ArtifactUnavailableError",
    "AssemblyPolicy",
    "AssemblyReport",
    "AssemblyResult",
    "ContextArtifactStore",
    "ContextAssembler",
    "ContextBudgetError",
    "ContextMaterial",
    "MemoryFact",
    "RequestCounter",
    "Scorer",
    "Selection",
    "WorkingMemory",
    "canonical_json",
    "rank_materials",
]
