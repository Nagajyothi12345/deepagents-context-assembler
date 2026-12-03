"""Experimental, opt-in local context assembly contracts and storage."""

from deepagents.context_assembly.counting import RequestCounter
from deepagents.context_assembly.models import AssemblyPolicy, AssemblyReport, ContextBudgetError, ContextMaterial
from deepagents.context_assembly.planner import AssemblyResult, ContextAssembler, Selection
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
    "RequestCounter",
    "Selection",
]
