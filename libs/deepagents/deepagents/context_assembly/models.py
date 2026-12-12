"""Contracts for local, deterministic context assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

Kind = Literal["document", "memory", "history", "tool"]
Task = Literal["research", "conversation", "debugging", "balanced"]
KINDS: tuple[Kind, ...] = ("document", "memory", "history", "tool")


class ContextBudgetError(ValueError):
    """Mandatory context or a final request cannot fit its declared budget."""


@dataclass(frozen=True)
class ContextMaterial:
    """Evidence supplied by the caller, never discovered implicitly.

    Args:
        id: Unique request-local identifier.
        content: Original evidence text.
        source: Human-readable provenance reference.
        kind: Allocation category for this material.
        priority: Caller priority, between zero and one.
        required: Require a representation of this material.
        protected: Exact strings that every retained excerpt must contain.
        verbatim: Require complete original content whenever retained.
    """

    id: str
    content: str
    source: str
    kind: Kind = "document"
    priority: float = 0.5
    required: bool = False
    protected: tuple[str, ...] = ()
    verbatim: bool = False

    def __post_init__(self) -> None:
        """Validate identity, priority, and exact preservation requirements."""
        object.__setattr__(self, "protected", tuple(self.protected))
        if not self.id or not self.source or self.kind not in KINDS:
            msg = "Material needs an ID, a source, and a supported kind"
            raise ValueError(msg)
        if not 0 <= self.priority <= 1:
            msg = "Material priority must be between zero and one"
            raise ValueError(msg)
        if any(not value or value not in self.content for value in self.protected):
            msg = "Every nonempty protected string must occur in the original"
            raise ValueError(msg)


@dataclass(frozen=True)
class AssemblyPolicy:
    """Input admission limits and allocation policy.

    Args:
        context_window: Total configured model capacity.
        output_reserve: Capacity reserved for generation.
        safety_margin: Extra capacity withheld from input admission.
        task: Fixed task profile, or automatic deterministic inference.
        category_caps: Optional hard charges per category.
        required_sources: Sources that must have at least one retained item.
        max_materials: Bound on evidence plus historical groups and tool schemas.
        excerpt_targets: Descending local text budgets tried when shortening non-verbatim evidence.
        neighbor_window: Number of adjacent sentences kept around matched/protected spans when budget allows.
        tool_output_offload_threshold: Optional size threshold above which outgoing ToolMessages are offloaded.
        cache_friendly: Keep tool schemas in deterministic sorted order for KV-cache prefix stability.
    """

    context_window: int
    output_reserve: int = 1024
    safety_margin: int = 256
    task: Task | Literal["auto"] = "auto"
    category_caps: Mapping[Kind, int] = field(default_factory=dict)
    required_sources: tuple[str, ...] = ()
    max_materials: int = 256
    excerpt_targets: tuple[int, ...] = (512, 256, 128, 0)
    neighbor_window: int = 1
    tool_output_offload_threshold: int | None = None
    cache_friendly: bool = True

    def __post_init__(self) -> None:
        """Reject invalid budgets and copy category caps into immutable storage."""
        values = (self.context_window, self.output_reserve, self.safety_margin, self.max_materials)
        if any(type(value) is not int for value in values) or min(values) < 0 or self.max_materials == 0:
            msg = "Budget values must be nonnegative integers and max_materials must be positive"
            raise ValueError(msg)
        if self.output_reserve == 0 or self.input_limit <= 0:
            msg = "Reserve positive output capacity and leave positive input capacity"
            raise ValueError(msg)
        if self.task not in ("auto", "research", "conversation", "debugging", "balanced"):
            msg = "Unknown task profile"
            raise ValueError(msg)
        if any(kind not in KINDS or type(cap) is not int or cap < 0 for kind, cap in self.category_caps.items()):
            msg = "Category caps must use supported kinds and nonnegative integers"
            raise ValueError(msg)
        targets = tuple(self.excerpt_targets)
        if not targets or any(type(target) is not int or target < 0 for target in targets):
            msg = "excerpt_targets must be a nonempty sequence of nonnegative integers"
            raise ValueError(msg)
        if type(self.neighbor_window) is not int or self.neighbor_window < 0:
            msg = "neighbor_window must be a nonnegative integer"
            raise ValueError(msg)
        if self.tool_output_offload_threshold is not None and (
            type(self.tool_output_offload_threshold) is not int or self.tool_output_offload_threshold <= 0
        ):
            msg = "tool_output_offload_threshold must be a positive integer or None"
            raise ValueError(msg)
        object.__setattr__(self, "category_caps", MappingProxyType(dict(self.category_caps)))
        object.__setattr__(self, "required_sources", tuple(self.required_sources))
        object.__setattr__(self, "excerpt_targets", targets)

    @property
    def input_limit(self) -> int:
        """Capacity available to the complete model input."""
        return self.context_window - self.output_reserve - self.safety_margin


@dataclass(frozen=True)
class Decision:
    """A content-free selection receipt for one candidate."""

    id: str
    source: str
    kind: Kind
    action: str
    reason: str
    artifact_id: str
    original_tokens: int
    selected_tokens: int


@dataclass(frozen=True)
class AssemblyReport:
    """Durable result of one assembly attempt."""

    id: str
    scope: str
    task: Task
    counter: str
    counting_mode: str
    input_limit: int
    original_tokens: int
    final_tokens: int
    output_reserve: int
    safety_margin: int
    quotas: dict[Kind, int]
    category_tokens: dict[Kind, int]
    decisions: tuple[Decision, ...]
    status: str = "admitted"
    prefix_hash: str = ""
    cache_prefix_stable: bool | None = None
    offloaded_tool_outputs: int = 0
