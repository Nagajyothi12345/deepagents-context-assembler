"""Budget-constrained evidence selection with durable decisions."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from uuid import uuid4

from deepagents.context_assembly.models import KINDS, AssemblyPolicy, AssemblyReport, ContextBudgetError, ContextMaterial, Decision, Kind, Task
from deepagents.context_assembly.selection import Scorer, excerpt, quotas_for, rank_materials, task_for

if TYPE_CHECKING:
    from deepagents.context_assembly.storage import ContextArtifactStore


@dataclass(frozen=True)
class Selection:
    """One selected representation and the reference to its original."""

    material: ContextMaterial
    text: str
    artifact_id: str

    @property
    def action(self) -> str:
        """Whether the representation retains the complete source text."""
        return "included" if self.text == self.material.content else "excerpted"


@dataclass(frozen=True)
class AssemblyResult:
    """Selected representations plus the durable report."""

    selections: tuple[Selection, ...]
    report: AssemblyReport


Measure = Callable[[Sequence[Selection]], int]
Charge = Callable[[Selection], int]
PrefixHash = Callable[[Sequence[Selection]], str]


class ContextAssembler:
    """Plan evidence against a measurement of the complete rendered request.

    Args:
        policy: Window reservation and allocation policy.
        store: Explicitly scoped artifact and receipt database.
        count_text: Counter used for local category charges and excerpts.
        counter_name: Human-readable accounting implementation.
        counting_mode: Whether accounting is estimated or provider-supplied.
        scorer: Optional custom relevance scorer overriding deterministic BM25-lite.
    """

    def __init__(
        self,
        policy: AssemblyPolicy,
        store: ContextArtifactStore,
        *,
        count_text: Callable[[str], int],
        counter_name: str,
        counting_mode: str = "estimate",
        scorer: Scorer | None = None,
    ) -> None:
        """Configure a stateless planner around an explicitly scoped store."""
        self.policy, self.store = policy, store
        self.count_text, self.counter_name, self.counting_mode = count_text, counter_name, counting_mode
        self.scorer = scorer

    def assemble(
        self,
        query: str,
        materials: Sequence[ContextMaterial],
        *,
        measure: Callable[[Sequence[Selection]], int],
        charge: Callable[[Selection], int] | None = None,
        prefix_hash_fn: PrefixHash | None = None,
        offloaded_tool_outputs: int = 0,
    ) -> AssemblyResult:
        """Persist sources, allocate, select, and admit one outgoing request.

        Args:
            query: Current user question.
            materials: Candidate evidence, history groups, and tool schemas.
            measure: Measures the fully rendered request for a proposed selection.
            charge: Measures one candidate's category charge including its envelope.
            prefix_hash_fn: Optional callback returning a digest of the cache-stable prefix.
            offloaded_tool_outputs: Count of oversized tool messages offloaded prior to assembly.

        Raises:
            ContextBudgetError: Mandatory content or a required source cannot fit.
        """
        if len(materials) > self.policy.max_materials or len({item.id for item in materials}) != len(materials):
            msg = "Too many materials or duplicate material IDs"
            raise ValueError(msg)
        artifact_ids = self.store.put_many([item.content for item in materials])
        candidates = [Selection(item, item.content, artifact_id) for item, artifact_id in zip(materials, artifact_ids, strict=True)]
        task = task_for(query, self.policy)
        before, fixed = measure(candidates), measure(())
        cost = charge or (lambda selected: self.count_text(selected.text))
        scores = rank_materials(materials, query, scorer=self.scorer)
        quotas: dict[Kind, int] | None = None
        selected: list[Selection] = []
        reasons: dict[str, str] = {}
        try:
            required = self._required(candidates, scores)
            self._seed_required(candidates, required, selected, measure, cost, query)
            remaining = max(self.policy.input_limit - measure(selected), 0)
            mandatory_costs = self._category_costs(selected, cost)
            quotas = {kind: value + mandatory_costs[kind] for kind, value in quotas_for(task, remaining).items()}
            ordered = sorted(candidates, key=lambda item: (-scores[item.material.id], item.material.id))
            self._pack(ordered, selected, reasons, measure, cost, query, quotas=quotas)
            self._pack(ordered, selected, reasons, measure, cost, query)
            self._check_final(selected, measure)
        except ContextBudgetError as error:
            if quotas is None:
                quotas = quotas_for(task, max(self.policy.input_limit - fixed, 0))
            reasons.update({item.material.id: str(error) for item in candidates})
            report = self._report(
                candidates,
                selected,
                reasons,
                task,
                before,
                measure(selected),
                quotas,
                cost,
                status="rejected",
                offloaded_tool_outputs=offloaded_tool_outputs,
            )
            self.store.save_report(report)
            raise
        prefix_hash = prefix_hash_fn(selected) if prefix_hash_fn else ""
        prior_hash = self.store.last_prefix_hash() if prefix_hash else None
        cache_prefix_stable = (prefix_hash == prior_hash) if (prefix_hash and prior_hash is not None) else None
        report = self._report(
            candidates,
            selected,
            reasons,
            task,
            before,
            measure(selected),
            quotas,
            cost,
            prefix_hash=prefix_hash,
            cache_prefix_stable=cache_prefix_stable,
            offloaded_tool_outputs=offloaded_tool_outputs,
        )
        self.store.save_report(report)
        return AssemblyResult(tuple(selected), report)

    def _required(self, candidates: list[Selection], scores: dict[str, float]) -> set[str]:
        required = {item.material.id for item in candidates if item.material.required}
        for source in self.policy.required_sources:
            matches = [item for item in candidates if item.material.source == source]
            if not matches:
                msg = f"Required source is absent: {source}"
                raise ContextBudgetError(msg)
            required.add(max(matches, key=lambda item: (scores[item.material.id], item.material.id)).material.id)
        return required

    def _small(self, candidate: Selection, query: str, target: int) -> Selection:
        if candidate.material.verbatim:
            return candidate
        text = excerpt(
            candidate.material,
            query,
            self.count_text,
            target,
            neighbor_window=self.policy.neighbor_window,
        )
        return replace(candidate, text=text) if text else candidate

    def _variants(self, candidate: Selection, query: str) -> Iterator[Selection]:
        """Yield candidate representations lazily, avoiding redundant work on verbatim items."""
        yield candidate
        if candidate.material.verbatim:
            return
        seen_texts = {candidate.text}
        for target in self.policy.excerpt_targets:
            variant = self._small(candidate, query, target)
            if variant.text not in seen_texts:
                seen_texts.add(variant.text)
                yield variant

    def _seed_required(
        self,
        candidates: list[Selection],
        required: set[str],
        selected: list[Selection],
        measure: Measure,
        cost: Charge,
        query: str,
    ) -> None:
        if measure(()) > self.policy.input_limit:
            msg = "Fixed system instructions and request settings exceed the input budget"
            raise ContextBudgetError(msg)
        default_seed_target = next((target for target in reversed(self.policy.excerpt_targets) if target > 0), 128)
        for item in candidates:
            if item.material.id in required:
                # Seed exact protected facts before spending space on optional context.
                target = 0 if item.material.protected else default_seed_target
                small = self._small(item, query, target)
                selected.append(small)
        if not self._fits(selected, measure, cost):
            msg = "Mandatory context or protected facts exceed the input or category budget"
            raise ContextBudgetError(msg)

    def _fits(self, selected: Sequence[Selection], measure: Measure, cost: Charge) -> bool:
        if measure(selected) > self.policy.input_limit:
            return False
        used = self._category_costs(selected, cost)
        return all(used[kind] <= cap for kind, cap in self.policy.category_caps.items())

    @staticmethod
    def _category_costs(selected: Sequence[Selection], cost: Charge) -> dict[Kind, int]:
        return {kind: sum(cost(item) for item in selected if item.material.kind == kind) for kind in KINDS}

    def _pack(
        self,
        candidates: list[Selection],
        selected: list[Selection],
        reasons: dict[str, str],
        measure: Measure,
        cost: Charge,
        query: str,
        *,
        quotas: dict[Kind, int] | None = None,
    ) -> None:
        for item in candidates:
            current = next((entry for entry in selected if entry.material.id == item.material.id), None)
            if current is not None and current.action == "included":
                continue
            if current is None and self._duplicate(item, selected):
                reasons[item.material.id] = "exact same-source duplicate"
                continue
            remainder = [entry for entry in selected if entry.material.id != item.material.id]
            for variant in self._variants(item, query):
                proposal = [*remainder, variant]
                if self._fits(proposal, measure, cost) and self._quota_fits(proposal, cost, quotas):
                    selected[:] = proposal
                    reasons[item.material.id] = "ranked within allocation" if quotas else "unused capacity redistributed"
                    break
            else:
                reasons.setdefault(item.material.id, "input/category budget or allocation limit")

    @staticmethod
    def _quota_fits(proposal: Sequence[Selection], cost: Charge, quotas: dict[Kind, int] | None) -> bool:
        return quotas is None or all(value <= quotas[kind] for kind, value in ContextAssembler._category_costs(proposal, cost).items())

    @staticmethod
    def _duplicate(item: Selection, selected: list[Selection]) -> bool:
        return any(
            entry.material.kind == item.material.kind
            and entry.material.source == item.material.source
            and entry.material.content == item.material.content
            for entry in selected
        )

    def _check_final(self, selected: Sequence[Selection], measure: Measure) -> None:
        if measure(selected) > self.policy.input_limit:
            msg = "Final request exceeds its input budget"
            raise ContextBudgetError(msg)

    def _report(
        self,
        candidates: list[Selection],
        selected: list[Selection],
        reasons: dict[str, str],
        task: Task,
        before: int,
        after: int,
        quotas: dict[Kind, int],
        cost: Charge,
        *,
        status: str = "admitted",
        prefix_hash: str = "",
        cache_prefix_stable: bool | None = None,
        offloaded_tool_outputs: int = 0,
    ) -> AssemblyReport:
        retained = {item.material.id: item for item in selected}
        decisions = tuple(
            Decision(
                item.material.id,
                item.material.source,
                item.material.kind,
                retained[item.material.id].action if item.material.id in retained else "dropped",
                reasons.get(item.material.id, "mandatory context retained"),
                item.artifact_id,
                cost(item),
                cost(retained[item.material.id]) if item.material.id in retained else 0,
            )
            for item in candidates
        )
        return AssemblyReport(
            uuid4().hex,
            self.store.scope,
            task,
            self.counter_name,
            self.counting_mode,
            self.policy.input_limit,
            before,
            after,
            self.policy.output_reserve,
            self.policy.safety_margin,
            quotas,
            self._category_costs(selected, cost),
            decisions,
            status,
            prefix_hash,
            cache_prefix_stable,
            offloaded_tool_outputs,
        )
