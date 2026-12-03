import pytest

from deepagents.context_assembly import AssemblyPolicy, ContextAssembler, ContextBudgetError, ContextMaterial
from deepagents.context_assembly.selection import quotas_for, task_for


@pytest.mark.parametrize(
    ("query", "task", "largest"),
    [
        ("Compare papers", "research", "document"),
        ("Remember earlier", "conversation", "history"),
        ("Debug exception", "debugging", "tool"),
        ("Hello", "balanced", "document"),
    ],
)
def test_task_changes_allocation(query, task, largest):
    actual = task_for(query, AssemblyPolicy(1000, output_reserve=100, safety_margin=10))
    quotas = quotas_for(actual, 1000)
    assert actual == task
    assert max(quotas, key=quotas.get) == largest


def test_required_sources_both_survive(make_middleware, make_request):
    materials = [ContextMaterial(name, "Background. " * 5000 + f"{name} score 42.", name, protected=(f"{name} score 42.",)) for name in ["A", "B"]]
    _, report = make_middleware(AssemblyPolicy(10000, required_sources=("A", "B")), materials=materials).prepare(make_request())
    retained = [item for item in report.decisions if item.kind == "document" and item.action != "dropped"]
    assert {item.source for item in retained} == {"A", "B"}


def test_missing_required_source_audited(make_middleware, make_request, store):
    with pytest.raises(ContextBudgetError, match="Required source"):
        make_middleware(AssemblyPolicy(25000, required_sources=("missing",))).prepare(make_request())
    assert store.reports()[0]["status"] == "rejected"


def test_duplicate_removed_with_receipt(make_middleware, make_request):
    materials = [ContextMaterial("a", "Repeated evidence.", "same"), ContextMaterial("b", "Repeated evidence.", "same")]
    _, report = make_middleware(materials=materials).prepare(make_request())
    assert sum(item.action == "dropped" for item in report.decisions if item.kind == "document") == 1
    assert any(item.reason == "exact same-source duplicate" for item in report.decisions)


def test_unused_capacity_redistributed(store):
    planner = ContextAssembler(AssemblyPolicy(1000, output_reserve=100, safety_margin=0), store, count_text=len, counter_name="characters")
    result = planner.assemble(
        "remember earlier", [ContextMaterial("doc", "x" * 700, "a", verbatim=True)], measure=lambda items: sum(len(item.text) for item in items)
    )
    assert result.report.quotas["document"] < 700
    assert result.selections[0].text == "x" * 700
    assert result.report.decisions[0].reason == "unused capacity redistributed"
