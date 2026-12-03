import pytest
from langchain_core.messages import SystemMessage
from langchain_core.tools import StructuredTool

from deepagents.context_assembly import AssemblyPolicy, ContextBudgetError, ContextMaterial, RequestCounter


@pytest.mark.parametrize("values", [(-1, 1, 0), (100, 0, 0), (100, 100, 0), (100, 10, -1)])
def test_invalid_budget(values):
    with pytest.raises(ValueError, match=r"Budget values|Reserve positive"):
        AssemblyPolicy(values[0], output_reserve=values[1], safety_margin=values[2])


def test_output_and_margin_reserved(make_middleware, make_request):
    prepared, report = make_middleware().prepare(make_request())
    assert report.input_limit == 25000 - 1000 - 256
    assert report.final_tokens <= report.input_limit
    assert prepared.model_settings["max_tokens"] == 1000


def test_negative_counter_rejected():
    with pytest.raises(ValueError, match="nonnegative integers"):
        RequestCounter(text_counter=lambda _: -1).text("x")


def test_noninteger_counter_rejected():
    with pytest.raises(ValueError, match="nonnegative integers"):
        RequestCounter(text_counter=lambda _: 2.5).text("x")


def test_tool_schemas_in_final_count(make_middleware, make_request):
    def lookup(query: str) -> str:
        """Lookup a document with a potentially long description."""
        return query

    tool = StructuredTool.from_function(lookup)
    middleware = make_middleware()
    _, without = middleware.prepare(make_request())
    _, with_tool = middleware.prepare(make_request(tools=[tool]))
    assert with_tool.final_tokens > without.final_tokens
    assert with_tool.category_tokens["tool"] > without.category_tokens["tool"]


def test_system_overflow_rejected_and_audited(make_middleware, make_request, store):
    with pytest.raises(ContextBudgetError):
        make_middleware().prepare(make_request(system_message=SystemMessage("x" * 30000)))
    assert store.reports()[0]["status"] == "rejected"


def test_output_limit_never_increased(make_middleware, make_request):
    prepared, _ = make_middleware().prepare(make_request(model_settings={"max_tokens": 10}))
    assert prepared.model_settings["max_tokens"] == 10


def test_category_cap_cannot_be_borrowed(make_middleware, make_request):
    middleware = make_middleware(
        AssemblyPolicy(25000, category_caps={"document": 0}),
        materials=[ContextMaterial("doc", "Important evidence.", "a")],
    )
    _, report = middleware.prepare(make_request())
    assert report.category_tokens["document"] == 0
    assert next(item for item in report.decisions if item.id == "doc").action == "dropped"


def test_mandatory_cap_failure(make_middleware, make_request):
    middleware = make_middleware(
        AssemblyPolicy(25000, category_caps={"document": 0}),
        materials=[ContextMaterial("doc", "Important evidence.", "a", required=True)],
    )
    with pytest.raises(ContextBudgetError):
        middleware.prepare(make_request())
