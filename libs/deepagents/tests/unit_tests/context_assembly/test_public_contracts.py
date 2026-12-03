import asyncio
from contextvars import ContextVar
from threading import Event

import pytest
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from deepagents.context_assembly import AssemblyPolicy, ContextArtifactStore, ContextAssembler, ContextMaterial


def test_required_protected_facts_fit_an_exact_category_cap(store):
    planner = ContextAssembler(
        AssemblyPolicy(1000, output_reserve=100, safety_margin=0, category_caps={"document": 4}),
        store,
        count_text=len,
        counter_name="characters",
    )
    material = ContextMaterial("measurement", "FACT\n" + "Background. " * 50, "source", required=True, protected=("FACT",))
    result = planner.assemble("measurement", [material], measure=lambda items: sum(len(item.text) for item in items))
    assert result.selections[0].text == "FACT"
    assert result.report.category_tokens["document"] == 4


def test_optional_evidence_can_use_a_smaller_excerpt(store):
    planner = ContextAssembler(AssemblyPolicy(250, output_reserve=100, safety_margin=0), store, count_text=len, counter_name="characters")
    material = ContextMaterial("doc", " ".join(f"Useful sentence {index}." for index in range(60)), "source")
    result = planner.assemble("Useful", [material], measure=lambda items: sum(len(item.text) for item in items))
    assert result.selections
    assert 0 < result.report.final_tokens <= 150


@pytest.mark.parametrize("interloper", [HumanMessage("next turn"), AIMessage("premature answer")])
def test_tool_results_must_immediately_follow_their_calls(interloper, make_middleware, make_request):
    messages = [
        HumanMessage("question"),
        AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "pending"}]),
        interloper,
        ToolMessage("late result", tool_call_id="pending"),
    ]
    with pytest.raises(ValueError, match="immediately follow"):
        make_middleware().prepare(make_request(messages=messages))


def test_recovery_tool_is_required_even_if_listed_optional(make_middleware, make_request):
    middleware = make_middleware(optional_tools=("recover_context_artifact",))
    prepared, report = middleware.prepare(make_request())
    assert any(tool.name == "recover_context_artifact" for tool in prepared.tools)
    decision = next(item for item in report.decisions if item.id == "tool/recover_context_artifact")
    assert decision.reason == "mandatory context retained"


def test_recovery_tool_name_cannot_be_replaced(make_middleware, make_request):
    def replacement(artifact_id: str) -> str:
        """An unrelated caller tool."""
        return artifact_id

    tool = StructuredTool.from_function(replacement, name="recover_context_artifact")
    with pytest.raises(ValueError, match="reserved"):
        make_middleware().prepare(make_request(tools=[tool]))


async def test_async_preparation_keeps_the_loop_responsive(make_middleware, make_request):
    release = Event()
    namespace = ContextVar("context_namespace", default="missing")
    token = namespace.set("session-42")

    def evidence(_request):
        assert release.wait(timeout=2), "Preparation blocked the event loop"
        return [ContextMaterial("doc", namespace.get(), "source")]

    async def handler(request):
        assert "session-42" in request.messages[-2].text
        return ModelResponse(result=[AIMessage("done")])

    timer = asyncio.get_running_loop().call_later(0.01, release.set)
    try:
        response = await make_middleware(materials=evidence).awrap_model_call(make_request(), handler)
        assert response.result[0].content == "done"
    finally:
        release.set()
        timer.cancel()
        namespace.reset(token)


@pytest.mark.parametrize("lifetime", [True, 0, -1, 1.5, float("nan")])
def test_artifact_lifetime_is_a_positive_integer(tmp_path, lifetime):
    with pytest.raises(ValueError, match="positive integer"):
        ContextArtifactStore(tmp_path / "invalid.sqlite", ttl_seconds=lifetime)


@pytest.mark.parametrize("options", [{"lines": True}, {"lines": 1.5}, {"start_line": 1.5}, {"max_bytes": True}])
def test_recovery_bounds_reject_noninteger_values(store, options):
    artifact = store.put("original")
    with pytest.raises(ValueError, match="integer"):
        store.slice(artifact, **options)


def test_preservation_configuration_is_detached_from_mutable_inputs():
    protected = ["FACT"]
    sources = ["source"]
    material = ContextMaterial("doc", "FACT", "source", protected=protected)
    policy = AssemblyPolicy(10000, required_sources=sources)
    protected.clear()
    sources.clear()
    assert material.protected == ("FACT",)
    assert policy.required_sources == ("source",)
