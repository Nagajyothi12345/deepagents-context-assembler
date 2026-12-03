from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from deepagents import create_deep_agent
from deepagents.context_assembly import ContextMaterial, RequestCounter


def test_provider_label_requires_request_counter():
    with pytest.raises(ValueError, match="requires a validated"):
        RequestCounter(mode="provider")


def test_structured_injection_explicitly_rejected(make_middleware, make_request):
    class Answer(BaseModel):
        value: str

    with pytest.raises(ValueError, match="Structured-output tool injection"):
        make_middleware().prepare(make_request(response_format=ToolStrategy(Answer)))


def test_orphan_tool_result_rejected(make_middleware, make_request):
    with pytest.raises(ValueError, match="Orphan"):
        make_middleware().prepare(make_request(messages=[HumanMessage("question"), ToolMessage("bad", tool_call_id="absent")]))


def test_missing_protected_fact_rejected():
    with pytest.raises(ValueError, match="protected string"):
        ContextMaterial("doc", "original", "source", protected=("missing fact",))


def test_colliding_material_ids_rejected(make_middleware, make_request):
    materials = [ContextMaterial("same", "a", "a"), ContextMaterial("same", "b", "b")]
    with pytest.raises(ValueError, match="duplicate material IDs"):
        make_middleware(materials=materials).prepare(make_request())


def test_reserved_evidence_id_rejected(make_middleware, make_request):
    with pytest.raises(ValueError, match="reserved"):
        make_middleware(materials=[ContextMaterial("tool/hidden", "evidence", "source")]).prepare(make_request())


def test_concurrent_assemblies_have_independent_receipts(make_middleware, make_request, store):
    middleware = make_middleware(materials=lambda request: [ContextMaterial("doc", request.messages[-1].text, "local")])

    def assemble(index):
        value = f"unique-value-{index}"
        prepared, report = middleware.prepare(make_request(messages=[HumanMessage(value)]))
        assert value in prepared.messages[-2].text
        return report.id

    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(assemble, range(8)))
    assert len(set(ids)) == 8
    assert {report["id"] for report in store.reports()} == set(ids)


def test_sdk_recovery_tool_executes(make_middleware, model_factory, store):
    artifact = store.put("original evidence: ITEM-42")
    model = model_factory(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "recover_context_artifact", "args": {"artifact_id": artifact}, "id": "recover-1"}]),
            AIMessage("recovered"),
        ]
    )
    agent = create_deep_agent(model=model, context_assembler=make_middleware())
    result = agent.invoke({"messages": [HumanMessage("Recover the evidence")]})
    outputs = [message.content for message in result["messages"] if isinstance(message, ToolMessage)]
    assert outputs == ["original evidence: ITEM-42"]
    assert len(store.reports()) == 2


def test_native_tool_schema_is_counted(make_middleware, make_request):
    tool = {"type": "web_search"}
    prepared, report = make_middleware().prepare(make_request(tools=[tool]))
    assert tool in prepared.tools
    assert any(item.id == "tool/web_search" and item.action == "included" for item in report.decisions)


def test_forced_native_tool_cannot_be_dropped(make_middleware, make_request):
    tool = {"type": "web_search"}
    prepared, report = make_middleware(optional_tools=("web_search",)).prepare(make_request(tools=[tool], tool_choice=tool))
    decision = next(item for item in report.decisions if item.id == "tool/web_search")
    assert tool in prepared.tools
    assert decision.reason == "mandatory context retained"
