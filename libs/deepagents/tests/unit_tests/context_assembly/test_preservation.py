from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from deepagents.context_assembly import AssemblyPolicy, ContextMaterial, RequestCounter


def test_latest_question_is_verbatim(make_middleware, make_request):
    question = "Use exactly these files: a.csv and b.csv; retain 3.14159."
    prepared, _ = make_middleware().prepare(make_request(messages=[HumanMessage(question)]))
    assert prepared.messages[-1].content == question


def test_system_is_verbatim(make_middleware, make_request):
    original = SystemMessage("Mandatory system constraints. Keep all values.")
    prepared, _ = make_middleware().prepare(make_request(system_message=original))
    assert prepared.system_message == original


def test_protected_fact_survives_excerpt(make_middleware, make_request, store):
    fact = "Measured value = 98.7654."
    material = ContextMaterial("doc", "Background. " * 5000 + fact, "paper", required=True, protected=(fact,))
    prepared, report = make_middleware(AssemblyPolicy(9000), materials=[material]).prepare(make_request())
    decision = next(item for item in report.decisions if item.id == "doc")
    assert decision.action == "excerpted"
    assert fact in prepared.messages[-2].content
    assert store.get(decision.artifact_id) == material.content


def test_tool_exchange_stays_atomic(make_middleware, make_request):
    messages = [
        HumanMessage("old question"),
        AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "call-1"}]),
        ToolMessage("result", tool_call_id="call-1"),
        AIMessage("old answer"),
        HumanMessage("current question"),
    ]
    prepared, _ = make_middleware().prepare(make_request(messages=messages))
    calls = [call["id"] for message in prepared.messages if isinstance(message, AIMessage) for call in message.tool_calls]
    results = [message.tool_call_id for message in prepared.messages if isinstance(message, ToolMessage)]
    assert calls == results


def test_estimated_media_rejected(make_middleware, make_request):
    message = HumanMessage(content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])
    with pytest.raises(ValueError, match="provider-validated"):
        make_middleware().prepare(make_request(messages=[message]))


def test_provider_counted_media_preserved(make_middleware, make_request):
    message = HumanMessage(content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])
    counter = RequestCounter(request_counter=lambda _: 1000, mode="provider", name="test-vision-counter")
    prepared, report = make_middleware(counter=counter).prepare(make_request(messages=[message]))
    assert prepared.messages[-1] == message
    assert report.counting_mode == "provider"


def test_independent_sources_not_deduplicated(make_middleware, make_request):
    materials = [
        ContextMaterial("a", "Identical measurement.", "paper-A", required=True),
        ContextMaterial("b", "Identical measurement.", "paper-B", required=True),
    ]
    _, report = make_middleware(materials=materials).prepare(make_request())
    assert all(item.action != "dropped" for item in report.decisions if item.kind == "document")


def test_outgoing_transform_does_not_mutate_state(make_middleware, make_request):
    messages = [HumanMessage("old"), AIMessage("answer"), HumanMessage("new")]
    request = make_request(messages=messages, state={"messages": messages})
    original = deepcopy(request.messages)
    make_middleware(materials=[ContextMaterial("doc", "evidence", "a")]).prepare(request)
    assert request.messages == original
    assert request.state["messages"] == original
