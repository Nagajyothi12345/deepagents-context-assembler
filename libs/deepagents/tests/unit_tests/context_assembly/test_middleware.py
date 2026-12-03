import pytest
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from deepagents import create_deep_agent
from deepagents.backends.utils import create_file_data
from deepagents.context_assembly import AssemblyPolicy, ContextBudgetError, ContextMaterial


def test_sync_handler_receives_admitted_request(make_middleware, make_request):
    captured = []

    def handler(request):
        captured.append(request)
        return ModelResponse(result=[AIMessage("answer")])

    response = make_middleware().wrap_model_call(make_request(), handler)
    assert response.result[0].content == "answer"
    assert captured[0].model_settings["max_tokens"] == 1000


async def test_async_handler_receives_admitted_request(make_middleware, make_request):
    captured = []

    async def handler(request):
        captured.append(request)
        return ModelResponse(result=[AIMessage("answer")])

    response = await make_middleware().awrap_model_call(make_request(), handler)
    assert response.result[0].content == "answer"
    assert captured[0].model_settings["max_tokens"] == 1000


def test_rejection_prevents_model_execution(make_middleware, make_request):
    captured = []
    request = make_request(messages=[HumanMessage("required question " * 100)])
    with pytest.raises(ContextBudgetError):
        make_middleware(AssemblyPolicy(1000, output_reserve=100)).wrap_model_call(request, captured.append)
    assert captured == []


def test_final_guard_includes_tail_memory(make_middleware, model_factory):
    model = model_factory()
    assembler = make_middleware(AssemblyPolicy(25000))
    agent = create_deep_agent(model=model, memory=["/AGENTS.md"], context_assembler=assembler)
    state = {"messages": [HumanMessage("hello")], "files": {"/AGENTS.md": create_file_data("TAIL_MEMORY " * 4000)}}
    with pytest.raises(ContextBudgetError):
        agent.invoke(state)
    assert model.received == []


def test_opt_out_preserves_default_agent(model_factory, store):
    model = model_factory()
    result = create_deep_agent(model=model).invoke({"messages": [HumanMessage("hello")]})
    assert result["messages"][-1].content == "done"
    assert len(model.received) == 1
    assert store.reports() == []


def test_sdk_subagents_inherit_guard(make_middleware, model_factory, store):
    parent = model_factory(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "task", "args": {"description": "compare papers", "subagent_type": "worker"}, "id": "worker-call"},
                    {"name": "task", "args": {"description": "remember earlier", "subagent_type": "general-purpose"}, "id": "gp-call"},
                ],
            ),
            AIMessage("general-purpose answer"),
            AIMessage("final answer"),
        ]
    )
    worker = model_factory()
    assembler = make_middleware(AssemblyPolicy(100000))
    agent = create_deep_agent(
        model=parent,
        context_assembler=assembler,
        subagents=[
            {"name": "worker", "description": "Research worker", "system_prompt": "Research carefully.", "model": worker},
        ],
    )
    result = agent.invoke({"messages": [HumanMessage("compare papers")]})
    assert result["messages"][-1].content == "final answer"
    assert len(worker.received) == 1
    assert len(store.reports()) == 4


def test_evidence_provider_is_request_local(make_middleware, make_request):
    assembler = make_middleware(materials=lambda request: [ContextMaterial("doc", request.messages[-1].text, "per-request")])
    first, _ = assembler.prepare(make_request(messages=[HumanMessage("first value")]))
    second, _ = assembler.prepare(make_request(messages=[HumanMessage("second value")]))
    assert "first value" in first.messages[-2].text
    assert "first value" not in second.messages[-2].text
    assert "second value" in second.messages[-2].text


def test_forced_optional_tool_cannot_be_dropped(make_middleware, make_request):
    def lookup(query: str) -> str:
        """Look up evidence."""
        return query

    tool = StructuredTool.from_function(lookup, description="description " * 2000)
    assembler = make_middleware(AssemblyPolicy(10000), optional_tools=("lookup",))
    prepared, _ = assembler.prepare(make_request(tools=[tool]))
    assert all(item.name != "lookup" for item in prepared.tools)
    with pytest.raises(ContextBudgetError):
        assembler.prepare(make_request(tools=[tool], tool_choice={"type": "function", "function": {"name": "lookup"}}))
