from collections.abc import Sequence

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from deepagents.context_assembly import AssemblyPolicy, ContextArtifactStore
from deepagents.middleware.context_assembly import ContextAssemblyMiddleware


class RecordingModel(BaseChatModel):
    responses: list[AIMessage] = Field(default_factory=lambda: [AIMessage(content="done")])
    received: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "context-assembly-test"

    def bind_tools(self, tools: Sequence, *, tool_choice=None, **kwargs: object):
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: object):
        self.received.append((messages, kwargs))
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


@pytest.fixture
def store(tmp_path):
    return ContextArtifactStore(tmp_path / "context.sqlite", scope="test")


@pytest.fixture
def model_factory():
    return RecordingModel


@pytest.fixture
def make_request():
    def create(messages=None, **kwargs: object):
        return ModelRequest(model=RecordingModel(), messages=messages or [HumanMessage("Compare the papers")], **kwargs)

    return create


@pytest.fixture
def make_middleware(store):
    def create(policy=None, **kwargs: object):
        return ContextAssemblyMiddleware(policy or AssemblyPolicy(25000, output_reserve=1000), store, **kwargs)

    return create
