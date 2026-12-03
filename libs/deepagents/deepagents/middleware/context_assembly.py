"""Final-request context assembly, without rewriting persisted conversation state."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from typing import cast

from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage, messages_to_dict
from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from deepagents.context_assembly import (
    AssemblyPolicy,
    AssemblyReport,
    ContextArtifactStore,
    ContextAssembler,
    ContextMaterial,
    RequestCounter,
    Selection,
)

MaterialProvider = Callable[[ModelRequest], Sequence[ContextMaterial]]


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tool_name(tool: BaseTool | dict) -> str:
    schema = convert_to_openai_tool(tool)
    function = schema.get("function", {})
    name = function.get("name", schema.get("name", schema.get("type")))
    if not isinstance(name, str) or not name:
        msg = "A tool schema needs a function name or native tool type"
        raise ValueError(msg)
    return name


def _evidence_text(item: Selection) -> str:
    provenance = _json({"id": item.material.id, "source": item.material.source, "artifact": item.artifact_id})
    suffix = "\n[Excerpt; recover the original with recover_context_artifact.]" if item.action == "excerpted" else ""
    return f"[Context evidence {provenance}]\n{item.text}{suffix}"


def _has_media(message: BaseMessage) -> bool:
    return isinstance(message.content, list) and any(isinstance(block, dict) and block.get("type") != "text" for block in message.content)


class ContextAssemblyMiddleware(AgentMiddleware):
    """Assemble and check the final model request.

    !!! warning "Experimental local extension"

        Install with `create_deep_agent(context_assembler=...)` to guarantee the
        final middleware position. Compiled and remote subagents need their own
        installation. Budget guarantees are relative to the declared counter.

    Args:
        policy: Input/output reservations and evidence policy.
        store: Explicit local artifact store and namespace.
        materials: Static evidence or a request-local evidence provider.
        counter: Request and local text accounting contract.
        optional_tools: Tools permitted to be omitted from the visible schemas.
        on_report: Callback after durable report storage and before model execution.
        output_parameter: Provider-supported output-limit keyword.

    Async calls offload synchronous preparation to a worker thread. Evidence
    providers, counters, and report callbacks must support that execution context.
    Context variables propagate into the worker.
    """

    def __init__(
        self,
        policy: AssemblyPolicy,
        store: ContextArtifactStore,
        *,
        materials: Sequence[ContextMaterial] | MaterialProvider = (),
        counter: RequestCounter | None = None,
        optional_tools: Sequence[str] = (),
        on_report: Callable[[AssemblyReport], None] | None = None,
        output_parameter: str = "max_tokens",
    ) -> None:
        """Configure final-request assembly and register scoped recovery."""
        self.policy, self.store = policy, store
        self._provider = cast("MaterialProvider", materials) if callable(materials) else None
        self._materials = () if callable(materials) else tuple(materials)
        self.counter = counter or RequestCounter()
        self.optional_tools, self.on_report = frozenset(optional_tools), on_report
        if output_parameter not in {"max_tokens", "max_completion_tokens", "max_output_tokens"}:
            msg = "Choose a supported output-limit parameter"
            raise ValueError(msg)
        self.output_parameter = output_parameter
        self.tools = [self._recovery_tool()]

    def _recovery_tool(self) -> BaseTool:
        def recover_context_artifact(artifact_id: str, start_line: int = 1, lines: int = 10) -> str:
            """Recover original context evidence by artifact ID and a bounded line range."""
            return self.store.slice(artifact_id, start_line=start_line, lines=lines, max_bytes=4096)

        return StructuredTool.from_function(recover_context_artifact)

    def _settings(self, request: ModelRequest) -> dict:
        settings = dict(request.model_settings)
        aliases = {"max_tokens", "max_completion_tokens", "max_output_tokens"} & settings.keys()
        if len(aliases) > 1:
            msg = "Conflicting generation-limit parameters"
            raise ValueError(msg)
        key = next(iter(aliases), self.output_parameter)
        value = settings.get(key, self.policy.output_reserve)
        if type(value) is not int or value <= 0:
            msg = "Generation limit must be a positive integer"
            raise ValueError(msg)
        settings[key] = min(value, self.policy.output_reserve)
        return settings

    def _validate(self, request: ModelRequest) -> None:
        if request.response_format is not None:
            msg = "Structured-output tool injection is outside this counter contract; use a separately validated adapter"
            raise ValueError(msg)
        messages = ([request.system_message] if request.system_message else []) + request.messages
        if self.counter.mode == "estimate" and any(_has_media(message) for message in messages):
            msg = "Multimodal requests require a provider-validated counter"
            raise ValueError(msg)

    @staticmethod
    def _groups(messages: Sequence[AnyMessage]) -> list[list[AnyMessage]]:
        groups: list[list[AnyMessage]] = []
        for message in messages:
            if not groups or (isinstance(message, HumanMessage) and groups[-1]):
                groups.append([])
            groups[-1].append(message)
        return groups

    def _history_materials(self, groups: list[list[AnyMessage]]) -> list[ContextMaterial]:
        return [
            ContextMaterial(
                f"history/{index}",
                _json(messages_to_dict(group)),
                f"conversation/{index}",
                "history",
                priority=(index + 1) / max(len(groups), 1),
                required=index == len(groups) - 1
                or any(
                    isinstance(message, SystemMessage) or _has_media(message) or message.additional_kwargs.get("context_required")
                    for message in group
                ),
                verbatim=True,
            )
            for index, group in enumerate(groups)
        ]

    def _tool_materials(self, request: ModelRequest, tools: list) -> list[ContextMaterial]:
        forced = request.tool_choice
        forced_name = forced.get("function", {}).get("name", forced.get("name", forced.get("type"))) if isinstance(forced, dict) else forced
        return [
            ContextMaterial(
                f"tool/{_tool_name(tool)}",
                _json(convert_to_openai_tool(tool)),
                f"tool-schema/{_tool_name(tool)}",
                "tool",
                required=_tool_name(tool) == self.tools[0].name or _tool_name(tool) not in self.optional_tools or _tool_name(tool) == forced_name,
                verbatim=True,
            )
            for tool in tools
        ]

    @staticmethod
    def _protocol(messages: Sequence[BaseMessage]) -> None:
        pending: set[str] = set()
        for message in messages:
            if pending and not isinstance(message, ToolMessage):
                msg = "Tool results must immediately follow their pending calls"
                raise ValueError(msg)
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    identifier = call["id"]
                    if not identifier or identifier in pending:
                        msg = "Tool calls need nonempty, unique pending IDs"
                        raise ValueError(msg)
                    pending.add(identifier)
            if isinstance(message, ToolMessage):
                if message.tool_call_id not in pending:
                    msg = "Orphan tool result in assembled request"
                    raise ValueError(msg)
                pending.remove(message.tool_call_id)
        if pending:
            msg = "Unanswered tool calls in assembled request"
            raise ValueError(msg)

    def prepare(self, request: ModelRequest) -> tuple[ModelRequest, AssemblyReport]:
        """Create and audit an outgoing request without modifying its state.

        Args:
            request: Final request after upstream middleware transformations.

        Returns:
            Admitted request and its persisted report.
        """
        self._validate(request)
        self._protocol(request.messages)
        base = request.override(model_settings=self._settings(request))
        groups = self._groups(request.messages)
        query = next((message.text for message in reversed(request.messages) if isinstance(message, HumanMessage)), "")
        tools = list(request.tools)
        if any(_tool_name(tool) == self.tools[0].name and tool is not self.tools[0] for tool in tools):
            msg = "The tool name recover_context_artifact is reserved for scoped recovery"
            raise ValueError(msg)
        if not any(_tool_name(tool) == self.tools[0].name for tool in tools):
            tools.extend(self.tools)
        external = list(self._provider(request) if self._provider is not None else self._materials)
        if any(item.id.startswith(("history/", "tool/")) for item in external):
            msg = "Evidence IDs must not use reserved history/ or tool/ prefixes"
            raise ValueError(msg)
        candidates = [*self._history_materials(groups), *self._tool_materials(request, tools), *external]

        def render(selected: Sequence[Selection]) -> ModelRequest:
            ids = {item.material.id for item in selected}
            messages = [message for index, group in enumerate(groups) if f"history/{index}" in ids for message in group]
            evidence = [_evidence_text(item) for item in selected if not item.material.id.startswith(("history/", "tool/"))]
            position = next((index for index in range(len(messages) - 1, -1, -1) if isinstance(messages[index], HumanMessage)), len(messages))
            if evidence:
                messages.insert(position, HumanMessage(content="\n\n".join(evidence), name="context_evidence"))
            visible_tools = [tool for tool in tools if f"tool/{_tool_name(tool)}" in ids]
            return base.override(messages=messages, tools=visible_tools)

        assembler = ContextAssembler(
            self.policy,
            self.store,
            count_text=self.counter.text,
            counter_name=self.counter.name,
            counting_mode=self.counter.mode,
        )
        result = assembler.assemble(
            query,
            candidates,
            measure=lambda selected: self.counter.request(render(selected)),
            charge=lambda item: self.counter.text(item.text if item.material.id.startswith(("history/", "tool/")) else _evidence_text(item)),
        )
        prepared = render(result.selections)
        self._protocol(prepared.messages)
        if self.on_report:
            self.on_report(result.report)
        return prepared, result.report

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        """Admit and execute a synchronous final model call."""
        prepared, _ = self.prepare(request)
        return handler(prepared)

    async def awrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
        """Admit and execute an asynchronous final model call."""
        prepared, _ = await asyncio.to_thread(self.prepare, request)
        return await handler(prepared)


def install_context_assembler(stack: list[AgentMiddleware], assembler: ContextAssemblyMiddleware | None) -> None:
    """Keep an explicit per-agent assembler or inherit one at the final position.

    Args:
        stack: Fully constructed middleware stack.
        assembler: Optional assembler inherited from the main agent.
    """
    configured = [item for item in stack if isinstance(item, ContextAssemblyMiddleware)]
    if len(configured) > 1:
        msg = "Only one context assembler may guard a model request"
        raise ValueError(msg)
    chosen = configured[0] if configured else assembler
    stack[:] = [*[item for item in stack if not isinstance(item, ContextAssemblyMiddleware)], *([chosen] if chosen else [])]
