"""Explicit request accounting, with an injectable provider counter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.messages import messages_to_dict
from langchain_core.utils.function_calling import convert_to_openai_tool

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain.agents.middleware.types import ModelRequest


def request_json(request: ModelRequest) -> str:
    """Serialize visible input fields; this is not a provider wire-format promise."""
    messages = ([request.system_message] if request.system_message else []) + request.messages
    payload = {
        "messages": messages_to_dict(messages),
        "tools": [convert_to_openai_tool(tool) for tool in request.tools],
        "tool_choice": request.tool_choice,
        "settings": request.model_settings,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class RequestCounter:
    """Counter contract for final requests and local category charges.

    The default counts UTF-8 bytes of a canonical representation. It overestimates
    ordinary text token counts but is explicitly only a local estimate. Supply a
    provider-specific `request_counter` and matching text counter for deployment.

    Args:
        text_counter: Measures excerpt text and category charges.
        request_counter: Measures the complete final input, including provider framing.
        name: Accounting method recorded in every receipt.
        mode: `estimate` or caller-validated provider accounting.
    """

    text_counter: Callable[[str], int] = lambda text: len(text.encode("utf-8"))
    request_counter: Callable[[ModelRequest], int] | None = None
    name: str = "canonical-utf8-bytes"
    mode: str = "estimate"

    def __post_init__(self) -> None:
        """Require an explicit request counter for provider accounting."""
        if self.mode not in {"estimate", "provider"} or not self.name:
            msg = "Choose a named estimate or provider counter"
            raise ValueError(msg)
        if self.mode == "provider" and self.request_counter is None:
            msg = "Provider mode requires a validated full-request counter callback"
            raise ValueError(msg)

    def text(self, value: str) -> int:
        """Measure text and reject invalid counter outputs."""
        return self._valid(self.text_counter(value))

    def request(self, value: ModelRequest) -> int:
        """Measure the final request using the declared accounting method."""
        count = self.request_counter(value) if self.request_counter else self.text(request_json(value))
        return self._valid(count)

    @staticmethod
    def _valid(value: int) -> int:
        if type(value) is not int or value < 0:
            msg = "Token counters must return nonnegative integers"
            raise ValueError(msg)
        return value
