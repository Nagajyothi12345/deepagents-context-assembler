"""Explicit request accounting, with injectable provider and tokenizer counters."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.messages import messages_to_dict
from langchain_core.utils.function_calling import convert_to_openai_tool

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain.agents.middleware.types import ModelRequest


def canonical_json(value: object) -> str:
    """Serialize a JSON-compatible object deterministically without extra whitespace."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def request_json(request: ModelRequest, *, tool_schemas: Sequence[dict[str, object]] | None = None) -> str:
    """Serialize visible input fields; this is not a provider wire-format promise."""
    messages = ([request.system_message] if request.system_message else []) + request.messages
    tools = list(tool_schemas) if tool_schemas is not None else [convert_to_openai_tool(tool) for tool in request.tools]
    payload = {
        "messages": messages_to_dict(messages),
        "tools": tools,
        "tool_choice": request.tool_choice,
        "settings": request.model_settings,
    }
    return canonical_json(payload)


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

    @classmethod
    def char_estimate(cls, chars_per_token: int = 4) -> RequestCounter:
        """Create a lightweight offline character-ratio token estimate counter.

        Args:
            chars_per_token: Positive integer characters-per-token divisor.
        """
        if type(chars_per_token) is not int or chars_per_token <= 0:
            msg = "chars_per_token must be a positive integer"
            raise ValueError(msg)
        return cls(
            text_counter=lambda text: math.ceil(len(text) / chars_per_token) if text else 0,
            name=f"char-estimate-{chars_per_token}",
            mode="estimate",
        )

    @classmethod
    def from_tiktoken(cls, model: str = "gpt-4o", *, encoding_name: str | None = None) -> RequestCounter:
        """Create a local BPE token counter backed by optional `tiktoken`.

        Remains labelled `mode="estimate"` because provider message framing is
        model-dependent; supply a full `request_counter` for `mode="provider"`.

        Args:
            model: Model name used to resolve a tiktoken encoding when `encoding_name` is omitted.
            encoding_name: Explicit tiktoken encoding name (e.g. `o200k_base`, `cl100k_base`).
        """
        try:
            import tiktoken  # noqa: PLC0415
        except ImportError as exc:
            msg = "tiktoken is required for RequestCounter.from_tiktoken(); install tiktoken or use the default counter"
            raise ImportError(msg) from exc
        if encoding_name is not None:
            encoding = tiktoken.get_encoding(encoding_name)
        else:
            try:
                encoding = tiktoken.encoding_for_model(model)
            except KeyError:
                encoding = tiktoken.get_encoding("o200k_base")
        return cls(
            text_counter=lambda text: len(encoding.encode(text, disallowed_special=())),
            name=f"tiktoken:{encoding.name}",
            mode="estimate",
        )

    def text(self, value: str) -> int:
        """Measure text and reject invalid counter outputs."""
        return self._valid(self.text_counter(value))

    def request(self, value: ModelRequest, *, tool_schemas: Sequence[dict[str, object]] | None = None) -> int:
        """Measure the final request using the declared accounting method."""
        count = self.request_counter(value) if self.request_counter else self.text(request_json(value, tool_schemas=tool_schemas))
        return self._valid(count)

    @staticmethod
    def _valid(value: int) -> int:
        if type(value) is not int or value < 0:
            msg = "Token counters must return nonnegative integers"
            raise ValueError(msg)
        return value
