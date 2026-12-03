"""Offline context-assembly comparison and real SDK smoke run.

Run from libs/deepagents with:
    uv run --no-sync python scripts/context_assembly_demo.py --out results/context-assembly
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from langchain.agents.middleware.types import ModelRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import HumanMessage

from deepagents import ContextAssemblyMiddleware, create_deep_agent
from deepagents.context_assembly import AssemblyPolicy, ContextArtifactStore, ContextBudgetError, ContextMaterial

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.runnables import Runnable
    from langchain_core.tools import BaseTool


class OfflineModel(GenericFakeChatModel):
    """A tool-bindable fake model for a credential-free SDK execution check."""

    def bind_tools(self, tools: Sequence[BaseTool | dict], **kwargs: object) -> Runnable:
        """Bind schemas for the local smoke run without contacting a provider."""
        return self.bind(tools=list(tools), **kwargs)


def sdk_smoke(output: Path) -> dict[str, object]:
    """Invoke the actual SDK graph with the assembler and an offline model."""
    store = ContextArtifactStore(output / "artifacts.sqlite", scope="sdk-smoke")
    reports = []
    assembler = ContextAssemblyMiddleware(AssemblyPolicy(100000), store, on_report=reports.append)
    model = OfflineModel(messages=iter(["Offline SDK execution completed."]))
    result = create_deep_agent(model=model, context_assembler=assembler).invoke({"messages": [HumanMessage("Run the local smoke check")]})
    return {"response": result["messages"][-1].text, "reports": len(reports), "provider_called": False}


def fixtures() -> list[tuple[str, str, list[ContextMaterial], int]]:
    """Return fixed domain-neutral fixtures with explicit expected evidence."""
    return [
        (
            "compare_sources",
            "Compare the evaluation methods in both papers",
            [
                ContextMaterial(
                    "paper-a",
                    "General background. " * 4000 + "A uses a held-out test set.",
                    "paper-A",
                    required=True,
                    protected=("A uses a held-out test set.",),
                ),
                ContextMaterial(
                    "paper-b",
                    "Other background. " * 4000 + "B uses five-fold cross-validation.",
                    "paper-B",
                    required=True,
                    protected=("B uses five-fold cross-validation.",),
                ),
            ],
            12000,
        ),
        (
            "debug_output",
            "Debug the failing operation",
            [
                ContextMaterial(
                    "log",
                    "INFO normal operation. " * 3000 + "ERROR operation-17 failed with code E42.",
                    "log-1",
                    "tool",
                    required=True,
                    protected=("ERROR operation-17 failed with code E42.",),
                ),
            ],
            9000,
        ),
        (
            "remember_preference",
            "Remember the earlier output preference",
            [
                ContextMaterial(
                    "preference",
                    "Unrelated memory. " * 3000 + "User requires editable CSV output.",
                    "memory-1",
                    "memory",
                    required=True,
                    protected=("User requires editable CSV output.",),
                ),
            ],
            9000,
        ),
        (
            "mandatory_overflow",
            "Retain the entire required document",
            [
                ContextMaterial("required", "Must retain every byte. " * 2000, "contract", required=True, verbatim=True),
            ],
            9000,
        ),
    ]


def evaluate(output: Path) -> dict[str, object]:
    """Measure deterministic retention, local accounting, and assembly latency.

    Args:
        output: Directory for fixture receipts, originals, and comparison JSON.

    Returns:
        Evaluation record; no provider-quality or invoice claim is made.
    """
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, question, materials, window in fixtures():
        store = ContextArtifactStore(output / "artifacts.sqlite", scope=name)
        assembler = ContextAssemblyMiddleware(AssemblyPolicy(window, output_reserve=1000), store, materials=materials)
        request = ModelRequest(model=GenericFakeChatModel(messages=iter(["unused"])), messages=[HumanMessage(question)])
        original_text = "\n".join(item.content for item in materials)
        facts = [fact for item in materials for fact in item.protected]
        started = perf_counter()
        try:
            prepared, report = assembler.prepare(request)
        except ContextBudgetError:
            cases.append({"name": name, "status": "rejected", "expected_rejection": name == "mandatory_overflow", "model_called": False})
            continue
        elapsed = (perf_counter() - started) * 1000
        visible = "\n".join(message.text for message in prepared.messages)
        naive = original_text[: report.input_limit]
        (output / f"{name}.report.json").write_text(json.dumps(asdict(report), indent=2) + "\n")
        cases.append(
            {
                "name": name,
                "status": report.status,
                "counter": report.counter,
                "counting_mode": report.counting_mode,
                "original_request_units": report.original_tokens,
                "assembled_request_units": report.final_tokens,
                "input_limit": report.input_limit,
                "required_facts": len(facts),
                "assembled_facts_retained": sum(fact in visible for fact in facts),
                "naive_prefix_facts_retained": sum(fact in naive for fact in facts),
                "assembly_ms": elapsed,
                "report_id": report.id,
            }
        )
    result = {
        "scope": "offline evidence retention; UTF-8 estimate units; no LLM quality or paid API measurement",
        "cases": cases,
        "sdk_smoke": sdk_smoke(output),
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    """Run the offline comparison and print its artifact location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/context-assembly"))
    args = parser.parse_args()
    result = evaluate(args.out)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
