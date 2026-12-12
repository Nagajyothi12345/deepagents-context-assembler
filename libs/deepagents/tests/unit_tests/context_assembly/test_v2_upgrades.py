"""Unit tests for v2 context-engineering upgrades: KV-cache stability, offloading, BM25-lite, neighbors, counters, and working memory."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from deepagents.context_assembly import (
    AssemblyPolicy,
    ContextArtifactStore,
    ContextMaterial,
    RequestCounter,
    WorkingMemory,
    rank_materials,
)
from deepagents.context_assembly.selection import excerpt
from deepagents.middleware.context_assembly import ContextAssemblyMiddleware

if TYPE_CHECKING:
    from pathlib import Path


def _fake_model() -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter(["ok"]))


def test_order_preserving_neighbor_excerpt_keeps_qualifiers() -> None:
    content = (
        "Introduction background sentence one. "
        "Unrelated filler sentence two. "
        "Assay measured IC50 = 3.2 nM for clone Ab-7. "
        "This affinity holds only at pH 5.0 and drops 10x at neutral pH. "
        "Closing remarks about future work."
    )
    material = ContextMaterial(
        "paper-ab7",
        content,
        "paper-ab7",
        protected=("IC50 = 3.2 nM",),
    )
    out = excerpt(material, "affinity of clone Ab-7", lambda text: len(text.encode("utf-8")), 260, neighbor_window=1)
    assert "IC50 = 3.2 nM" in out
    assert "only at pH 5.0" in out
    assert out.index("IC50 = 3.2 nM") < out.index("only at pH 5.0")


def test_excerpt_preserves_document_order_with_ellipsis() -> None:
    content = "Alpha method overview. Filler middle text one. Filler middle text two. Omega benchmark result."
    material = ContextMaterial("doc-1", content, "doc-1")
    out = excerpt(material, "Alpha Omega", lambda text: len(text.encode("utf-8")), 60, neighbor_window=0)
    assert "Alpha method overview." in out
    assert "Omega benchmark result." in out
    assert "[...]" in out
    assert out.index("Alpha method overview.") < out.index("Omega benchmark result.")


def test_bm25_lite_weights_rare_query_terms_higher() -> None:
    common_only = ContextMaterial("m1", "antibody design protocol overview", "s1", priority=0.5)
    rare_hit = ContextMaterial("m2", "antibody paratope CDRH3 loop geometry", "s2", priority=0.5)
    filler = ContextMaterial("m3", "antibody library screening steps", "s3", priority=0.5)
    scores = rank_materials([common_only, rare_hit, filler], "antibody CDRH3")
    assert scores["m2"] > scores["m1"]
    assert scores["m2"] > scores["m3"]


def test_custom_pluggable_scorer_overrides_lexical_ranking(tmp_path: Path) -> None:
    store = ContextArtifactStore(tmp_path / "artifacts.sqlite", scope="scorer-test")
    materials = [
        ContextMaterial("low-lexical", "Completely different wording about binders.", "s1", priority=0.1),
        ContextMaterial("high-lexical", "Compare evaluation methods in paper.", "s2", priority=0.5),
    ]
    assembler = ContextAssemblyMiddleware(
        AssemblyPolicy(4500, output_reserve=500, safety_margin=100, category_caps={"document": 220}),
        store,
        materials=materials,
        scorer=lambda item, _query: 10.0 if item.id == "low-lexical" else 0.1,
    )
    request = ModelRequest(model=_fake_model(), messages=[HumanMessage("Compare evaluation methods in paper")])
    _, report = assembler.prepare(request)
    decisions = {decision.id: decision.action for decision in report.decisions}
    assert decisions["low-lexical"] == "included"


def test_tool_message_offloading_preserves_state_and_allows_recovery(tmp_path: Path) -> None:
    store = ContextArtifactStore(tmp_path / "artifacts.sqlite", scope="offload-test")
    big_log = "\n".join(f"line-{index}: normal diagnostic output payload" for index in range(1, 200))
    tool_message = ToolMessage(content=big_log, tool_call_id="call-1")
    messages = [
        HumanMessage("Inspect the diagnostic log"),
        AIMessage(content="", tool_calls=[{"id": "call-1", "name": "read_log", "args": {}}]),
        tool_message,
    ]
    assembler = ContextAssemblyMiddleware(
        AssemblyPolicy(6000, output_reserve=500, tool_output_offload_threshold=400),
        store,
    )
    request = ModelRequest(model=_fake_model(), messages=messages)
    prepared, report = assembler.prepare(request)

    # Original message in LangGraph state must remain untouched.
    assert tool_message.content == big_log
    assert report.offloaded_tool_outputs == 1
    assert report.final_tokens <= report.input_limit

    outgoing_tool = next(msg for msg in prepared.messages if isinstance(msg, ToolMessage))
    assert "[Offloaded tool output" in outgoing_tool.text
    match = re.search(r'"artifact":"([0-9a-f]{64})"', outgoing_tool.text)
    assert match is not None
    recovered = assembler.tools[0].invoke({"artifact_id": match.group(1), "start_line": 100, "lines": 3})
    assert "line-100: normal diagnostic output payload" in recovered


def test_kv_cache_prefix_hash_and_tool_sorting_stability(tmp_path: Path) -> None:
    store = ContextArtifactStore(tmp_path / "artifacts.sqlite", scope="kv-cache")

    def alpha(x: str) -> str:
        """Alpha tool."""
        return x

    def zeta(x: str) -> str:
        """Zeta tool."""
        return x

    tool_a = StructuredTool.from_function(alpha)
    tool_z = StructuredTool.from_function(zeta)
    assembler = ContextAssemblyMiddleware(AssemblyPolicy(20000, output_reserve=1000, cache_friendly=True), store)

    # Pass tools in opposite order across two turns; cache_friendly=True sorts them identically.
    req1 = ModelRequest(
        model=_fake_model(),
        system_message=SystemMessage("You are a precise assistant."),
        messages=[HumanMessage("Turn 1 question")],
        tools=[tool_z, tool_a],
    )
    prepared1, report1 = assembler.prepare(req1)
    assert report1.prefix_hash
    assert report1.cache_prefix_stable is None
    assert [tool.name for tool in prepared1.tools] == ["alpha", "recover_context_artifact", "zeta"]

    req2 = ModelRequest(
        model=_fake_model(),
        system_message=SystemMessage("You are a precise assistant."),
        messages=[HumanMessage("Turn 1 question"), AIMessage("Turn 1 answer"), HumanMessage("Turn 2 question")],
        tools=[tool_a, tool_z],
    )
    _, report2 = assembler.prepare(req2)
    assert report2.prefix_hash == report1.prefix_hash
    assert report2.cache_prefix_stable is True

    # Mutating system prompt breaks prefix stability.
    req3 = ModelRequest(
        model=_fake_model(),
        system_message=SystemMessage("Different system instructions."),
        messages=[HumanMessage("Turn 3 question")],
        tools=[tool_a, tool_z],
    )
    _, report3 = assembler.prepare(req3)
    assert report3.prefix_hash != report2.prefix_hash
    assert report3.cache_prefix_stable is False


def test_request_counter_char_estimate_and_tiktoken() -> None:
    char_counter = RequestCounter.char_estimate(chars_per_token=4)
    assert char_counter.mode == "estimate"
    assert char_counter.name == "char-estimate-4"
    assert char_counter.text("") == 0
    assert char_counter.text("abcdefgh") == 2

    with pytest.raises(ValueError, match="positive integer"):
        RequestCounter.char_estimate(chars_per_token=0)

    tiktoken_counter = RequestCounter.from_tiktoken("gpt-4o")
    assert tiktoken_counter.mode == "estimate"
    assert tiktoken_counter.name.startswith("tiktoken:")
    assert tiktoken_counter.text("Hello, world!") > 0


def test_working_memory_tracks_and_exports_protected_facts(tmp_path: Path) -> None:
    memory = WorkingMemory()
    fact = memory.add(
        "Clone Ab-7 has IC50 = 3.2 nM at pH 5.0.",
        source="assay-table-2",
        fact_id="ab7-ic50",
        protected=("IC50 = 3.2 nM", "pH 5.0"),
    )
    assert len(memory) == 1
    assert memory.facts() == (fact,)

    store = ContextArtifactStore(tmp_path / "artifacts.sqlite", scope="working-memory")
    assembler = ContextAssemblyMiddleware(
        AssemblyPolicy(12000, output_reserve=1000),
        store,
        materials=lambda _req: memory.to_materials(),
    )
    prepared, report = assembler.prepare(ModelRequest(model=_fake_model(), messages=[HumanMessage("What is Ab-7 IC50?")]))
    visible = "\n".join(message.text for message in prepared.messages)
    assert "IC50 = 3.2 nM" in visible
    assert "pH 5.0" in visible
    assert any(d.id == "memory/ab7-ic50" and d.action == "included" for d in report.decisions)

    assert memory.remove("ab7-ic50") is True
    assert len(memory) == 0


def test_policy_validates_new_fields() -> None:
    with pytest.raises(ValueError, match="excerpt_targets"):
        AssemblyPolicy(4096, excerpt_targets=())
    with pytest.raises(ValueError, match="neighbor_window"):
        AssemblyPolicy(4096, neighbor_window=-1)
    with pytest.raises(ValueError, match="tool_output_offload_threshold"):
        AssemblyPolicy(4096, tool_output_offload_threshold=0)


def test_store_put_many_commits_atomically(tmp_path: Path) -> None:
    store = ContextArtifactStore(tmp_path / "artifacts.sqlite", scope="batch")
    ids = store.put_many(["first artifact", "second artifact", "first artifact"])
    assert len(ids) == 3
    assert ids[0] == ids[2]
    assert store.get(ids[0]) == "first artifact"
    assert store.get(ids[1]) == "second artifact"
