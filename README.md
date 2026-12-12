# Deep Agents Dynamic Context Assembler

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An opt-in **context-engineering extension** for [LangChain Deep Agents](https://github.com/langchain-ai/deepagents) that prepares every model call with explicit evidence selection, protected facts, strict input-budget admission, automatic large-tool-output offloading, structured working memory, KV-cache prefix stability, recoverable originals, and durable decision reports.

> **Attribution & Scope:** The extension is opt-in via `create_deep_agent(context_assembler=...)` and adds **zero new required runtime dependencies**. The surrounding harness comes from upstream LangChain Deep Agents (`0.7.40`, commit `0e76f59e1fd9df53ff5c5f55856a2ace0dc4ce26`, MIT license retained); this context-assembly extension is an independent local contribution and **not an official LangChain release**.

---

## Architecture & Request Flow

```mermaid
flowchart LR
    I[History, Tools, Working Memory & Materials] --> T[Tool-Output Offloading]
    T --> V[Validate Supported Request]
    V --> S[BM25-Lite / Pluggable Ranking & Neighbor-Aware Excerpts]
    S --> P[Protected Content & Lazy Packing]
    P --> C[Full-Request Budget Accounting]
    C -->|Within Budget| A[Persist Report, Track KV-Cache Hash & Send to Model]
    C -->|Required Input Exceeds Budget| R[Fail Closed Before Model Call]
    S --> O[(Scoped SQLite Artifact Store)]
    T --> O
    A --> M[Model Response or Recovery Tool Call]
```

---

## What the Extension Adds

| Capability | Description |
| :--- | :--- |
| **Full-Request Accounting & Admission** | Measures the complete rendered model request (system prompt, tool schemas, history, evidence) against a configured budget and fails closed if required content cannot fit. Includes UTF-8 byte default, `RequestCounter.char_estimate()`, and optional lazy `RequestCounter.from_tiktoken()`. |
| **Corpus-Aware Evidence Selection** | Deterministic task profiles, **BM25-lite** ranking (plus optional pluggable `scorer` callback), deduplication, and order-preserving **neighbor-aware passage extraction** (`neighbor_window` + `[...]` markers) so qualifiers adjacent to protected facts survive. |
| **Protected Content & Working Memory** | Pins required facts/sources before optional evidence and provides `WorkingMemory` for structured cross-turn scratchpad state. |
| **Automatic Tool-Output Offloading** | Automatically offloads oversized `ToolMessage` payloads (`tool_output_offload_threshold`) to scoped SQLite storage without mutating persisted LangGraph state. |
| **KV-Cache Stability Tracking** | Deterministic tool ordering (`cache_friendly=True`) with `prefix_hash` and `cache_prefix_stable` metrics recorded in `AssemblyReport`. |
| **Recoverable Originals & Decision Reports** | Persists original content in batched SQLite transactions (`put_many`) with expiry/integrity checks and exposes a recovery tool so the agent can inspect full source text on demand. |

---

## Quick Start

### Prerequisites
- Python **3.11+** and [`uv`](https://docs.astral.sh/uv/)

### Run the Offline End-to-End Demo

```bash
cd libs/deepagents
uv sync --all-groups --frozen
uv run --no-sync python scripts/context_assembly_demo.py --out results/context-assembly
```

The demo uses deterministic fixtures and a fake chat model (no external API call required).

### Run the Extension Test Suite

```bash
cd libs/deepagents
uv run --no-sync pytest tests/unit_tests/context_assembly/
```

---

## Where the Implementation Lives

```text
libs/deepagents/deepagents/context_assembly/
├── __init__.py               # Public extension exports
├── models.py                 # Policy, material, result, and AssemblyReport contracts
├── counting.py               # Full-request accounting, char_estimate & tiktoken helpers
├── selection.py              # Task profiles, BM25-lite / pluggable ranking & neighbor excerpts
├── memory.py                 # Structured cross-turn WorkingMemory scratchpad
├── planner.py                # Required selection, lazy packing, budget admission & reports
└── storage.py                # Scoped SQLite originals, batched put_many, expiry & recovery

libs/deepagents/deepagents/middleware/context_assembly.py   # SDK middleware, tool offloading & recovery tool
libs/deepagents/deepagents/graph.py                         # Opt-in `create_deep_agent(context_assembler=...)`
libs/deepagents/scripts/context_assembly_demo.py            # Offline end-to-end demonstration
libs/deepagents/tests/unit_tests/context_assembly/          # Unit & v2 upgrade test suite (85 tests)
```

---

## Documentation

- [Complete Implementation Guide](docs/context-assembly/guide.md) — integration, configuration, recovery behavior, examples, and troubleshooting
- [Implementation Notes & v2 Upgrade Summary](docs/context-assembly/implementation-notes.md)
- [Architecture & Research Notes](docs/context-assembly/architecture-and-research.md)
- [Provenance Record](docs/context-assembly/provenance.json)

---

## Validation & Boundaries

- Local validation covers **85 unit tests** (93% statement coverage, `ruff` and `ty` clean), SDK checks, and the offline demo. Generated validation artifacts under `libs/deepagents/results/` are Git-ignored.
- The default counter estimates UTF-8 bytes rather than provider-billed tokens; supply a validated provider tokenizer for exact billing alignment.
- SQLite artifacts are not encrypted at rest, and application-controlled scopes do not replace authentication or authorization. See [Operation & Troubleshooting](docs/context-assembly/guide.md#17-operation-and-troubleshooting).

---

## License & Attribution

MIT. Upstream Deep Agents license and attribution are retained. See [LICENSE](LICENSE) and the [upstream repository](https://github.com/langchain-ai/deepagents).
