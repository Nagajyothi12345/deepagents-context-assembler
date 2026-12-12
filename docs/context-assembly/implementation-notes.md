# Context Assembly Implementation Notes

The [implementation guide](guide.md) covers the extension, architecture, setup, integration, request flow, configuration, recovery, and validation boundaries.

## Original scope

The implementation scope was to add final-request accounting, task-dependent allocation, evidence ranking and deduplication, required-content preservation, recoverable shortening, and durable decision reports. The feature remains opt-in, preserves the existing harness path, and adds no required runtime dependency.

The implementation is based on `langchain-ai/deepagents` commit `0e76f59e1fd9df53ff5c5f55856a2ace0dc4ce26`, SDK version `0.7.40`. Upstream MIT attribution is retained.

## Delivered implementation

| Responsibility | Owner |
|---|---|
| Policy, materials, report contracts | `libs/deepagents/deepagents/context_assembly/models.py` |
| Complete visible-request counting & tokenizer helpers | `libs/deepagents/deepagents/context_assembly/counting.py` |
| Task profiles, BM25-lite/pluggable ranking, neighbor-aware excerpts | `libs/deepagents/deepagents/context_assembly/selection.py` |
| Structured working memory scratchpad | `libs/deepagents/deepagents/context_assembly/memory.py` |
| Mandatory selection, lazy packing, admission, reports | `libs/deepagents/deepagents/context_assembly/planner.py` |
| Scoped originals, batched writes, expiry, integrity, recovery | `libs/deepagents/deepagents/context_assembly/storage.py` |
| SDK request adaptation, tool offloading, KV-cache metrics, recovery tool | `libs/deepagents/deepagents/middleware/context_assembly.py` |
| Main/subagent opt-in installation | `libs/deepagents/deepagents/graph.py` |
| Reproducible offline demonstration | `libs/deepagents/scripts/context_assembly_demo.py` |
| Behavior and regression coverage | `libs/deepagents/tests/unit_tests/context_assembly/` |

## Validation progression

The original plan specified 48 behavior cases. Edge-case review expanded that to 58. The public-use review expanded it to 75 and corrected tight required-evidence budgets, interleaved tool-call handling, reserved recovery names, storage argument validation, mutable preservation inputs, and blocking asynchronous preparation.

The v2 context-engineering upgrade expanded coverage to **85 unit tests (93% statement coverage, `ruff` and `ty` clean)** and added:
- Redundancy removal: centralized `canonical_json`, precomputed tool schemas per `prepare()`, lazy variant packing (skipping redundant excerpt generation on `verbatim=True` items), policy-configurable `excerpt_targets`, and single-transaction `ContextArtifactStore.put_many()`.
- Order-preserving, neighbor-aware passage extraction (`neighbor_window` + `[...]` span markers) so qualifiers and negations adjacent to protected facts survive.
- Corpus-aware BM25-lite deterministic ranking plus an optional pluggable `scorer` callback.
- Automatic dual-form `ToolMessage` offloading (`tool_output_offload_threshold`) without mutating persisted LangGraph state.
- KV-cache-friendly deterministic tool ordering (`cache_friendly=True`) plus `prefix_hash` and `cache_prefix_stable` tracking in `AssemblyReport`.
- Optional `RequestCounter.char_estimate()` and lazy `RequestCounter.from_tiktoken()` constructors, plus `WorkingMemory` for structured cross-turn facts.

The recorded validation scope and results are summarized in the implementation guide. Detailed generated reports remain local and Git-ignored.

## Remaining boundary

Default accounting is estimated, not provider-billed token accounting. Provider answer quality, invoice savings, model latency, and comparative capability rankings remain unmeasured. Structured-output and real multimodal provider integration need separately validated adapters. These boundaries are described in the complete guide.

The validation and implementation history here is evidence from a local development run, not a claim of hosted CI or production deployment.
