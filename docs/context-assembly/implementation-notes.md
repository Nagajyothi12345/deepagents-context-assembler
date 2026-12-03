# Context Assembly Implementation Notes

The [implementation guide](guide.md) covers the extension, architecture, setup, integration, request flow, configuration, recovery, and validation boundaries.

## Original scope

The implementation scope was to add final-request accounting, task-dependent allocation, evidence ranking and deduplication, required-content preservation, recoverable shortening, and durable decision reports. The feature remains opt-in, preserves the existing harness path, and adds no required runtime dependency.

The implementation is based on `langchain-ai/deepagents` commit `0e76f59e1fd9df53ff5c5f55856a2ace0dc4ce26`, SDK version `0.7.40`. Upstream MIT attribution is retained.

## Delivered implementation

| Responsibility | Owner |
|---|---|
| Policy, materials, report contracts | `libs/deepagents/deepagents/context_assembly/models.py` |
| Complete visible-request counting | `libs/deepagents/deepagents/context_assembly/counting.py` |
| Task profiles, ranking, excerpts | `libs/deepagents/deepagents/context_assembly/selection.py` |
| Mandatory selection, allocation, admission, reports | `libs/deepagents/deepagents/context_assembly/planner.py` |
| Scoped originals, expiry, integrity, recovery | `libs/deepagents/deepagents/context_assembly/storage.py` |
| SDK request adaptation and recovery tool | `libs/deepagents/deepagents/middleware/context_assembly.py` |
| Main/subagent opt-in installation | `libs/deepagents/deepagents/graph.py` |
| Reproducible offline demonstration | `libs/deepagents/scripts/context_assembly_demo.py` |
| Behavior and regression coverage | `libs/deepagents/tests/unit_tests/context_assembly/` |

## Validation progression

The original plan specified 48 behavior cases. Edge-case review expanded that to 58. The public-use review expanded it to 75 and corrected tight required-evidence budgets, interleaved tool-call handling, reserved recovery names, storage argument validation, mutable preservation inputs, and blocking asynchronous preparation.

The recorded validation scope and results are summarized in the implementation guide. Detailed generated reports remain local and Git-ignored.

## Remaining boundary

Default accounting is estimated, not provider-billed token accounting. Provider answer quality, invoice savings, model latency, and comparative capability rankings remain unmeasured. Structured-output and real multimodal provider integration need separately validated adapters. These boundaries are described in the complete guide.

The validation and implementation history here is evidence from a local development run, not a claim of hosted CI or production deployment.
