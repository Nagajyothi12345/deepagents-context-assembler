# Deep Agents Dynamic Context Assembly

An experimental extension to [LangChain Deep Agents](https://github.com/langchain-ai/deepagents) that prepares each model request with explicit evidence selection, protected facts, input-budget admission, recoverable originals, and decision reports.

The extension is opt-in through `create_deep_agent(context_assembler=...)`. The surrounding agent harness comes from the upstream Deep Agents codebase; this context-assembly feature is a local contribution and is **not an official LangChain release** or part of the published `deepagents` package.

## Why it exists

Long-running agents accumulate conversation history, tool schemas, and external evidence. Sending everything can exceed a model's input limit; keeping only the beginning can remove the facts needed to answer a question. This extension builds and measures the complete outgoing request, preserves required input, selects optional evidence under a policy, and records what it included or omitted.

For example, a research comparison can require one finding from each source, retain those protected statements, and use remaining capacity for other relevant material. If required content cannot fit, the request is rejected before it reaches the model.

## What the extension adds

- **Request accounting and admission:** measure the rendered model request against a configured input budget.
- **Evidence selection:** choose task-relevant history and caller-supplied materials using deterministic profiles and ranking.
- **Protected content:** retain required facts and sources before optional material.
- **Recoverable originals:** store full source content in scoped SQLite artifacts before selecting or shortening it.
- **Decision reports:** persist selected candidates, omissions, counts, and reasons for review.
- **SDK integration:** install the middleware only when the application opts in; the existing agent path remains available without it.

The default counter estimates UTF-8 bytes; it is not a provider tokenizer or a billed-token meter. Use a validated provider-specific counter before making provider-token claims.

## Request flow

```mermaid
flowchart LR
    I[History, tools, and supplied materials] --> V[Validate supported request]
    V --> S[Select required and relevant context]
    S --> C[Measure complete request]
    C -->|Within budget| A[Persist report and send to model]
    C -->|Required input cannot fit| R[Reject before model call]
    S --> O[(Store original content for recovery)]
    A --> M[Model response or tool calls]
```

## Quick start

Requirements: Python 3.11 or later and [`uv`](https://docs.astral.sh/uv/).

```bash
cd libs/deepagents
uv sync --all-groups --frozen
uv run --no-sync python scripts/context_assembly_demo.py --out results/context-assembly
```

The demo uses deterministic fixtures and a fake chat model. It makes no provider call. The extension is not installed by `uv add deepagents` from PyPI; use this source checkout for the opt-in feature.

For application integration, configuration options, recovery behavior, examples, and troubleshooting, see the [complete implementation guide](docs/context-assembly/guide.md).

## Where the implementation lives

```text
libs/deepagents/deepagents/context_assembly/
├── models.py                 # Policy, material, result, and report contracts
├── counting.py               # Full-request counting contracts
├── selection.py              # Task profiles, ranking, and excerpts
├── planner.py                # Required selection, allocation, and admission
└── storage.py                # Scoped original-content and report storage

libs/deepagents/deepagents/middleware/context_assembly.py  # SDK adapter and recovery tool
libs/deepagents/deepagents/graph.py                        # Optional agent-factory integration
libs/deepagents/scripts/context_assembly_demo.py           # Offline end-to-end demonstration
libs/deepagents/tests/unit_tests/context_assembly/         # Extension behavior tests
```

This checkout retains the upstream Deep Agents monorepo and MIT license. The extension is based on upstream commit `0e76f59e1fd9df53ff5c5f55856a2ace0dc4ce26` (SDK version `0.7.40`). See the [architecture and research notes](docs/context-assembly/architecture-and-research.md) and [provenance record](docs/context-assembly/provenance.json).

## Validation and boundaries

The recorded local validation covered the extension tests, the SDK suite, sandbox checks, offline lock verification, packaging, and the offline example. The detailed reports are generated under the Git-ignored `libs/deepagents/results/` directory; they are not included in this source tree. Validation was local and does not establish hosted CI behavior or provider-specific answer quality.

The extension does not crawl or index documents, call an LLM provider by itself, guarantee better answers, or estimate billed tokens unless a validated provider-specific counter is supplied. SQLite artifacts are not encrypted, and application-controlled scopes do not replace authentication or authorization. Read the guide's [security and operational notes](docs/context-assembly/guide.md#17-operation-and-troubleshooting) before integrating it.

## License and attribution

MIT. The upstream Deep Agents license and attribution are retained. See [LICENSE](LICENSE) and the [upstream repository](https://github.com/langchain-ai/deepagents).
