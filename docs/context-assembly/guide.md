# Deep Agents with Dynamic Context Assembly

A technical guide to the context assembly extension, its architecture, usage, configuration, and validation boundaries.

**Status:** experimental extension implemented and tested locally. **Foundation:** LangChain's Deep Agents SDK, version `0.7.40`, upstream commit `0e76f59e1fd9df53ff5c5f55856a2ace0dc4ce26`. **License:** the upstream MIT license and attribution are retained. This extension is not an official LangChain release.

## Contents

1. [What the project does](#1-what-the-project-does)
2. [The problem it solves](#2-the-problem-it-solves)
3. [Upstream features and added capabilities](#3-upstream-features-and-added-capabilities)
4. [Architecture](#4-architecture)
5. [Repository structure](#5-repository-structure)
6. [A request from start to finish](#6-a-request-from-start-to-finish)
7. [Budgeting and counting](#7-budgeting-and-counting)
8. [Task profiles, ranking, and allocation](#8-task-profiles-ranking-and-allocation)
9. [Preservation and compression](#9-preservation-and-compression)
10. [Original storage and recovery](#10-original-storage-and-recovery)
11. [Reports and observability](#11-reports-and-observability)
12. [Install and run](#12-install-and-run)
13. [Integrate your application](#13-integrate-your-application)
14. [Configuration reference](#14-configuration-reference)
15. [Subagents and middleware](#15-subagents-and-middleware)
16. [Validation and measured results](#16-validation-and-measured-results)
17. [Operation and troubleshooting](#17-operation-and-troubleshooting)
18. [Public source distribution](#18-public-source-distribution)
19. [Limitations and further work](#19-limitations-and-further-work)
20. [Reading the implementation](#20-reading-the-implementation)

## 1. What the project does

This project combines the existing Deep Agents harness with an optional context assembler. The harness provides the agent loop and tools. The assembler decides which supplied evidence and older conversation turns will be sent in an individual model request, and checks that the final request fits a configured input budget under its declared counter.

It keeps required instructions and the active conversation intact, preserves explicitly marked facts, selects other evidence by deterministic relevance, stores originals before shortening or omitting them, and records its decisions. When required input cannot fit, it raises an error before calling the model.

The project is a Python SDK extension. An application can use it to build a research assistant, coding assistant, document comparison tool, or conversational agent. It does not itself provide a web interface, a document crawler, a vector database, a model service, or an automatically trained intelligence improvement.

### The main concepts

| Concept | Meaning |
|---|---|
| Agent harness | Deep Agents' construction of tools, middleware, subagents, and the agent graph. |
| Context | The information supplied to one model call: instructions, messages, evidence, schemas, and relevant request settings. |
| Material | A caller-supplied piece of evidence, or an internal candidate representing a history group or tool schema. |
| Assembly | Selecting full or shortened representations and constructing the outgoing request. |
| Admission | Accepting a request only when its measured input fits the configured limit. |
| Artifact | A stored original, addressed by a SHA-256 digest within an application-selected scope. |
| Report | A durable record of counts, selected representations, omissions, and their reasons. |

## 2. The problem it solves

A long-running agent may accumulate many messages, tool descriptions, documents, and remembered preferences. Passing everything can exceed the model's context window. Taking only the beginning can remove the exact measurements, constraints, or independent sources needed to answer correctly.

For example, a comparison task may need the evaluation method from each of two papers. Those methods may appear near the end of both documents. A simple prefix can keep pages of background while losing both methods. The application can instead identify each method as a protected fact and require both sources. The assembler then keeps those facts and their provenance, adds other evidence when space permits, and retains originals for recovery.

The improvement is concrete control and visibility over model input. It is not proof that every answer will improve. Marking the right required evidence and validating the model's final answer remain application responsibilities.

## 3. Upstream features and added capabilities

### 3.1 Existing Deep Agents foundation

The upstream project supplies the following features; this extension does not reimplement them:

- Agent construction through `create_deep_agent`, on LangChain's `create_agent` and the LangGraph runtime.
- Planning and task tools, filesystem tools, configurable backends, and conditional shell execution.
- Subagent delegation, skills, persistent-memory integrations, and human approval configuration.
- History summarization and tool-output offloading.
- Streaming, checkpointing, and runtime behavior through LangGraph and its configured integrations.
- Provider and model profiles, middleware customization, and tracing integrations.

Filesystem and shell capabilities depend on the selected backend and permissions. Persistence across process restarts depends on the application's checkpoint/store configuration. Installing this extension does not configure those services automatically.

### 3.2 The six implemented additions

| Addition | What was added | Practical benefit |
|---|---|---|
| Final-request budgeting | A complete rendered-request measurement with output reservation and a safety margin. | Avoids admitting input that exceeds the configured limit under the selected counter. |
| Task-dependent allocation | Four profiles, per-category quotas, borrowing, and optional hard caps. | Allows different tasks to spend space differently. |
| Evidence selection | Lexical ranking, caller priority, exact same-source deduplication, and required-source retention. | Reduces irrelevant repetition while keeping explicitly required sources. |
| Preservation | Required materials, exact protected strings, verbatim retention, atomic history turns, and tool-protocol checks. | Makes critical retention requirements explicit and testable. |
| Recoverable shortening | SQLite originals committed before projection, scoped digest references, expiry, and a bounded recovery tool. | Makes omitted original text accessible without placing all of it in every request. |
| Decision reporting | Per-attempt reports for successful assembly and planner budget rejection. | Explains what was included, excerpted, or dropped and why. |

The extension is opt-in. Existing `create_deep_agent(...)` behavior remains available when `context_assembler` is omitted. Installing the official package from PyPI does not install these source modifications.

## 4. Architecture

The project uses four layers:

```text
Application             Chooses model, permissions, evidence, scope, and policy
Deep Agents             Builds tools, backends, middleware, and subagents
LangChain               Builds and drives the model/tool agent abstraction
LangGraph               Executes graph state, streaming, checkpoints, interrupts
```

The new assembler participates at the model-request boundary:

```mermaid
flowchart TD
    A[Application request and authorized evidence] --> B[Deep Agents middleware]
    B --> C[Final context assembly middleware]
    C --> D[Validate request and reserve output]
    D --> E[Persist candidate originals]
    E --> F[Keep mandatory input and select evidence]
    F --> G{Final measured input fits?}
    G -->|No| H[Save rejected report and raise budget error]
    G -->|Yes| I[Save admitted report]
    I --> J[Model call]
    J --> K{Tool call?}
    K -->|No| L[Answer]
    K -->|Yes| M[Deep Agents tool execution]
    M --> B
    E --> S[(Scoped SQLite artifacts and reports)]
    S --> R[Bounded recovery tool]
    R --> M
```

The admission layer transforms only the outgoing request. It does not rewrite the persisted LangGraph conversation. Subsequent calls assemble again from the then-current request, so selecting evidence in one call does not permanently delete it from graph state.

The new artifact store is separate from the upstream filesystem backend, long-term-memory store, and checkpoint store. Each has a different purpose and must be configured separately.

## 5. Repository structure

The upstream monorepo layout is retained:

```text
.
├── README.md                         Extension overview and quick start
├── docs/context-assembly/            Project-specific technical documentation
│   ├── guide.md                      Full implementation guide
│   ├── architecture-and-research.md  Architecture and research notes
│   ├── implementation-notes.md       Implementation record
│   └── provenance.json               Upstream base and extension provenance
├── LICENSE                           Original MIT license and attribution
├── examples/                         Upstream examples
├── .github/                          Upstream CI and release infrastructure
└── libs/
    ├── ARCHITECTURE.md               Upstream runtime architecture
    ├── DEVELOPMENT.md                Shared development workflow
    ├── deepagents/                   Core SDK; extension lives here
    ├── code/                         Terminal coding agent
    ├── acp/                          Agent Client Protocol integration
    ├── evals/                        Evaluation infrastructure
    ├── talon/                        Runtime host
    └── partners/                     Provider and sandbox integrations
```

The extension is contained in the core SDK package:

```text
libs/deepagents/
├── pyproject.toml                    Dependencies and explicit package discovery
├── uv.lock                           Reproducible dependency resolution
├── Makefile                          SDK development and test commands
├── deepagents/
│   ├── __init__.py                   Exports ContextAssemblyMiddleware
│   ├── graph.py                      Optional context_assembler factory argument
│   ├── context_assembly/
│   │   ├── __init__.py               Public extension contracts
│   │   ├── models.py                 Policy, materials, reports, and budget error
│   │   ├── counting.py               Full-request and local text counter contract
│   │   ├── selection.py              Task inference, weights, rank, and excerpts
│   │   ├── planner.py                Required input, packing, admission, reports
│   │   └── storage.py                SQLite originals, scopes, expiry, and recovery
│   └── middleware/
│       └── context_assembly.py        SDK adapter, rendering, recovery tool, wrappers
├── scripts/
│   └── context_assembly_demo.py       Reproducible fixtures and SDK smoke execution
├── tests/unit_tests/context_assembly/
│   ├── conftest.py                   Test model, store, and request fixtures
│   ├── test_budget.py
│   ├── test_selection.py
│   ├── test_preservation.py
│   ├── test_storage.py
│   ├── test_middleware.py
│   ├── test_evaluation.py
│   ├── test_edge_cases.py
│   └── test_public_contracts.py       Additional public-use regression cases
└── results/                          Generated local data; ignored by Git
```

Counting, selection, planning, storage, and SDK adaptation have separate owners. No new required runtime dependency was introduced. The implementation uses the existing SDK dependencies and Python's standard library.

## 6. A request from start to finish

1. **The application constructs the agent.** It supplies a chat model, backend and permission configuration, an artifact store, materials or a material provider, an assembly policy, and optionally a provider-specific counter.
2. **The factory builds the graph.** With `context_assembler=guard`, the guard is placed at the final model-call position in supported SDK-built agent stacks.
3. **Upstream middleware prepares a request.** Memory, skills, summarization, tool visibility, and other configured behavior run according to the upstream stack.
4. **The guard validates its supported contract.** It rejects hidden structured-output injection, unsupported estimated multimodal input, malformed tool exchanges, and reserved-name collisions.
5. **Output capacity is reserved.** A supported generation-limit setting is added or reduced to the configured output reservation. An existing smaller setting is retained.
6. **Candidates are constructed.** Historical turns become atomic history candidates, tool schemas become verbatim tool candidates, and the application's external materials become evidence candidates.
7. **Originals are saved.** Every candidate's complete text is committed to scoped SQLite storage before lossy projection. This includes candidates later omitted.
8. **The complete candidate request is measured.** The counter sees rendered messages, system instructions, schemas, tool choice, and model settings. Category charges are measured separately.
9. **Required input is seeded.** The active turn, protected history, required tool schemas, required materials, and a material from each required source are retained. Protected facts seed a minimal representation before extra context is added.
10. **The task profile is selected.** The policy either specifies a profile or uses deterministic keyword inference from the latest user question.
11. **Optional space is allocated.** Candidates are ranked, checked against category quotas, and considered as full text or excerpts. A second pass redistributes unused capacity. Hard caps continue to apply.
12. **The final request is checked and reported.** An admitted report is saved before the model handler runs. An unsatisfiable planner budget produces a saved rejected report and raises `ContextBudgetError`.
13. **The model responds or requests tools.** Tool results enter normal graph state. A recovery call retrieves a bounded part of a stored original; the next model request is assembled and checked again.

If a validation error occurs before the planner, or a storage/counter callback fails, no admitted request is sent. These failures do not necessarily produce an assembly report. The report system is not a general request/error logging service.

## 7. Budgeting and counting

### 7.1 Budget equation

```text
input_limit = context_window - output_reserve - safety_margin
```

For example, a configured window of 32,000 units, output reservation of 4,000, and safety margin of 1,000 leaves 27,000 units for measured input. This is an illustrative configuration, not a measured model capacity.

Admission requires:

```text
measured final request <= input_limit
```

The limit applies to the full rendered request under the declared counter. It is not just a sum of document lengths. Category costs are standalone representation charges; with a nonadditive tokenizer, their sum need not equal the complete request count.

### 7.2 Default counter

`RequestCounter()` uses canonical JSON serialization and counts its UTF-8 bytes. Reports identify it as `canonical-utf8-bytes` with `counting_mode="estimate"`.

**These units are not provider tokens.** The default is useful for reproducible offline checks and local input control. It does not certify a provider's context-window accounting, invoice, hidden framing, image cost, or reasoning budget. Report fields ending in `_tokens` carry the declared counter's units, even in estimate mode.

### 7.3 Provider-specific accounting

An application can supply:

```python
counter = RequestCounter(
    text_counter=count_text_for_your_adapter,
    request_counter=count_complete_request_for_your_adapter,
    name="validated-adapter-counter-v1",
    mode="provider",
)
```

Both functions must return nonnegative integers. `request_counter` receives the actual `ModelRequest` and must account for the supported provider framing, messages, schemas, and other charged inputs. The text counter should use consistent units for category charges and excerpt targets.

This is a callback contract, not a built-in certification service. Provider mode requires an explicit full-request callback but cannot prove that a caller's callback is correct. Validate it against the chosen adapter/provider before claiming a provider-token guarantee. Hidden transformations inside a custom model adapter remain outside an unvalidated counter's assurance.

### 7.4 Generation settings

The default output-limit keyword is `max_tokens`. The guard also supports configuring `max_completion_tokens` or `max_output_tokens` for adapters that require them. It retains an already specified smaller limit and rejects conflicting aliases or nonpositive limits. Other model settings are retained and included in the visible request representation.

## 8. Task profiles, ranking, and allocation

### 8.1 Task profiles

The implementation uses the following first-pass weights:

| Profile | Documents | Memory | History | Tools |
|---|---:|---:|---:|---:|
| Research | 60% | 15% | 10% | 15% |
| Conversation | 10% | 30% | 45% | 15% |
| Debugging | 20% | 10% | 20% | 50% |
| Balanced | 35% | 20% | 25% | 20% |

These are policy defaults, not benchmark-derived optimal percentages. Mandatory costs are accounted for first; the remaining capacity is distributed by profile. Unused quotas can be borrowed in a second pass.

Automatic inference checks explicit terms such as `debug`, `error`, `paper`, `compare`, `remember`, and `earlier`. Debugging terms take precedence, followed by research terms, then conversation terms. An explicit `policy.task` avoids inference. Profile inference is intentionally simple and should not be treated as a multilingual intent model.

### 8.2 Candidate ranking

The ranking score combines caller priority and normalized query-term overlap:

```text
score = priority + |query_terms intersect material_terms| / max(|query_terms|, 1)
```

The implementation lowercases terms and extracts word tokens of at least three characters. Ordering is deterministic. It uses no embedding service, reranking model, paid API, or training step.

Exact duplicate removal applies to candidates with the same kind, source, and original text. Matching text from two independent sources remains separate. Mandatory requirements take precedence over dropping duplicates.

### 8.3 Soft quotas and hard caps

A quota is a first-pass target. A hard category cap is a limit on standalone category charges even when other categories have unused capacity. A required item that cannot satisfy a hard cap causes a budget error rather than quietly losing its required facts.

The `tool` category includes visible tool schemas and external materials explicitly marked `kind="tool"`. Active tool-call results are part of the mandatory active history group; this extension does not silently shorten those results. Upstream offloading may run before the final guard.

Selection is a heuristic packing procedure, not an optimal knapsack solver. It tries full text, then bounded extractive alternatives. A supplied source with no useful short representation can remain too large. For important large materials, provide exact protected facts, smaller authorized materials, or an appropriate budget.

## 9. Preservation and compression

### 9.1 What is always retained

- The system message presented to this middleware.
- The most recent human turn and its following active exchange.
- Historical groups containing system messages, supported media, or explicit `context_required` flags.
- Required tool schemas, including the artifact recovery tool and any forced tool.
- Required materials and a selected material for each configured required source.

History is grouped by human turns. Old exchanges are included or omitted atomically, so a tool result cannot be retained separately from its calling exchange. Tool results must immediately follow their pending calls; orphan, duplicated pending, interleaved, or unanswered calls are rejected.

### 9.2 Material preservation controls

| Setting | Meaning |
|---|---|
| `required=True` | A representation of the material must be retained. |
| `protected=("exact fact", ...)` | Every retained excerpt must contain these exact original strings. It does not by itself make the material required. |
| `verbatim=True` | Whenever retained, the complete original text must be retained. It does not by itself make the material required. |
| `required=True, verbatim=True` | The complete material is mandatory. |
| `required_sources=(...)` on policy | At least one material from each listed source must be retained. |

Use these controls for measurements, identifiers, constraints, and facts that must survive. The assembler validates that each protected string occurs in the original. It does not automatically discover all important facts.

### 9.3 How excerpts work

Compression is extractive: protected strings and selected original sentences are used rather than model-generated summaries. The planner starts required protected items with their protected facts and then attempts to add richer representations within the budget. It can try shorter alternatives when a larger excerpt does not fit.

Excerpted evidence includes the source, material ID, artifact digest, and a recovery instruction. Extracting exact strings does not guarantee preservation of every qualification, relationship, negation, or surrounding interpretation. Future questions may need the original.

To protect an old conversation turn, set a message's additional metadata:

```python
message = HumanMessage(
    "Use the original identifiers in every result.",
    additional_kwargs={"context_required": True},
)
```

This protects the entire history group containing that message. It can therefore increase the mandatory budget substantially.

## 10. Original storage and recovery

### 10.1 Storage model

`ContextArtifactStore` stores originals and reports in a local SQLite file. Its tables are:

| Table | Fields | Purpose |
|---|---|---|
| `artifacts` | `scope`, `id`, `content`, `expires` | Original candidate text, keyed by scope and digest. |
| `reports` | `scope`, `id`, `body` | Serialized decision reports, keyed by scope and report ID. |

The application chooses the path and scope. The model cannot choose another scope through the recovery tool. The same file can hold multiple namespaces, but namespace checks are application storage behavior, not a substitute for authenticating users or controlling filesystem access.

Writes use per-operation database connections and transactions. Original text is committed before selection. Rewriting identical content in the same scope refreshes its lifetime. The default lifetime is 86,400 seconds, or 24 hours. Reads do not renew it. Reports remain after artifact expiry and pruning.

### 10.2 Recovery API

Application code can access:

```python
artifact_id = store.put("First line\nSecond line")
complete_original = store.get(artifact_id)
second_line = store.slice(artifact_id, start_line=2, lines=1)
expired_count = store.prune()
```

`get` returns the full original and verifies SHA-256. It raises `ArtifactUnavailableError` for absent, expired, or out-of-scope content and `ArtifactIntegrityError` for corrupt content. `get` is an application API, not a bounded model tool.

The registered model tool is:

```text
recover_context_artifact(artifact_id, start_line=1, lines=10)
```

It permits 1–100 lines and at most 4,096 UTF-8 bytes per response. An oversized range raises an error requesting a narrower range; it is not silently clipped. A single oversized line may require application-side chunking, since the model tool slices lines rather than byte offsets.

The tool name is reserved, and the recovery schema remains required even if mistakenly listed as optional. Existing unrelated tools cannot replace it. Recovery can survive a process restart when the application reopens the same database and scope before expiry.

### 10.3 Data handling

New database files are created with private permissions, and newly created parent directories use a private mode where supported by the operating system. Existing directory permissions are not rewritten. The file is not encrypted by this extension.

Evidence is inserted as a named human message with provenance. Its text is not sanitized or made safe merely by that envelope; the extension does not prevent prompt injection. Backend authorization and the application's treatment of untrusted text remain necessary.

Only provide authorized evidence. Use an application-controlled scope per appropriate user/session boundary. Do not put credentials or private content into material IDs or source names; they appear in reports. Artifact hashes are deterministic and should not be treated as secret authentication tokens.

Keep original databases, journals, generated receipts, environments, and credentials out of public distributions. The examples write under the Git-ignored SDK `results/` directory. Storage retention and report retention are separate operational decisions.

## 11. Reports and observability

An `AssemblyReport` identifies one planner attempt and contains:

- Report ID and scope.
- Task profile and counter name/mode.
- Input limit, original count, final count, output reserve, and safety margin.
- Per-category quotas and selected category charges.
- A decision for each candidate: ID, source, kind, action, reason, original digest, and original/selected charges.
- Status: `admitted` or `rejected` for a planner budget error.

Actions are `included`, `excerpted`, or `dropped`. Reasons distinguish required retention, ranked allocation, redistributed capacity, exact duplicates, and budget limits.

Application access:

```python
recent_reports = store.reports(limit=10)
report_body = store.report(recent_reports[0]["id"])
```

The middleware also accepts `on_report=callback`. The callback runs after successful report persistence and before the model handler. A callback failure prevents that model call; it is not silently ignored. In asynchronous calls, preparation and the callback run in a worker thread.

Reports omit the original text field, but caller-controlled IDs and sources can still reveal information. A rejected report can describe a partial attempted selection; it does not mean that any part of that request reached the model.

## 12. Install and run

### 12.1 Requirements

The SDK declares Python `>=3.11,<4.0`. Use `uv` for dependency management and `make` for the package's standard workflow. This local validation used Linux and Python 3.12; it did not establish a fresh cross-platform or multi-Python test matrix.

Start from the root of this source checkout:

```bash
cd libs/deepagents
uv sync --all-groups --frozen
```

This creates the SDK environment inside the package. There is no root Python project to install. No new runtime dependency was added by the context extension.

### 12.2 Credential-free demonstration

Run from `libs/deepagents`:

```bash
uv run --no-sync python scripts/context_assembly_demo.py --out results/context-assembly
```

The demo runs four deterministic fixtures and an actual SDK graph invocation using a fake chat model. It makes no LLM provider call. It prints JSON and saves:

```text
results/context-assembly/
├── artifacts.sqlite
├── comparison.json
├── compare_sources.report.json
├── debug_output.report.json
└── remember_preference.report.json
```

The deliberate overflow rejection has no admitted per-case JSON file; its rejected planner report is retained in the database. Repeated runs add receipts and renew stored originals. Report IDs and local timings vary between runs.

### 12.3 Build for local installation

```bash
uv build --wheel --out-dir results/dist
```

The wheel includes `deepagents.context_assembly` and the middleware. Explicit package discovery excludes top-level generated results, tests, and scripts from installation. The wheel remains a modified development build under the existing upstream distribution name/version; it is not an official release or a separately registered package.

## 13. Integrate your application

### 13.1 Construct an agent

The following complete factory accepts an already configured LangChain chat model. This avoids hard-coding a provider, model ID, credential, or billing account into the project.

```python
from langchain_core.language_models import BaseChatModel
from deepagents import ContextAssemblyMiddleware, create_deep_agent
from deepagents.context_assembly import (
    AssemblyPolicy,
    ContextArtifactStore,
    ContextMaterial,
    RequestCounter,
)


def build_agent(model: BaseChatModel):
    store = ContextArtifactStore(
        "results/my-application.sqlite",
        scope="user-123/session-1",
        ttl_seconds=86400,
    )
    materials = [
        ContextMaterial(
            id="paper-a",
            content="Background. Paper A uses a held-out test set.",
            source="paper-A",
            required=True,
            protected=("Paper A uses a held-out test set.",),
        ),
        ContextMaterial(
            id="paper-b",
            content="Background. Paper B uses five-fold cross-validation.",
            source="paper-B",
            required=True,
            protected=("Paper B uses five-fold cross-validation.",),
        ),
    ]
    guard = ContextAssemblyMiddleware(
        policy=AssemblyPolicy(
            context_window=100000,
            output_reserve=4000,
            safety_margin=1000,
            task="research",
            required_sources=("paper-A", "paper-B"),
            category_caps={"document": 20000},
        ),
        store=store,
        materials=materials,
        counter=RequestCounter(),
    )
    agent = create_deep_agent(
        model=model,
        system_prompt="Compare supplied evidence and identify its sources.",
        context_assembler=guard,
    )
    return agent, store
```

The example's limits use default estimate units, not a real model's advertised token capacity. Replace the counter and validate the adapter before making provider-token claims. Use the output keyword accepted by your model adapter. Authorize the chosen backend and tools according to your application's requirements.

### 13.2 Invoke synchronously or asynchronously

```python
agent, store = build_agent(configured_chat_model)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Compare the evaluation methods."}]
})
print(result["messages"][-1].text)

# In an async application:
result = await agent.ainvoke({
    "messages": [{"role": "user", "content": "Compare the evaluation methods."}]
})
```

`configured_chat_model` represents your initialized model. Live calls can incur provider costs. Preparation is synchronous for `invoke` and offloaded with `asyncio.to_thread` for `ainvoke`; the model handler is awaited normally. Context variables propagate into the worker. Counters, synchronous evidence providers, and callbacks must support worker-thread execution and concurrent calls if the application uses them concurrently.

### 13.3 Supply evidence per request

Instead of a fixed list, pass a synchronous material provider:

```python
from langchain.agents.middleware.types import ModelRequest


def materials_for_request(request: ModelRequest) -> list[ContextMaterial]:
    question = next(
        (message.text for message in reversed(request.messages)
         if message.type == "human"),
        "",
    )
    return [
        ContextMaterial(
            id="task-note",
            content=f"The current question is: {question}",
            source="application/request-note",
            kind="memory",
        )
    ]


# Pass materials=materials_for_request when constructing the guard.
```

A production provider can call your authorized retrieval system and return its results. Retrieval, authorization, document parsing, and tenant selection belong to the application. An async coroutine is not accepted as the material provider; bridge it outside this synchronous provider contract.

Do not change a shared guard's materials or scope to switch between users. Construct appropriately scoped guards/stores or use a correctly scoped application boundary. By default, SDK-built subagents inherit the guard, including its material-provider behavior.

### 13.4 Handle a budget rejection

```python
from deepagents.context_assembly import ContextBudgetError

try:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
except ContextBudgetError as error:
    recent = store.reports(limit=1)
    # Return an actionable application error or revise the supplied evidence.
    # Do not silently remove required facts and retry with a different contract.
    print(str(error), recent)
```

The latest report is useful in a single-request example. In concurrent applications, use report callbacks and application request correlation rather than assuming the newest receipt belongs to a particular request.

## 14. Configuration reference

### 14.1 `AssemblyPolicy`

| Field | Default | Meaning |
|---|---|---|
| `context_window` | Required | Total configured accounting capacity. |
| `output_reserve` | `1024` | Positive capacity held for generation. |
| `safety_margin` | `256` | Extra capacity withheld from input. |
| `task` | `"auto"` | `research`, `conversation`, `debugging`, `balanced`, or `auto`. |
| `category_caps` | Empty mapping | Optional hard charges for `document`, `memory`, `history`, `tool`. |
| `required_sources` | Empty tuple | Sources requiring at least one retained material. |
| `max_materials` | `256` | Maximum combined external, history-group, and tool-schema candidates. |

The policy rejects invalid integer budgets, unsupported profiles/categories, and a nonpositive remaining input budget. Category mappings and source lists are copied so later caller mutation does not change preservation requirements.

### 14.2 `ContextMaterial`

| Field | Default | Meaning |
|---|---|---|
| `id` | Required | Unique candidate ID within one request. |
| `content` | Required | Complete original text. |
| `source` | Required | Provenance label; application-controlled. |
| `kind` | `"document"` | Allocation category. |
| `priority` | `0.5` | Caller priority from 0 to 1. |
| `required` | `False` | A representation is mandatory. |
| `protected` | Empty tuple | Exact strings required in every retained excerpt. |
| `verbatim` | `False` | If retained, use complete original text. |

IDs must not begin with the internal `history/` or `tool/` prefixes. Protected strings are copied and validated against the original. IDs and sources are provenance claims from the application; the assembler does not verify external source authenticity.

### 14.3 `ContextAssemblyMiddleware`

| Parameter | Default | Meaning |
|---|---|---|
| `policy` | Required | Admission and preservation policy. |
| `store` | Required | Explicit scoped artifact/report database. |
| `materials` | Empty sequence | Fixed evidence or synchronous per-request provider. |
| `counter` | Estimate counter | Full-request and local text accounting. |
| `optional_tools` | Empty sequence | Tool names whose schemas may be omitted; recovery remains required. |
| `on_report` | `None` | Callback after persistence and before execution. |
| `output_parameter` | `"max_tokens"` | Supported adapter generation-limit keyword. |

A forced named/native tool stays required. Tool visibility affects what the model sees; it does not grant or revoke backend authorization.

## 15. Subagents and middleware

Use `create_deep_agent(context_assembler=guard)` for normal integration. The factory moves the chosen guard to the final position after the supported prompt and tool mutations. An explicit per-agent assembler overrides an inherited one; multiple guards in one stack are rejected.

| Agent type | Installation behavior |
|---|---|
| Main SDK-built agent | Installs the configured guard. |
| SDK-built general-purpose subagent | Inherits the keyword-configured guard. |
| Declarative SDK-built subagent | Inherits the guard unless its middleware supplies an explicit guard. |
| Already compiled subagent | Must install its guard at its own construction boundary. |
| Remote/async external graph | Must implement and validate admission in that external graph. |

Passing a guard only inside the main agent's generic `middleware=` list does not provide the same explicit inheritance contract as the `context_assembler=` keyword.

Upstream memory/skill system injections are counted and treated as fixed trusted instructions. They are not moved into the adaptive `memory` quota. Supply separate adaptive memory evidence through `ContextMaterial(kind="memory")` when appropriate. Large mandatory system context can therefore cause a rejection.

Upstream summarization and offloading can transform history before the guard receives it. The extension stores originals of its received candidates, not an automatic archive of everything that existed before upstream transformations. The application should retain upstream history/offloaded artifacts according to its own persistence requirements.

## 16. Validation and measured results

### 16.1 What is tested

The extension tests cover budget enforcement, complete visible-request charges, generation limits, task allocation, hard caps, independent sources, duplicate handling, exact preservation, history immutability, protocol validity, storage persistence, expiry, corruption, scope isolation, concurrency, sync/async wrappers, SDK subagents, and actual recovery-tool execution.

The public-use review added regression cases for minimal protected facts, tighter excerpt budgets, interleaved tool calls, recovery-name collisions, mandatory recovery visibility, integer storage bounds, immutable preservation inputs, and event-loop responsiveness with propagated context variables.

The validation commands are owned by the SDK `Makefile`:

```bash
# From libs/deepagents
make lint
make test TEST_FILE=tests/unit_tests/context_assembly PYTEST_EXTRA='-n 2 -q' COV_ARGS=''
make test TEST_FILE=tests/unit_tests PYTEST_EXTRA='-n 2 -q' COV_ARGS=''
uv lock --check --offline
uv build --wheel --out-dir results/dist
```

The existing CI workflow selects changed SDK files and runs the SDK unit suite, which automatically discovers this test directory. No second overlapping CI workflow was added. Local checks do not prove that GitHub-hosted CI has run or passed.

### 16.2 Fresh validation status

<!-- validation-status:start -->
Validated locally on 2026-11-19 with Linux and Python 3.12.13.

| Check | Result |
|---|---|
| Full SDK unit suite | 3,875 passed; 115 skipped; 3 expected failures; 3,993 collected. |
| Additional sandbox and extension run | 188 passed: 113 previously skipped sandbox cases plus all 75 extension cases. |
| Combined unique test cases | **3,988 passed; 2 skipped; 3 expected failures**, after deduplicating repeated test IDs. |
| Extension coverage | **93.43%** statement coverage (469/502 statements). |
| Formatting, lint, types | Passed through `make lint`. |
| Lockfile | `uv lock --check --offline` passed. |
| Wheel | Built successfully; direct wheel imports verified; no generated databases/results included. |
| Guide examples | Eight Python blocks compiled; table-of-contents anchors checked; application factory executed through the SDK with a fake model. |

The remaining two skips require native Windows pipe handles. The three existing expected failures concern shared StoreBackend route isolation (two cases) and callback forwarding to subagents (one case, upstream issue #2315). They were not repaired by this extension review.

The additional run used:

```bash
RUN_SANDBOX_TESTS=true make test \
  TEST_FILE='tests/unit_tests/test_local_sandbox_operations.py tests/unit_tests/context_assembly' \
  PYTEST_EXTRA='-n 2 -q' COV_ARGS=''
```

These totals are observed local SDK evidence. They do not cover every monorepo package, hosted provider integration, or operating system.
<!-- validation-status:end -->

Generated local reports, logs, coverage data, source inventory, and wheel verification are under `libs/deepagents/results/`. They are excluded from public source archives because that directory can also contain original user evidence. The counts here are a dated local result, not a permanent guarantee for future dependencies or platforms.

### 16.3 Offline demonstration

The demo compares retention in assembled evidence against a deliberately simple document-prefix baseline. It also measures full and assembled request size using the declared estimate counter. Three fixtures are admitted; one impossible verbatim requirement is rejected before model execution.

<!-- demo-results:start -->
| Fixture | Full request estimate | Assembled estimate | Input limit | Protected facts retained | Prefix baseline retained |
|---|---:|---:|---:|---:|---:|
| compare_sources | 153081 | 1249 | 10744 | 2/2 | 0/2 |
| debug_output | 69886 | 974 | 7744 | 1/1 | 0/1 |
| remember_preference | 54901 | 984 | 7744 | 1/1 | 0/1 |
| mandatory_overflow | Unsatisfiable mandatory input | Rejected | 7744 | No model call | Not applicable |

All four protected facts in the admitted fixtures survived. The comparison JSON records local assembly timing per fixture; it is not provider latency. The real SDK smoke execution completed with one admitted request and no LLM provider call.
<!-- demo-results:end -->

The baseline is document-only prefix retention, not a competitive retrieval system or an LLM answer evaluator. The full input and assembled input are measured under the same local counter, but the prefix baseline does not model provider framing or prove an equally sized production request. Timings cover local assembly only.

The SDK smoke invocation uses a fixed fake answer to prove graph construction and execution. It does not measure factual answer quality. There are no measured provider invoices, live model latency results, or capability rankings in this project.

## 17. Operation and troubleshooting

| Symptom | Meaning and action |
|---|---|
| `ContextBudgetError` | Fixed input, protected requirements, or hard caps cannot be satisfied by the planner. Inspect the receipt, reduce optional evidence, revise explicit requirements deliberately, or increase a validated budget. |
| Required source absent | The material provider did not return that source. Check retrieval and source labels. |
| Duplicate/reserved material IDs | Use unique application IDs without `history/` or `tool/` prefixes. |
| Structured-output rejection | V1 rejects schema/tool injection outside its counter contract. A separately validated adapter is required before enabling this combination. |
| Estimated media rejection | Supply a provider-validated counter before admitting media. Real multimodal provider behavior was not tested here. |
| Orphan/interleaved/unanswered tool call | Repair the application or adapter's message sequence; do not remove arbitrary messages to bypass the check. |
| Recovery unavailable | Verify database path, application scope, artifact digest, and expiry. |
| Recovery range too large | Request fewer lines. If one line exceeds the tool bound, use application-side chunking. |
| Digest mismatch | Stored original content changed or is corrupt. Investigate storage integrity. |
| SQLite contention | A connection can wait up to 30 seconds. Reconsider concurrency/storage design if a single local SQLite file becomes a service bottleneck. |
| Too many materials | The limit includes history groups and tools, not just documents. Bound retrieval upstream and avoid unbounded candidate lists. |
| Unknown model output keyword | Configure the supported output parameter and validate the model adapter. |
| No extension after PyPI install | Install this source checkout or its local development wheel; the official release lacks these modifications. |

For a hosted application, add authentication, scope selection, input-size limits, backend authorization, storage lifecycle controls, request correlation, and provider monitoring at the application boundary. The extension does not implement a hosted service or a complete tenant security system.

## 18. Public source distribution

### 18.1 What to present publicly

Describe this as an experimental context assembly extension to Deep Agents. Attribute the upstream project, retain its license notices, and identify the base commit. Explain the six additions, supported boundaries, actual validation scope, and reproducible demonstration. Use this guide as the central explanation linked from the README.

The upstream logo, badges, links, package name, and release files remain upstream assets. The README extension notice identifies the modified tree. Do not imply LangChain endorsement or claim that PyPI download counts/badges measure adoption of this extension.

### 18.2 What belongs in the source release

Include source code, tests, the demo script, manifests/lockfiles, documentation, provenance, and licenses. Exclude `.git` internals, `.venv`, caches, generated databases, receipts containing private metadata, credentials, logs, and local build output.

Use a public source archive or a reviewed Git diff as the handoff artifact. The prepared source archive under `libs/deepagents/results/public-source/` is a local distribution artifact. Creating it does not publish the repository or upload data.

### 18.3 Source sharing versus package publishing

Sharing a fork's source is different from publishing a package under the upstream `deepagents` name. This pass keeps the upstream name and version for compatibility and does not create a separate PyPI identity. Before a separately branded package release, choose and validate its name, versioning, package metadata, dependencies, support policy, and upgrade strategy.

The monorepo retains upstream CI/release workflows. Review repository-specific permissions, secrets, automated release jobs, and branding before enabling them in a new fork. Do not configure public release credentials merely to share source. Existing workflow files are not evidence of hosted CI success for these changes.

Commit, push, public repository creation, and release publication are separate actions. None is performed by the local preparation described here.

## 19. Limitations and further work

### Current boundaries

- Default accounting is an estimate; there is no built-in exact provider wire/token adapter.
- Hidden structured-output injection is rejected. Multimodal admission needs a caller-validated counter, and real multimodal provider execution was not evaluated.
- Relevance is lexical, not semantic reranking. Selection is heuristic rather than globally optimal.
- Protected facts must be supplied correctly. Excerpts can change meaning by losing context even when strings survive.
- The active exchange and fixed system context can be too large; mandatory content is not silently shortened to force success.
- The extension does not implement document parsing, crawling, vector retrieval, automatic long-term-memory generation, or service authentication.
- SQLite originals are unencrypted, and reports have no automatic expiration. The application controls lifecycle and privacy.
- Async preparation uses a thread. Canceling an awaiting call cannot forcibly stop an already running Python worker; persistence may finish even when no model handler is executed.
- Already-compiled and external graphs need their own integration.
- Offline retention tests do not establish model answer quality, provider costs, production throughput, or superiority over other agent systems.

### Useful next measurements

1. Implement one provider adapter with validated request accounting and integration tests.
2. Evaluate final-answer correctness on representative tasks with a reproducible grader and human review.
3. Measure actual API usage, costs, latency distributions, and concurrency behavior.
4. Compare against upstream summarization and other context strategies on the same tasks, models, input budgets, and scoring rules.
5. Evaluate semantic reranking or alternative packing only when those measurements show a useful benefit.
6. Add structured-output or multimodal adapters with explicit complete-request accounting tests before relaxing rejection.

These are proposed follow-up items, not completed capabilities. The project should be described by its implemented behavior and measured evidence rather than as the universally most capable agent.

## 20. Reading the implementation

A practical reading order is:

1. `libs/ARCHITECTURE.md`: understand the existing Deep Agents, LangChain, and LangGraph layers.
2. `deepagents/context_assembly/models.py`: learn the policy, materials, and report contract.
3. `deepagents/context_assembly/counting.py`: understand exactly what the selected counter measures.
4. `deepagents/context_assembly/selection.py`: inspect task profiles and extractive ranking.
5. `deepagents/context_assembly/planner.py`: follow mandatory seeding, packing, caps, and final admission.
6. `deepagents/context_assembly/storage.py`: follow original persistence, scope checks, expiry, and recovery.
7. `deepagents/middleware/context_assembly.py`: see how SDK messages, tools, evidence, and output settings become a final request.
8. `deepagents/graph.py`: find `context_assembler` installation in main and SDK-built subagent stacks.
9. `scripts/context_assembly_demo.py`: reproduce the end-to-end offline behavior.
10. `tests/unit_tests/context_assembly/`: inspect the behavioral cases and failure boundaries.

Paths in steps 2–10 are relative to `libs/deepagents`. The existing monorepo development guide remains authoritative for its normal `uv`, `make`, lint, test, and release workflow.
