# Deep Agents Dynamic Context Assembler — Project Deep Dive

This document explains the extension, its research rationale, request flow, and the scope of recorded local validation. Read it with the [implementation guide](guide.md) for setup, configuration, integration, and troubleshooting.

## At a glance

| Question | Answer |
|---|---|
| What is this repository? | A local source checkout of the Deep Agents monorepo with a custom, optional context-assembly extension inside its `deepagents` SDK package. |
| What does the extension do? | It reshapes the information in an outgoing model request to fit a declared input budget while preserving required context, storing the originals, and recording what was selected or omitted. |
| Is the feature in official Deep Agents releases? | No. The extension is a local experimental fork change. It is not part of the official PyPI `deepagents` package. |
| How is it activated? | Pass a `ContextAssemblyMiddleware` instance through `create_deep_agent(context_assembler=...)`. Omitting the option retains the normal factory path. |
| Does it train or fine-tune a model? | No. It deterministically assembles request context at inference time. |
| What does the default budget count? | UTF-8 bytes in canonicalized request JSON, explicitly labelled an estimate. It does not count provider tokens or billed usage. |
| Was a paid/live provider evaluated? | No. The saved demo and SDK smoke run are offline; a provider quality, billing, or latency comparison was not run. |
| Was this pushed or published? | The current checkout contains uncommitted local changes and ignored generated artifacts. No commit, push, package publication, or remote deployment is recorded. |

## 1. What problem it addresses

An agent request can contain instructions, a long conversation, tool schemas, tool-call/result pairs, retrieved documents, memories, and the latest question. Sending all available context can exceed a model's input capacity. Cutting a simple prefix can remove the most useful evidence—especially facts appearing late in independent documents—while retaining unhelpful background.

The extension introduces a final request-admission step. The application supplies evidence and its requirements. The assembler decides which representations to send on this model call, verifies the result against a configured counter and limit, and writes a report. It does **not** decide whether the application supplied the right evidence, whether an answer is true, or whether an external provider's invoice matches its estimate.

The motivating comparison scenario uses two independent sources that each contain a required fact near the end. The offline fixture reports that its deterministic selection retained both required facts while its deliberately simple prefix baseline retained neither. This demonstrates the fixture's preservation behavior; it is not a general benchmark of retrieval or model answer quality.

## 2. Upstream foundation versus local work

The base checkout records `langchain-ai/deepagents` commit `0e76f59e1fd9df53ff5c5f55856a2ace0dc4ce26`, SDK version `0.7.40`, in [provenance record](provenance.json). The upstream license and attribution are retained. The monorepo already includes the Deep Agents SDK plus adjacent packages for a terminal coding agent, ACP integration, evaluation infrastructure, Talon runtime, provider/sandbox partners, and examples.

Deep Agents already provides the agent construction and execution foundation: middleware stacks, tools and backends, subagents, skills, memory integrations, streaming, and graph execution through its LangChain/LangGraph stack. It also has its own history summarization and tool-output offloading mechanisms. The local extension addresses an additional concern: controlling the complete **outgoing model request** after supported SDK middleware has prepared it.

The extension is not a replacement for the SDK's agent loop, memory, checkpointing, document search, application authorization, provider, or evaluation service. It does not crawl documents or discover evidence on its own. The host application remains responsible for evidence choice, permissions, scope, counter correctness, model configuration, and answer review.

### Local code changes

The current source diff identifies these tracked changes:

- `libs/deepagents/deepagents/graph.py`: add an optional keyword-only `context_assembler` factory argument; install it in the main SDK-built agent stack and SDK-built subagent stacks.
- `libs/deepagents/deepagents/__init__.py` and `middleware/__init__.py`: expose the middleware from the SDK package.
- `libs/deepagents/pyproject.toml`: explicitly discover the `deepagents` package tree so the new subpackage is present in a built wheel.
- Root `README.md`: add an entry point that labels the extension experimental, optional, local, and absent from the official PyPI release.
- `.gitignore`: exclude local generated extension results.

The current untracked additions include the new `context_assembly` package, the middleware adapter, a demo script, and its dedicated unit-test suite. They are visible in `git status`; they have not been committed.

## 3. The extension architecture

The implementation separates policy/data contracts, counting, selection, planning, persistence, and SDK integration:

```text
Application
  supplies query, authorized materials, scope, policy, model, and counter
       ↓
Deep Agents middleware stack
  prepares instructions, messages, tools, and other supported request settings
       ↓
ContextAssemblyMiddleware (final model-request boundary)
  validates supported request shape and tool protocol
  stores original candidate text
  selects required and optional material
  constructs final ModelRequest
  measures complete rendered request and checks budget
       ↓ admitted                         ↓ rejected
durable report → model handler        durable rejection report → error
       ↓
normal tool/agent execution; each next model request is assembled again
```

The middleware transforms a request passed to a model handler; it does not rewrite the persisted LangGraph state or delete older content from the conversation history. Later model calls assemble again from their own request. This distinction matters: omitted text can still exist in graph state and in the artifact store.

### File ownership in the extension

| File | What it owns |
|---|---|
| `libs/deepagents/deepagents/context_assembly/models.py` | Frozen `ContextMaterial`, `AssemblyPolicy`, `Decision`, and `AssemblyReport` contracts, supported material kinds/task labels, validation, and `ContextBudgetError`. |
| `libs/deepagents/deepagents/context_assembly/counting.py` | Canonical request rendering and `RequestCounter`, including validation of counter callback results and the explicit estimate/provider label. |
| `libs/deepagents/deepagents/context_assembly/selection.py` | Lexical term extraction, deterministic task-profile inference, category quotas, relevance ranking, and extractive sentence selection. |
| `libs/deepagents/deepagents/context_assembly/planner.py` | Required-selection rules, budget seeding, category caps/quotas, packing, deduplication, final admission, rejection, and decision-receipt construction. |
| `libs/deepagents/deepagents/context_assembly/storage.py` | Scoped SQLite originals and reports, content digest validation, bounded slice recovery, expiry, pruning, and report lookup. |
| `libs/deepagents/deepagents/middleware/context_assembly.py` | SDK adapter: request validation, candidate construction from history/tool schemas/application materials, message/tool-protocol checks, request rebuilding, recovery tool, synchronous/asynchronous wrappers, report integration. |
| `libs/deepagents/deepagents/graph.py` | The opt-in factory integration, including propagation to SDK-built subagents. |
| `libs/deepagents/scripts/context_assembly_demo.py` | Credential-free offline fixtures, assembly reports, and an SDK smoke path with a fake model. |
| `libs/deepagents/tests/unit_tests/context_assembly/` | Focused tests for budgets, selection, preservation, storage, middleware, public contracts, and fixture evaluation. |

## 4. Request flow in detail

1. **The caller constructs the guard.** It provides an `AssemblyPolicy`, a `ContextArtifactStore` with an application-chosen scope, a text counter, and either materials or a request-local material provider.
2. **The caller opts in.** `create_deep_agent(context_assembler=guard)` installs the guard after supported SDK middleware has prepared the stack. SDK-built general-purpose and declared subagents receive the same guard. The factory's default remains opt-out.
3. **The wrapper sees the outgoing request.** Synchronous and asynchronous paths go through `prepare` before the model handler. The history in the request, currently available tool schemas, system content, model settings, and supplied materials are considered according to the adapter's supported contract.
4. **Unsupported or ambiguous shapes are rejected.** Structured-output injection and estimated multimodal requests are not silently undercounted. Tool-call/result exchanges must form a valid protocol, material IDs must be unique, and the reserved `recover_context_artifact` tool name cannot be shadowed.
5. **The output reserve is applied.** The policy computes `input_limit = context_window - output_reserve - safety_margin`. Existing smaller generation limits remain respected; the guard does not raise an already lower output cap.
6. **Candidates and originals are saved.** History groups, tool schemas, and caller-provided evidence become materials. Original candidate text is stored before the outgoing representation is shortened or omitted. Tool exchanges are treated as protocol-sensitive/atomic material rather than independently dropping the call or result.
7. **Required input is seeded first.** The active turn, required material IDs, required-source coverage, protected exact strings, and mandatory tool schemas constrain the selection. If mandatory content cannot fit, the planner saves a rejected report and raises before the model call.
8. **A task profile and ordering are selected.** The policy can fix `research`, `conversation`, `debugging`, or `balanced`; `auto` uses deterministic query keywords. Ranking combines caller priority and lexical overlap. This is not an embedding or semantic-relevance model.
9. **Capacity is allocated and redistributed.** The first pass applies task category quotas and configured hard caps; unused capacity can be redistributed in a second pass. Candidates can be included whole or reduced to sentence excerpts; exact same-source duplicates can be removed. A second pass can use remaining capacity without quotas, but hard category caps still apply.
10. **The complete request is measured.** The request counter sees the supported rendered request rather than merely adding document string lengths. A final fit check runs before the handler. The report records per-material action and reason, counter metadata, before/after measurements, limits, quota charges, and artifact references.
11. **The model or tools proceed normally.** If the model asks to recover text, the bounded recovery tool fetches a portion of the stored original. The subsequent model request is assembled and checked again.

## 5. Budgeting, selection, and preservation

### Budget contract

```text
input limit = configured context window − output reserve − safety margin
admit only if measured complete input ≤ input limit
```

`AssemblyPolicy` checks nonnegative integer budgets, a positive output reserve, positive remaining input capacity, known task profile and kind names, valid per-kind caps, and a positive bound on candidate count. Required sources can require at least one supplied material from each configured source. If a required source is missing, the operation rejects rather than inventing its content.

The default `RequestCounter` serializes the supported request representation as canonical JSON and counts its UTF-8 bytes. Reports call this `canonical-utf8-bytes` and use `counting_mode="estimate"`. These are not tokenizer tokens, provider-reported token usage, hidden provider framing, multimodal charges, or invoice units. A provider-specific callback can be supplied, but that callback must be checked against the exact provider/adapter before describing the resulting measurement as provider-accurate.

### Deterministic profiles and ranking

The built-in profile weights, ordered as document/memory/history/tool, are:

| Profile | Weights |
|---|---|
| Research | 60 / 15 / 10 / 15 |
| Conversation | 10 / 30 / 45 / 15 |
| Debugging | 20 / 10 / 20 / 50 |
| Balanced | 35 / 20 / 25 / 20 |

Automatic inference uses keyword sets for debugging, research, and conversation, with balanced as the fallback. Material ranking adds its caller priority to the fraction of current-query terms found in the material. This simple lexical heuristic is reproducible but cannot understand synonyms, meaning, or domain-specific importance as an embedding/reranker might.

### Preservation contract

`ContextMaterial` can mark a material `required`, specify exact `protected` substrings, and require whole-text retention with `verbatim`. Policy `required_sources` requires at least one candidate for each named source. Protected strings must exist in the original at construction time and are seeded into the smallest required representation. The latest user request and required system/tool protocol material have their own adapter-level preservation rules.

Optional shortening is extractive: sentences are scored by query-term overlap, then considered within a local target. The complete rendered-request measurement remains authoritative; a local sentence target alone never admits the request. This approach keeps original sentences and protected strings, but may produce awkward order or omit connective context. Applications should identify critical facts and source requirements deliberately.

The selection system can only preserve required facts that the caller actually supplies and marks correctly. It cannot establish that an evidence set is complete, that a protected fact is relevant, or that the final model answer faithfully uses it.

## 6. Storage, recovery, and reports

`ContextArtifactStore` writes original material content to SQLite before selection. Artifacts are keyed using content digests inside a configured scope, checked for integrity during recovery, and subject to a positive integer TTL. `slice` has bounded line and byte limits. `prune` removes expired originals while durable, content-free assembly reports can remain available for review. Reports keep source references, action/reason, accounting values, and artifact IDs—not full evidence text.

The built-in recovery tool is named `recover_context_artifact` and is mandatory for the intended recovery contract. Applications must reserve that name. Recovery takes a valid artifact ID and bounded slice arguments. Scope checks prevent the store API from returning an artifact under a different configured scope.

The SQLite file is **not encrypted**. Scope labels and digest addressing are application-level controls, not substitutes for filesystem/database access control or caller authentication. An embedding application must choose a scope that matches its users/tenants, protect the database and backups, set retention intentionally, and avoid returning one user's artifact ID to another. Hashes detect alteration; they do not encrypt data.

Reports explain assembler decisions but are not general application logs, traces, provider bills, or proof of answer correctness. Validation failures before a report can be planned, or failures in callbacks/storage, may not result in an assembly report.

## 7. Repository map

```text
deepagents-context-assembler/
├── README.md                         Upstream entry point plus local extension notice
├── docs/context-assembly/guide.md                 Detailed user/integration/operations guide
├── docs/context-assembly/architecture-and-research.md  This research and implementation map
├── docs/context-assembly/implementation-notes.md  Scope and implementation record
├── docs/context-assembly/provenance.json          Upstream base and extension provenance
├── AGENTS.md                         Contributor and repository instructions
├── examples/                         Existing Deep Agents examples; not all are extension code
├── openwiki/                         Existing/generated Deep Agents wiki source and claim records
└── libs/
    ├── ARCHITECTURE.md               Shared runtime architecture
    ├── DEVELOPMENT.md                Repository workflow and test commands
    ├── deepagents/                   Core Python SDK; local extension is here
    ├── code/                         Terminal coding agent package
    ├── acp/                          Agent Client Protocol integration
    ├── evals/                        Evaluation runners and adapters
    ├── talon/                        Agent runtime host
    └── partners/                     Provider and sandbox integrations
```

The extension's implementation-specific files and ownership are listed in section 3. Generated local reports, extracted source, databases, archive, and build artifacts live under `libs/deepagents/results/`; they are ignored/local evidence, not application source code or a published service.

## 8. Prior research and implementation history

### Upstream/curriculum research

The work began as part of a broader audit of a 15-project AI engineering curriculum. The user asked whether the project ideas were mutually exclusive and whether existing public GitHub repositories actually implemented each requirement. The resulting research treated a repository as a starting point only after checking its documentation/source against the requested capability; it explicitly distinguished partial matches, SDK examples, and complete implementations. That broader audit also called out that an official SDK can be a useful reference without satisfying a learning objective to implement a protocol directly, and that an archived project is not an appropriate current foundation without further review.

For this project, Deep Agents was selected as an existing agent harness to extend, rather than claiming the harness itself already provided this specific final-request admission feature. The upstream base was pinned locally to the commit and package version in the provenance record. Upstream history summarization and output offloading were examined as related features; the local scope focused on complete request measurement, explicit evidence requirements, deterministic selection, recoverable originals, and decision receipts.

This is a dated research and checkout record. It is not a fresh audit of the current online repository, current upstream release, provider specifications, or the status of every repository in the wider curriculum.

### Implementation progression

The initial plan specified 48 behavior cases. Source review expanded this to 58 edge cases and then 75 public-use regression cases. The additional cases exposed and drove fixes for:

- Required/protected evidence under tight total and category budgets.
- Smaller excerpts when full optional material does not fit.
- Interleaved tool-call and tool-result protocol handling.
- Reserved recovery-tool naming and mandatory availability.
- Material-count/ID and recovery-argument validation.
- Correctly rejecting async preparation that would block the event loop.
- Detaching preservation configuration from later mutation of caller-provided objects.
- Scope isolation, expiry, digest corruption, concurrent writes, and report content boundaries.

The local implementation plan and generated validation report are the source records for these changes. This history documents local work; it does not assert that the same changes have been accepted upstream.

## 9. Validation evidence and what it means

The local validation summary (generated under the Git-ignored `libs/deepagents/results/` directory) records Linux/Python 3.12.13 validation dated 2026-11-19:

| Check | Recorded result | Correct interpretation |
|---|---:|---|
| Focused extension tests | 75 passed | All dedicated context-assembly test cases passed in the recorded run. |
| Full SDK unit run | 3,875 passed, 115 skipped, 3 expected failures | Existing SDK unit coverage ran locally; 115 were initially skipped and three known failures remained expected. |
| Additional sandbox + extension rerun | 188 passed | Re-ran all 75 extension tests plus 113 sandbox tests that had been skipped in the full run. |
| Combined unique test IDs | 3,988 passed, 2 skipped, 3 expected failures | Deduplicated total; two native Windows-pipe tests remained skipped. |
| Extension statement coverage | 469 / 502, or 93.43% | Coverage report of the new extension statements; coverage is not a guarantee of completeness. |
| Lint, format, type check | Passed | Recorded local static checks for the SDK scope. |
| Offline lock check | Passed | Dependency lock consistency was checked offline. No new required runtime dependency was added. |
| Wheel build/import | Passed | A wheel was built and imported from its artifact path; the report says it contained the extension and no private artifacts. This is not a public release. |
| Guide checks | Passed | Eight Python examples compiled, contents/anchors were checked, and the real SDK factory executed with a fake model. |
| Offline demo | Passed | Four deterministic fixtures admitted or rejected as intended; the SDK smoke response came from offline execution and did not call a provider. |
| Source archive smoke | Passed | A 1,952-file local archive had member hashes checked and was extracted for an SDK/demo smoke. It was not published. |

The three expected failures recorded by the validation report are existing monorepo failures involving composite backend route isolation (sync and async) and callback forwarding to subagent invocations. They are not represented as passing extension behavior. The two remaining skips require native Windows pipe handles.

The demo's sample `assembly_ms` measurements describe those local fixture runs only. The UTF-8 counters are estimate units. Neither the demo's lower request size nor fact-retention fixture demonstrates provider-token savings, reduced cost, lower production latency, improved real-world answer quality, or a comparative model ranking.

The provenance record says the public-source archive passed an extraction smoke. The current `git status` still shows source/documentation modifications and untracked extension files; validation success is not a commit, merge, hosted CI run, PyPI publication, or production deployment.

## 10. Security, reliability, and operating boundaries

- **Scope is explicit, but caller identity is external.** The extension takes a store scope; the host application must derive and enforce that scope from authenticated identity. Do not trust a user-supplied scope string as authorization.
- **SQLite is plaintext.** Protect the database and backups with OS access controls and retention policy. Do not put private artifacts into a shared store without tenant-bound access enforcement.
- **Content can be lossy in the outgoing prompt.** Originals are saved first, and reports say what was selected, but the agent only sees selected text unless it calls recovery. It can still miss relevant evidence or answer incorrectly.
- **Admission guarantee is conditional.** It holds relative to the request shape and counter supplied. With the default byte estimate, it is not a provider token guarantee. A mislabeled or inaccurate custom counter can provide false assurance.
- **Not all model input is supported automatically.** Structured output and estimated multimodal inputs are rejected in the unsupported path. A provider-specific integration needs explicit request rendering/counting and dedicated tests.
- **Subagent integration has boundaries.** SDK-built subagents inherit the guard. Already compiled subagents, remote graphs, or separate agent factories need their own integration at the model boundary.
- **State is not deleted.** The middleware rewrites only a request copy. Persisted graph state can continue to grow; existing summarization/checkpoint management remains relevant.
- **No quality proof.** Deterministic context selection is not a judge. The application should evaluate retrieval relevance, supported claims, omissions, adversarial content, and human-review outcomes.
- **No hosted or provider claim.** Local tests use fake models for SDK paths and offline fixture behavior. The saved evidence contains no live provider quality, usage, bill, or latency trial.

## 11. How to inspect or reproduce locally

Use `libs/deepagents/DEVELOPMENT.md` for environment requirements and the precise development setup. The recorded focused commands from the SDK package directory are:

```bash
cd ../../libs/deepagents
make lint
make test TEST_FILE=tests/unit_tests/context_assembly PYTEST_EXTRA='-n 2 -q' COV_ARGS=''
make test TEST_FILE=tests/unit_tests PYTEST_EXTRA='-n 2 -q' COV_ARGS=''
uv lock --check --offline
uv build --wheel --out-dir results/dist
```

The recorded extra sandbox/extension run was:

```bash
RUN_SANDBOX_TESTS=true make test \
  TEST_FILE='tests/unit_tests/test_local_sandbox_operations.py tests/unit_tests/context_assembly' \
  PYTEST_EXTRA='-n 2 -q' COV_ARGS=''
```

These commands describe the recorded local workflow. Detailed result files are generated under the Git-ignored `libs/deepagents/results/` directory and are not included in this source tree.

The offline example is `libs/deepagents/scripts/context_assembly_demo.py`. It uses fake model behavior for the SDK smoke. Do not run a provider-backed experiment unless you explicitly configure a model adapter, an appropriate full-request counter, evidence scope/storage, and the credentials/cost boundaries expected by your application.

## 12. Where to continue reading

1. [Implementation guide](guide.md): end-to-end flow, setup, integration, configuration, operations, and boundaries.
2. [Implementation notes](implementation-notes.md): scope and ownership history.
3. [Provenance record](provenance.json): upstream base and extension metadata.
4. [`../../libs/deepagents/deepagents/context_assembly/`](../../libs/deepagents/deepagents/context_assembly/): core policy/count/selection/planning/storage implementation.
5. [`../../libs/deepagents/deepagents/middleware/context_assembly.py`](../../libs/deepagents/deepagents/middleware/context_assembly.py): SDK request adaptation and recovery tool.
6. [`../../libs/deepagents/tests/unit_tests/context_assembly/`](../../libs/deepagents/tests/unit_tests/context_assembly/): test contracts and failure cases.
7. Detailed result files are generated locally and excluded from the source tree.

## Summary

This repository is Deep Agents 0.7.40 plus a locally implemented, opt-in context-assembly extension at the model-request boundary. Its distinctive implementation work is deterministic task-aware allocation, full-request admission under a declared counter, required/protected evidence handling, original-text recovery, and per-attempt reports. The local code and offline behavior received substantial regression and integration checking. Provider-token accuracy, production answer quality, cost savings, latency, broad hosted integration, and public release remain unverified or unperformed.
