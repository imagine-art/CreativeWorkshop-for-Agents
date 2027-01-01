# RFC 0007: Bounded parallel execution of graph recipes

- **Status:** proposed
- **Affects:** `scheduler@1` (new), `executor@2`, `pipeline@2`, a proposed request-scoped runtime cancellation contract, CLI and MCP run options; [issue #642](https://github.com/imagine-art/CreativeWorkshop-for-Agents/issues/642)

## Summary

Allow independent steps of one compiled recipe graph to run concurrently, up to an explicit limit. Keep one as the default limit. The pipeline derives dependencies from the compiler's existing wires and passes plain data to a replaceable scheduler. The pipeline owns the bounded worker pool, recipe loading, planning, result presentation and callbacks. Scoped executors own provider sessions; no session is shared between tasks.

This RFC describes the contract before changing engine code. It does not change recipe syntax, utility contracts or provider bindings.

## Problem and motivation

At upstream `main` commit `110aa40c8780f7b423e54d918ada65e64ce57f31` (2026-12-29), `pipeline-chain` compiles chains and named graphs to a flat list, then `Pipeline.run` calls `Executor.execute` in an `enumerate(steps)` loop. A graph can therefore contain independent branches, yet only one step runs at a time. Creative workflows such as a video preview and an unrelated transcript wait on each other even when their inputs are ready.

The existing graph compiler already retains input wires of the form `("input",)`, `("step", index, port)` and, after preparation, `("ref", media_ref)`. A nested recipe is flattened into the same list. The pipeline can derive dependency edges from those wires without duplicating the compiler. List position alone must not imply an edge.

Concurrency also changes lifecycle assumptions. `Executor.sessions` is a mutable dictionary keyed by provider name; `Session.call` mutates a request id and uses one pair of process pipes. Neither is safe to call concurrently. The content-addressed store has atomic final writes, but duplicate work and session ownership still require explicit rules. The current CLI emits a callback as each sequential step finishes; MCP does not currently publish step progress.

## Current architecture and related work

```text
CLI / MCP -> pipeline: load -> compile and resolve -> prepare inputs -> plan or run
                         |          |
                         |          +-- router chooses provider and fallbacks
                         +-- flat steps retain wires and declared output order
run -> executor: cache lookup -> per-step workspace -> runtime session -> provider invoke
               -> store output objects -> cache entry -> step record
pipeline -> named outputs -> interface export; finally executor closes sessions
```

The compiler validates named references, types and settings, expands nested recipes, and preserves output mapping order. `Pipeline.plan` walks steps in order and uses known cache hits to forecast later hits. `Pipeline.run` walks steps in order, gathers predecessor outputs, executes, emits `on_step`, then collects outputs. It processes input files sequentially. `Executor.execute` selects a provider or fallback, reuses one session per provider, creates and removes a private step workspace, stores output files, and caches deterministic results. `Store.put` and `Store.cache_put` publish through temporary files and `os.replace`; `cache_get` checks that referenced objects exist. `Pipeline.run` closes the executor in `finally`.

As of this RFC, [PR #817](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/817) is open and changes `Executor.close` to attempt every session close after an ordinary exception. [PR #811](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/811) is open and adds MCP request cancellation, a runtime cancellation event, and workspace retry cleanup. [PR #683](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/683) is open and changes process termination and signal cleanup; its review identifies a session tracking gap and cumulative close delay. [PR #700](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/700) is open and changes pipeline input-type guidance, while draft [PR #331](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/331) changes CLI search flag handling. These touch files the implementation will likely edit, but none implements graph scheduling. The merged main branch also contains separate forced-stop work for Unix and Windows. Implementation must rebase on the final lifecycle contracts and avoid independently recreating those changes.

## Proposal

### Machine boundaries and contracts

Introduce `scheduler@1` as a replaceable module selected by `assembly/`. Its proposed methods are `start(nodes, limit) -> state`, `claim(state) -> {state, indices}`, `complete(state, index, success) -> state`, and `halt(state) -> state`. Inputs and outputs are JSON-compatible data. Node descriptors contain `index`, `dependencies` and an optional opaque `exclusive_group`; state records ready, running and completed indices. Only the pipeline coordinator calls these methods. `claim` marks at most the available capacity as running before returning their indices; `complete` releases dependents only on success. `halt` prevents further claims. The scheduler validates the plan and owns dependency and dispatch decisions. It never receives Python callbacks, executor objects, media references or shared worker state. This follows the data boundary in `spec/machines/README.md`.

Keep graph compilation and wire resolution in the pipeline. `pipeline@2` retains the public result shape and existing `load`, `compile`, `plan` and `run` behavior. Its `run` constraints gain `max_concurrency`, defaulting to one. The pipeline derives each node's distinct predecessor indices from **all** `step["wires"]` entries with tag `step`. A wire from `input` or `ref` is already available. The coordinator uses scheduler claims to submit no more than the limit to a fixed worker pool. It gathers each node's inputs only after predecessors succeed, records results by index, reports completions to the scheduler, and assembles outputs in recipe order. After a wait returns multiple completed tasks, it processes the whole completed set before claiming more work, so an observed failure cannot be followed by a new dispatch.

`executor@2` adds `open_worker() -> scope`, where the scope exposes `execute(step, inputs) -> result` and `close()`. A scope is a lifecycle object like the existing `runtime@1.session()` result, not a value passed through the scheduler contract. The machine-contract guide otherwise describes JSON-compatible data, so maintainers should explicitly accept this existing session-style exception or prefer a data-only isolated-execution method. Each parallel task opens and closes its own scope in a `finally` block; the parent executor registers each live scope before its first invocation and removes it only after close completes. Registration and shutdown must be synchronized so a signal cannot miss a newly created scope. `close()` attempts every owned session close, even when one fails. The parent retains `lookup` for planning and the unchanged serial execution path. This is a justified machine-contract change: `executor@1` has no way to obtain isolated sessions from an injected executor, and concurrent calls on its one instance would race. The current composer provides one version of each contract name per assembly, so continued machine-level `@1` availability requires a separate legacy machine or adapter. Public CLI, MCP, recipe and provider behavior at limit one remains the compatibility requirement. Core maintainers must decide whether retaining old machine contracts is necessary.

`runtime@1.session(provider)` creates a separate process session, but does not define request-scoped interruption. PR #811 proposes passing one event through a mutable `VenvRuntime.cancel` attribute; each new session captures that event. One event can correctly cancel every worker in the **same** run, but a mutable runtime attribute is unsafe if runs ever overlap, and it does not interrupt first-time initialization. A possible data-only `runtime@2` boundary associates sessions with a request identifier and exposes `cancel(request_id)`; a session-scoped stop handle is another option, following the existing `runtime@1.session()` precedent. Both require synchronized registration and cleanup. The exact cancellation contract, its interaction with CLI signals, and whether it requires `@2` remain maintainer decisions to settle with #811 and #683. Parallel execution must not be enabled until the chosen contract can stop or safely settle all active sessions owned by the request.

```text
assembly -> pipeline@2 ----> scheduler@1 (plain dependency state)
               |  owns bounded pool
               +----> executor@2 -> task scope -> runtime cancellation boundary -> provider
               +----> router@1, store@1

No machine imports another machine. Assembly supplies each required contract.
```

The scheduler plan is internal engine data, not new recipe YAML. For example:

```text
index 0: extract, dependencies []
index 1: transcribe, dependencies [0]
index 2: preview, dependencies []
index 3: publish, dependencies [1, 2]
```

### Scheduling algorithm

Validate that the plan has unique node indices, all dependencies exist, no duplicate edges, and a complete acyclic ordering. Current compiled wires should always reference earlier indices; reject forward or self references defensively rather than guessing an order. An empty plan is valid only when the pipeline's existing output rules can resolve its outputs from the input. A malformed plan produces a structured engine error before any dispatch.

Build an indegree for every node and a reverse adjacency list. Put zero-indegree indices in a min-heap. `claim` returns the lowest **eligible** ready indices while fewer than `max_concurrency` are marked running. A node whose `exclusive_group` is already active remains ready; the claim may skip it to fill another slot with a different group. The tie-break among eligible nodes is compiled index. On success, `complete` decrements each dependent's indegree and enqueues newly ready nodes. On either success or failure it releases the node's group. Mark a node dispatched before handing it to a worker, so it can run at most once. The pipeline uses a fixed pool of at most the configured number of workers and never submits more tasks than claimed. If nodes remain but no ready or running node exists, fail as an invalid plan rather than waiting forever. Eligibility scans add bounded overhead; test this against a simple queue before choosing a data structure. No additional graph compiler is needed.

```text
extract ----> transcribe --+
                            +--> publish
preview -------------------+

Ready initially: extract, preview. Publish waits for both predecessors.
```

The first implementation schedules only within one input file's graph. Batch files remain sequential. A limit of one follows compiled index order and should use the current serial execution path where necessary to preserve exact callback and lifecycle behavior.

### Provider isolation and resource bounds

The runtime's session object has mutable protocol state (`next_id`, pipes and process lifetime); sharing it across tasks is prohibited. Each parallel task owns a fresh executor scope. A cache miss can create one or more provider sessions and private workspaces as fallbacks are tried; the task closes or removes each before its scope completes. This intentionally pays provider startup cost for the initial safe design; reuse is an optimization requiring separate evidence. The injected store and runtime factory remain shared, so their concurrent operations must be tested. A failed initialization leaves no published result, and the task closes any session it already owns. The serial path retains its current session reuse.

Independent processes do not prove that one provider is safe to run twice. Adapters may use common temporary paths, models, GPU state or a fixed service endpoint. The pipeline puts the chosen provider's identity in the node's opaque `exclusive_group`, so two ready steps using that provider do not occupy both workers while an independent provider waits. The parent executor also applies a per-provider gate keyed by the actual implementation's machine identity. It serializes session initialization, invocation and close across parallel tasks for that provider, including fallback attempts that differ from the chosen provider. It releases one gate before acquiring another, avoiding lock cycles. No provider declaration currently certifies concurrent sessions; an absent declaration therefore means serial access. Any later permission for multiple sessions requires an explicitly reviewed provider capability and conformance tests. Provider selection and fallback ordering remain the router's decisions. Parallelism is available across independent providers by default, subject to their shared runtime and store being safe.

The global operation limit covers a task from submission through scope cleanup, including initialization, invoke and cache lookup. Cache hits may return quickly but still occupy a scheduled node. No GPU-specific, memory-based or distributed scheduling is included. Users choose a conservative limit for CPU, subprocess, media memory and workspace capacity. Provider setup has an existing per-environment installation lock, but parallel tests must verify that runtime setup and log paths tolerate simultaneous sessions for distinct providers. A per-provider gate protects only one run's executor unless a broader policy is explicitly designed; unrelated processes can still contend for external provider resources.

### Failure, cancellation and cleanup

When a node fails, stop dispatching new nodes as soon as the coordinator observes the failure and call `halt`. Never start descendants of a failed node. Let already-running calls settle unless the runtime exposes a safe, request-scoped stop; do not promise immediate interruption. Wait for all started work before returning an error. Select the primary step failure by lowest compiled index among failed in-flight nodes, independent of completion order. Keep additional failures in diagnostics. A failing `on_step` callback also halts claims and settles active tasks; report it if no step failed, and otherwise retain it as a secondary diagnostic. Cancellation and cleanup errors must bypass the executor's ordinary provider-fallback loop, so stopping a call cannot start another provider. No partial graph outputs are exported on failure; already published content-addressed objects or valid cache entries may remain reusable. A cleanup error must not replace the primary step or callback failure; attach it as secondary diagnostic information. If no step or callback failed, report cleanup failure.

A cancellation token is checked before each claim, after each completion, and before result export. Cancellation calls `halt`, asks the request's runtime sessions to stop, and waits for owned scopes to settle and close. The coordinator must not call `Session.close` concurrently with a worker's `Session.call`; it signals stop through the runtime's safe cancellation path and lets the owning worker close the session. A cancellation received during initialization blocks subsequent invoke; initialization may have to finish first if that operation has no interruption contract. During provider execution, stop behavior is limited to what the runtime actually supports. A provider that ignores stop and has no timeout can prevent prompt return; a Python worker thread cannot be killed safely. Cancellation during cleanup must not abandon tracked sessions. On an explicit user cancellation, report cancellation instead of late successful outputs; record concurrent step and cleanup errors for diagnosis. Unix signals and CLI Ctrl+C must reach the pipeline coordinator on the main thread and request cleanup of every active scope. Windows forced termination and SIGKILL cannot guarantee in-process cleanup; existing process-group and job-object work applies. Do not duplicate PR #811 or #683's transport and termination logic.

### Cache and deterministic presentation

Keep the existing key: block and provider versions, upstream version, provider code hash, settings, and input hashes and formats. The current executor does not use a separate dependency fingerprint; a predecessor's output reference supplies the input hash. Evaluate a dependent node's key only after all predecessor outputs are available. Nondeterministic steps continue to bypass the cache. Retain per-step private workspaces and publish an output object before publishing its cache entry. The store stages object and cache writes with `os.replace`, so readers do not see a partly copied file or partly written JSON entry. Its `cache_get` also checks that referenced files exist. These properties do not make cache publication an exactly-once transaction. A per-provider gate avoids most same-key contention inside one run; after acquiring it, a task must repeat the cache lookup before invoking a provider. Cross-process duplicate work remains possible, and one finished entry may replace another for the same key. Test that race without assuming a universal cross-process lock. A store-contract change belongs in a separate reviewed proposal if a demonstrated integrity issue requires it.

Final `outputs`, `output`, step records, batch results and exported files retain compiled recipe order, regardless of worker completion order. The first named recipe output stays primary. Worker futures return indexed records to the pipeline coordinator; worker threads never call interface callbacks directly. For parallel runs, `on_step` callbacks are emitted by that coordinator in compiled order after contiguous completed steps become available; a slow early step can delay a later callback. After a failure, only the contiguous successful prefix is reported; later completed branches remain in diagnostics and cannot appear as out-of-order success callbacks. At limit one, each callback fires immediately as it does today. The callback describes completed work, while its delivery order describes recipe order. The CLI keeps stable progress numbers and summaries. MCP currently has no step progress notifications; adding them is outside this RFC. Errors use the stable primary-failure rule above.

## Compatibility

Expose one per-run option in both interfaces: CLI `cw run ... --max-concurrency N` and MCP `run.max_concurrency`. Both validate a positive integer with a documented finite upper bound and pass `constraints.max_concurrency` to the pipeline. The CLI's generic parser currently treats unknown flags as block settings, so it must recognize this option for `run` specifically and reject it for other verbs. No recipe setting is consumed or reinterpreted. `plan` may report the effective limit in a later compatible addition; that is not required for this feature. The assembly selects the scheduler and compatible machine versions; one is the default limit even when a scheduler is installed. Existing recipes, capability versions, provider bindings, CLI commands and MCP requests continue to work unchanged. The limit-one path must retain provider selection, cache lookup, step and output order, callback timing, failure and cleanup behavior, with intentional fixes from separately reviewed lifecycle PRs tracked explicitly.

## Alternatives

| Alternative | Advantage | Reason for the recommendation |
|---|---|---|
| Add scheduling inside `pipeline-chain` | Few files, no new scheduler contract, and simple data flow | Viable smaller first version; graph state cannot be replaced separately from the pipeline. Core maintainers should compare this cost with a separate machine. |
| New data-only `scheduler@1` machine, with scoped executor contract | Explicit replaceable boundary and isolated conformance tests | Recommended for review; requires justified `executor@2` and `pipeline@2` contracts and leaves pool coordination in the pipeline. |
| Put `Executor.execute` in a thread pool | Small first patch | Shares mutable session state, permits unsatisfied dependencies and obscures failure ordering. |
| Keep all execution sequential | Preserves current behavior | Leaves independent graph branches waiting without a dependency reason. |

## Validation completed before implementation

An untracked standard-library prototype used synchronization events to force two independent branches to overlap, verify a join waits for all predecessors, exercise limits one, two and four, prevent descendants after failure, test cancellation and resource cleanup, reject invalid plans, and force opposite completion orders while preserving indexed outputs. These assertions passed on macOS. The prototype did not invoke CreativeWorkshop providers or modify engine files. It was removed after the experiment, so the measurements are historical observations rather than a reproducible repository benchmark.

For a synthetic graph with four independent 40 ms waiting tasks followed by a 5 ms join, seven runs per limit produced these **observed medians** on this machine:

| Limit | Median elapsed time | Maximum active tasks | Output and cleanup |
|---:|---:|---:|---|
| 1 | 0.1787 s | 1 | correct; all released |
| 2 | 0.0967 s | 2 | correct; all released |
| 4 | 0.0522 s | 4 | correct; all released |

The 100-run no-wait harness measured mean per-run costs of 0.440 ms at limit one and 0.299 ms at limit four, including thread-pool construction. These are synthetic observations with scheduler and harness overhead combined. They do not measure provider initialization, real media workloads, CPU contention, GPU use or cross-platform performance. Production benchmarks must report those separately where measurable.

## Implementation plan and acceptance checks

1. Land the RFC after core-maintainer review. Rebase on the final forms of #817, #811 and #683; settle the scheduler boundary, machine-version migration, cancellation and shutdown ownership first.
2. Specify the data-only `scheduler@1` state transitions, `executor@2` scope lifecycle, `pipeline@2` run option and the minimal request-scoped runtime cancellation contract selected by maintainers. Add contract conformance tests and assembly wiring without changing recipes or bindings.
3. Implement indexed dependency scheduling and deterministic collection behind a default limit of one. Keep the serial path behavior exact. Add bounded pipeline workers, per-task executor scopes, conservative provider gates, cancellation propagation and complete cleanup.
4. Add one `max_concurrency` run option to CLI and MCP, with the same validation and default. Document callback ordering and resource limits.
5. Run the existing architecture, conformance and interface suites, then controlled offline benchmarks. Request separate approval before any production implementation work.

Acceptance requires: no execution before all dependencies; at most N tasks from submission through cleanup; no duplicate dispatch; a stable ready tie-break and output order; unchanged limit-one behavior; no shared session calls; conservative provider serialization; no new dispatch after observed failure or cancellation; every owned session and workspace cleaned up where the runtime permits; valid cache entries only after complete objects; and consistent CLI and MCP option behavior. Fault injection must show that a failed callback, failed scope close, or signal cannot leave the coordinator claiming more nodes. Tests must confirm that active tasks settle before output export or run return.

### Production test matrix

Use synthetic providers and small fixtures without paid APIs or model downloads. Cover linear, independent, diamond, nested and shared-dependency graphs; multiple terminal and named outputs; valid empty plans and invalid edges; limits one, two and four; provider selection and fallback; same-provider serialization and explicitly safe multiple sessions; initialization, callback and cleanup failures; simultaneous step failures; cancellation while queued, initializing, running and closing; cache hits, misses and same-key contention; input fingerprint propagation; callback and export order; private workspaces; and batch serial behavior. Test `claim`, `complete` and `halt` without worker threads, then use barriers or events for integrated overlap and ordering tests. Include a ready sequence of two steps from one provider followed by one from another to detect worker starvation, concurrent distinct-provider initialization, cache recheck under a gate, cross-process duplicate work, signal delivery while workers run, and cleanup failures after a primary error. Run on Linux and Windows in CI and macOS where available, including CLI interruption and platform-specific process termination. Keep current tests intact.

## Risks and open questions

- **Lifecycle integration:** #811's event can cancel workers of one request, but its mutable runtime attribute is unsuitable for overlapping requests. Should cancellation use a JSON-compatible request identifier or an explicit session handle, and does this need `runtime@2`? How should it coordinate with #683's proposed shared shutdown deadline and #817's cleanup behavior?
- **Provider opt-in:** What reviewed evidence is sufficient to declare a provider safe for multiple sessions, and should the declaration live in its manifest or a separate runtime policy?
- **Scheduler boundary and contract migration:** Is a separate data-only scheduler machine worth the extra contract and coordinator split, or should scheduling remain inside a replaceable pipeline machine? Should `executor@2` use a session-style scope object or a data-only isolated-execution method? If adopting `executor@2` and `pipeline@2`, should old machine contracts remain available through separate legacy implementations or adapters? The current composer cannot inject both major versions of the same contract name in one assembly.
- **Progress:** Is buffering callbacks in compiled order preferable to a separately named completion-order event stream for users who want immediate parallel progress?
- **Cache contention:** Is atomic publication plus duplicate-work tolerance sufficient for the first release, or does a demonstrated cross-process race justify a per-key store lock?
- **Configuration bound:** What maximum accepted `max_concurrency` value fits supported desktop workloads, and should an assembly impose a lower policy cap?

## Non-goals

Distributed workers, durable checkpoints, automatic resource optimization, GPU scheduling, concurrent processing of separate input files, new graph YAML, a replacement workflow engine, and unrelated provider or cache redesign are excluded.
