# RFC 0015: Stop a running tool when its run is cancelled

- **Status:** proposed
- **Affects:** `runtime@1`, `executor@1`

## Problem

A program that uses the engine cannot stop a tool that is at work. Only Ctrl+C in `cw` and `CW_PROVIDER_TIMEOUT` can.

An MCP client can cancel a run, and the official TypeScript client does so by itself after 60 seconds. `cw-mcp` has no way to pass that on. The tool works to the end, its result is still written to `cw-out`, and the server answers nothing else until then ([#808](https://github.com/imagine-art/CreativeWorkshop-for-Agents/issues/808)).

## Proposal

`runtime@1` gets one optional attribute:

| Attribute | Meaning |
|---|---|
| `cancel` | `None` (default), or an event with `is_set()`, such as `threading.Event`. The interface sets a new one for each run. |

When the event is set:

1. The running call stops the tool and every program it started, in the same way as `CW_PROVIDER_TIMEOUT`.
2. The call fails with the error code `runtime.cancelled`.
3. Nothing from that call is stored or cached, and its working folder is removed.
4. No fallback tool and no later step of the run starts.

A session follows the event that was set when it was opened. Sessions end with their run, so a cancel never reaches another run.

**When a result becomes final**

A reply from the tool is not final yet. The executor looks at the event one last time after it has checked the outputs, directly before it writes the first one to the store. That check decides:

| The event is set | The step | The store and the cache | What runs next |
|---|---|---|---|
| before the step starts | fails with `runtime.cancelled`, also when its result is cached | nothing is written | nothing |
| while the tool works | the tool is stopped, the step fails with `runtime.cancelled` | nothing is written | nothing |
| after the reply, before the last check | fails with `runtime.cancelled` | nothing is written | nothing |
| after the last check | is final | all its outputs and its cache entry are written | no later step starts, and the run fails with `runtime.cancelled` |
| after the last step is final | is final | stay as they are | the interface decides what happens to exported files |

So a step is stored completely or not at all. Results of earlier steps are final and stay in the cache.

**No fallback after a cancel**

The executor tries the next tool after an error, but `runtime.cancelled` ends the step at once. It also looks at the event before it starts each tool, so a tool that fails for another reason during a cancel does not lead to a fallback either.

What an interface does with this is its own choice. `cw-mcp` would set the event on `notifications/cancelled`, remove files that the run had already written to `cw-out`, and send no reply, as MCP asks.

## Compatibility

- Nobody breaks, and `@2` is not needed. With `cancel` left at `None`, everything works as today.
- Another runtime may ignore the attribute. A cancelled run then works to the end, as it does today.
- The provider protocol does not change, and no tool has to do anything.
- A first-time download of a tool is not stopped. The run ends after it.
- [RFC 0011](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/1309) says what happens to the input files of a cancelled call. The two can be accepted separately.

## Alternatives

- **A cancel message in the provider protocol.** A tool could then stop gently, but every adapter would have to listen while it works, and many call a program that cannot.
- **`session.cancel()`.** The interface does not know the sessions. The executor opens them, and a run can use several.
- **A cancel argument for `pipeline.run`, `executor.execute` and `session.call`.** More explicit, but it changes three contracts instead of one.
- **Only a time limit.** `CW_PROVIDER_TIMEOUT` already exists, but it also stops long jobs that somebody is waiting for.

## Acceptance checks

- After a cancel, the tool and a program it started are gone, and the call fails with `runtime.cancelled`.
- `cw-out` and `.cw/work` hold no file from the cancelled run.
- Set the event after the tool has replied and before the first write to the store. The step fails with `runtime.cancelled` and leaves no output and no cache entry.
- The first tool returns `runtime.cancelled` and a fallback is available. The fallback never starts, and there is no output and no cache entry.
- The first tool fails with another error while the event is set. The fallback never starts.
- Set the event during the first write to the store. The step is stored with all its outputs and its cache entry, and the next step never starts.
- A cancel that arrives after the run has ended changes nothing, and the next run works normally.
- Without an event, the existing tests pass unchanged.
