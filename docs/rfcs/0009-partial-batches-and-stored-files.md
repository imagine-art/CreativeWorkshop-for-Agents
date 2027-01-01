# RFC 0009: Partial batches and clearing stored files

- **Status:** proposed
- **Affects:** `pipeline@1`, `store@1`, `interface@1` (CLI and MCP `run`)

## Problem
`run` with several files stops at the first one that fails, and the files already made are not saved.
Errors name the copy in the store, not the person's file.

Every input and result is copied into `.cw/store`, including copies of decrypted files, and there is
no supported way to see how much is kept or to remove it.

## Proposal

### Partial batches
Opt in with `cw run --keep-going` or `keep_going: true` over MCP. Without it, nothing changes: the
first failure stops the run and no result is written.

`pipeline.run` takes an optional `on_error(file, error)`. When it is given, each input is read when
its turn comes, a failure is reported to it, and the other files are still run. It returns only the
results of the files that worked, in input order.

What callers receive with `keep_going`:

| Outcome | CLI | MCP `run` |
|---|---|---|
| Every file works | exit 0, as without the option | `results`, no `failed` |
| Some files fail | results saved, each error printed, then a line naming the failed files, exit 1 | a successful call with `results` and `failed` |
| Every file fails | errors printed, nothing saved, exit 1 | a tool error with the first file's code, and `failed` listing every file in order |

Each entry of `failed` is `{"input": <path>, "code", "message", "where", "fix"}`. A caller has to read
`failed` to know that a successful call was partial.

A failure to write a result stays fatal: it is not one file's fault.

Errors name the person's file, with or without the option.

### Stored files
`cw cache` reports the number of files and bytes kept. `cw cache clear [--older-than days]` removes
them, by age of last use. `store@1` gains:

- `running()`: held while a plan or a run uses the store.
- `usage()`: `{"path", "files", "bytes"}`.
- `clear(older_than_days=None)`: `{"files", "bytes"}` removed. Raises `store.busy` while any process
  holds `running()`.

A lease is an operating-system file lock, so it ends with the process however the process ends.
Nothing is removed unless asked.

## Compatibility
Commands and MCP calls without the new option behave as before. `failed` and `keep_going` are
additions. The CLI and MCP machines now require `store@1`, and a replacement store has to provide
`running`, `usage` and `clear`. No utility contract changes.

## Alternatives
- Carry on by default: scripts that rely on the first failure stopping the run would change behaviour.
- Return an error for a partial batch over MCP: the caller would lose the paths of the files made.
- Remove old files automatically: a person may rely on cached results, so removal is explicit.

## Acceptance checks
- Over MCP with `keep_going`, when every file fails, the error keeps the first file's code and lists every
  failure in input order, whichever order the files are given in (`tests/test_keep_going.py`).
- A lease held by one process makes `cw cache clear` in another refuse with `store.busy`. After the holder
  is killed, clearing works and its lease is gone (`tests/test_cache.py`).

## Deciding the two parts
Partial batches and clearing stored files do not depend on each other and can be accepted separately.
