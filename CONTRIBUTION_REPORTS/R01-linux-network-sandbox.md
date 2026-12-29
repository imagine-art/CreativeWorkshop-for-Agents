# R01: network isolation on Linux
Branch `engine-reliability`, commit `9b88e040`.

**Problem.** Tools that declare no network use were only blocked from the network on macOS.
**Implementation.** `runtimes/runtime-venv` runs them under `unshare --net` when the system allows it. `CW_NETWORK_SANDBOX=auto|require|off`.
**Limits.** Ubuntu 24.04 defaults and many containers forbid user namespaces; `auto` then runs without isolation, probably including CI. Documented in `SECURITY.md`.
**Tests.** 8 in `tests/test_network_sandbox.py`. Conformance with `require`: 402 passed, 0 failed.
**Originality.** No Linux equivalent found (see registry for scope).

**PR title.** feat(runtime): block the network for offline tools on Linux
**PR description.** Offline tools are now run in an empty network namespace on Linux, as they already are sandboxed on macOS. `CW_NETWORK_SANDBOX` selects auto, require or off. Where user namespaces are forbidden, auto runs as before.
