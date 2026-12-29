# R02: keep a batch going
Branch `engine-reliability`, commit `232f80d2`.

**Problem.** One bad file stopped a whole batch, and the error showed an internal store path.
**Implementation.** `--keep-going` in the CLI and `keep_going` in MCP `run`; errors name the user's file.
**Tests.** 10 in `tests/test_keep_going.py`.
**Originality.** Not found.

**PR title.** feat: let a batch keep going when a file fails
**PR description.** Adds opt-in continuation for batch runs, a summary with a non-zero exit code, and file names in errors. Default behaviour stays fail-fast.
