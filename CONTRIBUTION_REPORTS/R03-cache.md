# R03: cw cache
Branch `engine-reliability`, commit `208ba4e8`. Builds on R02.

**Problem.** `.cw/store` grows with no supported way to see or clear it.
**Implementation.** `cw cache`, `cw cache clear [--older-than days]`; a lock refuses clearing while a run is in progress. The interface machines now require `store@1`.
**Tests.** 9 in `tests/test_cache.py`. Full unit suite on the branch: 249 OK, 8 skipped.
**Originality.** Not found.

**PR title.** feat: add cw cache to see and clear stored files
**PR description.** Shows what the local store holds and clears it safely, refusing while another run is using it.
