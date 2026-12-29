# R06: moving or renaming the folder
Branch `survive-folder-move`, commits `7acc94f6`, `fa17e30d` (squash suggested).

**Problem.** With a uv-downloaded Python, moving the folder left `.venv` and tool environments linking to the old path, and `cw` failed from then on.
**Implementation.** Launchers remake a `.venv` that cannot start; the runtime rebuilds an environment whose Python link, base Python or source folders are gone. Stamps unchanged.
**Tests.** `tests/test_folder_moved.py`; suite 227 OK, 8 skipped; real move reproduced and fixed; 114 existing environments were not judged broken.
**Not tested.** The `bin/cw.cmd` change was not run on Windows. Please check it there before merging.
**Originality.** Not found; PR #30 is related but does not cover this.

**PR title.** fix: keep working after the folder is moved or renamed
**PR description.** Environments that can no longer start are now rebuilt instead of failing forever. Working environments are untouched.
