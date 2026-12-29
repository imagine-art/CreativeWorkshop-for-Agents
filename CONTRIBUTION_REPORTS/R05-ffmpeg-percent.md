# R05: percent signs in folder names
Branch `ffmpeg-percent-paths`, commit `687bae78`.

**Problem.** Six ffmpeg utilities failed when a folder name held `%`.
**Implementation.** Escape the folder part of numbered output patterns.
**Tests.** New test fails without the fix; provider file 388 OK; 98/98 ffmpeg bindings pass under an awkward path.
**Originality.** Not found.

**PR title.** fix(ffmpeg): handle a percent sign in folder names
**PR description.** ffmpeg read `%` in folder names as part of its frame-number pattern. The folder is now escaped.
