# R07: square brackets in the install path
Branch `scikit-image-bracket-paths`, commit `995eb285`.

**Problem.** In a folder such as `Projects [old]`, 13 scikit-image utilities failed with "No suitable plugin registered for imread". `skimage.io` 0.26 globs its own folder without escaping it.
**Implementation.** When no reader was found, the adapter scans again with the folder escaped. It uses private scikit-image names and does nothing on 0.27, which drops the plugin system.
**Tests.** New test fails without the fix; provider tests 111 OK; unit suite 222 OK, 8 skipped; 14/14 bindings pass under a bracketed path.
**Originality.** Not found in this repository. Whether scikit-image has a report of it was not checked.

**PR title.** fix(scikit-image): read pictures when the install folder has square brackets
**PR description.** Works around skimage.io not escaping its plugin folder before globbing, which left no image reader in such folders.
