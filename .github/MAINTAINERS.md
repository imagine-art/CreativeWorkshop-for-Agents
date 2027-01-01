# Maintainer Scoring Guide

The single org-wide scoring and labeling guide for all `imagine-art` repositories lives in [imagine-art/.github/MAINTAINERS.md](https://github.com/imagine-art/.github/blob/main/MAINTAINERS.md).

## Reviewing [focused contributions](../CONTRIBUTING.md#pull-request-guidelines)

Review, test and merge each PR on its own. Volume alone never triggers batching or a
`no-points` label. Ask contributors to keep related changes together. For spam or duplicates,
close the PR or apply `no-points` if already merged. For an artificially split
change, credit the combined impact once and mark only the redundant parts
`no-points`.

The bot can mistake a working YAML recipe for a configuration edit. Check that
the workflow is distinct, combines existing operations and produces the promised
outputs on a fixture. Review the label before merging. A tested new standalone
recipe normally merits `impact:small`. Follow the org guide for larger changes
with implementation and regression tests.

When grouping related contributions, link every source PR and preserve the
original commits and human authorship. Verify credits after merging. If GitHub shows
an original PR as closed instead of merged, give it its own impact label and
`batch-merged` so its author still earns the points. Mark the integration PR
`no-points` to avoid awarding the same work twice.
