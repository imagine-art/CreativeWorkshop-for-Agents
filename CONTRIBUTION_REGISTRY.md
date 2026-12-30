# Contribution registry

Check this before proposing anything. Scores (1 to 10): innovation / usefulness / technical significance / originality / feasibility / compatibility. All entries discovered 2026-12-30. "Not found" means not found in the repository, upstream branches, PR refs and the visible open issues. It does not mean the idea exists nowhere.

| ID | Candidate | Scores | Priority | Status | Originality and notes |
|---|---|---|---|---|---|
| C01 | Block the network for offline tools on Linux | 7/8/8/8/8/8 | high | done (R01) | macOS had it; Linux equivalent not found |
| C02 | `--keep-going` for batches, errors name the file | 5/8/6/8/9/9 | high | done (R02) | not found |
| C03 | `cw cache` to see and clear stored files | 5/8/6/8/9/9 | high | done (R03) | not found |
| C04 | Linked pictures and styles in HTML to PDF | 6/8/7/8/8/8 | high | done (R04) | not found |
| C05 | ffmpeg utilities in folders with `%` | 3/5/4/9/10/10 | medium | done (R05) | not found |
| C06 | Recover after the folder is moved or renamed | 5/9/7/9/9/9 | high | done (R06) | PR #30 touches installs, does not handle a move |
| C07 | scikit-image in folders with `[ ]` | 4/7/5/9/9/9 | high | done (R07) | not found |
| C08 | Markdown with linked images to DOCX and ODT | 5/7/6/7/7/8 | medium | deferred | refusal reproduced. Pandoc runs sandboxed and cannot read the files; needs Markdown parsing in the engine or a contract change, so design it first |
| C09 | `cw doctor`: report what is missing or broken | 4/6/4/?/8/9 | medium | pending | check originality first |
| C10 | `--json` output for the CLI | 3/6/4/?/8/9 | medium | pending | check originality first |
| C11 | Parallel batches (`--jobs`) | 5/7/7/?/6/7 | medium | pending | needs care with the one-process-per-tool model |
| C12 | Retry downloads on connection errors | 3/5/4/?/9/9 | low | pending | small |
| C13 | MCP progress notifications | 5/6/5/4/7/8 | low | rejected | overlaps a file changed by open PR #811 |
| C14 | Settings in recipes | 6/7/7/?/5/6 | low | deferred | contract change, needs an RFC first |
| C15 | `html-to-pdf` refuses PDF, Office, RTF and Markdown input | 2/7/5/9/10/8 | high | done (R08) | no open PR found that fixes it |
| C16 | Issue #932, sideways TIFF | n/a | low | rejected | upstream Pillow bug, fixed in 13.1.0; #276 updates it |
