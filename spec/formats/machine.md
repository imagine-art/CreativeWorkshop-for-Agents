# machine@1: every machine.yaml

| Field | Required | Meaning |
|---|---|---|
| `machine` | yes | unique name, same as the folder |
| `kind` | yes | `module`, `provider`, `runtime`, `interface`, `crawler`, `kit` |
| `implements` | yes | the contract it fulfils, e.g. `store@1` |
| `requires` | no | contracts it needs, injected by assembly; `?` suffix = optional |
| `entry` | yes | file the composer or runtime loads/starts |
| `version`, `status`, `license`, `maintainers` | yes | its own lifecycle |
| `upstream`, `runtime`, `bindings` | providers | what it wraps, how it runs, what it does |

### Provider `runtime` minimal-fetch options (`runtime-venv`)
Providers must never pull full upstream git history or unused repository files. Declare only what is needed:
- `requirements`: path to a pinned `requirements.txt` (optional when `source` or `binary` is used alone).
- `source`: `{ repo, ref, paths, strip_git?, python_path? }`: shallow (`--depth 1`), blobless (`--filter=blob:none`), sparse checkout of only `paths`, available via `CW_SOURCE_DIR` and `site-packages`.
- `binary`: map of `<os>-<arch>` (`darwin-arm64`, `darwin-x86_64`, `linux-x86_64`, `linux-arm64`, `windows-x86_64`) to `{ url, sha256, executable, extract? }`: downloads and verifies only the single binary into `CW_BIN_DIR`.

In-process Python machines expose `create(config: dict, deps: dict) -> object`.
`deps` is keyed by contract name (`store`, `runtime` …); a machine never names another machine.
