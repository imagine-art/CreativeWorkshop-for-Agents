# Validate an SVG file

Use `vector.svg.validate` to check an SVG document for XML errors, bad `viewBox` or dimensions, duplicate IDs, broken internal `url(#...)` or `href="#..."` references, malformed path or transform syntax, invalid inline CSS, portability warnings, and security hazards.

```sh
bin/cw run vector.svg.validate conformance/fixtures/vector/mark.svg -o report.json
bin/cw run vector.svg.validate icon.svg --strict true -o report.json
```

The output is a JSON report containing `valid`, `error_count`, `warning_count`, `element_count`, `id_count`, and the list of `issues` (each with `severity`, `code`, `element`, and `message`).

- `strict` (default `false`): when `true`, portability warnings also mark `valid` as `false`.
- `check_security` (default `true`): flags inline `<script>` tags, `on*` event handler attributes, and `javascript:` URLs as errors.
- `max_issues` (1 to 500, default 100): caps the number of issues returned in the report.
