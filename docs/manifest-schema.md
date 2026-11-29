# Run manifest schema

A Mythos film run writes `manifest.json` at the root of its run directory.
(Lesson runs write a simpler manifest of steps and timings; see the main README.)
The file now carries `schema_version` so readers can detect and migrate
contract changes instead of silently desyncing from new pipeline code.

## Current version

`schema_version` is `2`.

New manifests also include:

- `artifacts.validation` → `validation.json`
- a validation gate flag, `status.validation`

A resumed run also records each resume under `resumes`: when, the step it
restarted from, which steps it reused, and the model.

## `validation.json`

Every run workspace is seeded with:

```json
{
  "latex": null,
  "manim_code": null,
  "complexity": null,
  "ran_at": null
}
```

After static checks, the same file is rewritten with the structured
LaTeX report, the Manim AST report, a small complexity summary, and
`ran_at`.

## Migrations

Loaders run `migrate_manifest()` before trusting a file.

| From | To | Change |
|---|---|---|
| missing / `0` | `1` | Insert `schema_version` and the `artifacts` map |
| `1` | `2` | Add `validation.json` to `artifacts` and the validation gate flag |

A future bump must add `migrations[from_version]` and a unit test that
round-trips a fixture from the previous version to the new one.

The writer is `src/mythos/manifest_schema.py`.
