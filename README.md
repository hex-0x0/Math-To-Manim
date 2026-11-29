# Math-To-Manim (slim fork)

Turn a question about a physics or math idea into a Manim video, using Claude
through the `claude` command-line tool and your existing Claude login.

This fork keeps one pipeline, **Mythos**, and adds a fast **lesson** mode for
learning:

| Command | What you get | Model calls | Typical time |
|---|---|---|---|
| `m2m lesson "…"` | A 30–90 s 2D learning video. Every number on screen is computed and checked by a physics model in [`phy`](#the-phy-package) before anything renders. | 1 | under a minute |
| `m2m run "…"` | A long cinematic 3D film from the original six-stage Mythos chain. Good for the occasional showpiece. | 8 or more | 30 min or more |

[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)

## Install

**1. System packages.** Manim needs Cairo, Pango, FFmpeg and LaTeX. On Debian or Ubuntu:

```bash
scripts/bootstrap-render.sh
```

That installs the packages listed in
[`requirements/requirements-system.txt`](requirements/requirements-system.txt)
with `apt-get` (it asks for sudo).

**2. Python environment.** Python 3.11 or newer:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[render,dev,latex]"
```

This installs both commands, `m2m` and `phy`. The `latex` extra is only
needed so `phy quick` can read LaTeX input.

**3. Claude login.** Every model call runs `claude -p` with your subscription
login. Check it once:

```bash
claude /login
.venv/bin/m2m doctor --ping
```

`doctor` checks the backend, Manim, FFmpeg, LaTeX and the runs folder.
`--ping` also makes one short call per configured model.

## Lesson mode (recommended)

```bash
.venv/bin/m2m lesson "Why does a swinging pendulum die down, and how do underdamped, critically damped and overdamped motion differ?"
```

What happens:

1. **Plan, with one model call.** Claude reads the list of available `phy`
   models and returns a plan of at most 8 beats and 90 seconds. Captions name
   numbers by placeholder, such as `{Td:.3f}`, and never type them. A plan
   that types a decimal, uses an unknown series or quantity, or runs too long
   is sent back once with the reasons.
2. **Physics.** The chosen `phy` model runs and all of its checks must pass:
   units, closed-form solutions, limit cases, conservation laws and solver
   convergence. **If any check fails, nothing is rendered.**
3. **Assemble.** The placeholders are filled from the computed quantities.
   The scene is a fixed template that plays the plan with ready-made
   components. No model-written code runs.
4. **Render.** Each beat is its own Manim section.

A typical run takes about 13 s to plan, under 1 s for the physics and about
20 s to render at `-q l`. The video ends up in
`runs/lessons/<run>/lesson.mp4`.

### Beat kinds

| Kind | Shows |
|---|---|
| `headline` | A short full-screen sentence or question |
| `equation` | A LaTeX equation built term by term, with highlighted terms |
| `value` | One computed number in large type, e.g. "Each swing keeps 53% of its angle" |
| `plot` | Model series drawn over time, with marks at computed times |
| `rig` | The physical system (e.g. the pendulum) moving next to its own trace |

### Options

| Flag | Meaning |
|---|---|
| `-q l\|m\|h\|p\|k` | Render quality: 480p15 (default), 720p30, 1080p60, 1440p60, 4K |
| `--model ID` | Model for the planning call (default `claude-opus-5-5`; `claude-sonnet-5-5` is faster) |
| `--plan-file plan.json` | Skip the model and render your own plan; see [`examples/lesson/damped_pendulum.json`](examples/lesson/damped_pendulum.json) |
| `--resume RUN_DIR` | Re-run the physics and render of a saved run, without a model call |
| `--no-render` | Stop after writing `lesson.json` |

### What a lesson run leaves behind

```
runs/lessons/<timestamp>-<slug>/
  question.txt      what you asked
  plan.raw.txt      Claude's reply (plan.retry.raw.txt if it was sent back)
  plan.json         the plan, placeholders intact
  checks.json       every physics check, the quantities, params and a code hash
  data.npz          the model's arrays
  lesson.json       the plan with all numbers filled in
  lesson_scene.py   the fixed scene template
  render.log        Manim output
  lesson.mp4        the video
  manifest.json     timings and status
```

### Checks catch numbers, not wording

The checks prove the numbers are right. They cannot prove a caption says what
a number means. In one test run the planner wrote "keeps 53% of its *height*"
for a quantity that is the fraction of the *angle* kept; the fraction of
height kept is 28%. Quantity descriptions in `phy` are written to prevent
this, but still read the captions.

## Film mode (the original Mythos chain)

```bash
.venv/bin/m2m run "Why does a top precess?" --render -q m
```

Six reasoning stages (intent, cartographer, curriculum, math-director,
cinematographer, scene-composer) each write a JSON file. Then codegen writes
`mythos_scene.py`, static checks run, Manim renders, and up to 3 repair rounds
follow. Runs land in `runs/mythos/<timestamp>-<slug>/`.

It is slow and expensive. Each stage regenerates a larger document (up to
about 25k output tokens), and codegen reads all of them. Ask for one focused
idea: a broad prompt can plan a film so long that a stage's reply exceeds the
CLI's output limit.

### Resume a run

A stage that fails or times out no longer costs the whole run:

```bash
.venv/bin/m2m resume last --timeout 2400 --render
.venv/bin/m2m resume <run-id> --from cinematographer --model claude-sonnet-5-5
```

`resume` reuses every saved stage file that passes its health check and
restarts at the first one that is missing or broken. `--from STEP` forces a
restart no later than `STEP`, which is one of the six stages, `codegen` or
`render`. With all six stages saved and a scene file present, it goes straight
to checking and rendering.

### Other commands

| Command | Purpose |
|---|---|
| `m2m runs` | List film runs, newest first |
| `m2m gif <run-id or .mp4>` | Palette-optimised GIF |
| `m2m run "…" --offline --render` | Fixed rehearsal scene with no model calls, to test the toolchain |
| `m2m run "…" --companions paper,lean` | Also write a LaTeX paper and a Lean file ([docs](docs/MYTHOS_COMPANIONS.md)) |
| `m2m serve-api` / `m2m serve-mcp` | REST API (needs the `api` extra) or MCP server over the film chain |

## Configuration

Settings come from the environment or a local `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `M2M_MODEL` | `claude-opus-5-5` | Model for every call |
| `M2M_MODEL_FALLBACKS` | `claude-sonnet-5-5` | Models tried in order if the main one fails (`''` disables) |
| `M2M_TIMEOUT` | `900` | Seconds per model call (film mode) |
| `M2M_RENDER_TIMEOUT` | `1800` | Seconds per render |
| `M2M_RUNS_DIR` | `<checkout>/runs` | Parent folder of `mythos/` and `lessons/` |
| `M2M_COMMAND` | `claude` | Backend CLI: `claude`, `codex`, `fugu-api` or a path |

The full list is in [`src/mythos/settings.py`](src/mythos/settings.py).

Model calls run in isolation:

- `claude -p` runs with no tools, no MCP servers, no slash commands and no
  user or project settings.
- It runs from an empty working directory, so no `CLAUDE.md` is loaded.

That cuts the fixed overhead of each call from about 35k input tokens to
about 3k.

## The `phy` package

`phy` lives in [`src/phy`](src/phy). It holds the physics models, their checks,
and matplotlib renderers you can use on their own. Output goes to `./out/`:

```bash
phy list                                                  # available models
phy check damped_pendulum -p zeta=0.2                     # run every check, print quantities
phy plot damped_pendulum -s theta,theta_small,envelope    # static figure (refuses if checks fail)
phy animate damped_pendulum -s theta -o swing.gif         # GIF or MP4 with the pendulum beside its trace
phy quick "exp(-a*t)*cos(3*t)" --var t -p a=0.3           # plot an expression as written, no checks
phy quick '\frac{\sin x}{x}' --range -20 20               # LaTeX input works too
```

To add a topic to lesson mode, add a model under
[`src/phy/models`](src/phy/models) with its own checks and import it in
`src/phy/models/__init__.py`. The planner sees it on the next run.

## Tests

```bash
.venv/bin/python -m pytest
```

No test calls a model. Tests that need the `api` extra (FastAPI) skip
when it is not installed.

## Credits and license

The original Math-To-Manim and the Mythos chain are by Christian H. Cooper
([HarleyCoops/Math-To-Manim](https://github.com/HarleyCoops/Math-To-Manim)).
This fork removes the other model pipelines and the showcase media; see the
upstream repository for those. Lesson mode and `phy` were added here.

MIT. See [LICENSE](LICENSE).
