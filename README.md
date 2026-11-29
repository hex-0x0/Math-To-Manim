# Math-To-Manim (slim fork)

Ask a question about a physics or math idea and get the answer at the level you
need: a few sentences, a plot, a GIF, a short video or a full explainer. Claude
plans it through the `claude` command-line tool and your existing Claude login.
Every number comes from a physics model whose checks must pass first.

| Command | What you get | Model calls | Typical time |
|---|---|---|---|
| `m2m ask "…"` | A checked text answer, then each higher level on request with `m2m more` | 1 | ~20 s for text |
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

## Ask (recommended)

```bash
.venv/bin/m2m ask "Why does a swinging pendulum slow down and stop?"
.venv/bin/m2m more                   # the next level for the last run
.venv/bin/m2m more --to explainer    # every level up to the explainer
.venv/bin/m2m ask "…" --to gif       # straight to a level
```

### Levels

Each level includes every level below it. Start low and climb only as far as
you need.

| Level | File | What it is | Time on top of the level below |
|---|---|---|---|
| `text` | `answer.md` | A few sentences, the key equation, and a table of the numbers with what each one means. Also printed in the terminal. | ~20 s (the one model call) |
| `plot` | `figure.png` | A static figure of the model's series | ~2 s |
| `gif` | `anim.gif` | A looping animation, with the system (e.g. the pendulum) moving beside its trace | ~15 s |
| `video` | `video.mp4` | One or two Manim beats showing one idea in motion | ~10 s |
| `explainer` | `explainer.mp4` | Up to 8 Manim beats with captions, 30–90 s | ~20 s |

`more` never calls the model. It re-runs the physics (under a second, and its
checks must pass again) and renders the next level from the same plan, so a
higher level cannot disagree with a lower one.

### How a run works

1. **Plan, with one model call.** Claude reads the list of available `phy`
   models and returns one plan with a section for every level. Prose names
   numbers by placeholder, such as `{Td:.3f}`, and never types them. A plan is
   sent back once with the reasons if it types a decimal, names an unknown
   series or quantity, plots series with different units on one axis, or runs
   too long.
2. **Physics.** The chosen `phy` model runs and all of its checks must pass:
   units, closed-form solutions, limit cases, conservation laws and solver
   convergence. **If any check fails, nothing is rendered.**
3. **Fill.** The placeholders are filled from the computed quantities.
4. **Render** each level up to the one asked for. The plot and GIF come from
   `phy`'s matplotlib renderers. The video and explainer play the plan through a
   fixed Manim template made of ready-made components. No model-written code runs.

When no `phy` model fits the question, for example "what does sin(x)/x look
like?", the planner leaves the model out. The answer is then marked
**Unchecked**, and the plot and GIF draw the expression as written, with a
small "unchecked" tag. A level the plan has nothing for is skipped and listed
as skipped.

### Beat kinds (video and explainer)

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
| `--to LEVEL` | `ask`: highest level to make now (default `text`). `more`: level to reach (default the next one) |
| `-q l\|m\|h\|p\|k` | Manim quality for video and explainer: 480p15 (default), 720p30, 1080p60, 1440p60, 4K |
| `--model ID` | Model for the planning call (default `claude-opus-5-5`; `claude-sonnet-5-5` is faster) |
| `--plan-file plan.json` | Skip the model and use your own plan; see [`examples/plans/damped_pendulum.json`](examples/plans/damped_pendulum.json) |

`more` takes a run id, a path or `last` (the default).

### What a run leaves behind

```
runs/ask/<timestamp>-<slug>/
  question.txt      what you asked
  plan.raw.txt      Claude's reply (plan.retry.raw.txt if it was sent back)
  plan.json         the plan, placeholders intact
  checks.json       every physics check, the quantities, params and a code hash
  data.npz          the model's arrays
  lesson.json       the plan with all numbers filled in
  answer.md         text
  figure.png        plot   (figure.json: what made it and whether it was checked)
  anim.gif          gif    (anim.json)
  video.mp4         video  (render-video.log)
  explainer.mp4     explainer (render-explainer.log)
  lesson_scene.py   the fixed Manim template
  manifest.json     timings, outputs, skipped levels and status
```

### Checks catch numbers, not wording

The checks prove the numbers are right. They cannot prove that a sentence says
what a number means. In one test run the planner wrote "keeps 53% of its
*height*" for a quantity that is the fraction of the *angle* kept; the fraction
of height kept is 28%. Quantity descriptions in `phy` are written to prevent
this, and `answer.md` lists each number next to its description, but still read
the prose.

## Film mode (the original Mythos chain)

```bash
.venv/bin/m2m run "Why does a top precess?" --render -q m
```

Six reasoning stages (intent, cartographer, curriculum, math-director,
cinematographer, scene-composer) each write a JSON file. Then codegen writes
`mythos_scene.py`, static checks run, Manim renders, and up to 3 repair rounds
follow. Runs land in `runs/mythos/<timestamp>-<slug>/`. Film mode is separate from the levels above.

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
| `M2M_RUNS_DIR` | `<checkout>/runs` | Parent folder of `mythos/` (film) and `ask/` |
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

To add a topic to `m2m ask`, add a model under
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
upstream repository for those. `ask`, its levels and `phy` were added here.

MIT. See [LICENSE](LICENSE).
