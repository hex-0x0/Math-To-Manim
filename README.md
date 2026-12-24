# Math-To-Manim (slim fork)

Ask a question about a physics or math idea and get the answer at the level you
need: a few sentences, a plot, a GIF, a short video or a full explainer. From the
GIF up you watch a **simulated instance** of the system: the pendulum swinging,
two gas parcels on a turning disk pulling apart, ripples from two slits
interfering. Every frame is drawn from
solved equations, not animated by hand. Claude plans it through the `claude`
command-line tool and your existing Claude login.

| Command | What you get | Model calls | Typical time |
|---|---|---|---|
| `m2m "…"` | A text answer, then each higher level when you ask for it | 1, plus 1 if the plan needs a correction | 20–80 s for text |
| `m2m run "…"` | A long cinematic 3D film from the original six-stage Mythos chain. Good for the occasional showpiece. | 8 or more | 30 min or more |

[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)

## Install

**1. System packages.** Manim needs Cairo, Pango, FFmpeg and LaTeX. On Debian or Ubuntu:

```bash
scripts/bootstrap-render.sh
```

That installs the packages listed in
[`requirements-system.txt`](requirements-system.txt)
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
.venv/bin/m2m "Why does a swinging pendulum slow down and stop?"
```

You get the text, then a prompt that takes you as far as you want:

```
[Enter = plot | gif | video | explainer | zeta=<value> | zeta=<a>,<b> to compare | describe a change | ask a question? | explore | q]
>
```

Press Enter for the next level, type a level to jump to it, type `zeta=0.3` to
try another value, `zeta=0.05,0.3` to see both side by side, or say what you
want different ("show two pendulums"). Anything ending in `?` is a follow-up question.

The same steps as single commands, for scripts or for picking up a run later:

```bash
.venv/bin/m2m "…" --to gif           # straight to a level, no prompt
.venv/bin/m2m more                   # the next level for the last run
.venv/bin/m2m more --to explainer    # every level up to the explainer
.venv/bin/m2m change zeta=0.3        # what if? A new run, no model call
.venv/bin/m2m change zeta=0.05,0.3   # compare 2 to 4 values side by side, no model call
.venv/bin/m2m change "make the barrier twice as wide"   # revise it, one model call
.venv/bin/m2m follow "What if it is twice as heavy?"    # a follow-up question, one model call
.venv/bin/m2m explore --open         # an interactive page with sliders, no model call
.venv/bin/m2m runs                   # list your runs
.venv/bin/m2m gallery --open         # one page with all of them, no model call
```

A comparison adds `compare-<name>-<values>.png` (one curve per value) and `.gif`
(all of them moving on one clock, to one scale) to the run. Every variant must
pass its checks.

A **follow-up** is answered in text from the same run. It can measure something new
(how long until it first points along the field?) or solve the system again with
other values and compare before and after. Those numbers are computed and checked
like the rest. Answers are added to `followups.md`, and the run itself does not
change. If the run cannot answer, you get a command to try instead.

**`explore`** writes `explore.html` into the run and `--open` opens it in your browser.
Play, pause and scrub the system, move a slider to change a parameter, and watch the
numbers and a graph follow. Grey in the graph is the run's own values.

- The page solves nothing itself. Python solves every slider position first, so expect a
  few seconds, or up to about a minute for slow systems. After 45 s it stops and offers
  the values it has.
- Up to 3 sliders work together: every combination is solved, with 5 to 9 values each,
  as far as about 35 s allows. For slow systems (2D fields, gases) moving one slider puts
  the others back. The page says which of these applies.
- `m2m explore k=1..5` or `m2m explore k=1,2,5 m=1..3` picks the sliders yourself.
- A value or combination whose solution fails an accuracy check is left out, and the page says so. If
  only a formula stops matching, such as a small-angle period at a large angle, the
  motion is shown with a note.
- It is one file that works offline, 0.1 to about 20 MB. The run's own pictures and
  videos show up in it while they sit in the same folder.

**`gallery`** writes `runs/ask/index.html`: a card for each run with its picture, question
and links, and a search box. Once that file exists, every later run adds itself.

Any other `change` makes a new run and leaves the first one alone. With new values, every number is
recomputed and the checks run again; the wording stays, and `answer.md` says
so. If the checks fail with the new values, the plan goes to the model once to
be corrected.

### Levels

Each level includes every level below it. Start low and climb only as far as
you need.

| Level | File | What it is | Time on top of the level below |
|---|---|---|---|
| `text` | `answer.md` | A few sentences, the key equation, and a table of the numbers with what each one means. Also printed in the terminal. | 20–80 s (the one model call) |
| `plot` | `figure.png` | A static figure of the simulated series | ~2 s |
| `gif` | `anim.gif` | The system itself moving, drawn from the simulation (matplotlib) | ~15 s |
| `video` | `video.mp4` | The same simulation in Manim, plus at most one more beat | 20–50 s |
| `explainer` | `explainer.mp4` | Up to 8 Manim beats with captions, 30–90 s, opening with the simulation | ~30–60 s |

`more` never calls the model. It re-runs the physics (its checks must pass again;
a solution that took over 2 seconds is kept in `runs/ask/.solved` and reused as
long as the equations, values and code are the same) and renders the next level from the same plan, so a
higher level cannot disagree with a lower one.

### Where the physics comes from

The planner picks one of these sources, and every output says which:

| Label | Source | What the checks prove |
|---|---|---|
| **Checked** | A hand-built `phy` model (today: the damped pendulum) | The numbers, and the physics against closed forms, limit cases and conservation laws |
| **Simulated** | A simulation spec the planner writes for the question | The motion solves the stated equations accurately, and measured values match the stated theory. Not that the equations are the right physics. |
| **Calculated** | A spec without motion: lens rays, forces on a bridge, a circuit | The drawn values are finite and agree with a second route to the same number, e.g. where two rays cross against the lens equation. Not that the formulas are the right physics. |
| **Unchecked** | There is no system to draw (e.g. "what does sin(x)/x look like?") | Nothing: text and a plot of the expression, no GIF or video |

A **simulation spec** is data, not code: parameters, state variables with
initial values, the time derivative of each, derived series, quantities to
measure, checks, and a **scene** that says how to draw the system. For the
magnetorotational instability it is Hill's equations for two parcels joined by
a field line, drawn on a turning disk; see
[`examples/plans/magnetorotational_instability.json`](examples/plans/magnetorotational_instability.json).
`phy.sim` screens every expression against an allow-list of names and
characters before SymPy parses it, solves the equations with SciPy (DOP853),
and runs the checks:

- the solver reaches the end with finite values;
- a looser tolerance gives the same motion (to 1e-4). For chaotic systems,
  where any two runs eventually separate, `checks.converge_until` limits this to
  the early motion;
- every measured quantity is a finite number (a "period" from a run too short
  to oscillate twice blocks the render instead of printing "nan");
- declared invariants, such as energy, stay constant;
- fields are solved again on half the grid and must barely change;
- measured quantities match theory, e.g. the growth rate fitted from the run
  equals the dispersion relation's 0.75 Ω. The spec must include at least one
  check of this kind or an invariant, and its tolerance is capped (10% for
  theory, 5% for invariants) so a check cannot be made meaningless.

**Waves, heat and wave functions** are fields on a grid. The spec gives
`grid`, `fields` and their equations, e.g. `"v": "c**2*u_xx"`, in one or two
dimensions with fixed, free or periodic edges. `derived` turns a field into a
series: an integral, a maximum, or its value at a point. See
[`two_slits.json`](examples/plans/two_slits.json) (2D) and
[`quantum_tunnelling.json`](examples/plans/quantum_tunnelling.json) (1D).

**Bounces and collisions** are `events`: when an expression crosses zero, the
state jumps, e.g. `{"when": "y", "set": {"v": "-e*v"}}`. Touching bodies pass a
hit along in order, and bounces that pile up without end are refused instead of
letting the ball fall through the floor. See
[`newtons_cradle.json`](examples/plans/newtons_cradle.json).

**Many bodies and random motion** are a `swarm`: up to 1000 alike bodies (200 if
they act on each other) with random starts, pair forces and noise. Runs repeat
exactly, because the random numbers come from a seed. `derived` takes the mean,
sum or spread over the bodies. With noise, the check is that half the time step
along the same random path gives the same motion. See
[`maxwell_speeds.json`](examples/plans/maxwell_speeds.json).

**3D scenes** give positions as `[x, y, z]`, with a floor grid for depth and an
optional camera angle; see
[`magnetic_bottle.json`](examples/plans/magnetic_bottle.json) and
[`spinning_top.json`](examples/plans/spinning_top.json). `turn` swings the camera
slowly round during the run, which shows depth. Near things hide far ones, and a rod
through a box disappears inside it. Solid bodies are a `ball`, a `box`, a `cylinder` (also a
disk, a wheel or a cone) and flat plates (`polygon`), shaded by one light. Everything is cut
into small pieces and drawn far to near, so where two solids overlap in space the seam is a
little rough. The view is orthographic, and there are no shadows.

**Still pictures** answer questions where nothing moves by itself. The spec has
parameters and formulas but no equations of motion, and the plot is the drawn system
instead of a curve. There is no GIF; the video compares cases and `explore` moves the
sliders. See [`converging_lens.json`](examples/plans/converging_lens.json).

**Fields of force and flow** are `vectors`: a grid of arrows for an electric field,
a wind or a current, which can follow the bodies that cause it. Longer means
stronger, but lengths level off near a source so its neighbours stay readable. See
[`electric_dipole.json`](examples/plans/electric_dipole.json). `lines` draws the
same kind of field as field lines, traced from the charges that make it; see
[`like_charges.json`](examples/plans/like_charges.json). Lines show the shape of a
field, not its exact strength. Both are for 2D scenes only.

Scene items are particles (with trails), rods, springs, arrows, solid boxes and polygons, circles,
turning disks, anchors, live text, swarms, grids of vectors, field lines, curves (a string, a wave) and heatmaps (a
field as colour). Their positions are expressions of the
simulated state, so the GIF (matplotlib) and the video and explainer (Manim)
draw every frame from the same solved arrays.

**Solid shapes** in 2D are a `box` (centre, size and turn), a `ball` or a `polygon` (its
corners), for blocks, wheels, ramps, planks and walls. They hide what is listed before them. Particles,
arrows, rods, springs, circles and solid shapes can carry a `label`: it sits beside the
item (an arrow's at its tip), or inside a shape that has room, and moves aside
for arrows, bodies and other labels. See
[`block_on_ramp.json`](examples/plans/block_on_ramp.json).

The **figure** need not be a curve over time. It can also be a sweep (the
simulation repeated for up to 40 values of a parameter, e.g. a resonance curve),
one series against another (a phase portrait), a histogram over a swarm, a
field at several times, or the scene itself at one moment. In a sweep, values whose checks fail are left out and
the figure says how many; the comparison with theory is the drawn curve. See
[`swing_resonance.json`](examples/plans/swing_resonance.json).

### How a run works

1. **Plan, with one model call.** Claude reads the list of `phy` models and
   returns one plan for every level: the physics source, the scene, the answer,
   the figure, the GIF, the video beats and the explainer beats. Prose names
   numbers by placeholder, such as `{Td:.3f}`, and never types them. A plan is
   sent back once with the reasons if it types a decimal, names something that
   does not exist, writes an expression outside the allow-list, mixes units on
   one axis, or runs too long.
2. **Physics.** The model or simulation runs and all of its checks must pass.
   If one fails, the plan goes back to the model once with the failures, and
   `answer.md` says it was corrected. **If a check still fails, nothing is
   rendered.**
3. **Fill.** The placeholders are filled from the computed quantities.
4. **Render** each level up to the one asked for. No model-written code runs.

### Beat kinds (video and explainer)

| Kind | Shows |
|---|---|
| `headline` | A short full-screen sentence or question |
| `equation` | A LaTeX equation built term by term, with highlighted terms |
| `value` | One computed number in large type, e.g. "Each swing keeps 53% of its angle" |
| `plot` | Model series drawn over time, with marks at computed times |
| `sim` | The scene playing: the simulated system moving, with a clock. With `plot`, up to 3 series are drawn beside it on the same clock |
| `compare` | The scene side by side for 2 or 3 values of a parameter, each solved and checked |
| `chart` | The figure, when it is a sweep, phase portrait, histogram or field snapshot |
| `rig` | The pendulum moving next to its own trace (pendulum model only) |

### Options

| Flag | Meaning |
|---|---|
| `--to LEVEL` | `ask`: highest level to make now (default `text`, then the prompt). `more`: level to reach (default the next one). `change`: default the level the original reached |
| `-q l\|m\|h\|p\|k` | Manim quality for video and explainer: 480p15 (default), 720p30, 1080p60, 1440p60, 4K |
| `--model ID` | Model for the planning call (default `claude-sonnet-5-6`; `claude-opus-5-5` for harder questions) |
| `--plan-file plan.json` | Skip the model and use your own plan; see [`examples/plans/damped_pendulum.json`](examples/plans/damped_pendulum.json) |

`more` takes a run id, a path or `last` (the default); `change` takes the same
after `--run`.

### What a run leaves behind

```
runs/ask/<timestamp>-<slug>/
  question.txt      what you asked
  plan.raw.txt      Claude's reply (plan.retry.raw.txt if it was sent back)
  plan.json         the plan, placeholders intact
  plan.failed.json  the first plan, if its physics failed and it was corrected
  checks.json       every physics check, the quantities, params and a code hash
  data.npz          the model's arrays
  lesson.json       the plan with all numbers filled in
  answer.md         text
  figure.png        plot   (figure.json: what made it and whether it was checked)
  anim.gif          gif    (anim.json)
  video.mp4         video  (render-video.log)
  explainer.mp4     explainer (render-explainer.log)
  lesson_scene.py   the fixed Manim template
  compare-*.png/gif comparisons, if you asked for any
  followups.md      follow-up questions and answers, if you asked any
  explore.html      the interactive page, if you asked for it
  chart.json        the figure's curves, if it is not a curve over time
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
.venv/bin/m2m resume <run-id> --from cinematographer --model claude-opus-5-5
```

`resume` reuses every saved stage file that passes its health check and
restarts at the first one that is missing or broken. `--from STEP` forces a
restart no later than `STEP`, which is one of the six stages, `codegen` or
`render`. With all six stages saved and a scene file present, it goes straight
to checking and rendering.

### Other commands

| Command | Purpose |
|---|---|
| `m2m runs --film` | List film runs, newest first |
| `m2m gif <run-id or .mp4>` | Palette-optimised GIF |
| `m2m run "…" --offline --render` | Fixed rehearsal scene with no model calls, to test the toolchain |
| `m2m run "…" --companions paper,lean` | Also write a LaTeX paper and a Lean file ([docs](docs/MYTHOS_COMPANIONS.md)) |
| `m2m serve-api` / `m2m serve-mcp` | REST API (needs the `api` extra) or MCP server over the film chain |

## Configuration

Settings come from the environment or a local `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `M2M_MODEL` | `claude-sonnet-5-6` | Model for every call |
| `M2M_MODEL_FALLBACKS` | `claude-opus-5-5` | Models tried in order if the main one fails (`''` disables) |
| `M2M_TIMEOUT` | `900` | Seconds per model call (film mode) |
| `M2M_RENDER_TIMEOUT` | `1800` | Seconds per render |
| `M2M_RUNS_DIR` | `<checkout>/runs` | Parent folder of `mythos/` (film) and `ask/` |
| `M2M_COMMAND` | `claude` | The Claude CLI to run (name or path) |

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
phy animate damped_pendulum --t-max 8 -o swing.gif       # the pendulum swinging, GIF or MP4
phy quick "exp(-a*t)*cos(3*t)" --var t -p a=0.3           # plot an expression as written, no checks
phy quick '\frac{\sin x}{x}' --range -20 20               # LaTeX input works too
```

To make a topic **Checked** instead of **Simulated**, add a model under
[`src/phy/models`](src/phy/models) with its own checks and a `scene`, and import
it in `src/phy/models/__init__.py`. The planner prefers it from the next run on.

Simulations and scenes also work from Python:

```python
from phy.sim import run
from phy import scene

result = run(spec)                      # spec: the "sim" object of a plan
look, arrays = scene.evaluate(scene_spec, result.namespace(), len(result.t))
scene.animate(look, arrays, result.t, "out/system.gif")
```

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
