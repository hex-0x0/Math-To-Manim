"""The plan: one model call writes every level, Python checks and fills it.

A plan answers one question at five levels, cheapest first::

    text       answer: a few sentences, the key equation, a table of numbers
    plot       figure: model series against time (or an expression, unchecked)
    gif        gif:    the system itself moving (its scene)
    video      video:  one or two Manim beats, one idea
    explainer  beats:  up to MAX_BEATS Manim beats with captions

The planner picks a verified physics model from ``phy`` (or none, for a purely
symbolic question). It never types a measured or derived number: prose says
``{Td:.3f}`` and the model's computed value is filled in.
"""

from __future__ import annotations

import copy
import json
import re
import string
from typing import Any

LEVELS = ("text", "plot", "gif", "video", "explainer")
#: Which plan key holds each level.
LEVEL_KEYS = {"text": "answer", "plot": "figure", "gif": "gif", "video": "video",
              "explainer": "beats"}

MAX_BEATS = 8
MAX_SECONDS = 90.0
MAX_VIDEO_BEATS = 2
MAX_VIDEO_SECONDS = 25.0
MAX_ANSWER_WORDS = 140
KINDS = ("headline", "equation", "value", "plot", "rig", "sim", "chart", "compare")
MAX_SWEEP = 40
#: A decimal number typed into prose, e.g. "2.016" (placeholders are allowed).
_TYPED_DECIMAL = re.compile(r"(?<![{\w.])\d+\.\d+")
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")

BEAT_SECONDS = {"headline": 3.0, "equation": 5.0, "value": 4.0, "plot": 9.0, "rig": 10.0,
                "sim": 10.0, "chart": 7.0, "compare": 10.0}

PLANNER_CHARTER = f"""You plan the answer to one physics question at five levels. The learner reads level 1
first and may then ask for the next level. The point is to SEE THE PHYSICS HAPPEN: from the gif up, the
learner watches a simulated instance of the system moving in real space (parcels orbiting, a bob swinging,
a charge spiralling), never a curve being traced. Every level must agree with the others.
You do not write code. You return ONE JSON object and nothing else.

WHERE THE PHYSICS COMES FROM (pick one)
A. "model": a phy model from AVAILABLE MODELS, when one fits. It is fully checked and has its own scene.
B. "sim": when no model fits but something moves, write a simulation spec. Python solves it and checks it:
   {{"title": "...",
     "params": {{"m": {{"value": 1.0, "unit": "kg", "description": "mass"}}, ...}},
     "state": {{"x": {{"initial": "x0", "label": "position", "unit": "m"}}, "v": 0}},
                                                    initial values (numbers or expressions of params),
                                                    optionally with a label and unit for plots
     "equations": {{"x": "v", "v": "-k/m*x - c/m*v"}}, d/dt of EVERY state variable
     "derived": {{"E": {{"expr": "m*v**2/2 + k*x**2/2", "label": "energy", "unit": "J"}}}},
     "quantities": {{"T_sim": {{"expr": "x", "reduce": "period", "unit": "s", "description": "measured period"}},
                    "T_theory": {{"expr": "2*pi*sqrt(m/k)", "unit": "s", "description": "period from theory"}}}},
     "checks": {{"invariants": [{{"name": "energy is conserved", "expr": "E", "rtol": 1e-6}}],
                "expect": [{{"name": "period matches 2 pi sqrt(m/k)", "value": "T_sim", "equals": "T_theory", "rtol": 0.01}}]}},
     "t_end": 20, "time_unit": "s"}}               time_unit "" when time is in scaled units
   - Use the standard textbook model of the mechanism (e.g. Hill's equations with magnetic tension for the
     MRI, Newton plus Lorentz force for a charge in a field), in units where the numbers are order 1.
   - Units are real units (m, s, J, rad, 1/s) or "" for scaled, dimensionless units. Never a stand-in
     letter like "L" or "T": a plot axis shows the unit.
   - WAVES, HEAT, WAVE FUNCTIONS and anything spread out in space: add "grid" and "fields" (state may
     then be {{}}). Python solves the partial differential equations on the grid:
       "grid": {{"x": [0, 10], "boundary": "fixed"}}          add "y": [lo, hi] for two dimensions
       "fields": {{"u": {{"initial": "exp(-(x-3)**2)", "label": "displacement", "unit": "m"}}, "v": 0}}
       "equations": {{"u": "v", "v": "c**2*u_xx"}}            d/dt of every field, first order in time
     Field expressions may use x (and y), t, params, state, fields and the derivatives u_x, u_xx (u_y, u_yy).
     boundary: fixed (edge keeps its value), free (zero slope) or periodic; or per axis {{"x":..,"y":..}}.
     Split complex fields into real and imaginary parts. Drive sources with smooth functions of x, y, t.
     To let waves leave, damp near the edges: "- 6*Max(abs(x)-L,0)*v". Make barriers with a large damping
     or a tall smooth potential. Resolve everything: at least 12 grid points per wavelength or pulse width
     ("points" per axis: up to 401 in 1D, default 201; up to 201 in 2D, default 121). In 2D keep t_end to
     a few domain crossings.
     "derived" turns fields into series over time: {{"expr": "(v**2 + c**2*u_x**2)/2", "over": "integral"}}
     (over: integral, max, min, argmax = the x of the maximum) or {{"expr": "u", "at": [5]}} (a probe
     point, one coordinate per axis). Quantities, plots and invariants use those series, never a field.
     Field invariants need rtol about 0.01. Typical checks: pulse speed (argmax, reduce slope), decay
     rate of a mode (probe, reduce growth), conserved integral, amplitude ratio.
   - BOUNCES, COLLISIONS, kicks and switches: add "events" (not with fields). The state jumps when an
     expression crosses zero:
       "events": [{{"when": "y - r", "direction": "down", "set": {{"y": "r", "v": "-e*v"}}}}]
     direction is down (falling through zero, the default) or up. "set" uses the values just before the
     jump, so an equal-mass collision swaps: {{"v1": "v2", "v2": "v1"}}. For bodies that touch, "when" is
     the gap between their surfaces. A ball losing energy bounces ever faster: end the run before the
     bounces pile up. Count events with a state variable whose equation is 0 and "set": {{"n": "n + 1"}}.
   - MANY BODIES or RANDOM MOTION (a gas, diffusion, Brownian motion, a star cluster, a chain of
     springs): add "swarm" (not with fields or events; "state" may be {{}}):
       "swarm": {{"count": 300, "seed": 1,
         "state": {{"x": "g1", "vx": "sqrt(T)*g2"}},     per body; initial values may use i (0..N-1), N,
                                                       u1..u4 (uniform 0-1) and g1..g4 (standard normal)
         "equations": {{"x": "vx", "vx": "fx"}},         may use the body's state, pair sums, params, state, t
         "pair": {{"fx": "G*d_x/(d_x**2+0.01)**1.5"}},   summed over the other bodies; d_x = x of the other
                                                       minus x of this one; keep it finite at zero distance
         "noise": {{"x": "sqrt(2*D)"}}}}                  random kicks per sqrt(time), for diffusion
     count at most 1000, or 200 with pair (use about 100). Walls: steep forces, "-k*Max(x-L,0)+k*Max(-x,0)".
     "derived" turns a swarm into series: {{"expr": "x**2", "over": "mean"}} (mean, sum, max, min, std).
     Energy of pairs: a pair term with half the pair energy, then "over": "sum". A swarm's averages
     scatter by about 1/sqrt(count), so average over time ("from") and use expect rtol 0.05 to 0.1.
     Colliding bodies are chaotic: set converge_until to a time before most have collided.
   - For chaotic systems add "converge_until": <time> to checks: solver accuracy is compared only up
     to then, before nearby trajectories separate.
   - reduce is one of max, min, final, initial, mean, growth (exponential rate of |expr| over the second
     half of the run), slope (straight-line rate of change), period. Add "from" and/or "to"
     (times: numbers or expressions of params and earlier quantities) to measure part of the run, e.g. one
     bounce, or the steady state after a transient. A quantity without reduce is an expression of params and
     of quantities listed above it (theory). Write theory in terms of the params, never with the number
     one of them has now: the reader can change them.
   - Tolerances: expect rtol at most 0.1, invariant rtol at most 0.05. Choose honest ones.
   - Include at least one expect check that compares something MEASURED from the run with theory, and an
     invariant whenever something is conserved. Use "atol" in expect when the theory value is 0.
   - Expressions: SymPy syntax using only declared names, t, numbers, + - * / ** ( ) and sin cos tan exp
     log sqrt abs atan2 sinh cosh tanh Max Min sign floor pi. Names must not be Python keywords.
   - WHEN NOTHING MOVES BY ITSELF (light through a lens or prism, forces on a bridge or a ladder, a
     circuit, a geometry or level diagram): still write a sim, with "state": {{}} and "equations": {{}}, and
     draw the thing itself as the scene. Everything then follows from params and "derived", which may use
     t and the derived series listed above them. The learner gets a page with sliders, so make what
     matters a parameter (the object's distance, the angle, the load) and compute every position from
     it. Checks: get one number in two different ways, e.g. where two drawn rays really cross against the
     lens formula, or the sum of all forces against 0 (with "atol").
     Choose one: a still picture (nothing uses t; "gif": null, "video": null, "t_end": 1, figure
     {{"scene": true}}, sim beats with t_max 5 show it in the explainer), or, when a change teaches more,
     let t move one thing slowly (the object walks to the lens: "do": "d0 - v*t") and make the gif and video.
C. Neither ("model": null, "sim": null) only when there is no system to draw (pure mathematics, a
   definition, history).

"scene" (required with "sim"; optional with a model, which has its own): what the system looks like.
   {{"items": [...], "view": [xmin, xmax, ymin, ymax]}}   positions are [x, y] expressions of t, state,
   derived and params. Draw the system in real space, the way it would look, not a graph. Items:
   {{"type":"particle","at":[x,y],"color":"blue","size":"s|m|l","label":"short name","trail":<seconds>}}
   {{"type":"rod","from":[x,y],"to":[x,y]}}  a straight line; with "color" a light ray or a wire, and with
     "dashed": true a construction line, an axis or a virtual ray      {{"type":"spring","from":[x,y],"to":[x,y],"color":"purple"}}
   {{"type":"arrow","from":[x,y],"vector":[vx,vy],"scale":1,"color":"red","label":"weight"}}   (force, velocity, field)
     The label sits beside the tip. Name every arrow this way, in one or two words, never with a colour key.
   {{"type":"box","at":[x,y],"width":1,"height":0.6,"angle":"-alpha","label":"block"}}   a solid block, cart,
     piston, beam or slit wall: its centre, its size and its turn anticlockwise in radians. 2D only
   {{"type":"polygon","points":[[x,y],[x,y],[x,y]]}}   any solid shape by its 3-40 corners: a ramp, a wedge, a
     prism, a wall; in 3D a flat plate or a loop of wire, with corners [x, y, z]
     Solid shapes hide what is listed before them, so list the ground first, bodies next and arrows last.
     Bodies people know as solid (a crate, a car, a door) are shapes, not dots; put them ON their surface.
   {{"type":"circle","center":[x,y],"radius":r,"dashed":true}}   {{"type":"anchor","at":[x,y]}} (a fixed support)
   {{"type":"disk","center":[x,y],"radius":r,"angle":"Omega*t"}}  (a turning disk or frame, with spokes)
   {{"type":"text","at":[x,y],"text":"separation {{sep:.2f}}"}}  (live values of state, derived, params, t)
   {{"type":"curve","x":"x","y":"A*u"}}   a 1D field as a line (a string, a wave); scale its height with a
     parameter so it is clearly visible, because x and y share one scale
   {{"type":"curve","s":[0,1],"x":"...s...","y":"...s..."}}   any curve with its own parameter s (a field line,
     a rope, a wall, a potential well)
   {{"type":"heatmap","value":"u","map":"diverging|sequential"}}   a 2D field as colour, filling the grid
     (diverging for signed waves, sequential for amounts such as temperature or |psi|^2); over a 1D grid
     add "y": [lo, hi] to draw it as a coloured bar (a hot rod). List it first, so other items lie on top.
   {{"type":"swarm","at":["x","y"],"size":"s","bodies":[0,150]}}   every body of a swarm as a dot (bodies
     optional: a range, to colour groups differently)
   {{"type":"vectors","vector":["-Y/(X**2+Y**2)","X/(X**2+Y**2)"],"x":[-3,3],"y":[-2,2],"count":16}}
     a FIELD OF FORCE OR FLOW as a grid of arrows (electric, magnetic, gravitational, wind, water): X and Y
     are the point each arrow sits on, next to t, state, derived and params, so the field can follow moving
     charges. Longer means stronger, capped near a source; "full" optionally sets the strength of a
     full-length arrow. List it before the bodies. 2D only. Whenever a field causes the motion, show it.
   {{"type":"lines","vector":["...X, Y..."," ..."],"x":[-3,3],"y":[-2,2],"around":[["x1",0]],"count":12}}
     FIELD LINES of the same kind of field, the classic picture of charges, magnets and currents. They start
     evenly spaced around each charge in "around" (list the positive charges only, or every charge when all
     have one sign), and/or pass through the points in "from": [[x,y],...]. Use lines for the shape of a
     field and vectors for its strength, rarely both. Not for a field that is the same everywhere.
   Particles, arrows, boxes, polygons, circles, rods and springs may have a "label"; it finds its own place.
   Any item may have "body": 0 to follow one body of the swarm: its expressions may then use that body's
     state, e.g. a red particle with a trail inside a gas.
   {{"type":"ball","center":[x,y],"radius":0.5,"label":"Earth"}}   a solid round body (a planet, a ball, a nucleus)
   3D: when the system is truly three-dimensional (a helix, a precessing top, a tilted orbit, a current loop),
     give every position and vector as [x, y, z] and curves a "z" (z is up). Python projects it, and near
     things hide far ones. Solid bodies:
     {{"type":"ball","center":[x,y,z],"radius":r}}      {{"type":"box","at":[x,y,z],"width":a,"depth":b,"height":c,
       "angle":"turn about its height, radians","axis":[ax,ay,az]}} (axis: where its height points, default up)
     {{"type":"cylinder","from":[x,y,z],"to":[x,y,z],"radius":r,"end_radius":0,"angle":"psi"}} a wheel, a rod, a
       coil's core, a disk (from and to close together) or a cone (end_radius 0). Give "angle" if it spins: its
       sectors then show the turning. A polygon in 3D is a flat plate and must be convex.
     Add {{"type":"floor","size":<half-width>,"z":<height>}} for depth when there is a ground, and optionally
     "camera": {{"azimuth": 35, "elevation": 22, "turn": 40}} (degrees) next to "items"; turn swings the view
     slowly round over the whole run (30 to 60; leave it out if the motion is hard to follow). Leave "view" out.
     Text positions become fractions of the picture, [0.03, 0.95] = top left. Draw rings as curves or thin
     cylinders. No disk, anchor, heatmap, vectors or lines in 3D.
   colors: blue orange green red purple sky yellow grey white. Pick t_end, initial values and the view so
   the motion is clearly visible and stays on screen for the whole run.
   - Draw what an observer would see. If the system rotates or orbits, draw it in the lab frame: put the
     bodies on their actual orbits (e.g. radius R0 + x at angle Omega*t + y/R0) and add a turning disk,
     even if the equations are written in a rotating frame. Exaggerate small offsets with a scale
     parameter so they are visible.
   - A clock is drawn top right automatically; do not add a time label. Keep text inside the
     view, near its top-left corner.

LEVELS
1. "answer" (always):
   {{"text": "3-6 plain sentences, <= {MAX_ANSWER_WORDS} words. No LaTeX and no braces except placeholders.",
     "equation": "the one key equation in LaTeX, or null",
     "numbers": ["model or sim quantity names worth a table, most important first; [] if neither"]}}
2. "figure": one static plot, or null if a plot would not help.
   With a model or sim: {{"series": ["<series>",...], "t_max": <seconds>, "notes": ["T = {{T_sim:.3f}} s"],
                          "log": false}}
   A picture of the scene itself at one moment: {{"scene": true, "t": 0, "notes": []}}. Use it for still
   pictures, force diagrams and layouts.
   With fields, instead of series: {{"field": "u", "times": [0, 1, 2], "notes": []}}  (snapshots, up to 5)
   Other charts with a model or sim, when the answer is not a curve over time:
     {{"sweep": "<parameter>", "range": [lo, hi], "points": 25, "quantity": "<measured quantity>",
       "theory": "<theory quantity>"}}   the simulation repeated for many values: resonance curves,
       thresholds, scaling laws. Often the best figure for "how does X depend on Y". Not for a swarm or 2D.
     {{"series": ["v"], "against": "x", "t_max": 20}}   one series against another: phase portraits, orbits
     {{"histogram": "sqrt(vx**2+vy**2)", "from": 10, "bins": 30, "theory": "q*exp(-q**2/2)",
       "x_label": "speed"}}   how a swarm is spread, pooled over times from..to (default the end). The
       theory is a normalised density of q, using params and quantities.
   With neither: {{"expression": "SymPy syntax", "var": "x", "range": [lo, hi], "params": {{}},
                   "title": "what the plot shows, <= 8 words", "x_label": "...", "y_label": "..."}}
   Keep expressions simple: no re()/im() wrappers, use real-valued forms.
3. "gif": the system moving (its scene), as a short loop: {{"t_max": <seconds>, "speed": <playback speed>}}.
   null when there is no model or sim.
4. "video": a list of 1-{MAX_VIDEO_BEATS} beats (<= {MAX_VIDEO_SECONDS:.0f} s) that SHOW the system moving: lead with a sim beat.
   null when there is no model or sim.
5. "beats": the explainer, a SHORT 2D learning video (30-{MAX_SECONDS:.0f} s), at most {MAX_BEATS} beats. When there is a
   scene, show the system moving early (a sim beat) before equations and plots.

BEAT KINDS (for "video" and "beats")
- sim: {{"kind":"sim","t_max":<seconds of simulated time>,"speed":<playback speed>,"caption":"..."}}
  (the scene playing; only with a model or sim). Add "plot": ["<series>"] (1-3 series, one unit) to draw
  their graph beside the scene on the same clock: the best way to show WHERE a curve comes from. The
  scene is then half as wide. Use it for one sim beat, in place of a separate plot beat of those series.
- compare: {{"kind":"compare","param":"zeta","values":[0.05,0.3],"t_max":...,"speed":...,"caption":"..."}}
  (the scene side by side for 2 or 3 values of one parameter; Python solves and checks each, so pick
  values for which every check still holds. Great for "what does X change?")
- chart: {{"kind":"chart","caption":"..."}}  (the figure drawn on screen, when it is a sweep, histogram,
  against or 1D field figure; plot beats are for series over time)
- headline: {{"kind":"headline","text":"a complete short sentence or question, <= 9 words"}}
- equation: {{"kind":"equation","latex":["part","part",...],"highlight":[indices],"caption":"..."}}
  latex is a list of MathTex parts so single terms can be highlighted. Symbols only, no measured values.
- value: {{"kind":"value","text":"one striking number, e.g. Each swing keeps {{swing_ratio:.0%}} of its angle","caption":"..."}}
- plot: {{"kind":"plot","series":["<series>",...],"t_max":<seconds>,"marks":[{{"t":"{{Td}}","label":"T_d = {{Td:.2f}} s"}}],"caption":"...","duration":<seconds to draw>,"log":false}}
  Set "log": true (in a plot beat or the figure) for anything that grows or decays exponentially: on a log
  axis it is a straight line whose slope is the rate, visible from the start. It plots magnitudes |value|.
- rig: {{"kind":"rig","series":"<angle series>","t_max":<seconds>,"caption":"..."}}  (only for models with a rig)

HARD RULES
1. Every number derived from the physics MUST be a placeholder naming a model or sim quantity or parameter,
   e.g. "{{Td:.3f}} s", "{{s_sim:.2f}}", "{{swing_ratio:.0%}}". Never type a decimal like 2.016 in prose.
   Mark times "t" must be a placeholder naming a time quantity ("{{Td}}"); never a typed time.
   Every series in one plot or plot beat must have the same unit (they share one axis).
2. Only use series and quantities that exist, and read each description: say exactly what the quantity
   is (an angle ratio is not an energy or height ratio). With a model, set "params" only for parameters
   it lists; with a sim, put every parameter in sim.params and leave "params" empty.
3. One idea per beat. Captions <= 14 words, plain English, no jargon without a gloss.
4. The explainer starts with a headline and ends with the single takeaway. Prefer showing over telling.

Return exactly:
{{"title":"...","claim":"the one sentence to remember","model":"<model name or null>","params":{{}},
  "sim":{{...}} or null,"scene":{{...}} or null,"answer":{{...}},"figure":{{...}} or null,
  "gif":{{...}} or null,"video":[...] or null,"beats":[...]}}
"""


def planner_prompt(question: str, catalog: str) -> str:
    return (f"{PLANNER_CHARTER}\nAVAILABLE MODELS (JSON):\n{catalog}\n\n"
            f"THE LEARNER ASKED:\n{question}\n")


def retry_prompt(prompt: str, plan: dict, problems: list[str]) -> str:
    """Send a plan back: it broke the format, or its physics failed when it ran."""
    return (f"{prompt}\nYOUR PREVIOUS PLAN:\n{json.dumps(plan)}\n\n"
            "IT WAS REJECTED FOR:\n- " + "\n- ".join(problems)
            + "\nFind the actual mistake: a wrong equation, theory formula, initial value, t_end or "
              "grid. Do not weaken or drop a check to make it pass.\n"
              "Return a corrected plan (the whole JSON object).")


def change_prompt(prompt: str, plan: dict, request: str) -> str:
    return (f"{prompt}\nYOU ALREADY MADE THIS PLAN:\n{json.dumps(plan)}\n\n"
            f"THE LEARNER NOW ASKS FOR THIS CHANGE:\n{request}\n\n"
            "Return the whole revised plan as one JSON object. Keep everything the change does "
            "not touch, and make sure the prose still matches the physics.")


def with_params(plan: dict, values: dict[str, float]) -> dict:
    """The plan with new parameter values (a what-if)."""
    plan = copy.deepcopy(plan)
    if plan.get("sim"):
        params = plan["sim"].setdefault("params", {})
        known = set(params)
    elif plan.get("model"):
        from phy.models import REGISTRY

        params = plan["params"] = plan.get("params") or {}
        known = set(REGISTRY[plan["model"]].describe()["params"])
    else:
        raise ValueError("this run has no physics, so it has no parameters to change")
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"no parameter {', '.join(unknown)}; this run has "
                         f"{', '.join(sorted(known)) or 'none'}")
    for name, value in values.items():
        if plan.get("sim") and isinstance(params[name], dict):
            params[name]["value"] = value
        else:
            params[name] = value
    return plan


FOLLOW_CHARTER = f"""A learner has just seen the answer below, worked out from a physics simulation, and asks a follow-up
question. Answer it from THIS run. You return ONE JSON object and nothing else:
{{"text": "2-6 plain sentences, <= {MAX_ANSWER_WORDS} words, answering the question first. No LaTeX.",
  "equation": "one LaTeX equation if it helps, or null",
  "params": {{}},      new values for parameters of the run, only for a what-if question ("what if it is twice as heavy?")
  "quantities": {{}},  new measurements this answer needs and the run does not have yet (only if the plan has a sim), e.g.
                     {{"lost": {{"expr": "E", "reduce": "final", "unit": "J", "description": "energy left at the end"}}}}
                     expr uses the plan's params, state and derived. reduce is max, min, final, initial, mean, growth, slope
                     or period, with optional "from" and "to" times; without reduce, expr uses params and quantities.
  "next": null}}       or, if this run cannot answer it, what the learner should do: {{"do": "change", "text": "..."}} to
                     alter this system, or {{"do": "ask", "text": "..."}} for a new question that stands on its own
RULES
- Python measures everything. Every number from the physics must be a placeholder naming a quantity or parameter, such as
  "{{T_sim:.2f}} s"; never type a decimal. Read each description: say exactly what the quantity is.
- With "params", every placeholder gives the value for the NEW values, and "{{was_T_sim:.2f}}" the value before. Compare them.
  Every check of the plan must still hold with the new values.
- If the question corrects a mistake in the answer, say so plainly.
- Say what is not shown by this simulation instead of guessing. Then give the general physics in words.
"""


def follow_prompt(question: str, plan: dict, values: list[str], answer: str,
                  earlier: list[dict]) -> str:
    kept = {k: v for k, v in plan.items() if k not in ("beats", "video", "gif")}
    said = "".join(f"\nQ: {e['question']}\nA: {e['text']}\n" for e in earlier[-5:])
    return (f"{FOLLOW_CHARTER}\nTHE PLAN OF THE RUN (JSON):\n{json.dumps(kept)}\n\n"
            "WHAT IT MEASURED:\n" + "\n".join(values) + f"\n\nTHE ANSWER THE LEARNER READ:\n"
            f"{answer}\n" + (f"\nEARLIER FOLLOW-UPS:{said}" if said else "")
            + f"\nTHE LEARNER NOW ASKS:\n{question}\n")


def followed(plan: dict, reply: dict) -> dict:
    """The plan with a follow-up's parameter values and extra quantities."""
    new = with_params(plan, reply["params"]) if reply.get("params") else copy.deepcopy(plan)
    if reply.get("quantities"):
        new["sim"]["quantities"] = {**(new["sim"].get("quantities") or {}), **reply["quantities"]}
    return new


def check_follow(reply: Any, plan: dict, model_meta: dict | None) -> list[str]:
    """Problems with a follow-up's reply; empty means it can be computed and filled."""
    if not isinstance(reply, dict) or not isinstance(reply.get("text"), str) or not reply["text"]:
        return ["text is required"]
    extra, params = reply.get("quantities") or {}, reply.get("params") or {}
    if not isinstance(extra, dict) or not isinstance(params, dict) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in params.values()):
        return ["params must map names to numbers, and quantities must be an object"]
    if extra and not plan.get("sim"):
        return ["quantities can only be added to a plan with a sim"]
    taken = sorted(set(extra) & set((plan.get("sim") or {}).get("quantities") or {}))
    if taken:
        return [f"quantities {taken} already exist; give the new ones other names"]
    try:
        meta, errors = physics_meta(followed(plan, reply), model_meta)
    except ValueError as exc:
        return [str(exc)]
    if errors:
        return errors
    ctx = _Context(meta)
    if params:
        ctx.names |= {f"was_{name}" for name in ctx.names}
    ctx.prose("text", reply["text"])
    words = len(_PLACEHOLDER.sub("N", reply["text"]).split())
    if words > MAX_ANSWER_WORDS:
        ctx.errors.append(f"text: {words} words; the limit is {MAX_ANSWER_WORDS}")
    after = reply.get("next")
    if after is not None and not (isinstance(after, dict) and after.get("do") in ("change", "ask")
                                  and isinstance(after.get("text"), str) and after["text"]):
        ctx.errors.append('next must be null or {"do": "change" or "ask", "text": "..."}')
    return ctx.errors


# --------------------------------------------------------------------- #
# Validation                                                            #
# --------------------------------------------------------------------- #

class _Context:
    def __init__(self, meta: dict | None, figure: Any = None):
        meta = meta or {}
        self.figure = figure
        self.meta = meta
        self.series = set(meta.get("series", {}))
        self.quantities = set(meta.get("quantities", {}))
        self.names = self.quantities | set(meta.get("params", {}))
        self.errors: list[str] = []

    def prose(self, where: str, text: Any) -> None:
        """No typed decimals; every placeholder names something and formats."""
        if not isinstance(text, str):
            return
        typed = _TYPED_DECIMAL.findall(_PLACEHOLDER.sub("", text))
        if typed:
            self.errors.append(f"{where}: typed number(s) {typed} in {text!r}; use placeholders")
        for ph in _PLACEHOLDER.findall(text):
            name = ph[1:-1].split(":")[0].split("!")[0]
            if name not in self.names:
                self.errors.append(f"{where}: placeholder {ph} names no model quantity")
                continue
            try:
                ph.format(**{name: 1.0})
            except (ValueError, IndexError, KeyError):
                self.errors.append(f"{where}: placeholder {ph} has a bad format")

    def series_list(self, where: str, keys: Any) -> None:
        if not isinstance(keys, list) or not keys:
            self.errors.append(f"{where}: series must be a non-empty list")
            return
        bad = [k for k in keys if k not in self.series]
        if bad:
            self.errors.append(f"{where}: series {bad} not in {sorted(self.series)}")
            return
        units = {self.meta["series"][k].get("unit", "") for k in keys}
        if len(units) > 1:
            self.errors.append(f"{where}: series {keys} mix units {sorted(units)}; "
                               "one plot shares one axis, so use series with one unit")


def _beats(ctx: _Context, where: str, beats: Any, max_beats: int, max_seconds: float) -> None:
    if not isinstance(beats, list) or not beats:
        ctx.errors.append(f"{where} must be a non-empty list of beats")
        return
    if len(beats) > max_beats:
        ctx.errors.append(f"{where}: {len(beats)} beats; the limit is {max_beats}")
    seconds = 0.0
    for i, beat in enumerate(beats):
        at = f"{where} beat {i}"
        kind = beat.get("kind") if isinstance(beat, dict) else None
        if kind not in KINDS:
            ctx.errors.append(f"{at}: kind must be one of {KINDS}")
            continue
        seconds += float(beat.get("duration", BEAT_SECONDS[kind]))
        if kind in ("headline", "value") and not beat.get("text"):
            ctx.errors.append(f"{at}: {kind} needs text")
        if kind == "equation" and not (isinstance(beat.get("latex"), list) and beat["latex"]):
            ctx.errors.append(f"{at}: equation needs a non-empty latex list")
        if kind == "plot":
            ctx.series_list(f"{at}: plot", beat.get("series"))
            if not isinstance(beat.get("log", False), bool):
                ctx.errors.append(f"{at}: log must be true or false")
        if kind == "sim":
            if not ctx.meta.get("has_scene"):
                ctx.errors.append(f"{at}: a sim beat needs a model or sim with a scene")
            if beat.get("plot") is not None:
                ctx.series_list(f"{at}: plot", beat["plot"])
                if isinstance(beat["plot"], list) and len(beat["plot"]) > 3:
                    ctx.errors.append(f"{at}: plot takes at most 3 series")
        if kind == "compare":
            values = beat.get("values")
            if not ctx.meta.get("has_scene"):
                ctx.errors.append(f"{at}: a compare beat needs a model or sim with a scene")
            if beat.get("param") not in ctx.meta.get("params", {}):
                ctx.errors.append(f"{at}: param {beat.get('param')!r} is not a parameter")
            if not (isinstance(values, list) and 2 <= len(values) <= 3
                    and all(isinstance(v, (int, float)) for v in values)
                    and len(set(values)) == len(values)):
                ctx.errors.append(f"{at}: values must list 2 or 3 different numbers")
        if kind == "chart" and not is_chart(ctx.figure, ctx.meta):
            ctx.errors.append(f"{at}: a chart beat shows the figure, which must be a sweep, "
                              "histogram, against or 1D field figure")
        if kind in ("sim", "compare"):
            if "duration" not in beat:
                seconds += float(beat.get("t_max", 10.0)) / float(beat.get("speed", 1.0) or 1.0) \
                    - BEAT_SECONDS["sim"]
        if kind == "rig":
            if not ctx.meta.get("has_rig"):
                ctx.errors.append(f"{at}: this model has no rig")
            elif beat.get("series", "theta") not in ctx.series:
                ctx.errors.append(f"{at}: rig series {beat.get('series')!r} unknown")
        for mark in beat.get("marks", []) or []:
            if not _PLACEHOLDER.fullmatch(str(mark.get("t", "")).strip()):
                ctx.errors.append(f"{at}: mark time {mark.get('t')!r} must be a placeholder "
                                  "like {Td}")
            ctx.prose(at, mark.get("t"))
            ctx.prose(at, mark.get("label"))
        ctx.prose(at, beat.get("text"))
        ctx.prose(at, beat.get("caption"))
    if seconds > max_seconds:
        ctx.errors.append(f"{where}: about {seconds:.0f} s of beats; the limit is "
                          f"{max_seconds:.0f} s")


def is_chart(figure: Any, meta: dict) -> bool:
    """Is the figure one that a chart beat can draw (its x axis is not time)?"""
    return isinstance(figure, dict) and (
        any(key in figure for key in ("sweep", "histogram", "against"))
        or ("field" in figure and len(meta.get("axes", ())) == 1))


def _pair(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(isinstance(v, (int, float)) for v in value) and value[0] < value[1])


def _sweep(ctx: _Context, figure: dict) -> None:
    if figure["sweep"] not in ctx.meta.get("params", {}):
        ctx.errors.append(f"figure: sweep must name a parameter, not {figure['sweep']!r}")
    for key in ("quantity", "theory"):
        if (key == "quantity" or figure.get(key)) and figure.get(key) not in ctx.quantities:
            ctx.errors.append(f"figure: {key} {figure.get(key)!r} is not a quantity")
    if not _pair(figure.get("range")):
        ctx.errors.append("figure: range must be [lo, hi], values of the swept parameter")
    points = figure.get("points", 25)
    if not isinstance(points, int) or not 5 <= points <= MAX_SWEEP:
        ctx.errors.append(f"figure: points must be a whole number from 5 to {MAX_SWEEP}")
    if len(ctx.meta.get("axes", ())) == 2 or ctx.meta.get("swarm"):
        ctx.errors.append("figure: a sweep repeats the simulation many times, too slow for a "
                          "swarm or a field in two dimensions")


def _histogram(ctx: _Context, figure: dict) -> None:
    from phy.sim import SpecError, parse

    if not ctx.meta.get("swarm"):
        ctx.errors.append("figure: a histogram needs sim.swarm")
    names = {"t", *ctx.meta.get("params", {})}
    for key, known in (("histogram", names | set(ctx.meta.get("swarm", ()))),
                       ("theory", ctx.names | {"q"})):
        if key == "histogram" or figure.get(key):
            try:
                parse(figure[key], known)
            except SpecError as exc:
                ctx.errors.append(f"figure.{key}: {exc}")
    for key in ("from", "to", "bins"):
        if key in figure and not isinstance(figure[key], (int, float)):
            ctx.errors.append(f"figure: {key} must be a number")
    if not isinstance(figure.get("x_label"), str):
        ctx.errors.append("figure: x_label is required for a histogram")


def _profiles(ctx: _Context, figure: dict) -> None:
    fields = ctx.meta.get("fields", {})
    if figure["field"] not in fields:
        ctx.errors.append(f"figure: field {figure['field']!r} not in {sorted(fields)}")
    times = figure.get("times")
    if not (isinstance(times, list) and 1 <= len(times) <= 5
            and all(isinstance(v, (int, float)) for v in times)):
        ctx.errors.append("figure: times must list 1 to 5 numbers")


def _expression(ctx: _Context, where: str, spec: dict) -> None:
    """A no-physics figure: the expression must parse safely and every name needs a value."""
    from phy.sim import SpecError, parse

    var = spec.get("var", "x")
    known = {var} | set(spec.get("params") or {})
    try:
        parse(spec.get("expression", ""), known)
    except SpecError as exc:
        ctx.errors.append(f"{where}: {exc} (give every name other than {var!r} a value in params)")
    rng = spec.get("range")
    if not (isinstance(rng, list) and len(rng) == 2 and all(isinstance(v, (int, float)) for v in rng)):
        ctx.errors.append(f"{where}: range must be [lo, hi]")
    for key in ("title", "x_label", "y_label"):
        if not (isinstance(spec.get(key), str) and spec[key].strip()):
            ctx.errors.append(f"{where}: {key} is required so the plot says what it shows")


def physics_meta(plan: dict, model_meta: dict | None) -> tuple[dict | None, list[str]]:
    """What the plan's physics offers (params, series, quantities, scene), and its problems."""
    from phy.scene import check_scene

    errors: list[str] = []
    sim = plan.get("sim")
    if plan.get("model") and sim:
        return None, ["set either model or sim, not both"]
    if plan.get("model"):
        if model_meta is None:
            return None, [f"unknown model {plan['model']!r}"]
        meta = dict(model_meta)
    elif sim:
        from phy.sim import SimSpec, check_spec

        errors += check_spec(sim)
        if errors:
            return None, errors
        meta = SimSpec.from_dict(sim).describe()
        if plan.get("params"):
            errors.append("params: with a sim, put parameters in sim.params")
    else:
        return None, []
    scene = plan.get("scene")
    if scene is not None:
        names = set(meta.get("series", {})) | set(meta.get("params", {}))
        errors += check_scene(scene, names, fields=meta.get("fields", ()),
                              axes=meta.get("axes", ()), swarm=meta.get("swarm", ()))
        meta["has_scene"] = True
    elif sim:
        errors.append("scene is required with a sim: it is what the learner watches")
    return meta, errors


def validate(plan: Any, model_meta: dict | None) -> list[str]:
    """Problems with a plan; empty means every level can be filled and rendered.

    ``model_meta`` is the phy model's description when the plan names one.
    """
    if not isinstance(plan, dict):
        return ["the plan is not a JSON object"]
    meta, errors = physics_meta(plan, model_meta)
    if meta is None and errors:
        return errors
    ctx = _Context(meta, plan.get("figure"))
    ctx.errors += errors
    has_physics = meta is not None
    if plan.get("model"):
        for key in (plan.get("params") or {}):
            if key not in ctx.meta.get("params", {}):
                ctx.errors.append(f"params: {key!r} is not a parameter of the model")

    answer = plan.get("answer")
    if not isinstance(answer, dict) or not isinstance(answer.get("text"), str) or not answer["text"]:
        ctx.errors.append("answer.text is required")
    else:
        ctx.prose("answer.text", answer["text"])
        words = len(_PLACEHOLDER.sub("N", answer["text"]).split())
        if words > MAX_ANSWER_WORDS:
            ctx.errors.append(f"answer.text: {words} words; the limit is {MAX_ANSWER_WORDS}")
        # Without physics there is nothing to tabulate, so the list is ignored.
        for name in (answer.get("numbers") or []) if has_physics else []:
            if name not in ctx.names:
                ctx.errors.append(f"answer.numbers: {name!r} is not a model quantity")

    figure = plan.get("figure")
    if figure is not None:
        if not isinstance(figure, dict):
            ctx.errors.append("figure must be an object or null")
        elif has_physics:
            if figure.get("scene"):
                if not ctx.meta.get("has_scene"):
                    ctx.errors.append("figure: there is no scene to draw")
                if not isinstance(figure.get("t", 0), (int, float)):
                    ctx.errors.append("figure: t must be a number, the moment to draw")
            elif "field" in figure:
                _profiles(ctx, figure)
            elif "sweep" in figure:
                _sweep(ctx, figure)
            elif "histogram" in figure:
                _histogram(ctx, figure)
            else:
                if "against" in figure:
                    ctx.series_list("figure.against", [figure["against"]])
                ctx.series_list("figure", figure.get("series"))
            if not isinstance(figure.get("log", False), bool):
                ctx.errors.append("figure: log must be true or false")
            for note in figure.get("notes") or []:
                ctx.prose("figure.notes", note)
        else:
            _expression(ctx, "figure", figure)

    gif = plan.get("gif")
    if gif is not None:
        if not isinstance(gif, dict):
            ctx.errors.append("gif must be an object or null")
        elif not ctx.meta.get("has_scene"):
            ctx.errors.append("gif shows the system moving, so it needs a model or sim with a "
                              "scene; set it to null otherwise")

    if plan.get("video") is not None:
        _beats(ctx, "video", plan["video"], MAX_VIDEO_BEATS, MAX_VIDEO_SECONDS)
    _beats(ctx, "beats", plan.get("beats"), MAX_BEATS, MAX_SECONDS)
    return ctx.errors


# --------------------------------------------------------------------- #
# Filling                                                               #
# --------------------------------------------------------------------- #

def fill_text(text: str, values: dict[str, float]) -> str:
    return string.Formatter().vformat(text, (), values)


def _fill_beats(beats: list[dict], values: dict[str, float]) -> list[dict]:
    out = []
    for beat in copy.deepcopy(beats):
        for key in ("text", "caption"):
            if isinstance(beat.get(key), str):
                beat[key] = fill_text(beat[key], values)
        for mark in beat.get("marks", []) or []:
            mark["t"] = float(fill_text(str(mark["t"]), values))
            mark["label"] = fill_text(str(mark.get("label", "")), values)
        out.append(beat)
    return out


def fill(plan: dict, values: dict[str, float]) -> dict:
    """The plan with every placeholder replaced by its computed value."""
    plan = copy.deepcopy(plan)
    answer = plan.get("answer")
    if isinstance(answer, dict) and isinstance(answer.get("text"), str):
        answer["text"] = fill_text(answer["text"], values)
    figure = plan.get("figure")
    if isinstance(figure, dict) and figure.get("notes"):
        figure["notes"] = [fill_text(n, values) for n in figure["notes"]]
    if plan.get("video"):
        plan["video"] = _fill_beats(plan["video"], values)
    plan["beats"] = _fill_beats(plan.get("beats") or [], values)
    return plan
