"""The plan: one model call writes every level, Python checks and fills it.

A plan answers one question at five levels, cheapest first::

    text       answer: a few sentences, the key equation, a table of numbers
    plot       figure: model series against time (or an expression, unchecked)
    gif        gif:    the same, animated, with the system moving beside it
    video      video:  one or two Manim beats, one idea
    explainer  beats:  up to MAX_BEATS Manim beats with captions

The planner picks a verified physics model from ``phy`` (or none, for a purely
symbolic question). It never types a measured or derived number: prose says
``{Td:.3f}`` and the model's computed value is filled in.
"""

from __future__ import annotations

import copy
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
KINDS = ("headline", "equation", "value", "plot", "rig")
#: A decimal number typed into prose, e.g. "2.016" (placeholders are allowed).
_TYPED_DECIMAL = re.compile(r"(?<![{\w.])\d+\.\d+")
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")

BEAT_SECONDS = {"headline": 3.0, "equation": 5.0, "value": 4.0, "plot": 9.0, "rig": 10.0}

PLANNER_CHARTER = f"""You plan the answer to one physics question at five levels. The learner reads level 1
first and may then ask for the next level, so every level must stand on its own and agree with the others.
You do not write code. You return ONE JSON object and nothing else.

LEVELS
1. "answer" (always):
   {{"text": "3-6 plain sentences, <= {MAX_ANSWER_WORDS} words. No LaTeX and no braces except placeholders.",
     "equation": "the one key equation in LaTeX, or null",
     "numbers": ["model quantity names worth a table, most important first; [] without a model"]}}
2. "figure": one static plot, or null if a plot would not help.
   With a model: {{"series": ["<series>",...], "t_max": <seconds>, "notes": ["T_d = {{Td:.3f}} s"]}}
   Without a model: {{"expression": "SymPy syntax, e.g. exp(-a*t)*cos(3*t)", "var": "t",
                      "range": [lo, hi], "params": {{"a": 0.3}},
                      "title": "what the plot shows, <= 8 words",
                      "x_label": "what var is, with units or scale, e.g. wavenumber k v_A / Omega",
                      "y_label": "what the curve is, e.g. growth rate / Omega"}}
   Keep the expression as simple as the idea allows: no re()/im() wrappers, use real-valued forms.
3. "gif": a short looping animation, or null.
   With a model: {{"series": ["<series>",...], "t_max": <seconds, keep it under 12>}}
   (the physical system moves beside its trace when the model has a rig).
   Without a model: the figure's expression and labels with "sweep": ["<param>", from, to].
4. "video": a list of 1-{MAX_VIDEO_BEATS} beats (<= {MAX_VIDEO_SECONDS:.0f} s) showing ONE idea in motion, or null.
5. "beats": the explainer, a SHORT 2D learning video (30-{MAX_SECONDS:.0f} s), at most {MAX_BEATS} beats.

BEAT KINDS (for "video" and "beats")
- headline: {{"kind":"headline","text":"a complete short sentence or question, <= 9 words"}}
- equation: {{"kind":"equation","latex":["part","part",...],"highlight":[indices],"caption":"..."}}
  latex is a list of MathTex parts so single terms can be highlighted. Symbols only, no measured values.
- value: {{"kind":"value","text":"one striking number, e.g. Each swing keeps {{swing_ratio:.0%}} of its angle","caption":"..."}}
- plot: {{"kind":"plot","series":["<series>",...],"t_max":<seconds>,"marks":[{{"t":"{{Td}}","label":"T_d = {{Td:.2f}} s"}}],"caption":"...","duration":<seconds to draw>}}
- rig: {{"kind":"rig","series":"<angle series>","t_max":<seconds>,"caption":"..."}}  (only for models with a rig)

HARD RULES
1. Every number derived from the physics MUST be a placeholder naming a model quantity or parameter,
   e.g. "{{Td:.3f}} s", "{{tau:.2f}} s", "{{swing_ratio:.0%}}". Never type a decimal like 2.016 yourself.
   Mark times "t" must be a placeholder naming a time quantity ("{{Td}}"); never a typed time.
   Every series in one plot, gif or plot beat must have the same unit (they share one axis).
2. Only use series and quantities that the chosen model lists, and read each description: say exactly
   what the quantity is (an angle ratio is not an energy or height ratio). Set "params" only for
   parameters it lists.
3. One idea per beat. Captions <= 14 words, plain English, no jargon without a gloss.
4. The explainer starts with a headline and ends with the single takeaway. Prefer showing over telling.
5. Without a model there are no computed numbers: the answer and beats stay symbolic and qualitative.

Return exactly:
{{"title":"...","claim":"the one sentence to remember","model":"<model name or null>","params":{{}},
  "answer":{{...}},"figure":{{...}} or null,"gif":{{...}} or null,"video":[...] or null,"beats":[...]}}
"""


def planner_prompt(question: str, catalog: str) -> str:
    return (f"{PLANNER_CHARTER}\nAVAILABLE MODELS (JSON):\n{catalog}\n\n"
            f"THE LEARNER ASKED:\n{question}\n")


# --------------------------------------------------------------------- #
# Validation                                                            #
# --------------------------------------------------------------------- #

class _Context:
    def __init__(self, meta: dict | None):
        meta = meta or {}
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


def _expression(ctx: _Context, where: str, spec: dict, sweep: bool) -> None:
    """A no-model figure or gif: the expression must parse and every symbol needs a value."""
    try:
        from phy.render import parse_expression

        expr = parse_expression(str(spec.get("expression", "")))
    except (Exception, SystemExit) as exc:  # sympy raises many kinds
        ctx.errors.append(f"{where}: expression does not parse ({exc})")
        return
    var = spec.get("var", "x")
    known = {var} | set(spec.get("params") or {})
    rng = spec.get("range")
    if not (isinstance(rng, list) and len(rng) == 2 and all(isinstance(v, (int, float)) for v in rng)):
        ctx.errors.append(f"{where}: range must be [lo, hi]")
    if sweep:
        sw = spec.get("sweep")
        if not (isinstance(sw, list) and len(sw) == 3 and isinstance(sw[0], str)):
            ctx.errors.append(f"{where}: sweep must be [\"param\", from, to]")
        else:
            known.add(sw[0])
    for key in ("title", "x_label", "y_label"):
        if not (isinstance(spec.get(key), str) and spec[key].strip()):
            ctx.errors.append(f"{where}: {key} is required so the plot says what it shows")
    missing = sorted(str(s) for s in expr.free_symbols if str(s) not in known)
    if missing:
        ctx.errors.append(f"{where}: give values for {missing} in params")


def validate(plan: Any, model_meta: dict | None) -> list[str]:
    """Problems with a plan; empty means every level can be filled and rendered."""
    if not isinstance(plan, dict):
        return ["the plan is not a JSON object"]
    ctx = _Context(model_meta)
    has_model = bool(plan.get("model"))
    if has_model and model_meta is None:
        return [f"unknown model {plan['model']!r}"]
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
        # Without a model there is nothing to tabulate, so the list is ignored.
        for name in (answer.get("numbers") or []) if has_model else []:
            if name not in ctx.names:
                ctx.errors.append(f"answer.numbers: {name!r} is not a model quantity")

    for key, sweep in (("figure", False), ("gif", True)):
        spec = plan.get(key)
        if spec is None:
            continue
        if not isinstance(spec, dict):
            ctx.errors.append(f"{key} must be an object or null")
        elif has_model:
            ctx.series_list(key, spec.get("series"))
            for note in spec.get("notes") or []:
                ctx.prose(f"{key}.notes", note)
        else:
            _expression(ctx, key, spec, sweep)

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
