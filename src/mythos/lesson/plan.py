"""The lesson plan: one model call writes it, Python checks and fills it.

The planner picks a verified physics model from ``phy`` (or none, for a purely
symbolic lesson) and lays out at most ``MAX_BEATS`` beats built from the
components in :mod:`mythos.lesson.components`. It never types a measured or
derived number: captions say ``{Td:.3f}`` and the model fills it in.
"""

from __future__ import annotations

import json
import re
from typing import Any

MAX_BEATS = 8
MAX_SECONDS = 90.0
KINDS = ("headline", "equation", "value", "plot", "rig")
#: A decimal number typed into prose, e.g. "2.016" (placeholders are allowed).
_TYPED_DECIMAL = re.compile(r"(?<![{\w.])\d+\.\d+")
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")

BEAT_SECONDS = {"headline": 3.0, "equation": 5.0, "value": 4.0, "plot": 9.0, "rig": 10.0}

PLANNER_CHARTER = f"""You plan a SHORT learning video (30-{int(MAX_SECONDS)} s) about one physics idea.
The video is 2D and plain: a few beats, each one idea, captions a newcomer can follow.
You do not write code. You return ONE JSON object and nothing else.

Use at most {MAX_BEATS} beats. Kinds:
- headline: {{"kind":"headline","text":"a complete short sentence or question, <= 9 words"}}
- equation: {{"kind":"equation","latex":["part","part",...],"highlight":[indices],"caption":"..."}}
  latex is a list of MathTex parts so single terms can be highlighted. Symbols only, no measured values.
- value: {{"kind":"value","text":"one striking number, e.g. Each swing keeps {{swing_ratio:.0%}} of its height","caption":"..."}}
- plot: {{"kind":"plot","series":["<series>",...],"t_max":<seconds>,"marks":[{{"t":"{{Td}}","label":"T_d = {{Td:.2f}} s"}}],"caption":"...","duration":<seconds to draw>}}
- rig: {{"kind":"rig","series":"<angle series>","t_max":<seconds>,"caption":"..."}}  (the physical system moving next to its trace; only for models with a rig)

Hard rules:
1. Every number derived from the physics MUST be a placeholder naming a model quantity or parameter,
   e.g. "{{Td:.3f}} s", "{{tau:.2f}} s", "{{swing_ratio:.0%}}". Never type a decimal like 2.016 yourself.
   Mark times "t" must be a placeholder naming a time quantity ("{{Td}}"); never a typed time.
2. Only use series and quantities that the chosen model lists, and read each description: say exactly
   what the quantity is (an angle ratio is not an energy or height ratio). Set "params" only for
   parameters it lists.
3. One idea per beat. Captions <= 14 words, plain English, no jargon without a gloss.
4. Start with a headline, end with the single takeaway. Prefer showing over telling.

Return exactly:
{{"title":"...","claim":"the one sentence a viewer should remember","model":"<model name or null>",
  "params":{{}},"beats":[...]}}
"""


def planner_prompt(question: str, catalog: str) -> str:
    return (f"{PLANNER_CHARTER}\nAVAILABLE MODELS (JSON):\n{catalog}\n\n"
            f"THE LEARNER ASKED:\n{question}\n")


def _strings(beat: dict) -> list[str]:
    out = []
    for key in ("text", "caption"):
        if isinstance(beat.get(key), str):
            out.append(beat[key])
    for mark in beat.get("marks", []) or []:
        out.append(str(mark.get("label", "")))
    return out


def validate(plan: Any, model_meta: dict | None) -> list[str]:
    """Problems with a plan; empty means it can be filled and rendered."""
    if not isinstance(plan, dict):
        return ["the plan is not a JSON object"]
    errors = []
    beats = plan.get("beats")
    if not isinstance(beats, list) or not beats:
        return ["beats must be a non-empty list"]
    if len(beats) > MAX_BEATS:
        errors.append(f"{len(beats)} beats; the limit is {MAX_BEATS}")
    if plan.get("model") and model_meta is None:
        errors.append(f"unknown model {plan['model']!r}")
    series = set((model_meta or {}).get("series", {}))
    names = set((model_meta or {}).get("quantities", {})) | set((model_meta or {}).get("params", {}))
    for key in (plan.get("params") or {}):
        if key not in (model_meta or {}).get("params", {}):
            errors.append(f"params: {key!r} is not a parameter of the model")
    seconds = 0.0
    for i, beat in enumerate(beats):
        where = f"beat {i}"
        kind = beat.get("kind") if isinstance(beat, dict) else None
        if kind not in KINDS:
            errors.append(f"{where}: kind must be one of {KINDS}")
            continue
        seconds += float(beat.get("duration", BEAT_SECONDS[kind]))
        if kind in ("headline", "value") and not beat.get("text"):
            errors.append(f"{where}: {kind} needs text")
        if kind == "equation" and not (isinstance(beat.get("latex"), list) and beat["latex"]):
            errors.append(f"{where}: equation needs a non-empty latex list")
        if kind == "plot":
            keys = beat.get("series") or []
            bad = [k for k in keys if k not in series]
            if not keys or bad:
                errors.append(f"{where}: plot series {bad or keys} not in {sorted(series)}")
        if kind == "rig":
            if not (model_meta or {}).get("has_rig"):
                errors.append(f"{where}: this model has no rig")
            elif beat.get("series", "theta") not in series:
                errors.append(f"{where}: rig series {beat.get('series')!r} unknown")
        for mark in beat.get("marks", []) or []:
            if not _PLACEHOLDER.fullmatch(str(mark.get("t", "")).strip()):
                errors.append(f"{where}: mark time {mark.get('t')!r} must be a placeholder "
                              "like {Td}")
        for text in _strings(beat):
            stripped = _PLACEHOLDER.sub("", text)
            typed = _TYPED_DECIMAL.findall(stripped)
            if typed:
                errors.append(f"{where}: typed number(s) {typed} in {text!r}; use placeholders")
            for ph in _PLACEHOLDER.findall(text):
                name = ph[1:-1].split(":")[0].split("!")[0]
                if name not in names:
                    errors.append(f"{where}: placeholder {ph} names no model quantity")
    if seconds > MAX_SECONDS:
        errors.append(f"about {seconds:.0f} s of beats; the limit is {MAX_SECONDS:.0f} s")
    return errors


def fill(plan: dict, values: dict[str, float]) -> dict:
    """The plan with every placeholder replaced by its computed value."""
    def sub(text: str) -> str:
        return text.format(**values)

    beats = []
    for beat in plan["beats"]:
        beat = json.loads(json.dumps(beat))
        for key in ("text", "caption"):
            if isinstance(beat.get(key), str):
                beat[key] = sub(beat[key])
        for mark in beat.get("marks", []) or []:
            mark["t"] = float(sub(str(mark["t"])))
            mark["label"] = sub(str(mark.get("label", "")))
        beats.append(beat)
    return {**plan, "beats": beats}
