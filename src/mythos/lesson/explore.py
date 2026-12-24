"""A run as one interactive page: play it, scrub it, and change its parameters.

A browser cannot check physics, so it does not solve any. Python solves the system for
a range of values of a few parameters, keeps those whose accuracy checks pass, and writes the
arrays into the page. The page (``explore.html``) only draws them, like the GIF and the
Manim beats do. It is one file with no outside links, apart from the run's own pictures
and videos next to it.
"""

from __future__ import annotations

import base64
import html
import io
import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np

from phy.scene import (_Camera, bounds, drawn_lines, drawn_vectors, label_moments, place_labels,
                       sample, share_scales)

TEMPLATE = Path(__file__).with_name("explore.html")
#: Values per parameter, parameters offered, and seconds spent solving before stopping.
VALUES, PARAMETERS, SOLVE_SECONDS = 9, 3, 45.0
#: Moments kept: for points, for curves and swarms, and for fields.
MOMENTS, CURVE_MOMENTS, FIELD_MOMENTS = 1500, 300, 100
#: The drawing area, in the page's own units; labels are placed for it.
WIDTH, HEIGHT = 900, 560
LETTER = 14
#: phy.scene colours that are too dark on the page's dark background.
ON_DARK = {"#0072B2": "#4FA3E0", "#888888": "#A0A0A0", "#DDDDDD": "#F2F2F2"}


def pack(values: np.ndarray, small: bool = False) -> dict:
    """An array as whole numbers between its extremes, in base64."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("part of the drawing has no finite position, so the page cannot show it")
    if len(values) > 1 and (values == values[:1]).all():
        values = values[:1]  # it never changes
    lo, hi = float(values.min(initial=0.0)), float(values.max(initial=0.0))
    top, kind = (255, "<u1") if small else (65535, "<u2")
    whole = np.round((values - lo) / ((hi - lo) or 1.0) * top).astype(kind)
    return {"lo": lo, "hi": hi, "bits": 8 if small else 16, "shape": list(values.shape),
            "data": base64.b64encode(whole.tobytes()).decode()}


def choices(plan: dict, params: dict[str, float], swept: dict[str, list[float]] | None = None
            ) -> dict[str, list[float]]:
    """The parameters worth a slider, most telling first, and the values to solve for each."""
    if swept:
        return {name: sorted({*values, params[name]}) for name, values in swept.items()}
    ranges: dict[str, tuple[float, float]] = {}
    figure = plan.get("figure") or {}
    if "sweep" in figure:
        ranges[figure["sweep"]] = tuple(map(float, figure["range"]))
    for beat in [*(plan.get("beats") or []), *(plan.get("video") or [])]:
        if beat["kind"] == "compare":
            near = [*beat["values"], params[beat["param"]]]
            ranges.setdefault(beat["param"], (min(near), max(near)))
    sim = plan.get("sim") or {}
    # A parameter that only the drawing or a check uses would change nothing.
    used = set(re.findall(r"[A-Za-z_]\w*", json.dumps(
        [sim.get(k) for k in ("state", "equations", "fields", "events", "swarm")]))) \
        if sim else set(params)
    for name, value in params.items():
        if name in used and value:
            ranges.setdefault(name, tuple(sorted((0.5 * value, 1.5 * value))))
    return {name: spread(lo, hi, params[name]) for name, (lo, hi) in
            list(ranges.items())[:PARAMETERS]}


def spread(lo: float, hi: float, own: float) -> list[float]:
    """Round values from ``lo`` to ``hi``, one of them the run's own."""
    values = [float(f"{v:.3g}") for v in np.linspace(lo, hi, VALUES)]
    if lo <= own <= hi:
        values[int(np.argmin([abs(v - own) for v in values]))] = own
    return sorted({*values, own})


def _item(item: dict, arrays: dict, i: int, t: np.ndarray, t_max: float) -> dict:
    """What the page needs to draw one item; positions are in scene units."""
    kind = item["type"]
    out = {"type": kind, "color": ON_DARK.get(item["color"], item["color"]),
           "size": item["size"], "dashed": item["dashed"]}
    times = np.linspace(0, t_max, MOMENTS)

    def line(key):
        return np.interp(times, t, arrays[f"{i}.{key}"])

    def point(key):
        return pack(np.stack([line(f"{key}_x"), line(f"{key}_y")], axis=-1))

    def many(moments, draw):
        return [draw(when) for when in np.linspace(0, t_max, moments)]

    for key in ("at", "from", "to", "vector", "center"):
        if f"{i}.{key}_x" in arrays and kind not in ("vectors", "lines", "swarm"):
            out[key] = point(key)
    for key in ("radius", "angle"):
        if f"{i}.{key}" in arrays:
            out[key] = pack(line(key))
    if kind == "particle":
        out["trail"] = item["trail"]
        if "camera" in item:  # the page projects old positions from where the camera is now
            out["path"] = pack(np.stack([np.interp(times, t, v)
                                         for v in arrays[f"{i}.path"].T], axis=-1))
            camera = _Camera(item["camera"], times / t[-1])
            out["camera"] = pack(np.stack([np.broadcast_to(d, times.shape) for d in
                                           (*camera.right, *camera.up)], axis=-1))
    if kind == "text":
        picks = np.clip(np.searchsorted(t, times), 0, len(t) - 1)
        out["text"] = [str(s) for s in arrays[f"{i}.text"][picks]]
        if len(set(out["text"])) == 1:
            out["text"] = out["text"][:1]
    if kind in ("curve", "swarm"):
        step = 2 if kind == "curve" and arrays[f"{i}.x"].shape[1] >= 200 else 1
        out["points"] = pack(np.array(many(CURVE_MOMENTS, lambda when: np.stack(
            [sample(arrays[f"{i}.{axis}"], t, when)[::step] for axis in "xy"], axis=-1))))
        out["thin"] = bool(item.get("thin"))
    if kind == "heatmap":
        import matplotlib

        every = max(1, int(np.ceil(max(arrays[f"{i}.value"].shape[1:]) / 130)))
        out["value"] = pack(np.clip(np.array(many(FIELD_MOMENTS, lambda when: sample(
            arrays[f"{i}.value"][:, ::every, ::every], t, when))), *item["range"]), small=True)
        cmap = matplotlib.colormaps[{"diverging": "berlin", "sequential": "inferno"}[item["map"]]]
        out |= {"range": item["range"], "extent": item["extent"],
                "colors": cmap(np.linspace(0, 1, 256), bytes=True)[:, :3].tolist()}
    if kind == "vectors":
        drawn = many(FIELD_MOMENTS, lambda when: np.concatenate(
            drawn_vectors(item, arrays, i, t, when)).T)
        out["arrows"] = pack(np.array(drawn))
    if kind == "lines":
        count = arrays[f"{i}.lines"].shape[1]

        def full(v):  # lines that vanish for a moment leave a gap in the array
            return np.concatenate([v, np.zeros((count - len(v), *v.shape[1:]))])

        drawn = many(FIELD_MOMENTS, lambda when: [
            full(v) for v in drawn_lines(arrays, i, t, when)])
        out["points"] = pack(np.array([lines[:, ::6] for lines, *_ in drawn]))
        out["heads"] = pack(np.array([np.concatenate([places, ways / np.maximum(
            np.hypot(*ways.T), 1e-30)[:, None]], axis=-1) for _, places, ways in drawn]))
    return out


def _labels(look: dict, arrays: dict, t: np.ndarray, t_max: float, view: list[float]) -> dict:
    """Offsets of the particles' labels, in page units, by item."""
    x0, x1, y0, y1 = view
    scale = min(WIDTH / (x1 - x0), HEIGHT / (y1 - y0))
    times = label_moments(np.array([0.0, t_max]))
    named, others = {}, []

    def size(text):  # near enough for a proportional font
        lines = text.split("\n")
        return np.array([0.56 * LETTER * max(map(len, lines)), 1.3 * LETTER * len(lines)])

    for i, item in enumerate(look["items"]):
        if item["type"] not in ("particle", "text"):
            continue
        path = scale * np.stack([np.interp(times, t, arrays[f"{i}.at_{axis}"]) for axis in "xy"],
                                axis=-1)
        if item["type"] == "text":
            wide = size(str(arrays[f"{i}.text"][0]))
            others.append((path + [wide[0] / 2, 0], wide))
        else:
            others.append((path, np.full(2, 1.5 * item["size"])))
            if item.get("label"):
                named[i] = path, size(item["label"]), 0.6 * item["size"] + 2
    if not named:
        return {}
    places = place_labels(*(np.array(v) for v in zip(*named.values())), others,
                          [scale * v for v in view])
    return {i: {"label": look["items"][i]["label"], "offset": pack(offsets)}
            for i, offsets in zip(named, places)}


def system(result: Any, scene: tuple, t_max: float, view: list[float], series: list[str]) -> dict:
    """One solved system for the page."""
    look, arrays = scene
    items = [_item(item, arrays, i, result.t, t_max) for i, item in enumerate(look["items"])]
    for i, label in _labels(look, arrays, result.t, t_max, view).items():
        items[i] |= label
    times = np.linspace(0, t_max, MOMENTS)
    return {"items": items,
            "series": {k: pack(np.interp(times, result.t, result.series[k].values))
                       for k in series},
            "differs": [c.name for c in result.checks
                        if not c.passed and c.kind == "theory"],
            "values": {k: q.value if np.isfinite(q.value) else None for k, q in result.quantities.items()}}


def equation(latex: str | None) -> str:
    """The equation as an SVG picture, or as its source where matplotlib cannot set it."""
    if not latex:
        return ""
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties

    out = io.BytesIO()
    # Spellings that matplotlib does not know.
    latex = re.sub(r"\\([td]?)frac\s*(\d)\s*(\d)", r"\\frac{\2}{\3}", latex)
    shown = re.sub(r"\\[td]frac", r"\\frac", re.sub(r"\\text\b", r"\\mathrm", latex))
    try:
        mathtext.math_to_image(f"${shown}$", out, prop=FontProperties(size=18), format="svg",
                               color="#F2F2F2")
    except (ValueError, RuntimeError):
        return f"<code>{html.escape(latex)}</code>"
    svg = out.getvalue().decode()
    svg = re.sub(r"(<g id=\"patch_1\">.*?</g>)", "", svg, count=1, flags=re.S)  # its white page
    return svg[svg.index("<svg"):]


def _drawable(look: dict, arrays: dict) -> bool:
    """Whether everything has a finite place; fields may be infinite at a point."""
    fields = {str(i) for i, item in enumerate(look["items"])
              if item["type"] in ("vectors", "lines", "heatmap")}
    return all(np.isfinite(v).all() for k, v in arrays.items()
               if k.split(".")[0] not in fields and np.asarray(v).dtype.kind == "f")


def _shared_view(solved: list[tuple]) -> list[float]:
    """One view for all, so that a change of size is seen as one. A system that runs away
    may widen it only so far, or the others would shrink to a dot."""
    own = np.array(solved[0][1][0]["view"], dtype=float)
    views = np.array([own] + [v for _, (look, arrays) in solved[1:]
                              for v in (look["view"], bounds(look["items"], arrays))])
    room = 0.4 * np.repeat(np.diff(own)[::2], 2)
    lo = np.maximum(views.min(axis=0), own - room)[::2]
    hi = np.minimum(views.max(axis=0), own + room)[1::2]
    return [float(v) for v in (lo[0], hi[0], lo[1], hi[1])]


def _coarse_first(values: list[float]) -> list[float]:
    """The ends, then the middle, then the gaps: stopping early still covers the range."""
    order, step = [0, len(values) - 1], len(values) - 1
    while step > 1:
        step = (step + 1) // 2
        order += range(0, len(values), step)
    return [values[k] for k in dict.fromkeys(order)]


def build(plan: dict, lesson: dict, base: tuple, solve: Callable[[str, float], tuple | None],
          swept: dict[str, list[float]], clock: Callable[[], float]) -> dict:
    """The page's data. ``base`` is the run's own ``(result, scene)``; ``solve`` gives the
    same with one parameter changed, or None when its checks fail."""
    result, scene = base
    started, stopped = clock(), False
    solved, sliders = [base], []
    for name, values in swept.items():
        kept, left_out = [], []
        for value in _coarse_first(values):
            if value == result.params[name]:
                kept.append((value, 0))
                continue
            if clock() - started > SOLVE_SECONDS:
                stopped = True
                break
            other = solve(name, value)
            if other is None or not _drawable(*other[1]):
                left_out.append(value)
            else:
                kept.append((value, len(solved)))
                solved.append(other)
        kept.sort()
        if len(kept) > 1:
            about = _about(result, name)
            sliders.append({"name": name, "about": about[0], "unit": about[1],
                            "values": [v for v, _ in kept], "systems": [k for _, k in kept],
                            "leftOut": sorted(left_out)})

    gif = plan.get("gif") or {}
    t_max = min(float(r.t[-1]) for r, _ in solved)
    t_max = min(t_max, float(gif.get("t_max") or t_max))
    share_scales([look["items"] for _, (look, _) in solved])
    view = _shared_view(solved)
    figure = plan.get("figure") or {}
    names = list(result.series)
    first = [k for k in figure.get("series") or [] if k in names][:1] or names[:1]
    return {
        "tMax": t_max, "speed": float(gif.get("speed") or 1.0), "view": view,
        "width": WIDTH, "height": HEIGHT, "letter": LETTER,
        "timeUnit": (lesson.get("model_meta") or {}).get("time_unit", "s"),
        "sliders": sliders, "stopped": stopped,
        "systems": [system(r, s, t_max, view, names) for r, s in solved],
        "series": {k: {"label": result.series[k].label.replace("$", ""),
                       "unit": result.series[k].unit} for k in names},
        "first": first[0] if first else None,
        "quantities": [{"name": k, "about": result.quantities[k].description,
                        "unit": result.quantities[k].unit}
                       for k in lesson["answer"].get("numbers") or [] if k in result.quantities],
    }


def _about(result: Any, name: str) -> tuple[str, str]:
    """A parameter's description and unit."""
    info = result.spec.params[name] if hasattr(result, "spec") else {}
    return info.get("description") or name, info.get("unit", "")


def page(data: dict, lesson: dict, question: str, note: str, media: list[Path],
         followups: list[dict]) -> str:
    """The finished HTML. Everything a model wrote is escaped."""
    title = html.escape(lesson.get("title") or question)
    pictures = "".join(
        f'<figure><video controls preload="metadata" src="{p.name}"></video></figure>'
        if p.suffix == ".mp4" else f'<figure><img alt="{title}" src="{p.name}"></figure>'
        for p in media)
    asked = "".join(f"<h3>{html.escape(f['question'])}</h3><p>{html.escape(f['text'])}</p>"
                    for f in followups)
    parts = {
        "TITLE": title, "QUESTION": html.escape(question),
        "ANSWER": html.escape(lesson["answer"]["text"].strip()),
        "EQUATION": equation(lesson["answer"].get("equation")), "NOTE": html.escape(note),
        "MEDIA": f"<section><h2>Pictures and videos</h2>{pictures}</section>" if media else "",
        "FOLLOWUPS": f"<section><h2>Follow-up questions</h2>{asked}</section>" if asked else "",
        # "</" would end the script early.
        "DATA": json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"),
    }
    return re.sub(r"@@([A-Z]+)@@", lambda m: parts[m[1]], TEMPLATE.read_text(encoding="utf-8"))
