"""Manim building blocks for short 2D learning videos.

A lesson scene is not written by a model. It is assembled from these
components, driven by a resolved plan (``lesson.json``: every caption already
has its numbers filled in from the physics model) and the model's arrays
(``data.npz``). Each beat is its own Manim section, so unchanged beats can be
reused and a failing beat is easy to find.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Axes,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    Line,
    MathTex,
    Scene,
    Text,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
    config,
    linear,
)

BG = "#111111"
INK = "#F2F2F2"
MUTED = "#9A9A9A"
#: Okabe-Ito, the same palette the matplotlib renderer uses.
COLORS = ["#56B4E9", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#F0E442", "#0072B2"]
ACCENT = "#E69F00"
MAX_POINTS = 600


def _series_style(key: str, index: int) -> dict:
    if "envelope" in key:
        return {"color": MUTED, "dashed": True}
    return {"color": COLORS[index % len(COLORS)], "dashed": "small" in key or "approx" in key}


class Captions:
    """One lower-third caption at a time; a new one replaces the old."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.current = None

    def set(self, text: str | None):
        anims = []
        if self.current is not None:
            anims.append(FadeOut(self.current, run_time=0.3))
        self.current = None
        if text:
            self.current = Text(text, font_size=26, color=INK, slant="ITALIC")
            if self.current.width > config.frame_width - 1:
                self.current.scale_to_fit_width(config.frame_width - 1)
            self.current.to_edge(DOWN, buff=0.35)
            anims.append(FadeIn(self.current, run_time=0.4))
        if anims:
            self.scene.play(*anims)

    def clear(self):
        self.set(None)


def _downsample(t: np.ndarray, *ys: np.ndarray, upto: float | None = None):
    mask = t <= (upto if upto is not None else t[-1]) + 1e-12
    t = t[mask]
    step = max(1, len(t) // MAX_POINTS)
    return (t[::step],) + tuple(y[mask][::step] for y in ys)


def _axes(t_max: float, lo: float, hi: float, y_label: str, width: float, height: float,
          log: bool = False, time_unit: str = "s", x_min: float = 0.0,
          x_label: str | None = None) -> VGroup:
    """Axes over time, or over anything else with ``x_label``.

    With ``log``, lo and hi are whole decades and the data are plotted as
    ``log10(y) - lo``, so the time axis (always drawn at 0) sits at the bottom.
    """
    decade = 0.0
    if log:
        decade = lo
        lo, hi = 0.0, hi - decade
        y_step = 1.0 if hi <= 8 else 2.0
    else:
        pad = 0.08 * ((hi - lo) or 1.0)
        lo, hi = lo - pad, hi + pad
        y_step = _nice_step(hi - lo)
        lo = _on_tick(lo, hi, y_step)
    x_min = _on_tick(x_min, t_max, _nice_step(t_max - x_min))
    axes = Axes(
        x_range=[x_min, t_max, _nice_step(t_max - x_min)],
        y_range=[lo, hi, y_step],
        x_length=width, y_length=height, tips=False,
        axis_config={"color": MUTED, "include_numbers": True, "font_size": 20,
                     "decimal_number_config": {"num_decimal_places": _decimals(y_step)}},
        x_axis_config={"decimal_number_config": {"num_decimal_places": _decimals(_nice_step(t_max - x_min))}},
        y_axis_config={"include_numbers": not log},
    )
    if log:
        axes.y_axis.add_labels({k: MathTex(f"10^{{{int(k + decade)}}}", font_size=26,
                                           color=MUTED)
                                for k in np.arange(lo, hi + 0.5, y_step)})
    if x_label is None:
        x_label = f"time ({time_unit})" if time_unit else "time"
    x_lab = Text(x_label, font_size=20, color=MUTED).next_to(axes, DOWN, buff=0.15)
    # Left-aligned at the axis, so a long name runs into the plot, not off the frame.
    y_lab = Text(y_label, font_size=20, color=MUTED).next_to(axes.y_axis, UP, buff=0.15)
    y_lab.align_to(axes.y_axis, LEFT)
    return VGroup(axes, x_lab, y_lab)


def _nice_step(span: float) -> float:
    raw = span / 5
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


def _on_tick(lo: float, hi: float, step: float) -> float:
    """The start of an axis that does not include zero, moved down to a round number:
    Manim counts ticks from the start, and labels are rounded, so 0.04 would read 0.0."""
    return float(np.floor(lo / step + 1e-9) * step) if lo > 0 or hi < 0 else lo


def _decimals(step: float) -> int:
    return max(0, int(-np.floor(np.log10(step)))) if step < 1 else 0


def _curve(axes: Axes, t, y, style: dict):
    line = axes.plot_line_graph(t, y, add_vertex_dots=False,
                                line_color=style["color"], stroke_width=3)["line_graph"]
    if style["dashed"]:
        from manim import DashedVMobject

        line = DashedVMobject(line, num_dashes=max(20, len(t) // 6))
    return line


_GREEK = {r"\zeta": "ζ", r"\theta": "θ", r"\omega": "ω", r"\tau": "τ", r"\alpha": "α",
          r"\beta": "β", r"\gamma": "γ", r"\lambda": "λ", r"\pi": "π", r"\Delta": "Δ"}


def plain(label: str) -> str:
    """Matplotlib-style ``$\\zeta=1$`` to plain ``ζ=1`` for Text."""
    for tex, char in _GREEK.items():
        label = label.replace(tex, char)
    return label.replace("$", "")


def _y_label(meta: dict, keys: list[str]) -> str:
    """What a plot's y axis shows: the series name for one series, with its unit."""
    units = sorted({meta["series"][k]["unit"] for k in keys} - {""})
    if len(keys) == 1:
        label = plain(meta["series"][keys[0]]["label"])
        return f"{label} ({units[0]})" if units else label
    return ", ".join(units) or "value"


def _legend(labels: list[tuple[str, str]]) -> VGroup:
    rows = VGroup(*[
        VGroup(Line(LEFT * 0.25, RIGHT * 0.25, color=c, stroke_width=4),
               Text(plain(label), font_size=20, color=INK)).arrange(RIGHT, buff=0.15)
        for label, c in labels
    ]).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
    return rows


# --------------------------------------------------------------------- #
# Beats                                                                 #
# --------------------------------------------------------------------- #

def headline(scene: Scene, cap: Captions, beat: dict, data, meta):
    cap.clear()
    text = Text(beat["text"], font_size=52, color=INK)
    if text.width > config.frame_width - 1:
        text.scale_to_fit_width(config.frame_width - 1)
    scene.play(FadeIn(text, shift=UP * 0.2), run_time=0.8)
    scene.wait(beat.get("hold", 1.6))
    scene.play(FadeOut(text), run_time=0.5)


def equation(scene: Scene, cap: Captions, beat: dict, data, meta):
    tex = MathTex(*beat["latex"], color=INK).scale(1.2)
    if tex.width > config.frame_width - 1:
        tex.scale_to_fit_width(config.frame_width - 1)
    scene.play(Write(tex), run_time=1.6)
    cap.set(beat.get("caption"))
    for part in beat.get("highlight", []):
        if 0 <= part < len(tex):
            scene.play(tex[part].animate.set_color(ACCENT), run_time=0.5)
            scene.play(Indicate(tex[part], color=ACCENT), run_time=0.8)
    scene.wait(beat.get("hold", 2.0))
    scene.play(FadeOut(tex), run_time=0.5)


def value(scene: Scene, cap: Captions, beat: dict, data, meta):
    text = Text(beat["text"], font_size=44, color=ACCENT)
    if text.width > config.frame_width - 1:
        text.scale_to_fit_width(config.frame_width - 1)
    cap.set(beat.get("caption"))
    scene.play(FadeIn(text, scale=0.9), run_time=0.7)
    scene.wait(beat.get("hold", 2.2))
    scene.play(FadeOut(text), run_time=0.5)


def plot(scene: Scene, cap: Captions, beat: dict, data, meta):
    """Curves drawn over time on one set of axes, with optional time marks."""
    keys = beat["series"]
    t_max = float(beat.get("t_max", data["t"][-1]))
    t, *ys = _downsample(data["t"], *[data[k] for k in keys], upto=t_max)
    log = bool(beat.get("log"))
    unit = _y_label(meta, keys)
    if log:
        signed = any(float(np.min(y)) < 0 for y in ys)
        top = max(float(np.max(np.abs(y))) for y in ys)
        floor = max(min(float(np.min(np.abs(y)[np.abs(y) > 0], initial=top)) for y in ys),
                    top * 1e-12, 1e-300)
        ys = [np.log10(np.maximum(np.abs(y), floor)) for y in ys]
        unit = f"|{unit}|, log scale" if signed else f"{unit}, log scale"
        lo_dec = float(np.floor(min(float(np.min(y)) for y in ys)))
        hi_dec = max(float(np.ceil(max(float(np.max(y)) for y in ys))), lo_dec + 1)
        ys = [y - lo_dec for y in ys]
    lo = min(float(np.min(y)) for y in ys)
    hi = max(float(np.max(y)) for y in ys)
    if log:
        lo, hi = lo_dec, hi_dec
    mirror = [k for k in keys if not log and "envelope" in k
              and meta["series"][k]["unit"] == "rad"]
    if mirror:
        lo = min(lo, -hi)
    group = _axes(t_max, lo, hi, unit, width=11.5, height=5.0, log=log,
                  time_unit=meta.get("time_unit", "s")).shift(UP * 0.35)
    axes = group[0]
    scene.play(FadeIn(group), run_time=0.6)
    cap.set(beat.get("caption"))

    curves, labels = [], []
    for i, (k, y) in enumerate(zip(keys, ys)):
        style = _series_style(k, i)
        curves.append(_curve(axes, t, y, style))
        if k in mirror:
            curves.append(_curve(axes, t, -y, style))
        labels.append((meta["series"][k]["label"], style["color"]))
    # One series is already named on the y axis; a legend would only repeat it.
    legend = _legend(labels).to_corner(UP + RIGHT, buff=0.4) if len(labels) > 1 else VGroup()
    if len(labels) > 1:
        scene.play(FadeIn(legend), run_time=0.4)
    scene.play(*[Create(c) for c in curves], run_time=beat.get("duration", 6.0), rate_func=linear)

    marks = VGroup()
    for mark in beat.get("marks", []):
        x = float(mark["t"])
        line = DashedLine(axes.c2p(x, axes.y_range[0]), axes.c2p(x, axes.y_range[1]),
                          color=ACCENT, stroke_width=2)
        label = Text(mark["label"], font_size=22, color=ACCENT).next_to(line, UP, buff=0.05)
        marks.add(line, label)
        scene.play(Create(line), FadeIn(label), run_time=0.6)
        scene.wait(0.8)
    scene.wait(beat.get("hold", 1.5))
    scene.play(FadeOut(VGroup(group, legend, marks, *curves)), run_time=0.5)


def rig(scene: Scene, cap: Captions, beat: dict, data, meta):
    """The pendulum swinging next to its own trace, both driven by one clock."""
    key = beat.get("series", "theta")
    t_max = float(beat.get("t_max", min(data["t"][-1], 8.0)))
    t_all, th_all = data["t"], data[key]
    L = float(meta["params"].get("L", 1.0))
    scale = 2.2 / L
    pivot = LEFT * 4.3 + UP * 1.6

    clock = ValueTracker(0.0)

    def angle():
        return float(np.interp(clock.get_value(), t_all, th_all))

    def bob_point():
        th = angle()
        return pivot + scale * L * np.array([np.sin(th), -np.cos(th), 0.0])

    ceiling = Line(pivot + LEFT * 0.8, pivot + RIGHT * 0.8, color=MUTED, stroke_width=6)
    rod = always_redraw(lambda: Line(pivot, bob_point(), color=INK, stroke_width=3))
    bob = always_redraw(lambda: Dot(bob_point(), radius=0.18, color=COLORS[0]))

    t, th = _downsample(t_all, th_all, upto=t_max)
    lo, hi = float(np.min(th)), float(np.max(th))
    group = _axes(t_max, lo, hi, meta["series"][key]["unit"], width=7.0, height=4.2)
    group.shift(RIGHT * 2.6 + UP * 0.35)
    axes = group[0]

    def trace():
        upto = clock.get_value()
        tt, yy = _downsample(t_all, th_all, upto=max(upto, t_all[1]))
        return axes.plot_line_graph(tt, yy, add_vertex_dots=False,
                                    line_color=COLORS[0], stroke_width=3)["line_graph"]

    live = always_redraw(trace)
    tip = always_redraw(lambda: Dot(axes.c2p(clock.get_value(), angle()), radius=0.06,
                                    color=ACCENT))
    scene.play(FadeIn(VGroup(ceiling, group)), run_time=0.6)
    scene.add(rod, bob, live, tip)
    cap.set(beat.get("caption"))
    scene.play(clock.animate.set_value(t_max), run_time=beat.get("duration", t_max),
               rate_func=linear)
    scene.wait(beat.get("hold", 1.0))
    for m in (rod, bob, live, tip):
        m.clear_updaters()
    scene.play(FadeOut(VGroup(ceiling, group, rod, bob, live, tip)), run_time=0.5)


#: phy.scene colours that are too dark on the black background.
_ON_DARK = {"#0072B2": "#4FA3E0", "#888888": "#A0A0A0", "#DDDDDD": INK}


def _scene_arrays(data, i: int, key: str):
    return data[f"scene.{i}.{key}"]


#: Dark-centred version of the signed map, so "zero" is not a glaring white sheet.
_MAPS_ON_DARK = {"diverging": "berlin", "sequential": "inferno"}


def _heatmap(item: dict, values: np.ndarray, t_all: np.ndarray, clock, m, scale: float):
    """A field as a coloured image that follows the clock."""
    import matplotlib
    from manim import RESAMPLING_ALGORITHMS, ImageMobject

    from phy.scene import sample

    cmap = matplotlib.colormaps[_MAPS_ON_DARK[item["map"]]]
    lo, hi = item["range"]

    def pixels():
        frame = sample(values, t_all, clock.get_value())[::-1]  # image rows run downwards
        return cmap(np.clip((frame - lo) / (hi - lo), 0, 1), bytes=True)

    x0, x1, y0, y1 = item["extent"]
    image = ImageMobject(pixels())
    image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
    image.stretch_to_fit_width((x1 - x0) * scale).stretch_to_fit_height((y1 - y0) * scale)
    image.move_to(m(((x0 + x1) / 2, (y0 + y1) / 2)))

    def follow(mob):
        mob.pixel_array = pixels()

    return image.add_updater(follow)


def _system(look: dict, data, clock: ValueTracker, origin=UP * 0.45, width: float = 12.4,
            height: float = 6.0, view: list | None = None) -> list:
    """The scene's items as mobjects that follow ``clock``, fitted into one area."""
    from manim import Arrow, Circle, VMobject

    from phy.scene import TYPES, sample, spring_points

    t_all = data["t"]
    x0, x1, y0, y1 = view or look["view"]
    scale = min(width / (x1 - x0), height / (y1 - y0))
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])

    def m(xy):
        xy = (np.asarray(xy, dtype=float) - centre) * scale
        return origin + np.array([xy[0], xy[1], 0.0])

    def val(i, key):
        return float(np.interp(clock.get_value(), t_all, _scene_arrays(data, i, key)))

    def P(i, key):
        return np.array([val(i, f"{key}_x"), val(i, f"{key}_y")])

    def colour(item):
        return _ON_DARK.get(item["color"], item["color"])

    def make(i, item):
        kind, c = item["type"], colour(item)
        if kind == "heatmap":
            return _heatmap(item, _scene_arrays(data, i, "value"), t_all, clock, m, scale)
        if kind == "particle":
            # Text is slow to build, so make the label once and only move copies of it.
            tag = (Text(item["label"], font_size=20, color=c).set_stroke(BG, 4, background=True)
                   if item.get("label") else None)

            def draw():
                p = m(P(i, "at"))
                parts = [Dot(p, radius=0.05 + 0.011 * item["size"], color=c)]
                if item["trail"] > 0:
                    now = clock.get_value()
                    mask = (t_all >= now - item["trail"]) & (t_all <= now)
                    xs = _scene_arrays(data, i, "at_x")[mask]
                    ys = _scene_arrays(data, i, "at_y")[mask]
                    step = max(1, len(xs) // 80)
                    pts = [m((x, y)) for x, y in zip(xs[::step], ys[::step])] + [p]
                    if len(pts) > 1:
                        parts.insert(0, VMobject(stroke_color=c, stroke_width=3,
                                                 stroke_opacity=0.45).set_points_as_corners(pts))
                if tag is not None:
                    # Alternate sides, so bodies that start together keep readable labels.
                    side = UP + RIGHT if i % 2 == 0 else DOWN + RIGHT
                    parts.append(tag.copy().next_to(p, side, buff=0.08))
                return VGroup(*parts)
        elif kind == "rod":
            def draw():
                return Line(m(P(i, "from")), m(P(i, "to")), color="#BBBBBB", stroke_width=4)
        elif kind == "spring":
            def draw():
                xs, ys = spring_points(P(i, "from"), P(i, "to"),
                                       width=0.025 * max(x1 - x0, y1 - y0))
                return VMobject(stroke_color=c, stroke_width=3).set_points_as_corners(
                    [m((x, y)) for x, y in zip(xs, ys)])
        elif kind == "arrow":
            def draw():
                a, v = P(i, "from"), P(i, "vector")
                if np.hypot(*v) * scale < 1e-3:
                    return VGroup()
                return Arrow(m(a), m(a + v), buff=0, color=c, stroke_width=5)
        elif kind in ("circle", "disk"):
            def draw():
                ctr, r = m(P(i, "center")), abs(val(i, "radius")) * scale
                ring = Circle(radius=max(r, 1e-3), color=c, stroke_width=3).move_to(ctr)
                if item.get("dashed"):
                    from manim import DashedVMobject

                    ring = DashedVMobject(ring, num_dashes=40)
                parts = [ring]
                if kind == "disk":
                    ang = val(i, "angle")
                    for k in range(6):
                        a = ang + k * np.pi / 3
                        parts.append(Line(ctr, ctr + r * np.array([np.cos(a), np.sin(a), 0]),
                                          color=c, stroke_width=2, stroke_opacity=0.6))
                return VGroup(*parts)
        elif kind == "curve":
            step = max(1, _scene_arrays(data, i, "x").shape[1] // 400)

            def draw():
                now = clock.get_value()
                xs = sample(_scene_arrays(data, i, "x"), t_all, now)[::step]
                ys = sample(_scene_arrays(data, i, "y"), t_all, now)[::step]
                return VMobject(stroke_color=c, stroke_width=1 if item.get("thin") else 4
                                ).set_points_as_corners(
                    [m((x, y)) for x, y in zip(xs, ys)])
        elif kind == "swarm":
            unit = Circle(radius=0.018 + 0.004 * item["size"]).points

            def draw():
                now = clock.get_value()
                xs = sample(_scene_arrays(data, i, "x"), t_all, now)
                ys = sample(_scene_arrays(data, i, "y"), t_all, now)
                at = (np.c_[xs, ys] - centre) * scale
                at = origin + np.c_[at, np.zeros(len(at))]
                # One shape holding every dot: hundreds of separate ones are slow.
                dots = VMobject(stroke_width=0, fill_color=c, fill_opacity=0.85)
                return dots.set_points((at[:, None, :] + unit[None, :, :]).reshape(-1, 3))
        elif kind == "anchor":
            def draw():
                p = m(P(i, "at"))
                return Line(p + LEFT * 0.6, p + RIGHT * 0.6, color=MUTED, stroke_width=6)
        else:  # text
            strings = _scene_arrays(data, i, "text")
            cache: dict[str, Text] = {}

            def draw():
                k = int(np.clip(np.searchsorted(t_all, clock.get_value()), 0, len(t_all) - 1))
                text = str(strings[k])
                if text not in cache:
                    cache[text] = Text(text, font_size=22, color=c).set_stroke(
                        BG, 4, background=True)
                return cache[text].copy().move_to(m(P(i, "at")), aligned_edge=LEFT)
        assert kind in TYPES
        return always_redraw(draw)

    return [make(i, item) for i, item in enumerate(look["items"])]


def _play_systems(scene: Scene, cap: Captions, beat: dict, clock: ValueTracker, mobs: list,
                  t_end: float):
    """Run the clock over ``mobs``, with the time shown top right."""
    from manim import DecimalNumber, Group

    # Never play past the end of the simulation (the picture would just freeze).
    t_max = min(float(beat.get("t_max") or 10.0), t_end)
    speed = float(beat.get("speed", 1.0))
    run_time = float(beat.get("duration") or t_max / max(speed, 1e-9))

    stamp = VGroup(Text("t =", font_size=22, color=MUTED),
                   DecimalNumber(0, num_decimal_places=1, font_size=34, color=MUTED))  # matches Text 22
    stamp.arrange(RIGHT, buff=0.12).to_corner(UP + RIGHT, buff=0.35)
    stamp[1].add_updater(lambda d: d.set_value(clock.get_value()))
    scene.play(*[FadeIn(mob) for mob in mobs], FadeIn(stamp), run_time=0.6)
    cap.set(beat.get("caption"))
    scene.play(clock.animate.set_value(t_max), run_time=run_time, rate_func=linear)
    scene.wait(beat.get("hold", 1.0))
    for mob in mobs + [stamp]:
        mob.clear_updaters()
    scene.play(FadeOut(Group(*mobs, stamp)), run_time=0.5)


def sim(scene: Scene, cap: Captions, beat: dict, data, meta):
    """The simulated system moving: every frame is drawn from the solved arrays."""
    clock = ValueTracker(0.0)
    _play_systems(scene, cap, beat, clock, _system(meta["scene"], data, clock),
                  float(data["t"][-1]))


def compare(scene: Scene, cap: Captions, beat: dict, data, meta):
    """The system for several values of one parameter, on one clock and to one scale."""
    systems = json.loads(Path(beat["file"]).with_suffix(".json").read_text(encoding="utf-8"))
    arrays = dict(np.load(Path(beat["file"]).with_suffix(".npz")))
    views = np.array([s["scene"]["view"] for s in systems])
    view = [views[:, 0].min(), views[:, 1].max(), views[:, 2].min(), views[:, 3].max()]
    for items in zip(*(s["scene"]["items"] for s in systems)):
        if items[0]["type"] == "heatmap":  # the same colours mean the same values
            shared = [min(i["range"][0] for i in items), max(i["range"][1] for i in items)]
            for item in items:
                item["range"] = shared
    clock, count = ValueTracker(0.0), len(systems)
    stacked = (view[1] - view[0]) / (view[3] - view[2]) > 1.8  # flat scenes go one above another
    width, height = (12.4, 5.7 / count) if stacked else (13.0 / count, 5.7)
    mobs = []
    for k, system in enumerate(systems):
        place = (k - (count - 1) / 2)
        middle = UP * 0.35 + (DOWN * place * height if stacked else RIGHT * place * width)
        name = Text(system["label"], font_size=24, color=ACCENT)
        name.move_to(middle + UP * (height / 2 - 0.15))
        own = {key.split(".", 1)[1]: v for key, v in arrays.items() if key.startswith(f"{k}.")}
        mobs += [name, *_system(system["scene"], own, clock, middle + DOWN * 0.2, width - 0.3,
                                height - 0.6, view)]
    _play_systems(scene, cap, beat, clock, mobs,
                  min(float(arrays[f"{k}.t"][-1]) for k in range(count)))


def chart(scene: Scene, cap: Captions, beat: dict, data, meta):
    """The plan's figure, when its x axis is not time: a sweep, distribution or portrait."""
    from manim import VMobject

    figure = json.loads(Path(beat["file"]).read_text(encoding="utf-8"))
    xs = np.concatenate([line["x"] for line in figure["lines"]])
    ys = np.concatenate([line["y"] for line in figure["lines"]])
    group = _axes(float(xs.max()), float(ys.min()), float(ys.max()), plain(figure["y_label"]),
                  width=11.5, height=5.0, x_min=float(xs.min()),
                  x_label=plain(figure["x_label"])).shift(UP * 0.35)
    axes = group[0]
    scene.play(FadeIn(group), run_time=0.6)
    cap.set(beat.get("caption"))
    drawn, labels = VGroup(), []
    anims = []
    for k, line in enumerate(figure["lines"]):
        color = COLORS[k % len(COLORS)]
        labels.append((line["label"], color))
        if line["style"] == "points":
            shape = VGroup(*[Dot(axes.c2p(x, y), radius=0.06, color=color)
                             for x, y in zip(line["x"], line["y"])])
            anims.append(FadeIn(shape, lag_ratio=0.1))
        elif line["style"] == "bars":
            edges, tops = line["x"], line["y"]
            shape = VGroup(*[VMobject(stroke_width=1, stroke_color=color, fill_color=color,
                                      fill_opacity=0.4).set_points_as_corners(
                [axes.c2p(a, 0), axes.c2p(a, top), axes.c2p(b, top), axes.c2p(b, 0),
                 axes.c2p(a, 0)]) for a, b, top in zip(edges, edges[1:], tops)])
            anims.append(FadeIn(shape, lag_ratio=0.1))
        else:
            step = max(1, len(line["x"]) // MAX_POINTS)
            shape = VMobject(stroke_color=color, stroke_width=3).set_points_as_corners(
                [axes.c2p(x, y) for x, y in zip(line["x"][::step], line["y"][::step])])
            anims.append(Create(shape))
        drawn.add(shape)
    legend = _legend(labels).to_corner(UP + RIGHT, buff=0.4) if len(labels) > 1 else VGroup()
    if len(labels) > 1:
        scene.play(FadeIn(legend), run_time=0.4)
    scene.play(*anims, run_time=beat.get("duration", 4.0), rate_func=linear)
    scene.wait(beat.get("hold", 2.0))
    scene.play(FadeOut(VGroup(group, legend, drawn)), run_time=0.5)


BEATS = {"headline": headline, "equation": equation, "value": value, "plot": plot, "rig": rig,
         "sim": sim, "compare": compare, "chart": chart}


def run_lesson(scene: Scene, folder: Path, key: str = "beats") -> None:
    """Play the beats under ``key`` in ``folder/lesson.json`` ("beats" for the explainer,
    "video" for the short video), with arrays from ``folder/data.npz``."""
    lesson = json.loads((folder / "lesson.json").read_text(encoding="utf-8"))
    data = dict(np.load(folder / "data.npz")) if (folder / "data.npz").exists() else {}
    meta = lesson.get("model_meta") or {}
    scene.camera.background_color = BG
    cap = Captions(scene)
    for i, beat in enumerate(lesson[key]):
        scene.next_section(f"beat_{i:02d}_{beat['kind']}")
        cap.clear()  # a caption belongs to its own beat
        if beat["kind"] == "compare":
            beat = beat | {"file": str(folder / f"compare-beat-{key}-{i}.npz")}
        if beat["kind"] == "chart":
            beat = beat | {"file": str(folder / "chart.json")}
        BEATS[beat["kind"]](scene, cap, beat, data, meta)
    cap.clear()
    scene.wait(0.5)
