"""Manim building blocks for short 2D learning videos.

A lesson scene is not written by a model. It is assembled from these
components, driven by a resolved plan (``lesson.json``: every caption already
has its numbers filled in from the physics model) and the model's arrays
(``data.npz``). Each beat is its own Manim section, so unchanged beats can be
reused and a failing beat is easy to find.
"""

from __future__ import annotations

import functools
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

from phy.scene import ON_DARK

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


# Manim copies every moving mobject on every frame, so a scene of labels, dashes and
# arrow tips crawls. Everything below that moves is one flat shape, and each frame only
# replaces its points.

def _live(points, moving: bool = True, outline: bool = False, **style):
    """One shape whose points come from calling ``points``, again on each frame if ``moving``."""
    from manim import VMobject

    shape = VMobject(**style).set_points(points())
    if outline:  # readable over a heatmap
        shape.set_stroke(BG, 4, background=True)
    return shape.add_updater(lambda mob: mob.set_points(points())) if moving else shape


def _edges(corners: np.ndarray) -> np.ndarray:
    """Straight edges through ``corners`` (..., corner, 3) as Bezier points, a path for each
    of the leading dimensions."""
    a, b = corners[..., :-1, :], corners[..., 1:, :]
    return np.stack([a, a + (b - a) / 3, a + 2 * (b - a) / 3, b], axis=-2).reshape(-1, 3)


def _flat(mob) -> np.ndarray:
    parts = [part.points for part in mob.get_family() if len(part.points)]
    return np.concatenate(parts) if parts else np.empty((0, 3))


def _arrows(tails: np.ndarray, vectors: np.ndarray, thick: float, head: float) -> np.ndarray:
    """Points of many arrows; ``thick`` is half the shaft's width, ``head`` the tip's length."""
    length = np.hypot(*vectors.T[:2])
    seen = length > 0.02
    tails, vectors, length = tails[seen], vectors[seen], length[seen]
    zero = np.zeros(len(tails))
    side = np.c_[-vectors[:, 1], vectors[:, 0], zero] / length[:, None]
    neck = 1 - np.minimum(0.35, head / length)  # where the tip starts, as a share of the length
    thick, wide = np.minimum(thick, 0.06 * length), 0.45 * (1 - neck) * length
    # Corners as (share of the way along, offset to the side), once round the arrow.
    corners = [(zero, thick), (neck, thick), (neck, wide), (zero + 1, zero), (neck, -wide),
               (neck, -thick), (zero, -thick), (zero, thick)]
    return _edges(np.stack([tails + s[:, None] * vectors + o[:, None] * side
                            for s, o in corners], axis=1))


@functools.lru_cache
def _dashes() -> np.ndarray:
    from manim import Circle, DashedVMobject

    return _flat(DashedVMobject(Circle(radius=1), num_dashes=40))


@functools.lru_cache(maxsize=None)
def _letter(letter: str, size: int) -> tuple[np.ndarray, float]:
    """A letter's points, on the baseline at 0, and how far the next one is from it."""
    def left(mob):
        return mob.get_left()[0]

    first, last = Text("HH", font_size=size)
    own = left(last) - left(first)
    first, *middle, last = Text(f"H{letter}H", font_size=size)
    corner = np.array([left(first) + own, first.get_bottom()[1], 0.0])
    points = [_flat(mob) for mob in middle]
    return (np.concatenate(points) - corner if points else np.empty((0, 3)),
            left(last) - left(first) - own)


def _write(text: str, size: int, at) -> np.ndarray:
    """Points of ``text`` with its left edge, half way up, at ``at``. Changing a number this
    way is far quicker than typesetting it again."""
    high = _letter("H", size)[0][:, 1].max()
    lines = text.split("\n")
    parts = [np.empty((0, 3))]
    for k, line in enumerate(lines):
        x, y = 0.0, ((len(lines) - 1) / 2 - k) * 2.4 * high - high / 2
        for letter in line:
            points, advance = _letter(letter, size)
            parts.append(points + [x, y, 0.0])
            x += advance
    return np.concatenate(parts) + at


def _system(look: dict, data, clock: ValueTracker, origin=UP * 0.45, width: float = 12.4,
            height: float = 6.0, view: list | None = None) -> list:
    """The scene's items as mobjects that follow ``clock``, fitted into one area."""
    from manim import Circle, VMobject

    from phy.solid import paint
    from phy.scene import (TYPES, drawn_lines, drawn_vectors, label_anchor, label_moments,
                           label_offsets, label_shown, sample, solid_fill, spring_points, trail)

    t_all = data["t"]
    arrays = {k.removeprefix("scene."): v for k, v in data.items() if k.startswith("scene.")}
    x0, x1, y0, y1 = view or look["view"]
    scale = min(width / (x1 - x0), height / (y1 - y0))
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    letters = 22 if width > 8 and height > 5 else 15  # lines spaced for a full screen

    def m(xy):
        """Scene coordinates, one point or many, to places on the screen."""
        xy = (np.asarray(xy, dtype=float) - centre) * scale
        return origin + np.concatenate([xy, np.zeros((*xy.shape[:-1], 1))], axis=-1)

    def middled(text):
        points = _write(text, letters - 2, 0.0)
        return points - (points.min(axis=0) + points.max(axis=0)) / 2

    # Where each label goes, so that they do not cover one another.
    moments = label_moments(t_all)
    found = label_offsets(
        look, arrays, t_all, to_page=lambda p: m(p)[..., :2], scale=scale,
        measure=lambda text: np.ptp(_write(text, letters, 0.0), axis=0)[:2],
        dot=lambda item: 0.1 + 0.022 * item["size"], gap=lambda item: 0.065 + 0.0077 * item["size"],
        frame=[origin[0] - width / 2, origin[0] + width / 2,
               origin[1] - height / 2, origin[1] + height / 2])

    def painted(group) -> None:
        """Draw a 3D scene's objects, far to near, as the flat shapes of ``group``. Shapes are
        used again, never replaced: Manim would leave the old ones on the screen."""
        layers = paint(bright, arrays, t_all, clock.get_value(), head=0.28 / scale,
                       span=max(x1 - x0, y1 - y0),
                       dot=lambda item: (0.05 + 0.011 * item["size"]) / scale)
        while len(group) < len(layers):
            group.add(VMobject())
        for shape, ((how, color, wide, opacity), paths) in zip(group, layers):
            filled = how == "fill"
            corners = [m(np.concatenate([p, p[:1]]) if filled else p) for p in paths]
            shape.set_points(np.concatenate([_edges(c) for c in corners]))
            shape.set_stroke(color, 1.6 * wide, opacity).set_fill(color, opacity if filled else 0)
        for shape in group[len(layers):]:
            shape.clear_points()

    def make(i, item) -> list:
        if "camera" in look and item["type"] != "text":
            return []
        kind, c = item["type"], ON_DARK.get(item["color"], item["color"])
        own = [v for k, v in arrays.items() if k.split(".")[0] == str(i)]
        moving = any((v[1:] != v[:-1]).any() for v in own)

        def P(key):
            return np.array([np.interp(clock.get_value(), t_all, arrays[f"{i}.{key}_{axis}"])
                             for axis in "xy"])

        def now(key):
            return sample(arrays[f"{i}.{key}"], t_all, clock.get_value())

        def line(points, stroke, **style):
            return _live(points, moving, stroke_color=c, stroke_width=stroke, **style)

        def filled(points, **style):
            return _live(points, moving, stroke_width=0, fill_color=c, **{"fill_opacity": 1} | style)

        if kind == "heatmap":
            return [_heatmap(item, arrays[f"{i}.value"], t_all, clock, m, scale)]
        if kind == "particle":
            dot = Circle(radius=0.05 + 0.011 * item["size"]).points

            def path():
                past = m(np.stack(trail(item, arrays, i, t_all, clock.get_value()), axis=-1))
                return _edges(np.concatenate([past[::max(1, len(past) // 80)], [m(P("at"))]]))

            parts = [filled(lambda: dot + m(P("at")))]
            if item["trail"] > 0:
                parts.insert(0, line(path, 3, stroke_opacity=0.45))
            return parts
        if kind in ("rod", "spring"):
            if kind == "rod" and item.get("dashed"):
                shares = np.linspace(0, 1, 40).reshape(-1, 2, 1)
                return [line(lambda: _edges(m(P("from") + shares * (P("to") - P("from")))), 3)]
            if kind == "rod":
                return [line(lambda: _edges(m([P("from"), P("to")])), 4)]
            wide = 0.025 * max(x1 - x0, y1 - y0)
            return [line(lambda: _edges(m(np.stack(spring_points(P("from"), P("to"), width=wide),
                                                   axis=-1))), 3)]
        if kind == "arrow":
            return [filled(lambda: _arrows(m([P("from")]), np.array([[*P("vector"), 0.0]]) * scale,
                                           0.025, 0.28))]
        if kind == "polygon":
            def outline():
                corners = np.stack([now("x"), now("y")], axis=-1)
                return _edges(m(np.concatenate([corners, corners[:1]])))

            return [line(outline, 3, fill_color=solid_fill(c, BG), fill_opacity=1)]
        if kind == "vectors":
            def grid():
                tails, v = drawn_vectors(item, arrays, i, t_all, clock.get_value())
                return _arrows(m(tails.T), np.c_[v.T, np.zeros(v.shape[1])] * scale, 0.013, 0.13)

            return [filled(grid, fill_opacity=0.75)]
        if kind == "lines":
            moving = len(arrays[f"{i}.moments"]) > 1

            def heads():
                _, places, ways = drawn_lines(arrays, i, t_all, clock.get_value())
                ways = 0.4 * ways / np.hypot(*ways.T)[:, None]
                return _arrows(m(places), np.c_[ways, np.zeros(len(ways))], 0.01, 1.0)

            return [line(lambda: _edges(m(drawn_lines(arrays, i, t_all,
                                                      clock.get_value())[0])), 2, stroke_opacity=0.75), filled(heads)]
        if kind in ("circle", "disk"):
            ring = _dashes() if item.get("dashed") else Circle(radius=1).points
            turns = np.arange(6) * np.pi / 3

            def radius():
                return abs(np.interp(clock.get_value(), t_all, arrays[f"{i}.radius"])) * scale

            def spokes():
                angles = turns + np.interp(clock.get_value(), t_all, arrays[f"{i}.angle"])
                rim = np.c_[np.cos(angles), np.sin(angles), 0 * angles] * radius()
                return _edges(m(P("center")) + np.stack([0 * rim, rim], axis=1))

            parts = [line(lambda: ring * radius() + m(P("center")), 3)]
            return parts + ([line(spokes, 2, stroke_opacity=0.6)] if kind == "disk" else [])
        if kind == "curve":
            step = max(1, arrays[f"{i}.x"].shape[1] // 400)
            return [line(lambda: _edges(m(np.stack([now("x"), now("y")], axis=-1)[::step])),
                         1 if item.get("thin") else 4)]
        if kind == "swarm":
            dot = Circle(radius=0.018 + 0.004 * item["size"]).points
            return [filled(lambda: (m(np.stack([now("x"), now("y")], axis=-1))[:, None, :]
                                    + dot[None, :, :]).reshape(-1, 3), fill_opacity=0.85)]
        if kind == "anchor":
            c = MUTED
            return [line(lambda: _edges(m(P("at")) + np.array([LEFT, RIGHT]) * 0.6), 6)]
        assert kind == "text" and kind in TYPES

        def words():
            k = int(np.clip(np.searchsorted(t_all, clock.get_value()), 0, len(t_all) - 1))
            return _write(str(arrays[f"{i}.text"][k]), letters, m(P("at")))

        return [filled(words, outline=True)]

    def tag(i, offsets):
        item = look["items"][i]
        letters_ = middled(item["label"])
        anchor, shown = label_anchor(item, arrays, i)[0], label_shown(item, arrays, i, look["view"])
        steady = all((v == v[0]).all() for v in (offsets, anchor, shown))

        def points():
            when = clock.get_value()
            if not shown[min(np.searchsorted(t_all, when), len(shown) - 1)]:
                return np.empty((0, 3))
            aside = [np.interp(when, moments, line) for line in offsets.T]
            return letters_ + [*aside, 0.0] + m([np.interp(when, t_all, line) for line in anchor.T])

        return _live(points, not steady, outline=True, stroke_width=0, fill_opacity=1,
                     fill_color=ON_DARK.get(item["color"], item["color"]))

    space = []
    if "camera" in look:
        bright = look | {"items": [item | {"color": ON_DARK.get(item["color"], item["color"])}
                                   for item in look["items"]]}
        space = [VGroup()]
        painted(space[0])
        if not look.get("still"):
            space[0].add_updater(painted)
    return space + [mob for i, item in enumerate(look["items"]) for mob in make(i, item)] + [
        tag(i, offsets) for i, offsets in found.items()]


def _play_systems(scene: Scene, cap: Captions, beat: dict, clock: ValueTracker, mobs: list,
                  t_end: float, still: bool = False):
    """Run the clock over ``mobs``, with the time shown top right."""
    from manim import Group

    if still:  # a picture: time to look at it, and no clock
        scene.play(*[FadeIn(mob) for mob in mobs], run_time=0.8)
        cap.set(beat.get("caption"))
        scene.wait(float(beat.get("duration") or min(max(float(beat.get("t_max") or 5.0), 4.0), 8.0)))
        scene.play(FadeOut(Group(*mobs)), run_time=0.5)
        return
    # Never play past the end of the simulation (the picture would just freeze).
    t_max = min(float(beat.get("t_max") or 10.0), t_end)
    speed = float(beat.get("speed", 1.0))
    run_time = float(beat.get("duration") or t_max / max(speed, 1e-9))

    room = np.ptp(_write(f"t = {t_max:.1f}", 24, 0.0)[:, 0])
    corner = np.array([config.frame_width / 2 - 0.35 - room, config.frame_height / 2 - 0.45, 0.0])
    stamp = _live(lambda: _write(f"t = {clock.get_value():.1f}", 24, corner),
                  stroke_width=0, fill_color=MUTED, fill_opacity=1)
    scene.play(*[FadeIn(mob) for mob in mobs], FadeIn(stamp), run_time=0.6)
    cap.set(beat.get("caption"))
    scene.play(clock.animate.set_value(t_max), run_time=run_time, rate_func=linear)
    scene.wait(beat.get("hold", 1.0))
    for mob in mobs + [stamp]:
        mob.clear_updaters()
    scene.play(FadeOut(Group(*mobs, stamp)), run_time=0.5)


def _live_plot(keys: list[str], data, meta, clock: ValueTracker, t_max: float, middle,
               width: float, height: float) -> list:
    """A graph that grows with the clock, next to the system that makes it."""
    t, *ys = _downsample(data["t"], *[data[k] for k in keys], upto=t_max)
    group = _axes(t_max, min(float(y.min()) for y in ys), max(float(y.max()) for y in ys),
                  _y_label(meta, keys), width, height, time_unit=meta.get("time_unit", "s"))
    axes = group[0]
    group.shift(middle - axes.get_center())
    mobs = [group]
    if len(keys) > 1:
        names = _legend([(meta["series"][k]["label"], COLORS[n]) for n, k in enumerate(keys)])
        fits = names.width + group[2].width + 0.3 < width  # beside the y label, or above it
        mobs.append(names.next_to(axes if fits else group[2], UP, buff=0.15)
                    .align_to(axes, RIGHT))

    def follow(y, color):
        points = np.array([axes.c2p(a, b) for a, b in zip(t, y)])

        def tip():
            now = min(clock.get_value(), float(t[-1]))
            return now, axes.c2p(now, float(np.interp(now, t, y)))

        def path():
            now, end = tip()
            return _edges(np.array([*points[t < now], end, end]))

        dot = Dot(radius=0.07).points
        return [_live(path, stroke_color=color, stroke_width=3),
                _live(lambda: dot + tip()[1], stroke_width=0, fill_color=color, fill_opacity=1)]

    return mobs + [mob for n, y in enumerate(ys) for mob in follow(y, COLORS[n])]


def sim(scene: Scene, cap: Captions, beat: dict, data, meta):
    """The simulated system moving: every frame is drawn from the solved arrays."""
    clock, look, t_end = ValueTracker(0.0), meta["scene"], float(data["t"][-1])
    if not beat.get("plot"):
        mobs = _system(look, data, clock)
    else:
        x0, x1, y0, y1 = look["view"]
        t_max = min(float(beat.get("t_max") or 10.0), t_end)
        if (x1 - x0) / (y1 - y0) > 1.8:  # a flat scene gets the graph below it
            mobs = _system(look, data, clock, UP * 1.75, 12.4, 3.2)
            mobs += _live_plot(beat["plot"], data, meta, clock, t_max, DOWN * 1.45, 11.0, 1.7)
        else:
            mobs = _system(look, data, clock, LEFT * 3.4 + UP * 0.35, 6.6, 6.0)
            mobs += _live_plot(beat["plot"], data, meta, clock, t_max, RIGHT * 3.6 + UP * 0.1,
                               5.6, 3.8)
    _play_systems(scene, cap, beat, clock, mobs, t_end, look.get("still", False))


def compare(scene: Scene, cap: Captions, beat: dict, data, meta):
    """The system for several values of one parameter, on one clock and to one scale."""
    from phy.scene import share_scales

    systems = json.loads(Path(beat["file"]).with_suffix(".json").read_text(encoding="utf-8"))
    arrays = dict(np.load(Path(beat["file"]).with_suffix(".npz")))
    views = np.array([s["scene"]["view"] for s in systems])
    view = [views[:, 0].min(), views[:, 1].max(), views[:, 2].min(), views[:, 3].max()]
    share_scales(s["scene"]["items"] for s in systems)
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
                  min(float(arrays[f"{k}.t"][-1]) for k in range(count)),
                  all(s["scene"].get("still") for s in systems))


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
