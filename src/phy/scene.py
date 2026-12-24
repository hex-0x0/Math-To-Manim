"""What the physical system looks like while it moves.

A scene is a list of drawing items (particles, rods, springs, arrows, boxes, polygons, circles,
turning disks, anchors, curves, heatmaps, grids of vectors, field lines and live text) whose positions are expressions of the
simulated series, the parameters and ``t``. :func:`evaluate` turns a scene and
a result into plain arrays. :func:`animate` draws them with matplotlib (GIF or
MP4), and the Manim ``sim`` beat draws the same arrays, so every frame of both
shows the simulated state, nothing drawn by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from phy import solid as solids
from phy.fields import Space
from phy.swarm import Crowd
from phy.sim import SpecError, compile_expr, on_grid, parse

TYPES = {
    "particle": ("at",),
    "rod": ("from", "to"),
    "spring": ("from", "to"),
    "arrow": ("from", "vector"),
    "circle": ("center",),
    "disk": ("center",),
    "box": ("at",),
    "polygon": (),
    "ball": ("center",),
    "cylinder": ("from", "to"),
    "anchor": ("at",),
    "text": ("at",),
    "curve": (),
    "heatmap": (),
    "floor": (),
    "swarm": (),
    "vectors": (),
    "lines": (),
}
#: Okabe-Ito, colour-blind safe.
COLORS = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
          "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#888888",
          "white": "#DDDDDD"}
#: Brighter stand-ins for the ones that are hard to read on a dark background.
ON_DARK = {"#0072B2": "#4FA3E0", "#009E73": "#2FC79A", "#D55E00": "#F2724B",
           "#888888": "#A0A0A0", "#DDDDDD": "#F2F2F2", "#444444": "#BBBBBB"}
#: The same for the white background of the GIF.
ON_LIGHT = {"#F0E442": "#B3A100", "#DDDDDD": "#9A9A9A"}
#: A plain rod, in no colour of its own.
ROD = "#444444"
#: Heatmap colour maps: signed values around zero, and amounts from low to high.
MAPS = {"diverging": "RdBu_r", "sequential": "inferno"}
#: Points per curve that has its own parameter s.
CURVE_POINTS = 200
#: Default viewpoint for three-dimensional scenes, in degrees.
CAMERA = {"azimuth": 35.0, "elevation": 22.0, "turn": 0.0}
#: Arrows in a grid of vectors: across its width by default, and in all at most.
VECTOR_COUNT, MAX_VECTORS = 16, 900
#: Field lines: at most this many, the steps each takes both ways from its start, how many
#: steps cross the area, and the moments at which moving ones are traced.
MAX_LINES, LINE_STEPS, STEPS_ACROSS, LINE_MOMENTS = 40, 150, 100, 400
#: Corners of a polygon at most, and how much of its colour fills a solid shape.
MAX_CORNERS, FILL = 40, 0.35
#: Moments at which the places of the labels are chosen.
LABEL_MOMENTS = 240
SIZES = {"s": 5, "m": 9, "l": 14}


def check_scene(scene: Any, names: set[str], *, fields: Any = (), axes: Any = (),
                swarm: Any = ()) -> list[str]:
    """Problems with a scene, given the names its expressions may use (t is added).

    ``fields`` and their grid ``axes`` may be used by curves and heatmaps only, and the names
    of a ``swarm`` by swarm items and by items that follow one ``body``.
    """
    if not isinstance(scene, dict) or not isinstance(scene.get("items"), list) \
            or not scene["items"]:
        return ["scene.items must be a non-empty list"]
    names = set(names) | {"t"}
    errors = []

    def need(where: str, text: Any, extra: Any = ()) -> None:
        try:
            parse(text, names | set(extra))
        except SpecError as exc:
            errors.append(f"{where}: {exc}")

    solid = is_3d(scene)
    camera = scene.get("camera") or {}
    if not isinstance(camera, dict) or not set(camera) <= set(CAMERA) or not all(
            isinstance(v, (int, float)) for v in camera.values()):
        errors.append("scene.camera may give azimuth, elevation and turn in degrees")
    for i, item in enumerate(scene["items"]):
        where = f"scene.items[{i}]"
        kind = item.get("type") if isinstance(item, dict) else None
        if kind not in TYPES:
            errors.append(f"{where}: type must be one of {sorted(TYPES)}")
            continue
        own_body = ()
        if "body" in item:
            own_body = swarm
            if not swarm or not isinstance(item["body"], int) or item["body"] < 0:
                errors.append(f"{where}.body must be the number of a body in sim.swarm")
        if kind == "swarm":
            point = item.get("at")
            if not swarm:
                errors.append(f"{where}: a swarm item needs sim.swarm")
            elif not (isinstance(point, list) and len(point) == (3 if solid else 2)):
                errors.append(f"{where}.at must be " + ("[x, y, z]" if solid else "[x, y]"))
            else:
                for axis, text in zip("xyz", point):
                    need(f"{where}.at.{axis}", text, swarm)
            if "bodies" in item and not _interval(item["bodies"]):
                errors.append(f"{where}.bodies must be [first, last + 1]")
        for key in TYPES[kind]:
            point = item.get(key)
            size = 3 if solid and kind != "text" else 2
            if not (isinstance(point, list) and len(point) == size):
                errors.append(f"{where}.{key} must be "
                              + ("[x, y, z], like the rest of this 3D scene" if size == 3
                                 else "[x, y]"))
                continue
            for axis, text in zip("xyz", point):
                need(f"{where}.{key}.{axis}", text, own_body)
        if kind == "curve":
            own = "s" in item
            if own and not _interval(item["s"]):
                errors.append(f"{where}.s must be [lo, hi] numbers")
            if not own and len(axes) != 1:
                errors.append(f'{where}: a curve needs "s": [lo, hi], or fields on a grid of x only')
            for key in ("x", "y", "z") if solid else ("x", "y"):
                need(f"{where}.{key}", item.get(key, 0 if key == "z" else ""), {"s"} if own else {*fields, *axes})
        if kind == "polygon":
            points, size = item.get("points"), 3 if solid else 2
            if not (isinstance(points, list) and 3 <= len(points) <= MAX_CORNERS
                    and all(isinstance(p, list) and len(p) == size for p in points)):
                errors.append(f"{where}.points must be 3 to {MAX_CORNERS} corners, each "
                              + ("[x, y, z]" if solid else "[x, y]"))
            else:
                for k, point in enumerate(points):
                    for axis, text in zip("xyz", point):
                        need(f"{where}.points[{k}].{axis}", text, own_body)
        if kind == "box" and not {"width", "height"} <= set(item):
            errors.append(f"{where}: box needs a width and a height")
        if solid and kind in ("box", "cylinder"):
            solids.check(where, kind, item, lambda at, text: need(at, text, own_body), errors)
        if kind == "cylinder" and not solid:
            errors.append(f"{where}: a cylinder is for 3D scenes; use a box in two dimensions")
        if solid and kind in ("heatmap", "disk", "anchor"):
            errors.append(f"{where}: a 3D scene cannot draw a {kind}")
        if kind == "floor":
            if not solid:
                errors.append(f"{where}: floor is for 3D scenes")
            if not (isinstance(item.get("size"), (int, float)) and item["size"] > 0):
                errors.append(f"{where}: floor needs a size, its half-width")
        if kind == "heatmap":
            if not fields:
                errors.append(f"{where}: a heatmap needs sim.fields")
            need(f"{where}.value", item.get("value", ""), {*fields, *axes})
            if len(axes) == 1 and not _interval(item.get("y")):
                errors.append(f'{where}: over a grid of x only, a heatmap needs "y": [lo, hi]')
            if item.get("map", "diverging") not in MAPS:
                errors.append(f"{where}: map must be one of {sorted(MAPS)}")
            if "range" in item and not _interval(item["range"]):
                errors.append(f"{where}.range must be [lo, hi] numbers")
        if kind == "vectors":
            _check_vectors(errors, where, item, names, solid)
            for axis, text in zip("xy", item.get("vector") or ()):
                need(f"{where}.vector.{axis}", text, {"X", "Y"})
        if kind == "lines":
            _check_lines(errors, where, item, names, solid)
            for axis, text in zip("xy", item.get("vector") or ()):
                need(f"{where}.vector.{axis}", text, {"X", "Y"})
            for key in ("from", "around"):
                for point in _points(item.get(key)) or ():
                    for text in point:
                        need(f"{where}.{key}", text)
        for key in ("radius", "angle", "scale", "width", "height"):
            if key in item:
                need(f"{where}.{key}", item[key], own_body)
        if kind in ("circle", "disk", "ball") and "radius" not in item:
            errors.append(f"{where}: {kind} needs a radius")
        if kind == "text":
            text = item.get("text")
            if not isinstance(text, str):
                errors.append(f"{where}: text needs a text string")
            else:
                for field in _fields(text):
                    if field not in names and field not in own_body:
                        errors.append(f"{where}: {{{field}}} names nothing in the simulation")
        if item.get("color", "blue") not in COLORS:
            errors.append(f"{where}: color must be one of {sorted(COLORS)}")
    view = scene.get("view")
    if view is not None and not (isinstance(view, list) and len(view) == 4
                                 and all(isinstance(v, (int, float)) for v in view)
                                 and view[0] < view[1] and view[2] < view[3]):
        errors.append("scene.view must be [xmin, xmax, ymin, ymax]")
    return errors


def _check_field(errors: list[str], where: str, item: dict, names: set[str],
                 solid: bool) -> bool:
    """Problems of vectors and lines alike; False if the area is missing."""
    if solid:
        errors.append(f"{where}: a 3D scene cannot draw {item['type']}")
    if not (isinstance(item.get("vector"), list) and len(item["vector"]) == 2):
        errors.append(f"{where}.vector must be [vx, vy], expressions of X and Y")
    if names & {"X", "Y"}:
        errors.append(f"{where}: X and Y are the points of the grid, so nothing in the "
                      "simulation may have those names")
    area = _interval(item.get("x")) and _interval(item.get("y"))
    if not area:
        errors.append(f"{where}: {item['type']} need x: [lo, hi] and y: [lo, hi], the area they fill")
    return area


def _check_vectors(errors: list[str], where: str, item: dict, names: set[str],
                   solid: bool) -> None:
    count = item.get("count", VECTOR_COUNT)
    if not _check_field(errors, where, item, names, solid):
        return
    if not isinstance(count, int) or count < 3 \
            or len(_vector_grid(item["x"], item["y"], count)[0]) > MAX_VECTORS:
        errors.append(f"{where}.count is the number of arrows across, from 3 up, with at most "
                      f"{MAX_VECTORS} in all")
    if "full" in item and not (isinstance(item["full"], (int, float)) and item["full"] > 0):
        errors.append(f"{where}.full must be a positive number")


def _points(value: Any) -> list | None:
    """``value`` if it is a list of [x, y] pairs."""
    return value if (isinstance(value, list) and value
                     and all(isinstance(p, list) and len(p) == 2 for p in value)) else None


def _check_lines(errors: list[str], where: str, item: dict, names: set[str],
                 solid: bool) -> None:
    _check_field(errors, where, item, names, solid)
    starts = [key for key in ("from", "around") if key in item]
    if not starts:
        errors.append(f'{where}: lines need "from" (points they pass through) or "around" '
                      "(charges they leave), each a list of [x, y]")
    for key in starts:
        if not _points(item[key]):
            errors.append(f"{where}.{key} must be a list of [x, y] points")
            return
    count = item.get("count", 12)
    if not isinstance(count, int) or count < 1 \
            or len(item.get("from", ())) + count * len(item.get("around", ())) > MAX_LINES:
        errors.append(f"{where}.count is the number of lines around each charge, with at most "
                      f"{MAX_LINES} lines in all")


def _trace(field, starts: np.ndarray, x: list[float], y: list[float]) -> np.ndarray:
    """Lines (moments, lines, points, 2) along ``field`` both ways from ``starts``.

    Each stops, and repeats its last point, where it leaves the area, meets an infinite or
    vanishing field, or turns back on itself (it has reached a charge).
    """
    step = float(np.hypot(x[1] - x[0], y[1] - y[0])) / STEPS_ACROSS
    halves = []
    for sign in (-1.0, 1.0):
        def along(p):
            v = field(p)
            with np.errstate(all="ignore"):
                return sign * v / np.linalg.norm(v, axis=-1, keepdims=True)

        p, before = starts, None
        alive = np.ones(p.shape[:-1], dtype=bool)
        points = [p]
        for _ in range(LINE_STEPS):
            a = along(p)
            b = along(p + step / 2 * a)
            c = along(p + step / 2 * b)
            d = along(p + step * c)
            move = (a + 2 * b + 2 * c + d) / 6
            alive &= np.isfinite(move).all(axis=-1) & (np.linalg.norm(move, axis=-1) > 0.5)
            if before is not None:
                alive &= (move * before).sum(axis=-1) > 0
            alive &= ((p[..., 0] >= x[0]) & (p[..., 0] <= x[1])
                      & (p[..., 1] >= y[0]) & (p[..., 1] <= y[1]))
            before = np.where(alive[..., None], move, 0.0)
            p = p + step * before
            points.append(p)
        halves.append(np.stack(points, axis=-2))
    return np.concatenate([halves[0][..., :0:-1, :], halves[1]], axis=-2)


def _field_lines(item: dict, env: dict[str, Any], n: int) -> tuple[np.ndarray, np.ndarray]:
    """The lines of one item, and the samples at which they were traced."""
    texts = [*item["vector"], *(v for key in ("from", "around") for p in item.get(key, ())
                                for v in p)]
    fn, used = compile_expr(texts, set(env) | {"X", "Y"})
    still = not any(np.ndim(env[u]) for u in used if u not in ("X", "Y"))
    picks = np.array([0]) if still else np.unique(
        np.linspace(0, n - 1, min(n, LINE_MOMENTS)).astype(int))
    known = {u: (np.asarray(env[u])[picks][:, None] if np.ndim(env[u]) else env[u])
             for u in used if u not in ("X", "Y")}

    def values(x, y):
        at = known | {"X": x, "Y": y}
        with np.errstate(all="ignore"):
            return fn(*[at[u] for u in used])

    def field(p):
        v = values(p[..., 0], p[..., 1])[:2]
        return np.stack([np.broadcast_to(np.asarray(part, float), p.shape[:-1]) for part in v],
                        axis=-1)

    zero = np.zeros((len(picks), 1))
    places = [np.broadcast_to(np.asarray(v, float), zero.shape) for v in values(zero, zero)[2:]]
    places = [np.stack(pair, axis=-1) for pair in zip(places[::2], places[1::2])]
    given = len(item.get("from", ()))
    starts = places[:given]
    count = int(item.get("count", 12))
    angles = 2 * np.pi * (np.arange(count) + 0.5) / count
    radius = 0.02 * float(np.hypot(item["x"][1] - item["x"][0], item["y"][1] - item["y"][0]))
    ring = radius * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    starts += [centre + ring for centre in places[given:]]
    return _trace(field, np.concatenate(starts, axis=1), item["x"], item["y"]), picks


def drawn_lines(arrays: dict[str, np.ndarray], i: int, t: np.ndarray, when: float):
    """Field lines at one time, and for each a place and direction for its arrowhead."""
    moments = arrays[f"{i}.moments"]
    # The nearest moment: a line may jump to another charge, so there is no in-between.
    lines = arrays[f"{i}.lines"][int(np.argmin(np.abs(t[moments] - when)))]
    steps = np.diff(lines, axis=1)
    moved = np.abs(steps).sum(axis=-1) > 0
    lines, steps, moved = (v[moved.any(axis=1)] for v in (lines, steps, moved))
    done = np.cumsum(moved, axis=1)
    middle = np.argmax(done >= (done[:, -1:] + 1) // 2, axis=1)
    row = np.arange(len(lines))
    return lines, lines[row, middle], steps[row, middle]


def place_labels(anchors: np.ndarray, sizes: np.ndarray, gap: np.ndarray, others: list[tuple],
                 frame: list[float], inside: Any = None,
                 also: list[list[tuple]] | None = None, shown: Any = None) -> np.ndarray:
    """Where each label's centre goes, from its body, as (labels, moments, 2).

    ``anchors`` are the bodies (labels, moments, 2), ``sizes`` the labels' widths and heights
    and ``gap`` the distance each keeps, one number or one per axis. Labels marked ``inside``
    may also sit on the middle of their body, and ``also`` holds more to keep clear of, for
    each label its own, with a weight. Moments when a label is not ``shown`` (labels, moments) do not
    count. A label takes the corner of its body that covers
    least of ``others`` (centres, size), of the labels before it and of the space outside
    ``frame``, and changes corner only when that saves more than a moment of overlap.
    """
    out = np.zeros_like(anchors, dtype=float)
    others = list(others)
    lo, hi = np.array(frame[::2]), np.array(frame[1::2])
    for k, (body, size) in enumerate(zip(anchors, sizes)):
        corners = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1], [0, 1], [0, -1]], dtype=float)
        if inside is not None and inside[k]:
            corners = np.concatenate([[[0.0, 0.0]], corners])
        offsets = corners * (size / 2 + gap[k] * np.where(corners[:, :1] == 0, 1.4, 1.0))
        places = offsets[:, None, :] + body[None]
        cost = np.zeros(places.shape[:2]) + 0.01 * np.arange(len(corners))[:, None]
        for centre, other, *weight in [*others, *(also[k] if also else ())]:
            shared = np.clip((size + other) / 2 - np.abs(places - centre), 0, np.minimum(size, other))
            cost += shared.prod(axis=-1) / size.prod() * (weight[0] if weight else 1.0)
        outside = np.maximum(lo - (places - size / 2), 0) + np.maximum(places + size / 2 - hi, 0)
        cost += (outside / size).sum(axis=-1)
        if shown is not None:
            cost *= shown[k]
        # Best sequence of corners, each change costing as much as a few covered moments.
        total, came = cost[:, 0], []
        for now in cost.T[1:]:
            best = int(np.argmin(total))
            stay = total <= total[best] + 4.0
            came.append(np.where(stay, np.arange(len(corners)), best))
            total = np.where(stay, total, total[best] + 4.0) + now
        path = [int(np.argmin(total))]
        for back in reversed(came):
            path.append(int(back[path[-1]]))
        out[k] = offsets[path[::-1]]
        others.append((body + out[k], size))
    return out


def _vector_grid(x: list[float], y: list[float], count: int):
    """Centres of the arrows, on square cells, and the width of a cell."""
    cell = (x[1] - x[0]) / count
    rows = max(1, int(round((y[1] - y[0]) / cell)))
    across = x[0] + cell * (np.arange(count) + 0.5)
    up = (y[0] + y[1]) / 2 + cell * (np.arange(rows) - (rows - 1) / 2)
    xs, ys = np.meshgrid(across, up)
    return xs.ravel(), ys.ravel(), cell


def drawn_vectors(item: dict, arrays: dict[str, np.ndarray], i: int, t: np.ndarray, when: float):
    """Tails and components of a grid of arrows at one time, in scene units.

    Length grows with strength and levels off at one cell, so the arrows beside a
    point charge do not hide the rest.
    """
    x, y, cell = _vector_grid(*item["extent"], item["count"])
    v = np.array([sample(arrays[f"{i}.vx"], t, when), sample(arrays[f"{i}.vy"], t, when)])
    strength = np.hypot(*v)
    v = v * 0.95 * cell * np.tanh(strength / item["full"]) / np.maximum(strength, 1e-30)
    return np.array([x, y]) - v / 2, v


def share_scales(groups) -> None:
    """Give the same item in several systems one scale: equal colours and equal arrow
    lengths then mean equal values. ``groups`` holds each system's items."""
    for items in zip(*groups):
        if items[0]["type"] == "heatmap":
            shared = [min(i["range"][0] for i in items), max(i["range"][1] for i in items)]
            for item in items:
                item["range"] = shared
        if items[0]["type"] == "vectors":
            full = max(i["full"] for i in items)
            for item in items:
                item["full"] = full


def trail(item: dict, arrays: dict[str, np.ndarray], i: int, t: np.ndarray, when: float):
    """Where a particle in a flat scene has been lately."""
    mask = (t >= when - item["trail"]) & (t <= when)
    return arrays[f"{i}.at_x"][mask], arrays[f"{i}.at_y"][mask]


def is_3d(scene: dict) -> bool:
    """A scene is 3D when any item has a z."""
    return any(isinstance(item, dict) and (
        item.get("type") == "floor" or "z" in item
        or any(isinstance(item.get(k), list) and len(item[k]) == 3
               for k in (*TYPES.get(item.get("type"), ()), "at"))
        or item.get("type") == "polygon" and isinstance(item.get("points"), list)
        and any(isinstance(p, list) and len(p) == 3 for p in item["points"])) for item in scene["items"])


class _Camera:
    """Orthographic view: 3D points to the plane of the picture."""

    def __init__(self, look: dict, progress: Any = 0.0):
        """``progress`` through the run, 0 to 1, is how far a turning camera has got."""
        look = CAMERA | look
        a, e = np.radians(look["azimuth"] + look["turn"] * progress), np.radians(look["elevation"])
        # As solids.directions, but for many moments at once.
        self.right = (-np.sin(a), np.cos(a), 0.0)
        self.up = (-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e))

    def __call__(self, x, y, z):
        axes = (self.right, self.up)
        if max(np.ndim(x), np.ndim(y), np.ndim(z)) == 2:  # (times, points)
            axes = [[d[:, None] if np.ndim(d) else d for d in axis] for axis in axes]
        return tuple(d[0] * x + d[1] * y + d[2] * z for d in axes)


def _floor_path(size: float, lines: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """One unbroken line that draws a square grid."""
    ticks = np.linspace(-size, size, lines + 1)
    ends = np.array([[-size, size] if k % 2 == 0 else [size, -size]
                     for k in range(lines + 1)]).ravel()
    across = np.repeat(ticks, 2)
    # Rows end at y = size, x = +-size; carry on down the columns from that corner.
    corner = np.sign(ends[-1])
    return (np.concatenate([ends, np.repeat(corner * -ticks, 2)[0:]]),
            np.concatenate([across, -ends]))


def _interval(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(isinstance(v, (int, float)) for v in value) and value[0] < value[1])


def _fields(template: str) -> list[str]:
    import string

    return [f.split(".")[0].split("[")[0] for _, f, _, _ in string.Formatter().parse(template)
            if f]


def evaluate(scene: dict, env: dict[str, Any], n: int,
             space: Space | Crowd | None = None) -> tuple[dict, dict[str, np.ndarray]]:
    """The scene as JSON-able metadata plus arrays, one value per time sample.

    Array keys are ``"<item index>.<field>"``, e.g. ``"0.at_x"``, ``"2.to_y"``.
    Curves are (n, points) and heatmaps (n, ny, nx); ``space`` holds the solved fields.
    A 3D scene is projected here, so everything downstream draws in two dimensions.
    """
    look = scene.get("camera") or {}
    turning = bool(look.get("turn"))
    camera = (_Camera(look, env["t"] / env["t"][-1] if turning else 0.0) if is_3d(scene)
              else None)
    arrays: dict[str, np.ndarray] = {}

    shared = env

    def arr(text: Any) -> np.ndarray:
        fn, used = compile_expr(text, own)
        return np.broadcast_to(np.asarray(fn(*[own[a] for a in used]), dtype=float),
                               (n,)).copy()

    def along(text: Any, interval: list[float]) -> np.ndarray:
        """One value per time and per point of a curve's own parameter ``s``."""
        columns = {k: (np.asarray(v)[:, None] if np.ndim(v) else v) for k, v in env.items()}
        columns["s"] = np.linspace(*map(float, interval), CURVE_POINTS)[None, :]
        fn, used = compile_expr(text, columns)
        return np.broadcast_to(np.asarray(fn(*[columns[a] for a in used]), dtype=float),
                               (n, CURVE_POINTS)).astype(np.float32)

    items = []
    for i, item in enumerate(scene["items"]):
        kind = item["type"]
        own = shared
        if "body" in item:
            if item["body"] >= space.swarm.count:
                raise SpecError(f"scene.items[{i}].body: there are {space.swarm.count} bodies")
            own = shared | space.body(item["body"])
        meta = {"type": kind, "color": COLORS[item.get("color", "blue")],
                "label": item.get("label"), "size": SIZES.get(item.get("size", "m"), 9),
                "trail": float(item.get("trail", 0.0)), "dashed": bool(item.get("dashed"))}
        if kind == "rod" and "color" not in item:
            meta["color"] = ROD
        world = []  # a 3D item's own places, before they are seen from anywhere
        for key in TYPES[kind]:
            point = [arr(text) for text in item[key]]
            if camera and kind != "text":
                world.append(np.stack(point, axis=1))
                if turning and meta["trail"] > 0:
                    meta["camera"] = look
                point = camera(*point)
            arrays[f"{i}.{key}_x"], arrays[f"{i}.{key}_y"] = point
        if kind == "arrow":
            scale = arr(item.get("scale", 1))
            arrays[f"{i}.vector_x"] *= scale
            arrays[f"{i}.vector_y"] *= scale
            if camera:
                world[1] = world[0] + world[1] * scale[:, None]
        if kind in ("circle", "disk", "ball"):
            arrays[f"{i}.radius"] = arr(item["radius"])
        if kind == "disk":
            arrays[f"{i}.angle"] = arr(item.get("angle", 0))
        if camera and kind in ("polygon", "box", "cylinder"):
            def number(key, default):
                value = item.get(key, default) if isinstance(key, str) else \
                    item.get(key[0], {key[1]: default})[key[1]]
                return arr(value)

            places = world or [np.stack([arr(v) for v in p], axis=1) for p in item["points"]]
            vectors, meta["shape"] = solids.build(kind, item, places, number)
            corners = np.array(meta["shape"]["mix"]) @ vectors
            arrays[f"{i}.world"] = vectors.astype(np.float32)
            arrays[f"{i}.x"], arrays[f"{i}.y"] = camera(*np.moveaxis(corners, 2, 0))
            meta["type"] = "polygon"
        elif world:
            arrays[f"{i}.world"] = np.stack(world, axis=1).astype(np.float32)
        if kind == "polygon" and not camera:
            arrays[f"{i}.x"], arrays[f"{i}.y"] = (
                np.stack([arr(p[k]) for p in item["points"]], axis=1) for k in range(2))
        if kind == "ball" and not camera:  # drawn as a round polygon
            x, y, r = (arrays.pop(f"{i}.{key}")[:, None] for key in ("center_x", "center_y", "radius"))
            turn = 2 * np.pi * np.arange(48) / 48
            arrays[f"{i}.x"], arrays[f"{i}.y"] = x + r * np.cos(turn), y + r * np.sin(turn)
            meta["type"] = "polygon"
        if kind == "box" and not camera:  # drawn as the polygon of its corners
            x, y = arrays.pop(f"{i}.at_x"), arrays.pop(f"{i}.at_y")
            w, h, a = arr(item["width"]) / 2, arr(item["height"]) / 2, arr(item.get("angle", 0))
            arrays[f"{i}.x"], arrays[f"{i}.y"] = (
                np.stack([start + sx * w * along_w + sy * h * along_h
                          for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], axis=1)
                for start, along_w, along_h in ((x, np.cos(a), -np.sin(a)), (y, np.sin(a), np.cos(a))))
            meta["type"] = "polygon"
        if kind == "curve":
            line = [along(item.get(key, 0), item["s"]) if "s" in item
                    else on_grid(item.get(key, 0), env, space, n).astype(np.float32)
                    for key in (("x", "y", "z") if camera else ("x", "y"))]
            if camera:
                arrays[f"{i}.world"] = np.stack(line, axis=-1)
            arrays[f"{i}.x"], arrays[f"{i}.y"] = camera(*line) if camera else line
        if kind == "swarm":
            point = [on_grid(text, env, space, n)[:, slice(*item.get("bodies", (None, None)))]
                     .astype(np.float32) for text in item["at"]]
            if camera:
                arrays[f"{i}.world"] = np.stack(point, axis=-1)
            arrays[f"{i}.x"], arrays[f"{i}.y"] = camera(*point) if camera else point
        if kind == "floor":  # drawn as a thin grey curve
            x, y = _floor_path(float(item["size"]))
            z = arr(item.get("z", 0))[:, None]
            arrays[f"{i}.x"], arrays[f"{i}.y"] = (np.broadcast_to(v, (n, len(x))).astype(np.float32)
                                                  for v in camera(x[None, :], y[None, :], z))
            arrays[f"{i}.world"] = np.stack([np.broadcast_to(v, (n, len(x))) for v in (x, y, z)],
                                            axis=-1).astype(np.float32)
            meta |= {"type": "curve", "color": COLORS["grey"], "thin": True, "floor": True}
        if kind == "heatmap":
            v = on_grid(item["value"], env, space, n).astype(np.float32)
            v = v if v.ndim == 3 else v[:, None, :]
            arrays[f"{i}.value"] = v
            kindof = item.get("map", "diverging")
            top = float(np.percentile(np.abs(v), 99.8)) or 1.0
            x, y = space.grid.axes["x"], space.grid.axes.get("y")
            meta |= {"map": kindof,
                     "range": [float(a) for a in item.get("range") or (
                         [-top, top] if kindof == "diverging"
                         else [float(v.min()), max(float(v.max()), float(v.min()) + 1e-9)])],
                     "extent": [float(x[0]), float(x[-1])] + [
                         float(a) for a in (item["y"] if y is None else (y[0], y[-1]))]}
        if kind == "vectors":
            count = int(item.get("count", VECTOR_COUNT))
            x, y, _ = _vector_grid(item["x"], item["y"], count)
            columns = {k: (np.asarray(v)[:, None] if np.ndim(v) else v)
                       for k, v in env.items()} | {"X": x[None, :], "Y": y[None, :]}
            fn, used = compile_expr(list(item["vector"]), columns)
            with np.errstate(all="ignore"):
                parts = fn(*[columns[a] for a in used])
            # On top of a charge the field is infinite: no arrow there.
            v = np.array([np.broadcast_to(p, (n, len(x))) for p in parts], dtype=float)
            v = np.where(np.isfinite(v).all(axis=0), v, 0.0)
            arrays[f"{i}.vx"], arrays[f"{i}.vy"] = v.astype(np.float32)
            strength = np.hypot(*v)
            meta |= {"extent": [list(map(float, item["x"])), list(map(float, item["y"]))],
                     "count": count, "full": float(item.get("full") or np.percentile(
                         strength, 75) or strength.max() or 1.0)}
        if kind == "lines":
            lines, arrays[f"{i}.moments"] = _field_lines(item, env, n)
            arrays[f"{i}.lines"] = lines.astype(np.float32)
            meta["extent"] = [list(map(float, item["x"])), list(map(float, item["y"]))]
        if kind == "text":
            values = {k: np.broadcast_to(np.asarray(v, dtype=float), (n,)) for k, v in own.items()}
            fields = _fields(item["text"])
            arrays[f"{i}.text"] = np.array(
                [item["text"].format(**{f: values[f][j] for f in fields}) for j in range(n)])
        items.append(meta)
    if scene.get("view") and not camera:
        view = _fit_waves(scene["view"], scene, arrays)
    else:
        view = bounds(items, arrays)
    if camera:
        for i, item in enumerate(items):
            if "shape" in item:
                corners = np.array(item["shape"]["mix"]) @ arrays[f"{i}.world"]
                item["shape"]["cells"] = solids.cells(corners, item["shape"]["faces"],
                                                      max(view[1] - view[0], view[3] - view[2]))
    if camera:
        for i, item in enumerate(items):
            if item.get("label") and item["type"] in ("particle", "ball", "arrow"):
                arrays[f"{i}.hidden"] = solids.hidden(CAMERA | look, items, arrays, i, env["t"],
                                                      max(view[1] - view[0], view[3] - view[2]))
    if camera:  # text sits at a fraction of the picture, since its plane is not x, y
        for i, item in enumerate(items):
            if item["type"] == "text":
                for key, lo, hi in (("at_x", *view[:2]), ("at_y", *view[2:])):
                    arrays[f"{i}.{key}"] = lo + arrays[f"{i}.{key}"] * (hi - lo)
    still = all((v == v[:1]).all() for v in arrays.values())
    seen = {"camera": {k: float(v) for k, v in (CAMERA | look).items()}} if camera else {}
    return {"items": items, "view": [float(v) for v in view], "still": still} | seen, arrays


def _fit_waves(view: list[float], scene: dict, arrays: dict[str, np.ndarray]) -> list[float]:
    """A given view made tall enough for every solved wave: its peaks are not known when
    the scene is written, and they change with the parameters."""
    x0, x1, y0, y1 = map(float, view)
    for i, item in enumerate(scene["items"]):
        if item["type"] == "curve" and "s" not in item:
            x, y = arrays[f"{i}.x"], arrays[f"{i}.y"]
            shown = y[(x >= x0) & (x <= x1)]
            if shown.size:
                pad = 0.05 * (float(shown.max()) - float(shown.min()))
                y0, y1 = min(y0, float(shown.min()) - pad), max(y1, float(shown.max()) + pad)
    return [x0, x1, y0, y1]


def bounds(items: list[dict], arrays: dict[str, np.ndarray]) -> list[float]:
    """A view that holds everything the scene draws, at every moment."""
    xs, ys = [], []
    for i, item in enumerate(items):
        if item["type"] in ("curve", "swarm", "polygon"):
            xs.append(arrays[f"{i}.x"])
            ys.append(arrays[f"{i}.y"])
        if item["type"] == "heatmap":
            xs.append(np.array(item["extent"][:2]))
            ys.append(np.array(item["extent"][2:]))
        if item["type"] in ("vectors", "lines"):
            xs.append(np.array(item["extent"][0]))
            ys.append(np.array(item["extent"][1]))
        if "camera" in item:  # an old trail swings round with the picture
            path = arrays[f"{i}.world"][:, 0]
            for progress in np.linspace(0, 1, 13):
                x, y = _Camera(item["camera"], progress)(*path[:1 + int(progress * len(path))].T)
                xs.append(x)
                ys.append(y)
        for key in TYPES[item["type"]]:
            if key == "vector":  # relative to "from", handled there
                continue
            x, y = arrays[f"{i}.{key}_x"], arrays[f"{i}.{key}_y"]
            if item["type"] == "arrow" and key == "from":
                xs += [x + arrays[f"{i}.vector_x"]]
                ys += [y + arrays[f"{i}.vector_y"]]
            if item["type"] in ("circle", "disk", "ball"):
                r = np.abs(arrays[f"{i}.radius"])
                xs += [x - r, x + r]
                ys += [y - r, y + r]
            if item["type"] != "text":
                xs.append(x)
                ys.append(y)
    if not xs:
        return [-1.0, 1.0, -1.0, 1.0]
    x0, x1 = float(min(map(np.min, xs))), float(max(map(np.max, xs)))
    y0, y1 = float(min(map(np.min, ys))), float(max(map(np.max, ys)))
    span = max(x1 - x0, y1 - y0, 1e-9)
    pad = 0.12 * span
    return [x0 - pad, x1 + pad, y0 - pad, y1 + pad]


def frame_times(t: np.ndarray, t_max: float | None, speed: float, fps: float) -> np.ndarray:
    end = min(float(t[-1]), float(t_max) if t_max else float(t[-1]))
    return np.linspace(0.0, end, max(2, int(round(end / max(speed, 1e-9) * fps))))


def spring_points(a: np.ndarray, b: np.ndarray, coils: int = 8, width: float = 0.1):
    """A zigzag from ``a`` to ``b`` with a fixed half-width, like a real coil spring."""
    d = b - a
    length = float(np.hypot(*d)) or 1e-9
    u = d / length
    nrm = np.array([-u[1], u[0]])
    s = np.linspace(0, 1, 2 * coils + 3)
    offs = np.zeros_like(s)
    offs[2:-2:2], offs[3:-2:2] = 1, -1
    amp = min(width, 0.4 * length)
    pts = a[None, :] + s[:, None] * d[None, :] + (offs * amp)[:, None] * nrm[None, :]
    return pts[:, 0], pts[:, 1]


def at(arrays: dict[str, np.ndarray], key: str, t: np.ndarray, when: float) -> float:
    return float(np.interp(when, t, arrays[key]))


def sample(values: np.ndarray, t: np.ndarray, when: float) -> np.ndarray:
    """A curve or heatmap at one time, interpolated between the two nearest samples."""
    k = int(np.clip(np.searchsorted(t, when) - 1, 0, len(t) - 2))
    w = float(np.clip((when - t[k]) / (t[k + 1] - t[k]), 0.0, 1.0))
    return values[k] * (1 - w) + values[k + 1] * w


def label_moments(t: np.ndarray) -> np.ndarray:
    return np.linspace(t[0], t[-1], LABEL_MOMENTS)


def label_anchor(item: dict, arrays: dict[str, np.ndarray], i: int
                 ) -> tuple[np.ndarray, np.ndarray] | None:
    """What an item's label belongs to: a point over time (n, 2), and how far the item
    reaches from it. None for items that take no label."""
    def pair(key):
        return np.stack([arrays[f"{i}.{key}_x"], arrays[f"{i}.{key}_y"]], axis=-1)

    kind, reach = item["type"], np.zeros(2)
    if kind == "particle":
        return pair("at"), reach
    if kind == "arrow":
        return pair("from") + pair("vector"), reach
    if kind in ("rod", "spring"):
        return (pair("from") + pair("to")) / 2, reach
    if kind in ("circle", "disk", "ball"):
        return pair("center"), reach + np.abs(arrays[f"{i}.radius"]).max()
    if kind == "polygon":
        corners = np.stack([arrays[f"{i}.x"], arrays[f"{i}.y"]], axis=-1)
        return corners.mean(axis=1), np.ptp(corners, axis=1).max(axis=0) / 2
    return None


def label_shown(item: dict, arrays: dict[str, np.ndarray], i: int, view: list[float]) -> np.ndarray:
    """Whether the label is there, over time: an arrow that has shrunk to nothing has none,
    nor has a thing that is behind something solid."""
    seen = ~arrays.get(f"{i}.hidden", np.zeros(1, dtype=bool))
    if item["type"] != "arrow":
        return seen
    span = max(view[1] - view[0], view[3] - view[2])
    return seen & (np.hypot(arrays[f"{i}.vector_x"], arrays[f"{i}.vector_y"]) > 0.01 * span)


def label_offsets(look: dict, arrays: dict[str, np.ndarray], t: np.ndarray, *, to_page, scale: float,
                  measure, dot, gap, frame: list[float], letters_from_middle: bool = True
                  ) -> dict[int, np.ndarray]:
    """For each labelled item, its label's offset at each of :func:`label_moments`.

    Everything is in the units of the page: ``to_page`` takes places there, ``scale`` is the
    page's length of one scene unit, ``measure(text)`` a text's width and height, and
    ``dot(item)`` and ``gap(item)`` a particle's diameter and a label's distance from it.
    """
    moments = label_moments(t)

    def path(places):
        return to_page(np.stack([np.interp(moments, t, line) for line in places.T], axis=-1))

    named, others, bodies = {}, [], {}
    for i, item in enumerate(look["items"]):
        kind = item["type"]
        if "shape" in item or kind == "ball":  # a label on another solid would seem to name it
            middle, reach = label_anchor(item, arrays, i)
            size = np.full((len(t), 2), 2 * reach)
            if kind != "ball":
                size = np.stack([np.ptp(arrays[f"{i}.{axis}"], axis=1) for axis in "xy"], axis=-1)
            size = np.stack([np.interp(moments, t, line) for line in size.T], axis=-1)
            # Covering a thing that has a name of its own is the worst.
            bodies[i] = path(middle), 0.8 * scale * size, 20.0 if item.get("label") else 1.0
        if kind == "text":
            size = np.asarray(measure(str(arrays[f"{i}.text"][0])))
            # Live text starts at its place, and sits on it or is centred on it.
            shift = size / 2 * [1, 0 if letters_from_middle else 1]
            others.append((path(np.stack([arrays[f"{i}.at_x"], arrays[f"{i}.at_y"]], axis=-1))
                           + shift, size))
        if kind == "particle":
            others.append((path(label_anchor(item, arrays, i)[0]), np.full(2, dot(item))))
        if kind == "arrow":  # small squares along the shaft
            tip = label_anchor(item, arrays, i)[0]
            tail = np.stack([arrays[f"{i}.from_x"], arrays[f"{i}.from_y"]], axis=-1)
            others += [(path(tail + s * (tip - tail)), np.full(2, 1.5 * gap(item)))
                       for s in np.linspace(0.05, 0.95, 10)]
        anchor = label_anchor(item, arrays, i) if item.get("label") else None
        if anchor:
            size, reach = np.asarray(measure(item["label"])), scale * anchor[1]
            fits = kind in ("polygon", "circle", "ball") and bool((size < 0.9 * reach).all())
            named[i] = path(anchor[0]), size, gap(item) + reach, fits
    if not named:
        return {}
    return dict(zip(named, place_labels(*(np.array(v) for v in list(zip(*named.values()))[:3]),
                                        others, frame, [fits for *_, fits in named.values()],
                                        [[] if named[i][-1] else [b for k, b in bodies.items() if k != i]
                                         for i in named],
                                        [np.interp(moments, t, np.broadcast_to(label_shown(
                                            look["items"][i], arrays, i, look["view"]), t.shape)) > 0
                                         for i in named])))


def solid_fill(color: str, background: str) -> str:
    """The colour that fills a shape outlined in ``color``. It is opaque: a block hides
    what is behind it."""
    mixed = [round(FILL * int(color[k:k + 2], 16) + (1 - FILL) * int(background[k:k + 2], 16))
             for k in (1, 3, 5)]
    return "#" + "".join(f"{v:02X}" for v in mixed)


def _panel(ax, meta: dict, arrays: dict[str, np.ndarray], t: np.ndarray, view: list[float]):
    """Set up one system on ``ax``; returns the function that draws it at a time."""
    from matplotlib.collections import PathCollection
    from matplotlib.colors import to_rgba
    from matplotlib.patheffects import withStroke
    from matplotlib.path import Path as MplPath

    x0, x1, y0, y1 = view
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    clock = ax.text(0.99, 0.99, "", transform=ax.transAxes, va="top", ha="right",
                    fontsize=11, color="#555555")
    outline = [withStroke(linewidth=3, foreground="white")]  # readable over a heatmap
    artists = []
    for i, item in enumerate(meta["items"]):
        c, kind = item["color"], item["type"]
        if "camera" in meta and kind != "text":
            continue  # in space, everything is drawn together, far to near
        if kind == "particle":
            path, = ax.plot([], [], color=c, alpha=0.35, lw=1.5)
            dot, = ax.plot([], [], "o", color=c, ms=item["size"], zorder=5)
            artists.append((i, item, (path, dot)))
        elif kind in ("rod", "spring"):
            line, = ax.plot([], [], color=c, lw=2.2 if kind == "rod" else 1.6,
                            ls="--" if item["dashed"] else "-")
            artists.append((i, item, (line,)))
        elif kind == "arrow":
            artists.append((i, item, [None]))
        elif kind == "polygon":
            shape, = ax.fill([0], [0], fc=solid_fill(c, "#FFFFFF"), ec=c, lw=1.8, zorder=2,
                             joinstyle="round")
            artists.append((i, item, (shape,)))
        elif kind in ("circle", "disk"):
            ring, = ax.plot([], [], color=c, lw=1.5, ls="--" if item["dashed"] else "-")
            spokes, = ax.plot([], [], color=c, lw=1.0, alpha=0.6)
            artists.append((i, item, (ring, spokes)))
        elif kind == "anchor":
            bar, = ax.plot([], [], color="#444444", lw=4)
            artists.append((i, item, (bar,)))
        elif kind == "curve":
            line, = ax.plot([], [], color=c, lw=0.6 if item.get("thin") else 2.2, ls="--" if item["dashed"] else "-")
            artists.append((i, item, (line,)))
        elif kind == "swarm":
            dots, = ax.plot([], [], "o", color=c, ms=0.55 * item["size"], alpha=0.75, mew=0)
            artists.append((i, item, (dots,)))
        elif kind == "heatmap":
            image = ax.imshow(arrays[f"{i}.value"][0], origin="lower", extent=item["extent"],
                              cmap=MAPS[item["map"]], vmin=item["range"][0],
                              vmax=item["range"][1], interpolation="bilinear", aspect="equal",
                              zorder=0)
            artists.append((i, item, (image,)))
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
        elif kind == "vectors":
            tails, v = drawn_vectors(item, arrays, i, t, 0.0)
            arrows = ax.quiver(*tails, *v, color=c, angles="xy", scale_units="xy", scale=1,
                               alpha=0.7, width=0.0028, headwidth=4.5, minlength=0.5, zorder=1)
            artists.append((i, item, (arrows,)))
        elif kind == "lines":
            path, = ax.plot([], [], color=c, lw=1.1, alpha=0.8, zorder=1)
            count = arrays[f"{i}.lines"].shape[1]
            heads = ax.quiver(*np.zeros((4, count)), color=c, angles="uv", units="dots",
                              scale_units="dots", scale=0.1, width=1.2, headwidth=7,
                              headlength=8, headaxislength=7, zorder=1)
            artists.append((i, item, (path, heads)))
        elif kind == "text":
            txt = ax.text(0, 0, "", fontsize=11, color=c, zorder=6, path_effects=outline)
            artists.append((i, item, (txt,)))
    span = max(x1 - x0, y1 - y0)
    ax.apply_aspect()
    per_dot = np.abs(np.diff(ax.transData.inverted().transform([[0, 0], [1, 1]]), axis=0))[0]
    per_point = per_dot.max() * ax.figure.dpi / 72

    def measure(text, fontsize=10):
        ghost = ax.text(0, 0, text, fontsize=fontsize)
        box = ghost.get_window_extent()
        ghost.remove()
        return np.array([box.width, box.height]) * per_dot

    moments = label_moments(t)
    labels = [(ax.text(0, 0, meta["items"][i]["label"], fontsize=10, color=meta["items"][i]["color"],
                       zorder=6, ha="center", va="center", path_effects=outline),
               label_anchor(meta["items"][i], arrays, i)[0],
               np.broadcast_to(label_shown(meta["items"][i], arrays, i, view), t.shape), offsets)
              for i, offsets in label_offsets(
                  meta, arrays, t, to_page=lambda p: p, scale=1.0, measure=measure,
                  dot=lambda item: item["size"] * per_point,
                  gap=lambda item: 0.6 * item["size"] * per_point, frame=view,
                  letters_from_middle=False).items()]
    theta = np.linspace(0, 2 * np.pi, 120)

    def P(i, key, when):
        return np.array([at(arrays, f"{i}.{key}_x", t, when), at(arrays, f"{i}.{key}_y", t, when)])

    space = PathCollection([], capstyle="round", joinstyle="round", zorder=2)
    if "camera" in meta:
        ax.add_collection(space, autolim=False)

    def draw_space(when):
        painted = solids.paint(meta, arrays, t, when, dot=lambda item: item["size"] * per_point / 2,
                               head=0.045 * span, span=span)
        clear = (0, 0, 0, 0)
        space.set_paths([MplPath.make_compound_path(*[MplPath(p) for p in paths])
                         for _, paths in painted])
        space.set_facecolor([to_rgba(c, a) if how == "fill" else clear for (how, c, _, a), _ in painted])
        space.set_edgecolor([to_rgba(c, a) for (_, c, _, a), _ in painted])
        space.set_linewidth([width for (_, _, width, _), _ in painted])

    def draw(when):
        if "camera" in meta:
            draw_space(when)
        clock.set_text("" if meta.get("still") else f"t = {when:.2f}")
        for text, anchor, shown, offsets in labels:
            text.set_visible(bool(shown[np.searchsorted(t, when).clip(0, len(t) - 1)]))
            text.set_position([np.interp(when, t, a) + np.interp(when, moments, o)
                               for a, o in zip(anchor.T, offsets.T)])
        for i, item, parts in artists:
            kind = item["type"]
            if kind == "particle":
                path, dot = parts
                p = P(i, "at", when)
                dot.set_data([p[0]], [p[1]])
                if item["trail"] > 0:
                    path.set_data(*trail(item, arrays, i, t, when))
            elif kind == "rod":
                a, b = P(i, "from", when), P(i, "to", when)
                parts[0].set_data([a[0], b[0]], [a[1], b[1]])
            elif kind == "spring":
                xs, ys = spring_points(P(i, "from", when), P(i, "to", when),
                                       width=0.025 * span)
                parts[0].set_data(xs, ys)
            elif kind == "arrow":
                if parts[0] is not None:
                    parts[0].remove()
                a, v = P(i, "from", when), P(i, "vector", when)
                parts[0] = ax.annotate("", xy=a + v, xytext=a,
                                       arrowprops=dict(arrowstyle="-|>", color=item["color"],
                                                       lw=2))
            elif kind in ("circle", "disk"):
                ring, spokes = parts
                c = P(i, "center", when)
                r = at(arrays, f"{i}.radius", t, when)
                ring.set_data(c[0] + r * np.cos(theta), c[1] + r * np.sin(theta))
                if kind == "disk":
                    ang = at(arrays, f"{i}.angle", t, when)
                    xs, ys = [], []
                    for k in range(6):
                        a = ang + k * np.pi / 3
                        xs += [c[0], c[0] + r * np.cos(a), np.nan]
                        ys += [c[1], c[1] + r * np.sin(a), np.nan]
                    spokes.set_data(xs, ys)
            elif kind == "anchor":
                p = P(i, "at", when)
                parts[0].set_data([p[0] - 0.06 * span, p[0] + 0.06 * span], [p[1], p[1]])
            elif kind == "polygon":
                parts[0].set_xy(np.stack([sample(arrays[f"{i}.{axis}"], t, when)
                                          for axis in "xy"], axis=-1))
            elif kind in ("curve", "swarm"):
                parts[0].set_data(sample(arrays[f"{i}.x"], t, when),
                                  sample(arrays[f"{i}.y"], t, when))
            elif kind == "heatmap":
                parts[0].set_data(sample(arrays[f"{i}.value"], t, when))
            elif kind == "vectors":
                tails, v = drawn_vectors(item, arrays, i, t, when)
                parts[0].set_offsets(tails.T)
                parts[0].set_UVC(*v)
            elif kind == "lines":
                lines, places, ways = drawn_lines(arrays, i, t, when)
                gaps = np.full((len(lines), 1, 2), np.nan)
                parts[0].set_data(*np.concatenate([lines, gaps], axis=1).reshape(-1, 2).T)
                # A quiver keeps its number of arrows: those of missing lines get no length.
                places, ways = (np.concatenate([v, np.zeros((parts[1].N - len(v), 2))])
                                for v in (places, ways))
                parts[1].set_offsets(places)
                parts[1].set_UVC(*(ways / np.maximum(np.hypot(*ways.T), 1e-30)[:, None]).T)
            elif kind == "text":
                p = P(i, "at", when)
                k = int(np.clip(np.searchsorted(t, when), 0, len(t) - 1))
                parts[0].set_position(p)
                parts[0].set_text(str(arrays[f"{i}.text"][k]))

    return draw


def animate(meta: dict, arrays: dict[str, np.ndarray], t: np.ndarray, out: Path, *,
            t_max: float | None = None, speed: float = 1.0, fps: int = 15, dpi: int = 72,
            title: str | None = None, verified: bool | None = True,
            stamp: dict | None = None) -> Path:
    """The system moving, as a GIF (``.gif``) or MP4 (anything else)."""
    return animate_side_by_side([(None, meta, arrays, t)], out, t_max=t_max, speed=speed, fps=fps,
                                dpi=dpi, title=title, verified=verified, stamp=stamp)


def _figure(systems: list[tuple], title: str | None, verified: bool | None):
    """A figure with each ``(name, meta, arrays, t)`` drawn to one scale, and the functions
    that draw them at a time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    views = np.array([meta["view"] for _, meta, _, _ in systems])
    view = [views[:, 0].min(), views[:, 1].max(), views[:, 2].min(), views[:, 3].max()]
    metas = [dict(meta, items=[dict(item) for item in meta["items"]]) for _, meta, _, _ in systems]
    share_scales(m["items"] for m in metas)
    for item in (item for meta in metas for item in meta["items"]):
        item["color"] = ON_LIGHT.get(item["color"], item["color"])
    aspect = (view[1] - view[0]) / (view[3] - view[2])
    count = len(systems)
    rows, cols = (count, 1) if aspect > 1.8 else (1, count)  # flat scenes stack
    # Wide, flat scenes get a short frame; several share about the width of two.
    most = 6.0 if count == 1 else 6.0 / rows ** 0.5
    height = min(most, max(2.4 if count == 1 else 1.6, 9.0 / aspect + 0.5))
    width = min(12.0, max(5.0 if count == 1 else 3.2, height * aspect))
    shrink = min(1.0, 14.0 / (width * cols))
    fig = plt.figure(figsize=(width * cols * shrink, height * rows * shrink))
    draws = []
    for k, ((name, _, arrays, t), meta) in enumerate(zip(systems, metas)):
        row, col = divmod(k, cols)
        ax = fig.add_axes([(col + 0.02) / cols, 0.02 + 0.9 * (rows - 1 - row) / rows,
                           0.96 / cols, 0.9 / rows * (0.92 if name else 1.0)])
        if name:
            ax.set_title(name, fontsize=11)
        draws.append(_panel(ax, meta, arrays, t, view))
    if title:
        fig.suptitle(title, fontsize=13)
    if verified is False:
        fig.text(0.5, 0.5, "UNVERIFIED", ha="center", va="center", fontsize=60, color="red",
                 alpha=0.2, rotation=25)
    return fig, draws


def picture(meta: dict, arrays: dict[str, np.ndarray], t: np.ndarray, out: Path, *,
            when: float = 0.0, title: str | None = None, notes=(), dpi: int = 130,
            stamp: dict | None = None) -> Path:
    """The system at one moment, as a still image."""
    import matplotlib.pyplot as plt

    fig, draws = _figure([(None, meta, arrays, t)], title, True)
    draws[0](min(when, float(t[-1])))
    if notes:
        fig.text(0.02, 0.02, "\n".join(notes), fontsize=10, va="bottom")
    out = Path(out)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    out.with_suffix(".json").write_text(json.dumps((stamp or {}) | {"kind": "scene", "t": when},
                                                   indent=1, default=float))
    return out


def animate_side_by_side(systems: list[tuple], out: Path, *, t_max: float | None = None,
                         speed: float = 1.0, fps: int = 15, dpi: int = 72,
                         title: str | None = None, verified: bool | None = True,
                         stamp: dict | None = None) -> Path:
    """Several ``(name, meta, arrays, t)`` moving on one clock, drawn to one scale."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    times = min((frame_times(t, t_max, speed, fps) for *_, t in systems), key=lambda v: v[-1])
    fig, draws = _figure(systems, title, verified)

    def frame(j):
        for draw in draws:
            draw(times[j])
        return []

    anim = FuncAnimation(fig, frame, frames=len(times), blit=False)
    writer = PillowWriter(fps=fps) if out.suffix == ".gif" else FFMpegWriter(fps=fps,
                                                                              bitrate=2400)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    out.with_suffix(".json").write_text(json.dumps(
        (stamp or {}) | {"kind": "scene animation", "t_max": float(times[-1]), "speed": speed,
                         "fps": fps}, indent=1, default=float))
    return out
