"""Three-dimensional scenes: solid objects, and what hides what.

:func:`build` gives an item its shape in space, as points that move plus a fixed
description. :func:`paint` cuts every item into small pieces, sorts them by how near they
are to the viewer and returns them in drawing order, as flat outlines in the plane of the
picture. The GIF and the Manim beats draw that list; the interactive page does the same
work in JavaScript from the same shapes (``explore.html``, "three dimensions").
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Sides of a cylinder, corners of a ball's outline, and pieces a straight line is cut into.
SIDES, ROUND, LINE_PIECES = 24, 40, 14
#: Steps of a curve per piece, and the most cells along one side of a face.
CURVE_PIECE, MAX_CELLS = 8, 10
#: Where the light comes from, along right, up and towards the viewer.
LIGHT = np.array([-0.45, 0.65, 0.62])
#: Lighter discs that make a ball look round: size, shift towards the light, whiteness.
SHINE = ((0.78, 0.16, 0.12), (0.52, 0.30, 0.26), (0.24, 0.44, 0.5))
#: Line widths, in points of the GIF.
WIDTHS = {"rod": 2.5, "spring": 1.6, "arrow": 2.2, "curve": 2.0, "thin": 0.6, "trail": 1.4,
          "ring": 1.5, "edge": 1.0}


def directions(look: dict, progress: float) -> np.ndarray:
    """Right, up and towards the viewer, as rows. ``look`` is in degrees and complete."""
    a = np.radians(look["azimuth"] + look["turn"] * progress)
    e = np.radians(look["elevation"])
    return np.array([[-np.sin(a), np.cos(a), 0.0],
                     [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)],
                     [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]])


def _frame(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Three unit vectors (n, 3, 3) with the last along ``axis`` (n, 3): the frame of x, y
    and z turned by ``angle`` about z, then tipped the short way until z is the axis."""
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-30)
    zero = np.zeros(len(axis))
    across = np.stack([np.cos(angle), np.sin(angle), zero], axis=1)
    side = np.stack([-np.sin(angle), np.cos(angle), zero], axis=1)
    down = axis[:, 2] < -1 + 1e-9
    share = 1 / np.where(down, 1.0, 1 + axis[:, 2])

    def tip(v):
        along = v[:, 0] * axis[:, 0] + v[:, 1] * axis[:, 1]
        moved = v - np.stack([axis[:, 0] * along * share, axis[:, 1] * along * share, along], axis=1)
        return np.where(down[:, None], v * [1, -1, 1], moved)

    return np.stack([tip(across), tip(side), axis], axis=1)


def build(kind: str, item: dict, points: list[np.ndarray], number) -> tuple[np.ndarray, dict]:
    """The moving vectors (n, vectors, 3) of a solid, and how they make up its faces.

    A corner is a sum of these vectors, with the weights in the row for it in ``mix``: a few
    vectors move a body with many corners.

    ``points`` are the item's places (n, 3) and ``number(key, default)`` a size over time.
    Each face has four corners (the last may repeat), listed anticlockwise from outside;
    ``rims`` says which of its sides are edges of the object, and ``tones`` how bright it is.
    """
    if kind == "polygon":
        last = len(points) - 1
        faces = [[0, k, k + 1, k + 1] for k in range(1, last)]
        rims = [[k == 1, True, False, k == last - 1] for k in range(1, last)]
        return np.stack(points, axis=1), {"mix": np.eye(len(points)).tolist(), "faces": faces,
                                          "rims": rims, "closed": False}
    if kind == "box":
        frame = _frame(np.stack([number(("axis", k), v) for k, v in enumerate((0, 0, 1))], axis=1),
                       number("angle", 0))
        half = np.stack([number(key, 1) for key in ("width", "depth", "height")], axis=1) / 2
        signs = np.array([[x, y, z] for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        vectors = np.concatenate([points[0][:, None], half[:, :, None] * frame], axis=1)
        mix = np.hstack([np.ones((8, 1)), signs])
        faces = [[3, 2, 1, 0], [4, 5, 6, 7]] + [[k, (k + 1) % 4, (k + 1) % 4 + 4, k + 4]
                                               for k in range(4)]
        return vectors, {"mix": mix.tolist(), "faces": faces, "rims": [[True] * 4] * 6, "closed": True}
    start, end = points  # a cylinder or a cone
    frame = _frame(end - start, number("angle", 0))
    turn = 2 * np.pi * np.arange(SIDES) / SIDES
    ring, none = np.round(np.stack([np.cos(turn), np.sin(turn)], axis=1), 6), np.zeros((SIDES, 2))
    first, last = np.tile([1, 0], (SIDES, 1)), np.tile([0, 1], (SIDES, 1))
    low = number("radius", 1)
    high = number("end_radius", None) if "end_radius" in item else low
    vectors = np.concatenate([start[:, None], end[:, None], low[:, None, None] * frame[:, :2],
                              high[:, None, None] * frame[:, :2]], axis=1)
    mix = np.vstack([np.hstack([first, ring, none]), np.hstack([last, none, ring]), np.eye(2, 6)])
    after = [(k + 1) % SIDES for k in range(SIDES)]
    faces = ([[k, after[k], after[k] + SIDES, k + SIDES] for k in range(SIDES)]
             + [[2 * SIDES, after[k], k, k] for k in range(SIDES)]
             + [[2 * SIDES + 1, k + SIDES, after[k] + SIDES, after[k] + SIDES] for k in range(SIDES)])
    rims = [[True, False, True, False]] * SIDES + [[False, True, False, False]] * 2 * SIDES
    shape = {"mix": mix.tolist(), "faces": faces, "rims": rims, "closed": True}
    if "angle" in item:  # sectors in two tones show that it turns
        shape["tones"] = [1.0 if (k % SIDES) // 3 % 2 else 0.72 for k in range(3 * SIDES)]
    return vectors, shape


def cells(corners: np.ndarray, faces: list[list[int]], span: float) -> list[list[int]]:
    """Into how many cells each face is cut, both ways: small ones sort reliably."""
    quads = corners[np.linspace(0, len(corners) - 1, 5).astype(int)][:, np.array(faces)]
    sides = np.linalg.norm(np.roll(quads, -1, axis=2) - quads, axis=-1).max(axis=0)  # (faces, 4)
    longest = np.stack([sides[:, [0, 2]].max(axis=1), sides[:, [1, 3]].max(axis=1)], axis=1)
    return np.clip(np.ceil(longest / (span / 12)), 1, MAX_CELLS).astype(int).tolist()


def hidden(camera: dict, items: list[dict], arrays: dict[str, np.ndarray], i: int,
           t: np.ndarray, span: float) -> np.ndarray:
    """Whether a particle, a ball's middle or an arrow's tip is behind something solid, over
    time, so that its label does not seem to name what hides it."""
    count = len(t)
    picks = np.unique(np.linspace(0, count - 1, 151).astype(int))
    views = np.stack([directions(camera, p) for p in t[picks] / t[-1]])

    def look(points):  # (moments, points, 3), from space to right, up and nearness
        return np.einsum("mpk,mrk->mpr", points, views)

    point = look(arrays[f"{i}.world"][picks, -1:].astype(float))[:, 0]
    behind, slack = np.zeros(len(picks), dtype=bool), 0.008 * span
    for k, item in enumerate(items):
        if k == i:
            continue
        if "shape" in item:
            corners = look(np.array(item["shape"]["mix"]) @ arrays[f"{k}.world"][picks])
            for triangle in ([0, 1, 2], [0, 2, 3]):
                a, b, c = np.moveaxis(corners[:, np.array(item["shape"]["faces"])[:, triangle]], 2, 0)
                u, v, w = b - a, c - a, point[:, None] - a
                area = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
                flat = np.abs(area) < 1e-12 * span ** 2
                area = np.where(flat, 1.0, area)
                p = (w[..., 0] * v[..., 1] - w[..., 1] * v[..., 0]) / area
                q = (u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]) / area
                near = a[..., 2] + p * u[..., 2] + q * v[..., 2]
                behind |= (~flat & (p >= 0) & (q >= 0) & (p + q <= 1)
                           & (near > point[:, None, 2] + slack)).any(axis=1)
        elif item["type"] == "ball":
            centre, r = look(arrays[f"{k}.world"][picks])[:, 0], arrays[f"{k}.radius"][picks]
            behind |= ((np.hypot(*(centre - point)[:, :2].T) < r)
                       & (centre[:, 2] > point[:, 2] + slack))
    return behind[np.searchsorted(picks, np.arange(count)).clip(0, len(picks) - 1)]


def _mix(color: str, tone: float, white: float = 0.0) -> str:
    parts = [int(color[k:k + 2], 16) * tone for k in (1, 3, 5)]
    return "#" + "".join(f"{int(round(v + (255 - v) * white)):02X}" for v in parts)


def _pieces(item: dict, corners: np.ndarray, view: np.ndarray, color: str) -> list[tuple]:
    """The visible cells of a solid: (nearness, [(style, path), ...]) each."""
    shape = item["shape"]
    quads = corners[np.array(shape["faces"])]
    normal = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    facing = normal @ view[2]
    if not shape["closed"]:  # a plate has two sides
        normal, facing = normal * np.where(facing < 0, -1, 1)[:, None], np.abs(facing)
    light = np.maximum(normal @ (LIGHT @ view), 0)
    tones = np.array(shape.get("tones") or [1.0] * len(quads))
    # Few steps of brightness, so that neighbours can be drawn as one shape.
    tone = np.round((0.5 + 0.5 * light) * tones * 24) / 24
    flat = quads @ view.T
    out = []
    for f in np.nonzero(facing > 1e-6)[0]:
        across, along = shape["cells"][f]
        u, v = np.linspace(0, 1, across + 1)[None, :, None], np.linspace(0, 1, along + 1)[:, None, None]
        a, b, c, d = flat[f]
        grid = (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * d + u * c)
        fill = ("fill", _mix(color, tone[f]), 0.7, 1.0)
        edge = ("line", _mix(color, 0.4 * tones[f]), WIDTHS["edge"], 1.0)
        rims = shape["rims"][f]
        for j in range(along):
            for i in range(across):
                cell = grid[[j, j, j + 1, j + 1], [i, i + 1, i + 1, i]]
                parts = [(fill, cell[:, :2])]
                sides = (rims[0] and j == 0, rims[1] and i == across - 1,
                         rims[2] and j == along - 1, rims[3] and i == 0)
                parts += [(edge, cell[[k, (k + 1) % 4], :2]) for k in range(4) if sides[k]]
                out.append((cell[:, 2].mean(), parts))
    return out


def _line(points: np.ndarray, style: tuple, step: int, lift: float) -> list[tuple]:
    """A line (points, 3) seen from the viewer, cut so that parts of it can be hidden."""
    return [(points[k:k + step + 1, 2].mean() + lift, [(style, points[k:k + step + 1, :2])])
            for k in range(0, len(points) - 1, step)]


def paint(look: dict, arrays: dict[str, np.ndarray], t: np.ndarray, when: float, *, dot, head: float,
          span: float) -> list[tuple[tuple, list[np.ndarray]]]:
    """Everything in a 3D scene at one time, as ``(style, paths)`` from far to near.

    A style is ``(fill or line, colour, width, opacity)`` and a path (points, 2). ``dot(item)``
    is a particle's radius and ``head`` the length of an arrow's tip, in scene units, and
    ``span`` the size of the view.
    """
    from phy.scene import sample, spring_points

    view = directions(look["camera"], when / t[-1])
    lift = 0.004 * span  # a line on a surface lies on top of it
    turn = 2 * np.pi * np.arange(ROUND) / ROUND
    circle = np.stack([np.cos(turn), np.sin(turn)], axis=1)
    found = []  # (nearness, order, item, parts)

    def add(i, pieces):
        found.extend((near, len(found) + k, i, parts) for k, (near, parts) in enumerate(pieces))

    for i, item in enumerate(look["items"]):
        kind = item["type"]
        if f"{i}.world" not in arrays:
            continue
        color = item["color"]
        world = sample(arrays[f"{i}.world"], t, when).astype(float)
        seen = world @ view.T
        if "shape" in item:
            add(i, _pieces(item, np.array(item["shape"]["mix"]) @ world, view, color))
        elif kind in ("particle", "swarm"):
            if kind == "particle" and item["trail"] > 0:
                times = np.linspace(max(0.0, when - item["trail"]), when, 97)
                past = np.stack([np.interp(times, t, line) for line in
                                 arrays[f"{i}.world"][:, 0].T], axis=1) @ view.T
                add(i, _line(past, ("line", color, WIDTHS["trail"], 0.5), CURVE_PIECE, lift))
            size = dot(item)
            add(i, [(p[2] + lift, [(("fill", color, 0.0, 1.0), p[:2] + size * circle)])
                    for p in seen])
        elif kind == "ball":
            r = float(np.interp(when, t, arrays[f"{i}.radius"]))
            (x, y, near), aim = seen[0], LIGHT[:2] / np.hypot(*LIGHT[:2])
            parts = [(("fill", _mix(color, 0.8), 0.0, 1.0), [x, y] + r * circle)]
            parts += [(("fill", _mix(color, 0.8 + 0.2 * k / len(SHINE), white), 0.0, 1.0),
                       [x, y] + shift * r * aim + size * r * circle)
                      for k, (size, shift, white) in enumerate(SHINE, 1)]
            add(i, [(near, parts)])
        elif kind == "circle":
            r = float(np.interp(when, t, arrays[f"{i}.radius"]))
            ring = np.concatenate([circle, circle[:1]]) * r
            path = np.concatenate([seen[0, :2] + ring, np.full((len(ring), 1), seen[0, 2])], axis=1)
            add(i, _line(path, ("line", color, WIDTHS["ring"], 1.0), CURVE_PIECE, lift))
        elif kind in ("rod", "arrow", "spring"):
            a, b = seen
            shares = np.linspace(0, 1, LINE_PIECES + 1)[:, None]
            style = ("line", color, WIDTHS[kind], 1.0)
            if kind == "spring":
                x, y = spring_points(a[:2], b[:2], width=0.025 * span)
                path = np.stack([x, y, np.linspace(a[2], b[2], len(x))], axis=1)
                add(i, _line(path, style, 1, lift))
                continue
            if kind == "arrow":
                way = (b - a)[:2]
                length = float(np.hypot(*way))
                tip = min(head, 0.4 * length)
                if length < 1e-3 * span:
                    continue
                way = way / length
                side = np.array([-way[1], way[0]]) * 0.42 * tip
                neck = a + (b - a) * (1 - tip / length)
                add(i, [(b[2] + lift, [(("fill", color, 0.0, 1.0), np.array(
                    [b[:2], neck[:2] + side, neck[:2] - side]))])])
                b = a + (b - a) * (1 - 0.8 * tip / length)
            pieces = _line(a + shares * (b - a), style, 1, lift)
            add(i, pieces[::2] if item.get("dashed") else pieces)
        else:  # a curve, or the floor, which everything stands on
            thin = item.get("thin")
            pieces = _line(seen, ("line", color, WIDTHS["thin" if thin else "curve"], 1.0),
                           1 if thin else CURVE_PIECE, lift)
            if item.get("floor"):
                pieces = [(-np.inf, parts) for _, parts in pieces]
            add(i, pieces[::2] if item.get("dashed") else pieces)

    found.sort(key=lambda piece: piece[:2])
    out: list[tuple[tuple, list[np.ndarray]]] = []
    # Pieces of one item that follow each other do not overlap: draw them together.
    k = 0
    while k < len(found):
        item, groups = found[k][2], {}
        while k < len(found) and found[k][2] == item:
            for style, path in found[k][3]:
                groups.setdefault(style, []).append(path)
            k += 1
        out += sorted(groups.items(), key=lambda group: group[0][0] == "line")
    return out


def check(where: str, kind: str, item: dict, need, errors: list[str]) -> None:
    """Problems with a solid that only exists in three dimensions."""
    wanted: Any = {"box": ("width", "depth", "height"), "cylinder": ("radius",)}[kind]
    missing = [key for key in wanted if key not in item]
    if missing:
        errors.append(f"{where}: a 3D {kind} needs {', '.join(missing)}")
    for key in ("depth", "end_radius"):
        if key in item:
            need(f"{where}.{key}", item[key])
    if "axis" in item:
        if kind != "box" or not (isinstance(item["axis"], list) and len(item["axis"]) == 3):
            errors.append(f"{where}.axis is for a box: [x, y, z], the way its height points")
        else:
            for text in item["axis"]:
                need(f"{where}.axis", text)
