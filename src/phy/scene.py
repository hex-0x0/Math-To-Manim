"""What the physical system looks like while it moves.

A scene is a list of drawing items (particles, rods, springs, arrows, circles,
turning disks, anchors and live text) whose positions are expressions of the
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

from phy.sim import SpecError, parse

TYPES = {
    "particle": ("at",),
    "rod": ("from", "to"),
    "spring": ("from", "to"),
    "arrow": ("from", "vector"),
    "circle": ("center",),
    "disk": ("center",),
    "anchor": ("at",),
    "text": ("at",),
}
#: Okabe-Ito, colour-blind safe; light variants for dark backgrounds are in the Manim beat.
COLORS = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
          "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#888888",
          "white": "#DDDDDD"}
SIZES = {"s": 5, "m": 9, "l": 14}


def check_scene(scene: Any, names: set[str]) -> list[str]:
    """Problems with a scene, given the names its expressions may use (t is added)."""
    if not isinstance(scene, dict) or not isinstance(scene.get("items"), list) \
            or not scene["items"]:
        return ["scene.items must be a non-empty list"]
    names = set(names) | {"t"}
    errors = []

    def need(where: str, text: Any) -> None:
        try:
            parse(text, names)
        except SpecError as exc:
            errors.append(f"{where}: {exc}")

    for i, item in enumerate(scene["items"]):
        where = f"scene.items[{i}]"
        kind = item.get("type") if isinstance(item, dict) else None
        if kind not in TYPES:
            errors.append(f"{where}: type must be one of {sorted(TYPES)}")
            continue
        for key in TYPES[kind]:
            point = item.get(key)
            if not (isinstance(point, list) and len(point) == 2):
                errors.append(f"{where}.{key} must be [x, y]")
                continue
            for axis, text in zip("xy", point):
                need(f"{where}.{key}.{axis}", text)
        for key in ("radius", "angle", "scale"):
            if key in item:
                need(f"{where}.{key}", item[key])
        if kind in ("circle", "disk") and "radius" not in item:
            errors.append(f"{where}: {kind} needs a radius")
        if kind == "text":
            text = item.get("text")
            if not isinstance(text, str):
                errors.append(f"{where}: text needs a text string")
            else:
                for field in _fields(text):
                    if field not in names:
                        errors.append(f"{where}: {{{field}}} names nothing in the simulation")
        if item.get("color", "blue") not in COLORS:
            errors.append(f"{where}: color must be one of {sorted(COLORS)}")
    view = scene.get("view")
    if view is not None and not (isinstance(view, list) and len(view) == 4
                                 and all(isinstance(v, (int, float)) for v in view)
                                 and view[0] < view[1] and view[2] < view[3]):
        errors.append("scene.view must be [xmin, xmax, ymin, ymax]")
    return errors


def _fields(template: str) -> list[str]:
    import string

    return [f.split(".")[0].split("[")[0] for _, f, _, _ in string.Formatter().parse(template)
            if f]


def evaluate(scene: dict, env: dict[str, Any], n: int) -> tuple[dict, dict[str, np.ndarray]]:
    """The scene as JSON-able metadata plus arrays, one value per time sample.

    Array keys are ``"<item index>.<field>"``, e.g. ``"0.x"``, ``"2.to_y"``.
    """
    names = set(env)
    arrays: dict[str, np.ndarray] = {}

    def arr(text: Any) -> np.ndarray:
        expr = parse(text, names)
        args = sorted(names)
        import sympy as sp

        fn = sp.lambdify([sp.Symbol(a) for a in args], expr, "numpy")
        return np.broadcast_to(np.asarray(fn(*[env[a] for a in args]), dtype=float),
                               (n,)).copy()

    items = []
    for i, item in enumerate(scene["items"]):
        kind = item["type"]
        meta = {"type": kind, "color": COLORS[item.get("color", "blue")],
                "label": item.get("label"), "size": SIZES.get(item.get("size", "m"), 9),
                "trail": float(item.get("trail", 0.0)), "dashed": bool(item.get("dashed"))}
        for key in TYPES[kind]:
            arrays[f"{i}.{key}_x"], arrays[f"{i}.{key}_y"] = (arr(item[key][0]),
                                                              arr(item[key][1]))
        if kind == "arrow":
            scale = arr(item.get("scale", 1))
            arrays[f"{i}.vector_x"] *= scale
            arrays[f"{i}.vector_y"] *= scale
        if kind in ("circle", "disk"):
            arrays[f"{i}.radius"] = arr(item["radius"])
        if kind == "disk":
            arrays[f"{i}.angle"] = arr(item.get("angle", 0))
        if kind == "text":
            values = {k: np.broadcast_to(np.asarray(v, dtype=float), (n,)) for k, v in env.items()}
            fields = _fields(item["text"])
            arrays[f"{i}.text"] = np.array(
                [item["text"].format(**{f: values[f][j] for f in fields}) for j in range(n)])
        items.append(meta)
    view = scene.get("view") or _auto_view(items, arrays)
    return {"items": items, "view": [float(v) for v in view]}, arrays


def _auto_view(items: list[dict], arrays: dict[str, np.ndarray]) -> list[float]:
    xs, ys = [], []
    for i, item in enumerate(items):
        for key in TYPES[item["type"]]:
            if key == "vector":  # relative to "from", handled there
                continue
            x, y = arrays[f"{i}.{key}_x"], arrays[f"{i}.{key}_y"]
            if item["type"] == "arrow" and key == "from":
                xs += [x + arrays[f"{i}.vector_x"]]
                ys += [y + arrays[f"{i}.vector_y"]]
            if item["type"] in ("circle", "disk"):
                r = np.abs(arrays[f"{i}.radius"])
                xs += [x - r, x + r]
                ys += [y - r, y + r]
            if item["type"] != "text":
                xs.append(x)
                ys.append(y)
    if not xs:
        return [-1.0, 1.0, -1.0, 1.0]
    x0, x1 = float(np.min(xs)), float(np.max(xs))
    y0, y1 = float(np.min(ys)), float(np.max(ys))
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


def animate(meta: dict, arrays: dict[str, np.ndarray], t: np.ndarray, out: Path, *,
            t_max: float | None = None, speed: float = 1.0, fps: int = 15, dpi: int = 72,
            title: str | None = None, verified: bool | None = True,
            stamp: dict | None = None) -> Path:
    """The system moving, as a GIF (``.gif``) or MP4 (anything else)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    times = frame_times(t, t_max, speed, fps)
    x0, x1, y0, y1 = meta["view"]
    aspect = (x1 - x0) / (y1 - y0)
    height = 6.0
    fig = plt.figure(figsize=(min(12.0, max(5.0, height * aspect)), height))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.9])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=13)
    if verified is False:
        fig.text(0.5, 0.5, "UNVERIFIED", ha="center", va="center", fontsize=60, color="red",
                 alpha=0.2, rotation=25)
    clock = ax.text(0.99, 0.99, "", transform=ax.transAxes, va="top", ha="right",
                    fontsize=11, color="#555555")
    artists = []
    for i, item in enumerate(meta["items"]):
        c, kind = item["color"], item["type"]
        if kind == "particle":
            trail, = ax.plot([], [], color=c, alpha=0.35, lw=1.5)
            dot, = ax.plot([], [], "o", color=c, ms=item["size"], zorder=5)
            label = ax.text(0, 0, item["label"] or "", fontsize=10, color=c, zorder=6)
            artists.append((i, item, (trail, dot, label)))
        elif kind in ("rod", "spring"):
            line, = ax.plot([], [], color="#444444" if kind == "rod" else c,
                            lw=2.5 if kind == "rod" else 1.6)
            artists.append((i, item, (line,)))
        elif kind == "arrow":
            artists.append((i, item, [None]))
        elif kind in ("circle", "disk"):
            ring, = ax.plot([], [], color=c, lw=1.5, ls="--" if item["dashed"] else "-")
            spokes, = ax.plot([], [], color=c, lw=1.0, alpha=0.6)
            artists.append((i, item, (ring, spokes)))
        elif kind == "anchor":
            bar, = ax.plot([], [], color="#444444", lw=4)
            artists.append((i, item, (bar,)))
        elif kind == "text":
            txt = ax.text(0, 0, "", fontsize=11, color=c)
            artists.append((i, item, (txt,)))
    span = max(x1 - x0, y1 - y0)
    theta = np.linspace(0, 2 * np.pi, 120)

    def P(i, key, when):
        return np.array([at(arrays, f"{i}.{key}_x", t, when), at(arrays, f"{i}.{key}_y", t, when)])

    def frame(j):
        when = times[j]
        clock.set_text(f"t = {when:.2f}")
        for i, item, parts in artists:
            kind = item["type"]
            if kind == "particle":
                trail, dot, label = parts
                p = P(i, "at", when)
                dot.set_data([p[0]], [p[1]])
                side = 1 if i % 2 == 0 else -1  # alternate, so coincident labels don't overlap
                label.set_position((p[0] + 0.02 * span, p[1] + side * 0.03 * span))
                label.set_va("bottom" if side > 0 else "top")
                if item["trail"] > 0:
                    mask = (t >= when - item["trail"]) & (t <= when)
                    trail.set_data(arrays[f"{i}.at_x"][mask], arrays[f"{i}.at_y"][mask])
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
            elif kind == "text":
                p = P(i, "at", when)
                k = int(np.clip(np.searchsorted(t, when), 0, len(t) - 1))
                parts[0].set_position(p)
                parts[0].set_text(str(arrays[f"{i}.text"][k]))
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
