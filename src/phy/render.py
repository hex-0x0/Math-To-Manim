"""Matplotlib renderers: static plots, animations, and the quick no-check tier.

Every output gets a sidecar ``<name>.json`` with its provenance (model, params,
code hash, check results). A result whose checks failed is refused unless
``force=True``, and then it is watermarked UNVERIFIED.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

from phy.checks import report  # noqa: E402
from phy.models.base import REGISTRY, Result  # noqa: E402

# Distinct, colour-blind-safe series colours (Okabe-Ito).
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]
STYLE = {
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 11, "legend.frameon": False,
}


class Unverified(RuntimeError):
    pass


def _gate(result: Result, force: bool) -> None:
    if not result.checks:
        raise Unverified(f"{result.model}: no checks were run")
    if not result.verified and not force:
        raise Unverified(f"{result.model}: checks failed, refusing to render "
                         f"(pass force=True / --force to draw it marked UNVERIFIED)\n"
                         f"{report(result.checks)}")


def _watermark(fig, result: Result) -> None:
    if not result.verified:
        fig.text(0.5, 0.5, "UNVERIFIED", ha="center", va="center", fontsize=60,
                 color="red", alpha=0.2, rotation=25)


def _write_stamp(out: Path, stamp: dict) -> None:
    out.with_suffix(".json").write_text(json.dumps(stamp, indent=1, default=float))


def _style_series(keys: Sequence[str]):
    """Envelope-like series draw dashed and grey; the rest get palette colours."""
    colors = iter(COLORS)
    for k in keys:
        if "envelope" in k:
            yield k, dict(color="#888888", ls="--", lw=1.2)
        elif "small" in k or "approx" in k:
            yield k, dict(color=next(colors), ls=(0, (5, 3)), lw=1.6)
        else:
            yield k, dict(color=next(colors), lw=1.8)


def _plot_series(ax, result: Result, keys: Sequence[str], upto: int | None = None,
                 mirror_envelopes: bool = True):
    lines = {}
    t = result.t[:upto]
    for k, style in _style_series(keys):
        s = result.series[k]
        lines[k], = ax.plot(t, s.values[:upto], label=s.label, **style)
        if mirror_envelopes and "envelope" in k and s.unit == "rad":
            ax.plot(t, -s.values[:upto], **style)
    units = {result.series[k].unit for k in keys}
    ax.set_xlabel("time (s)")
    ax.set_ylabel(", ".join(sorted(u for u in units if u)) or "value")
    return lines


def _upto(result: Result, t_max: float | None) -> int | None:
    """Index just past ``t_max`` (None: the whole run)."""
    if t_max is None:
        return None
    return max(2, int(np.searchsorted(result.t, t_max, side="right")))


def plot(result: Result, keys: Sequence[str], out: Path, *, title: str | None = None,
         notes: Sequence[str] = (), t_max: float | None = None, log: bool = False,
         force: bool = False) -> Path:
    """One static figure of ``keys`` against time. ``notes`` may use ``{quantity}``.

    ``log`` draws a log y axis of the magnitudes, for things that grow or decay
    exponentially (then a straight line whose slope is the rate).
    """
    _gate(result, force)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        if log:
            upto = _upto(result, t_max)
            signed = False
            for k, style in _style_series(keys):
                v = result.series[k].values[:upto]
                signed |= bool(np.min(v) < 0)
                ax.plot(result.t[:upto], np.abs(v), label=result.series[k].label, **style)
            ax.set_yscale("log")
            ax.set_xlabel("time (s)")
            unit = ", ".join(sorted({result.series[k].unit for k in keys} - {""})) or "value"
            ax.set_ylabel(f"|{unit}| (log scale)" if signed else f"{unit} (log scale)")
        else:
            _plot_series(ax, result, keys, upto=_upto(result, t_max))
        ax.set_title(title or REGISTRY[result.model].title)
        ax.legend(loc="upper right")
        if notes:
            ax.text(0.98, 0.04, "\n".join(result.fmt(n) for n in notes),
                    transform=ax.transAxes, fontsize=10, va="bottom", ha="right",
                    bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
        _watermark(fig, result)
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
    _write_stamp(out, result.stamp() | {"kind": "plot", "series": list(keys)})
    return out


def animate(result: Result, keys: Sequence[str], out: Path, *, speed: float = 1.0,
            fps: int = 30, title: str | None = None, rig_key: str | None = None,
            t_max: float | None = None, dpi: float | None = None,
            force: bool = False) -> Path:
    """Curves drawn in time, with the model's rig (e.g. the pendulum) beside them.

    ``out`` ending in .gif writes a GIF, anything else an MP4 through ffmpeg.
    """
    _gate(result, force)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = REGISTRY[result.model]
    rig = getattr(model, "rig", None)
    rig_key = rig_key or keys[0]
    end = _upto(result, t_max)
    t = result.t[:end]
    n_frames = max(2, int(t[-1] / speed * fps))
    idx = np.linspace(0, len(t) - 1, n_frames).astype(int)

    with plt.rc_context(STYLE):
        if rig is not None:
            fig, (ax_rig, ax) = plt.subplots(1, 2, figsize=(11, 4.5),
                                             gridspec_kw={"width_ratios": [1, 2.4]})
            x, y = rig(result, rig_key)
            reach = 1.15 * max(np.max(np.hypot(x, y)), 1e-9)
            ax_rig.set_xlim(-reach, reach)
            ax_rig.set_ylim(-reach, 0.25 * reach)
            ax_rig.set_aspect("equal")
            ax_rig.axis("off")
            ax_rig.plot([-0.25 * reach, 0.25 * reach], [0, 0], color="#444444", lw=3)
            rod, = ax_rig.plot([], [], color="#444444", lw=2)
            bob, = ax_rig.plot([], [], "o", color=COLORS[0], ms=16)
            trail, = ax_rig.plot([], [], color=COLORS[0], alpha=0.3, lw=1)
        else:
            fig, ax = plt.subplots(figsize=(9, 4.5))
        lines = _plot_series(ax, result, keys, upto=1)
        ax.set_xlim(t[0], t[-1])
        lo = min(np.min(result.series[k].values[:end]) for k in keys)
        hi = max(np.max(result.series[k].values[:end]) for k in keys)
        pad = 0.08 * (hi - lo or 1.0)
        ax.set_ylim(lo - pad, hi + pad)
        ax.legend(loc="upper right")
        dots = {k: ax.plot([], [], "o", color=lines[k].get_color(), ms=5)[0] for k in keys}
        clock = ax.text(0.02, 0.92, "", transform=ax.transAxes)
        fig.suptitle(title or model.title)
        _watermark(fig, result)
        fig.tight_layout()

        def frame(j):
            i = idx[j] + 1
            for k in keys:
                v = result.series[k].values
                lines[k].set_data(t[:i], v[:i])
                dots[k].set_data([t[i - 1]], [v[i - 1]])
            clock.set_text(f"t = {t[i - 1]:5.2f} s")
            if rig is not None:
                rod.set_data([0, x[i - 1]], [0, y[i - 1]])
                bob.set_data([x[i - 1]], [y[i - 1]])
                start = max(0, i - int(0.6 * fps * speed * len(t) / t[-1] / fps))
                trail.set_data(x[start:i], y[start:i])
            return []

        anim = FuncAnimation(fig, frame, frames=n_frames, blit=False)
        writer = PillowWriter(fps=fps) if out.suffix == ".gif" else FFMpegWriter(fps=fps, bitrate=2400)
        anim.save(out, writer=writer, dpi=dpi)
        plt.close(fig)
    _write_stamp(out, result.stamp() | {"kind": "animation", "series": list(keys),
                                        "speed": speed, "fps": fps, "t_max": t_max})
    return out


# --------------------------------------------------------------------- #
# Quick tier: plot an expression, no physics checks                     #
# --------------------------------------------------------------------- #

def parse_expression(text: str):
    """A SymPy expression from Python syntax (``exp(-t)*cos(3*t)``) or LaTeX (``\\frac{..}``)."""
    import sympy as sp

    if "\\" in text:
        from sympy.parsing.latex import parse_latex

        try:
            return parse_latex(text)
        except ImportError:
            raise SystemExit("LaTeX input needs the 'latex' extra: "
                             "pip install -e '.[latex]' "
                             "(or write the expression in Python syntax)") from None
    return sp.sympify(text.replace("^", "**"))


def quick(expression: str, out: Path, *, var: str = "x", lo: float = 0.0, hi: float = 10.0,
          params: dict[str, float] | None = None, sweep: tuple[str, float, float] | None = None,
          frames: int = 60, fps: int = 20, title: str | None = None,
          x_label: str | None = None, y_label: str | None = None) -> Path:
    """Plot ``expression`` against ``var``; with ``sweep`` animate one parameter (GIF/MP4)."""
    import sympy as sp

    expr = parse_expression(expression)
    params = dict(params or {})
    free = sorted(str(s) for s in expr.free_symbols if str(s) != var)
    missing = [s for s in free if s not in params and (not sweep or s != sweep[0])]
    if missing:
        raise ValueError(f"give values for {missing} (e.g. -p {missing[0]}=1)")
    names = [var] + free
    fn = sp.lambdify([sp.Symbol(n) for n in names], expr, "numpy")
    x = np.linspace(lo, hi, 800)

    def ys(values: dict[str, float]):
        y = fn(x, *[values[n] for n in free])
        return np.broadcast_to(np.asarray(y, dtype=float), x.shape)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    formula = sp.latex(expr)
    # Typeset the formula under the title only while it is short enough to read.
    shown = f"${formula}$" if len(formula) <= 70 else None
    if title:
        label = f"{title}\n{shown}" if shown else title
    else:
        label = shown or (expression if len(expression) <= 80 else "")
    stamp = {"kind": "quick", "expression": expression, "sympy": str(expr), "var": var,
             "range": [lo, hi], "params": params, "verified": None,
             "note": "quick tier: plotted as written, no physics checks"}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.set_xlabel(x_label or var)
        if y_label:
            ax.set_ylabel(y_label)
        fig.text(0.995, 0.005, "unchecked: plotted as written", ha="right", va="bottom",
                 fontsize=8, color="#999999")
        if sweep is None:
            ax.plot(x, ys(params), color=COLORS[0], lw=1.8)
            ax.set_title(label)
            fig.tight_layout()
            fig.savefig(out)
        else:
            name, a, b = sweep
            values = np.linspace(a, b, frames)
            all_y = [ys(params | {name: v}) for v in values]
            ax.set_ylim(min(map(np.min, all_y)), max(map(np.max, all_y)))
            line, = ax.plot(x, all_y[0], color=COLORS[0], lw=1.8)
            ax.set_title(label)
            txt = ax.text(0.02, 0.92, "", transform=ax.transAxes)
            fig.tight_layout()

            def frame(j):
                line.set_ydata(all_y[j])
                txt.set_text(f"{name} = {values[j]:.3g}")
                return [line, txt]

            anim = FuncAnimation(fig, frame, frames=frames)
            anim.save(out, writer=PillowWriter(fps=fps) if out.suffix == ".gif"
                      else FFMpegWriter(fps=fps))
            stamp["sweep"] = {"param": name, "from": a, "to": b}
        plt.close(fig)
    _write_stamp(out, stamp)
    return out
