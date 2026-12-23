"""Matplotlib renderers: static plots and the quick no-check tier.

Animations of the system itself live in :mod:`phy.scene`.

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


def y_label(result: Result, keys: Sequence[str]) -> str:
    """The series name for one series (with its unit), else the shared unit."""
    units = sorted({result.series[k].unit for k in keys} - {""})
    if len(keys) == 1:
        label = result.series[keys[0]].label.replace("$", "")
        return f"{label} ({units[0]})" if units else label
    return ", ".join(units) or "value"


def time_label(result: Result) -> str:
    """phy models run in seconds; a simulation says its unit, or none for scaled units."""
    unit = result.spec.describe()["time_unit"] if hasattr(result, "spec") else "s"
    return f"time ({unit})" if unit else "time"


def _plot_series(ax, result: Result, keys: Sequence[str], upto: int | None = None,
                 mirror_envelopes: bool = True):
    lines = {}
    t = result.t[:upto]
    for k, style in _style_series(keys):
        s = result.series[k]
        lines[k], = ax.plot(t, s.values[:upto], label=s.label, **style)
        if mirror_envelopes and "envelope" in k and s.unit == "rad":
            ax.plot(t, -s.values[:upto], **style)
    ax.set_xlabel(time_label(result))
    ax.set_ylabel(y_label(result, keys))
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
            ax.set_xlabel(time_label(result))
            unit = y_label(result, keys)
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


CHARTS = ("sweep", "histogram", "against", "field")


def chart_data(result: Result, figure: dict, solve=None) -> dict:
    """The curves of a figure whose x axis is not time, ready for any renderer.

    * ``sweep``: a quantity (and its theory) for many values of one parameter;
      ``solve(value)`` gives the quantities there, or None if its checks fail.
    * ``histogram``: how an expression is spread over a swarm, with its theory.
    * ``against``: series drawn against another series, e.g. a phase portrait.
    * ``field``: a 1D field at several times.
    """
    lines, notes = [], []

    def line(x, y, label="", style="line"):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        step = max(1, len(x) // 1500)
        lines.append({"x": x[::step].tolist(), "y": y[::step].tolist(), "label": label,
                      "style": style})

    def named(label, unit):
        return f"{label} ({unit})" if unit else label

    if "sweep" in figure:
        name, quantity, theory = figure["sweep"], figure["quantity"], figure.get("theory")
        values = np.linspace(*figure["range"], int(figure.get("points", 25)))
        solved = [(v, q) for v in values if (q := solve(float(v))) is not None]
        if len(solved) < max(3, len(values) // 2):
            raise RuntimeError(f"the sweep over {name}: checks failed at "
                               f"{len(values) - len(solved)} of {len(values)} values")
        if len(solved) < len(values):
            notes.append(f"{len(values) - len(solved)} of {len(values)} values left out: "
                         "their checks failed")
        x = [v for v, _ in solved]
        if theory:
            from phy.sim import theory as from_formula

            fine = np.linspace(*figure["range"], 150)
            curve = ([from_formula(result.spec, theory, {name: float(v)}) for v in fine]
                     if hasattr(result, "spec") else [None])
            if None in curve:  # it needs the simulation, so it is known only at the points
                line(x, [q[theory].value for _, q in solved], "theory")
            else:
                line(fine, curve, "theory")
        line(x, [q[quantity].value for _, q in solved], "simulated", "points")
        info = solved[0][1][quantity]
        about = result.spec.params.get(name, {}) if hasattr(result, "spec") else {}
        x_label = named(about.get("description") or name, about.get("unit", ""))
        y_label_ = named(info.description, "" if info.unit in ("1", "dimensionless") else info.unit)
    elif "histogram" in figure:
        from phy.sim import compile_expr, on_grid

        values = on_grid(figure["histogram"], result.namespace(), result.space, len(result.t))
        window = ((result.t >= figure.get("from", result.t[-1]))
                  & (result.t <= figure.get("to", result.t[-1])))
        values = values[window if window.any() else -1].ravel()
        density, edges = np.histogram(values, bins=int(figure.get("bins", 30)), density=True)
        lines.append({"x": edges.tolist(), "y": density.tolist(), "label": "simulated",
                      "style": "bars"})
        if figure.get("theory"):
            q = np.linspace(edges[0], edges[-1], 300)
            known = result.params | {k: v.value for k, v in result.quantities.items()} | {"q": q}
            fn, used = compile_expr(figure["theory"], set(known))
            line(q, np.broadcast_to(fn(*[known[u] for u in used]), q.shape), "theory")
        x_label = figure.get("x_label") or figure["histogram"]
        y_label_ = "share of bodies (density)"
    elif "against" in figure:
        upto = _upto(result, figure.get("t_max"))
        across = result.series[figure["against"]]
        for key in figure["series"]:
            line(across.values[:upto], result.series[key].values[:upto],
                 result.series[key].label.replace("$", ""))
        x_label = y_label(result, [figure["against"]])
        y_label_ = y_label(result, figure["series"])
    else:
        info = result.spec.describe()["fields"][figure["field"]]
        for when in figure["times"]:
            k = int(np.argmin(np.abs(result.t - when)))
            line(result.space.grid.axes["x"], result.space.values[figure["field"]][k],
                 f"t = {result.t[k]:.3g}")
        x_label, y_label_ = "x", named(info["label"], info["unit"])
    return {"lines": lines, "x_label": x_label, "y_label": y_label_, "notes": notes}


def chart(result: Result, data: dict, out: Path, *, title: str | None = None,
          notes: Sequence[str] = ()) -> Path:
    """Draw what :func:`chart_data` returned."""
    _gate(result, False)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        for item, color in zip(data["lines"], COLORS):
            if item["style"] == "bars":
                ax.stairs(item["y"], item["x"], fill=True, color=color, alpha=0.35,
                          label=item["label"])
            else:
                ax.plot(item["x"], item["y"], "o" if item["style"] == "points" else "-",
                        color=color, lw=1.8, ms=5, label=item["label"])
        ax.set(title=title or "", xlabel=data["x_label"], ylabel=data["y_label"])
        if len(data["lines"]) > 1:
            ax.legend(loc="best")
        if notes or data["notes"]:
            fig.supxlabel("   ".join([*notes, *data["notes"]]), fontsize=10)
        fig.savefig(out)
        plt.close(fig)
    _write_stamp(out, result.stamp() | {"kind": "chart", "chart": data})
    return out


def compare(results: Sequence[tuple[str, Result]], figure: dict, out: Path, *,
            title: str | None = None) -> Path:
    """One quantity for several runs of the same system: ``(name, result)`` pairs.

    ``figure`` is a plan's figure: its first series is drawn against time, or
    its field at the last of its times (against x, or at mid-height in 2D).
    """
    for _, result in results:
        _gate(result, False)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = results[0][1]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        if figure.get("field"):
            name, when = figure["field"], figure["times"][-1]
            info = first.spec.describe()["fields"][name]
            for (label, result), color in zip(results, COLORS):
                k = int(np.argmin(np.abs(result.t - when)))
                values, axes = result.space.values[name][k], result.space.grid.axes
                if values.ndim == 2:
                    values = values[len(values) // 2]
                ax.plot(axes["x"], values, color=color, lw=1.8, label=label)
            where = f", y = {axes['y'][len(axes['y']) // 2]:.3g}" if "y" in axes else ""
            unit = f" ({info['unit']})" if info["unit"] else ""
            ax.set(xlabel="x", ylabel=f"{info['label']}{unit} at t = {result.t[k]:.3g}{where}")
        else:
            key = (figure.get("series") or list(first.series))[0]
            log = bool(figure.get("log"))
            for (label, result), color in zip(results, COLORS):
                upto = _upto(result, figure.get("t_max"))
                values = result.series[key].values[:upto]
                ax.plot(result.t[:upto], np.abs(values) if log else values, color=color, lw=1.8,
                        label=label)
            if log:
                ax.set_yscale("log")
            ax.set(xlabel=time_label(first), ylabel=y_label(first, [key])
                   + (" (log scale)" if log else ""))
        ax.set_title(title or "")
        ax.legend(loc="best")
        fig.savefig(out)
        plt.close(fig)
    _write_stamp(out, {"kind": "comparison", "systems": [
        {"name": name} | result.stamp() for name, result in results]})
    return out


def field_maps(result: Result, name: str, times: Sequence[float], out: Path, *,
               title: str | None = None, notes: Sequence[str] = ()) -> Path:
    """A solved 2D field at several times, one map each."""
    _gate(result, False)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    values, axes = result.space.values[name], result.space.grid.axes
    info = result.spec.describe()["fields"][name]
    label = info["label"] + (f" ({info['unit']})" if info["unit"] else "")
    picks = [int(np.argmin(np.abs(result.t - when))) for when in times]
    with plt.rc_context(STYLE):
        fig, panels = plt.subplots(1, len(picks), figsize=(1.5 + 3.4 * len(picks), 4.0),
                                   squeeze=False, layout="constrained")
        top = float(np.max(np.abs(values[picks]))) or 1.0
        signed = bool(np.min(values[picks]) < 0)
        for ax, k in zip(panels[0], picks):
            image = ax.imshow(values[k], origin="lower", cmap="RdBu_r" if signed else "inferno",
                              vmin=-top if signed else 0, vmax=top,
                              extent=[*axes["x"][[0, -1]], *axes["y"][[0, -1]]])
            ax.set(title=f"t = {result.t[k]:.3g}", xlabel="x", ylabel="y")
            ax.grid(False)
        fig.colorbar(image, ax=panels[0], label=label, shrink=0.8)
        fig.suptitle(title or result.spec.title)
        if notes:
            fig.supxlabel("   ".join(notes), fontsize=10)
        fig.savefig(out)
        plt.close(fig)
    _write_stamp(out, result.stamp() | {"kind": "field maps", "field": name,
                                        "times": [float(result.t[k]) for k in picks]})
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
