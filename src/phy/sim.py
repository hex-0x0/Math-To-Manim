"""Simulations from a spec: equations in, checked arrays out.

A spec (usually written by a planner model) declares parameters, state
variables with initial values, the time derivative of every state variable,
derived series, named quantities and the checks that must pass. Nothing in
the spec is executed as code: every expression is screened against an
allow-list of names and characters, parsed by SymPy, and turned into numpy
functions. SciPy integrates the equations.

What the checks prove: the arrays solve the stated equations accurately
(the solver converges, declared invariants hold, measured quantities match
the stated theory). What they cannot prove: that the stated equations are the
right physics. Results say so with ``kind = "simulated"``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import solve_ivp

from phy.checks import Check, all_passed, close, conserved
from phy.fields import (OVER, Grid, Space, check_grid, derivative_names, names_in)
from phy.models.base import Quantity, Series
from phy.swarm import OVER as OVER_BODIES
from phy.swarm import RANDOM, Crowd, Swarm, check_swarm, reserved

FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log,
    "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs, "sinh": sp.sinh, "cosh": sp.cosh,
    "tanh": sp.tanh, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "atan2": sp.atan2,
    "Max": sp.Max, "Min": sp.Min, "sign": sp.sign, "floor": sp.floor, "pi": sp.pi,
}
REDUCERS = ("max", "min", "final", "initial", "mean", "growth", "slope", "period")
MAX_T_END = 600.0
#: Loosest tolerances a spec may ask for, so a check cannot be made meaningless.
MAX_EXPECT_RTOL, MAX_INVARIANT_RTOL = 0.1, 0.05
#: CPU time for one integration, so a busy machine does not fail a good run.
MAX_SOLVE_SECONDS = 120.0
#: Most jumps (bounces, collisions) in one run.
MAX_EVENTS = 500
#: Largest change allowed when a field is solved again on half the grid.
MAX_SWARM_CHANGE = {"exact": 1e-2, "noisy": 0.05}  # for a swarm, without and with noise
#: Time steps between two samples when a swarm has noise.
NOISE_STEPS = 20
MAX_GRID_CHANGE = {1: 0.05, 2: 0.15}
_SAFE_CHARS = re.compile(r"^[A-Za-z0-9_+\-*/^()., ]*$")
_NAME = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_RESERVED = set(FUNCTIONS) | {"t", "lambda", "import", "class", "def", "for", "if", "in",
                              "is", "not", "and", "or", "None", "True", "False"}


class SpecError(ValueError):
    """The spec cannot be simulated; the message names every problem."""


def parse(text: Any, names: set[str]) -> sp.Expr:
    """A SymPy expression from ``text`` using only ``names`` and known functions.

    Screens the raw string before SymPy sees it (SymPy's parser evaluates
    Python), so only arithmetic over declared names and numbers gets through.
    """
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return sp.Float(text)
    text = str(text).strip()
    if not text:
        raise SpecError("empty expression")
    if not _SAFE_CHARS.match(text) or "__" in text or re.search(r"\.(?!\d)|[A-Za-z_]\.", text):
        raise SpecError(f"{text!r}: only numbers, names, + - * / ^ ( ) and commas are allowed")
    unknown = sorted({m for m in _NAME.findall(text) if m not in names and m not in FUNCTIONS})
    if unknown:
        raise SpecError(f"{text!r}: unknown name(s) {unknown}")
    from sympy.parsing.sympy_parser import parse_expr

    local = {n: sp.Symbol(n) for n in names} | {k: v for k, v in FUNCTIONS.items()
                                               if k not in names}
    try:
        # evaluate=False: SymPy would otherwise compute e.g. 9**9**9 exactly and hang.
        return parse_expr(text.replace("^", "**"), local_dict=local, evaluate=False)
    except Exception as exc:  # SymPy raises many kinds
        raise SpecError(f"{text!r}: does not parse ({exc})") from None


def _entry(value: Any, key: str = "expr") -> dict:
    return value if isinstance(value, dict) else {key: value}


def _initial(value: Any) -> Any:
    """A state entry is its initial value, or {"initial": ..., "label": ..., "unit": ...}."""
    return value.get("initial") if isinstance(value, dict) else value


@dataclass
class SimSpec:
    title: str
    params: dict[str, dict]
    state: dict[str, Any]
    equations: dict[str, Any]
    derived: dict[str, dict]
    quantities: dict[str, dict]
    invariants: list[dict]
    expect: list[dict]
    t_end: float
    converge_until: float | None = None
    fields: dict[str, Any] = field(default_factory=dict)
    grid: dict | None = None
    events: list[dict] = field(default_factory=list)
    swarm: dict | None = None
    raw: dict = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, spec: Any) -> "SimSpec":
        problems = check_spec(spec)
        if problems:
            raise SpecError("; ".join(problems))
        return cls._build(spec)

    @classmethod
    def _build(cls, spec: dict) -> "SimSpec":
        checks = spec.get("checks") or {}
        return cls(
            title=str(spec.get("title") or "simulation"),
            params={k: _entry(v, "value") for k, v in (spec.get("params") or {}).items()},
            state=dict(spec.get("state") or {}),
            equations=dict(spec.get("equations") or {}),
            derived={k: _entry(v) for k, v in (spec.get("derived") or {}).items()},
            quantities={k: _entry(v) for k, v in (spec.get("quantities") or {}).items()},
            invariants=list(checks.get("invariants") or []),
            expect=list(checks.get("expect") or []),
            t_end=float(spec.get("t_end", 20.0)),
            converge_until=(float(checks["converge_until"])
                            if checks.get("converge_until") is not None else None),
            fields=dict(spec.get("fields") or {}),
            grid=spec.get("grid"),
            events=list(spec.get("events") or []),
            swarm=spec.get("swarm"),
            raw=spec,
        )

    def describe(self) -> dict[str, Any]:
        """The same shape as a phy model's ``describe()``, for planners and validators."""
        series = {k: {"label": _entry(v, "initial").get("label", k),
                      "unit": _entry(v, "initial").get("unit", "")}
                  for k, v in self.state.items()}
        series |= {k: {"label": d.get("label", k), "unit": d.get("unit", "")}
                   for k, d in self.derived.items()}
        return {
            "name": "sim", "title": self.title, "summary": self.title,
            "params": {k: float(v["value"]) for k, v in self.params.items()},
            "series": series,
            "quantities": {k: {"unit": q.get("unit", ""), "description": q.get("description", k)}
                           for k, q in self.quantities.items()},
            "fields": {k: {"label": _entry(v, "initial").get("label", k),
                           "unit": _entry(v, "initial").get("unit", "")}
                       for k, v in self.fields.items()},
            "swarm": reserved(self.swarm)[:-len(RANDOM)] if self.swarm else [],
            "axes": [a for a in ("x", "y") if a in (self.grid or {})],
            "time_unit": str(self.raw.get("time_unit") or ""),
            "has_rig": False,
        }

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True).encode()).hexdigest()[:16]


def _tolerance(errors: list[str], where: str, entry: dict, most: float) -> None:
    rtol = entry.get("rtol", 0.0)
    if not isinstance(rtol, (int, float)) or not 0 <= rtol <= most:
        errors.append(f"{where}: rtol must be a number from 0 to {most:g}")


def check_spec(spec: Any) -> list[str]:
    """Every problem with a spec, without running it."""
    if not isinstance(spec, dict):
        return ["sim must be an object"]
    errors: list[str] = []
    params = spec.get("params") or {}
    state = spec.get("state") or {}
    equations = spec.get("equations") or {}
    derived = spec.get("derived") or {}
    quantities = spec.get("quantities") or {}
    fields = spec.get("fields") or {}
    swarm = spec.get("swarm")
    if not isinstance(state, dict) or not isinstance(fields, dict) \
            or not (state or fields or swarm or params):
        return ["sim.state must name at least one state variable with its initial value "
                "(or sim.fields at least one field, or sim.swarm a crowd of bodies; "
                "a still picture needs sim.params)"]
    if not (state or fields or swarm) and spec.get("events"):
        return ["sim.events change the state, so they need sim.state"]
    if swarm and (fields or spec.get("events")):
        return ["sim.swarm cannot be combined with fields or events"]
    axes: set[str] = set()
    if fields:
        problems = check_grid(spec.get("grid"))
        if problems:
            return problems
        axes = {a for a in ("x", "y") if a in spec["grid"]}
    grads = derivative_names(fields, axes)
    declared = (list(params) + list(state) + list(derived) + list(quantities) + list(fields)
                + sorted(axes) + sorted(grads)
                + (reserved(swarm) if isinstance(swarm, dict) else []))
    clash = sorted({n for n in declared if declared.count(n) > 1 or n in _RESERVED
                    or not re.fullmatch(r"[A-Za-z_]\w*", n)})
    if clash:
        errors.append(f"sim: names {clash} are repeated, reserved or not identifiers")
    for name, entry in params.items():
        value = _entry(entry, "value").get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"sim.params.{name}: value must be a number")
    if set(equations) != set(state) | set(fields):
        errors.append("sim.equations must give d/dt for exactly the state and fields "
                      f"{sorted([*state, *fields])}; "
                      f"got {sorted(equations)}")
    p_names = set(params)
    series_names = set(state) | set(derived) | p_names | {"t"}

    def need(where: str, text: Any, names: set[str]) -> None:
        try:
            parse(text, names)
        except SpecError as exc:
            errors.append(f"{where}: {exc}")

    for name, init in state.items():
        need(f"sim.state.{name}", _initial(init), p_names)
    for name, init in fields.items():
        need(f"sim.fields.{name}", _initial(init), p_names | axes)
    events = spec.get("events") or []
    if not isinstance(events, list) or (events and fields):
        errors.append("sim.events must be a list, and only without sim.fields")
        events = []
    now = set(state) | p_names | {"t"}
    for i, event in enumerate(events):
        where = f"sim.events[{i}]"
        jump = event.get("set") if isinstance(event, dict) else None
        if not isinstance(jump, dict) or not jump or not set(jump) <= set(state):
            errors.append(f"{where}: set must give new values for one or more of {sorted(state)}")
            continue
        need(f"{where}.when", event.get("when", ""), now)
        if event.get("direction", "down") not in ("down", "up"):
            errors.append(f"{where}: direction must be down or up")
        for name, text in jump.items():
            need(f"{where}.set.{name}", text, now)
    bodies: set[str] = set()
    if swarm:
        reach = {"params": p_names, "now": now}
        problems = check_swarm(swarm, _initial, lambda where, text, scope, extra:
                               need(where, text, reach[scope] | extra))
        errors += problems
        if not problems:
            bodies = set(swarm["state"]) | set(swarm.get("pair") or {}) | {"i", "N"}
    over_grid = bodies | (series_names - set(derived)) | set(fields) | axes | grads
    for name, rhs in equations.items():
        need(f"sim.equations.{name}", rhs,
             over_grid if name in fields else series_names - set(derived))
    above: set[str] = set()  # a derived series may use the ones above it
    for name, entry in derived.items():
        d, where = _entry(entry), f"sim.derived.{name}"
        if not ("over" in d or "at" in d):
            need(where, d.get("expr"), (series_names - set(derived)) | above)
            above.add(name)
            continue
        above.add(name)
        need(where, d.get("expr"), over_grid)
        allowed = OVER_BODIES if swarm else OVER
        if not (fields or swarm) or (swarm and "at" in d):
            errors.append(f"{where}: at needs sim.fields; over needs sim.fields or sim.swarm")
        elif "over" in d and d["over"] not in allowed:
            errors.append(f"{where}: over must be one of {allowed}")
        elif "at" in d:
            if not isinstance(d["at"], list) or len(d["at"]) != len(axes):
                errors.append(f"{where}: at must give one coordinate per axis")
            else:
                for c in d["at"]:
                    need(f"{where}.at", c, p_names)
    earlier: set[str] = set()  # a theory quantity may use the ones above it
    for name, entry in quantities.items():
        q = _entry(entry)
        reduce = q.get("reduce")
        if reduce is not None and reduce not in REDUCERS:
            errors.append(f"sim.quantities.{name}: reduce must be one of {REDUCERS}")
        need(f"sim.quantities.{name}", q.get("expr"),
             series_names if reduce else p_names | earlier)
        for key in ("from", "to"):
            if key in q:
                need(f"sim.quantities.{name}.{key}", q[key], p_names | earlier)
                if not reduce:
                    errors.append(f"sim.quantities.{name}: {key} needs a reduce")
        earlier.add(name)
    checks = spec.get("checks") or {}
    for i, inv in enumerate(checks.get("invariants") or []):
        need(f"sim.checks.invariants[{i}]", (inv or {}).get("expr"), series_names)
        _tolerance(errors, f"sim.checks.invariants[{i}]", inv or {}, MAX_INVARIANT_RTOL)
    for i, ex in enumerate(checks.get("expect") or []):
        ex = ex or {}
        if ex.get("value") not in quantities:
            errors.append(f"sim.checks.expect[{i}]: value must name a sim quantity")
        elif str(ex.get("equals")).strip() == ex["value"]:
            errors.append(f"sim.checks.expect[{i}]: {ex['value']} is compared with itself")
        need(f"sim.checks.expect[{i}].equals", ex.get("equals"), p_names | set(quantities))
        _tolerance(errors, f"sim.checks.expect[{i}]", ex, MAX_EXPECT_RTOL)
    if not (checks.get("expect") or checks.get("invariants")):
        errors.append("sim.checks needs at least one invariant or expect check "
                      "(compare a measured quantity with theory)")
    until = checks.get("converge_until")
    if until is not None and (not isinstance(until, (int, float)) or until <= 0):
        errors.append("sim.checks.converge_until must be a positive time")
    t_end = spec.get("t_end", 20.0)
    if not isinstance(t_end, (int, float)) or not 0 < float(t_end) <= MAX_T_END:
        errors.append(f"sim.t_end must be a number in (0, {MAX_T_END:.0f}]")
    return errors


# --------------------------------------------------------------------- #
# Running                                                               #
# --------------------------------------------------------------------- #

@dataclass
class SimResult:
    """Duck-types :class:`phy.models.base.Result` for renderers and the runner."""

    spec: SimSpec
    params: dict[str, float]
    t: np.ndarray
    series: dict[str, Series]
    quantities: dict[str, Quantity]
    checks: list[Check]
    space: Space | Crowd | None = None
    model: str = "sim"
    kind: str = "simulated"

    @property
    def verified(self) -> bool:
        return bool(self.checks) and all_passed(self.checks)

    def fmt(self, template: str) -> str:
        values = {k: q.value for k, q in self.quantities.items()} | self.params
        return template.format(**values)

    def namespace(self) -> dict[str, Any]:
        """Arrays and numbers that scene expressions may use."""
        return {"t": self.t} | {k: s.values for k, s in self.series.items()} | self.params

    def stamp(self) -> dict[str, Any]:
        return {
            "model": "sim", "kind": self.kind, "title": self.spec.title,
            "spec_hash": self.spec.digest(), "spec": self.spec.raw,
            "params": self.params, "verified": self.verified,
            "checks": [c.to_dict() for c in self.checks],
            "quantities": {k: {"value": q.value, "unit": q.unit, "description": q.description}
                           for k, q in self.quantities.items()},
        }


def _lambda(expr: sp.Expr | list[sp.Expr], names: list[str]):
    # SymPy prints Max/Min as amax((a, b)), which cannot mix arrays with numbers.
    many = isinstance(expr, list)
    exprs = [e.replace(sp.Max, sp.Function("vmax")).replace(sp.Min, sp.Function("vmin"))
             for e in (expr if many else [expr])]
    helpers = {"vmax": lambda *a: functools.reduce(np.maximum, a),
               "vmin": lambda *a: functools.reduce(np.minimum, a)}
    return sp.lambdify([sp.Symbol(n) for n in names], exprs if many else exprs[0], [helpers, "numpy"],
                       cse=many)


def compile_expr(text: Any, names) -> tuple[Any, list[str]]:
    """A numpy function of the names ``text`` uses, and those names in order.

    A list of texts gives one function returning a list, sharing common parts.
    """
    used = sorted(names_in(text) & set(names))
    if isinstance(text, list):
        return _lambda([parse(part, set(names)) for part in text], used), used
    return _lambda(parse(text, set(names)), used), used


def on_grid(text: Any, scalars: dict[str, Any], space: Space | Crowd, n: int) -> np.ndarray:
    """``text`` at every time and grid point (or body): an (n, *shape) array."""
    env = space.env(scalars, str(text))
    fn, used = compile_expr(text, set(env))
    return np.broadcast_to(np.asarray(fn(*[env[k] for k in used]), dtype=float),
                           (n, *space.shape))


def _evaluate(text: Any, env: dict[str, Any], n: int) -> np.ndarray:
    names = sorted(env)
    expr = parse(text, set(names))
    value = _lambda(expr, names)(*[env[k] for k in names])
    return np.broadcast_to(np.asarray(value, dtype=float), (n,)).copy()


def _scalar(text: Any, env: dict[str, float]) -> float:
    names = sorted(env)
    return float(_lambda(parse(text, set(names)), names)(*[env[k] for k in names]))


def _reduce(kind: str, t: np.ndarray, y: np.ndarray) -> float:
    if kind == "max":
        return float(np.max(y))
    if kind == "min":
        return float(np.min(y))
    if kind == "final":
        return float(y[-1])
    if kind == "initial":
        return float(y[0])
    if kind == "mean":
        return float(np.mean(y))
    if kind == "growth":
        # Exponential rate of |y| over the second half, where the fastest mode dominates.
        half = len(t) // 2
        mag = np.abs(y[half:])
        ok = mag > 0
        if ok.sum() < 3:
            return float("nan")
        return float(np.polyfit(t[half:][ok], np.log(mag[ok]), 1)[0])
    if kind == "slope":
        return float(np.polyfit(t, y, 1)[0])
    if kind == "period":
        z = y - np.mean(y)
        up = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
        if len(up) < 2:
            return float("nan")
        times = t[up] - z[up] * (t[up + 1] - t[up]) / (z[up + 1] - z[up])
        return float(np.mean(np.diff(times)))
    raise SpecError(f"unknown reduce {kind!r}")


@dataclass
class _Solution:
    ok: bool
    message: str
    state: np.ndarray               # (state variables, times)
    space: Space | Crowd | None = None
    events: list[float] = field(default_factory=list)  # when the state jumped


class _TooSlow(RuntimeError):
    pass


_TOO_SLOW = (f"still solving after {MAX_SOLVE_SECONDS:.0f} s of computing; use fewer grid points, a shorter "
             "t_end or slower dynamics")


def _with_events(spec: SimSpec, params: dict[str, float], f, y: np.ndarray,
                 t_eval: np.ndarray, rtol: float) -> _Solution:
    """Integrate piece by piece, applying each event's jump when its ``when`` crosses zero.

    Contacts that close at the same instant (a row of touching balls) are
    applied one after another. A crossing the solver stepped over, such as
    bounces that pile up without end, is an error rather than a ball that
    falls through the floor.
    """
    names, pvals, end = list(spec.state), list(params.values()), float(t_eval[-1])
    order = names + list(params) + ["t"]
    whens = [_lambda(parse(e["when"], set(order)), order) for e in spec.events]
    signs = [1.0 if e.get("direction", "down") == "down" else -1.0 for e in spec.events]
    jumps = [{names.index(n): _lambda(parse(x, set(order)), order) for n, x in e["set"].items()}
             for e in spec.events]
    # gap(i) > 0 means event i has not happened; it fires as the gap closes.
    def gap(i, t, y):
        return signs[i] * float(whens[i](*y, *pvals, t))

    def closing(i, t, y, least=0.0):
        """Is the gap shrinking, by more than ``least`` of its size over the run?"""
        eps = 1e-8 * end
        change = gap(i, t + eps, y + eps * np.asarray(f(t, y))) - gap(i, t, y)
        return change / 1e-8 < -least * size

    def jump(i, t, y):
        new = y.copy()
        for j, fn in jumps[i].items():
            new[j] = float(fn(*y, *pvals, t))
        return new

    shift = [0.0] * len(whens)
    watch = []
    for i in range(len(whens)):
        def fires(t, y, i=i):
            return gap(i, t, y) + shift[i]
        fires.terminal, fires.direction = True, -1
        watch.append(fires)

    size = max([abs(gap(i, 0.0, y)) for i in range(len(whens))])
    size = size or float(np.max(np.abs(y))) or 1.0
    turned: set[int] = set()  # events whose jump has reversed the approach before
    out = np.full((len(names), len(t_eval)), np.nan)
    now, times = 0.0, []

    def fail(message):
        return _Solution(False, message, np.empty((len(names), 0)), events=times)

    def piled_up(i):
        return (f"event {i} was stepped over near t = {now:.4g}: the bounces pile up faster than "
                "they can be resolved. End the run before that, or make them lose less energy")

    while True:
        ahead = np.where(t_eval >= now)[0]
        gaps = [gap(i, now, y) for i in range(len(whens))]
        armed = [g > 1e-9 * size or (abs(g) <= 1e-9 * size and not closing(i, now, y))
                 for i, g in enumerate(gaps)]
        # Bodies resting in contact have a gap of zero give or take rounding: only a
        # real approach may count, so ask for slightly more than touching.
        shift[:] = [1e-7 * size if abs(g) <= 3e-8 * size and not closing(i, now, y, least=1e-5)
                    else 0.0 for i, g in enumerate(gaps)]
        with np.errstate(all="ignore"):
            sol = solve_ivp(f, (now, end), y, method="DOP853", t_eval=t_eval[ahead],
                            events=watch, rtol=rtol, atol=rtol * 1e-3)
        # With no sample inside the piece, SciPy returns an empty list for y.
        path = np.reshape(sol.y, (len(names), len(sol.t)))
        if sol.status < 0 or not np.all(np.isfinite(path)):
            return fail(sol.message)
        out[:, ahead[:len(sol.t)]] = path
        for i in range(len(whens)):
            gaps = [gap(i, t, s) for t, s in zip(sol.t, path.T)]
            size = max([size, *map(abs, gaps)])
            if armed[i] and gaps and min(gaps) < -1e-6 * size:
                return fail(piled_up(i))
        if sol.status == 0:
            return _Solution(True, "", out, events=times)
        i = next(i for i, hits in enumerate(sol.t_events) if len(hits))
        now, y = float(sol.t_events[i][0]), np.array(sol.y_events[i][0])
        for _ in range(50):
            y = jump(i, now, y)
            times.append(now)
            also = [j for j in range(len(whens)) if j != i
                    and abs(gap(j, now, y)) <= 2e-7 * size
                    and closing(j, now, y, least=1e-5)]
            if not also:
                break
            i = also[0]
        if len(times) > MAX_EVENTS:
            return fail(f"more than {MAX_EVENTS} events by t = {now:.4g}; end the run earlier")
        if not closing(i, now, y):
            turned.add(i)
        elif i in turned:
            return fail(piled_up(i))
        else:  # crossed without turning back: step off the zero
            eps = 1e-9 * end
            now, y = now + eps, y + eps * np.asarray(f(now, y))
        if now >= end:
            out[:, t_eval >= now] = y[:, None]
            return _Solution(True, "", out, events=times)


def _precompute(expr: sp.Expr, known: dict[str, Any], coords: set[str],
                fixed: dict[str, np.ndarray]) -> sp.Expr:
    """Replace parts that depend only on position (a slit, a barrier, a damping edge) with
    arrays worked out once and put in ``fixed``, instead of at every step."""
    names = {str(symbol) for symbol in expr.free_symbols}
    if not expr.args or not names & coords:
        return expr
    if names <= set(known):
        used, name = sorted(names), f"fixed_{len(fixed)}__"
        fixed[name] = np.asarray(_lambda(expr, used)(*[known[u] for u in used]), dtype=float)
        return sp.Symbol(name)
    return expr.func(*[_precompute(a, known, coords, fixed) for a in expr.args], evaluate=False)


def _integrate(spec: SimSpec, params: dict[str, float], t_eval: np.ndarray, rtol: float,
               coarse: bool = False) -> _Solution:
    """Solve the state variables and the fields together, as one system of ODEs."""
    names, fields = list(spec.state), list(spec.fields)
    order = names + list(params) + ["t"]
    rhs = [_lambda(parse(spec.equations[n], set(order)), order) for n in names]
    pvals = list(params.values())
    y0 = [_scalar(_initial(spec.state[n]), params) for n in names]
    k = len(names)
    grid, size, compiled, wanted = None, 0, [], set()
    fixed: dict[str, np.ndarray] = {}  # parts of the equations that never change
    if fields:
        grid = Grid.build(spec.grid, coarse)
        size = int(np.prod(grid.shape))
        coords = grid.coords()
        grads = derivative_names(fields, grid.axes)
        allowed = set(order) | set(fields) | set(coords) | grads
        for f in fields:
            fn, used = compile_expr(_initial(spec.fields[f]), set(params) | set(coords))
            start = fn(*[(params | coords)[u] for u in used])
            y0 = np.concatenate([y0, np.broadcast_to(
                np.asarray(start, dtype=float), grid.shape).ravel()])
            expr = _precompute(parse(spec.equations[f], allowed), params | coords, set(coords),
                               fixed)
            used = sorted(str(symbol) for symbol in expr.free_symbols)
            compiled.append((_lambda(expr, used), used))
            wanted |= set(compiled[-1][1]) & grads
    swarm = None
    if spec.swarm:
        swarm = Swarm.build(spec.swarm, params, set(order), compile_expr, _initial)
        y0 = np.concatenate([y0, swarm.start.ravel()])
    deadline = time.thread_time() + MAX_SOLVE_SECONDS

    def f(t, y):
        if time.thread_time() > deadline:
            raise _TooSlow
        args = list(y[:k]) + pvals + [t]
        out = [float(g(*args)) for g in rhs]
        if swarm:
            env = swarm.env(dict(zip(order, args)), y[k:].reshape(swarm.start.shape))
            return np.concatenate([out, swarm.rates(env).ravel()])
        if not fields:
            return out
        values = {f: y[k + i * size:k + (i + 1) * size].reshape(grid.shape)
                  for i, f in enumerate(fields)}
        env = (dict(zip(order, args)) | coords | fixed | values
               | grid.derivatives(values, wanted))
        rates = [np.asarray(out, dtype=float)]
        for fn, used in compiled:
            rate = np.array(np.broadcast_to(fn(*[env[u] for u in used]), grid.shape), dtype=float)
            rates.append(grid.hold_edges(rate).ravel())
        return np.concatenate(rates)

    if spec.events:
        try:
            return _with_events(spec, params, f, np.array(y0, dtype=float), t_eval, rtol)
        except _TooSlow:
            return _Solution(False, _TOO_SLOW, np.empty((k, 0)))

    if swarm and swarm.noise:
        try:
            with np.errstate(all="ignore"):
                path = _random_walk(swarm, f, order, list(params.values()), np.asarray(y0), t_eval,
                                    int(spec.swarm.get("seed", 1)), coarse)
        except _TooSlow:
            return _Solution(False, _TOO_SLOW, np.empty((k, 0)))
        ok = bool(np.all(np.isfinite(path)))
        return _Solution(ok, "" if ok else "the motion ran away to infinity", path[:k],
                         _crowd(swarm, path[k:]) if ok else None)

    # LSODA switches to an implicit method when diffusion makes the grid stiff.
    method = "LSODA" if fields and len(grid.axes) == 1 else "DOP853"
    try:
        with np.errstate(all="ignore"):
            sol = solve_ivp(f, (0.0, float(t_eval[-1])), y0, method=method, t_eval=t_eval,
                            rtol=rtol, atol=rtol * 1e-3)
    except _TooSlow:
        return _Solution(False, _TOO_SLOW, np.empty((k, 0)))
    ok = bool(sol.success and sol.y.shape[1] == len(t_eval) and np.all(np.isfinite(sol.y)))
    space = None
    if fields and ok:
        space = Space(grid, {f: sol.y[k + i * size:k + (i + 1) * size].T.reshape(-1, *grid.shape)
                             for i, f in enumerate(fields)})
    if swarm and ok:
        space = _crowd(swarm, sol.y[k:])
    return _Solution(ok, sol.message, sol.y[:k], space)


def _crowd(swarm: Swarm, path: np.ndarray) -> Crowd:
    blocks = path.reshape(len(swarm.names), swarm.count, -1)
    return Crowd(swarm, {name: blocks[j].T for j, name in enumerate(swarm.names)})


def _random_walk(swarm: Swarm, f, order: list[str], pvals: list[float], y: np.ndarray,
                 t_eval: np.ndarray, seed: int, coarse: bool) -> np.ndarray:
    """Euler-Maruyama steps. ``coarse`` takes half as many along the same random path,
    so comparing the two shows the error of the step and not a different draw."""
    rng = np.random.default_rng(seed + 1)
    k = len(y) - swarm.start.size
    names = order[:k]
    h = float(t_eval[1] - t_eval[0]) / NOISE_STEPS
    merge = 2 if coarse else 1
    out = np.empty((len(y), len(t_eval)))
    out[:, 0] = y
    for j in range(1, len(t_eval)):
        now = float(t_eval[j - 1])
        for _ in range(NOISE_STEPS // merge):
            walk = np.sqrt(h) * sum(rng.standard_normal(swarm.start.shape) for _ in range(merge))
            outer = dict(zip(names, y[:k])) | dict(zip(order[k:], [*pvals, now]))
            env = swarm.env(outer, y[k:].reshape(swarm.start.shape))
            step = np.asarray(f(now, y)) * h * merge
            step[k:] += swarm.kick(env, walk).ravel()
            y = y + step
            now += h * merge
        out[:, j] = y
    return out


def _samples(spec: SimSpec) -> int:
    if spec.fields:
        return 240 if "y" in spec.grid else 600
    if spec.swarm:
        return 600
    return int(min(8000, max(1500, 200 * spec.t_end)))


def _converges(spec: SimSpec, params: dict[str, float], t: np.ndarray, fine: _Solution) -> Check:
    """Solve again less accurately (and on half the grid, for fields): same motion?"""
    # Chaotic motion separates from any perturbation, so a spec may limit this
    # comparison to the time before nearby trajectories diverge.
    until = min(spec.converge_until or spec.t_end, spec.t_end)
    upto = t <= max(until, t[1]) + 1e-12  # solve no further than is compared
    limit = f" (to t = {until:g})" if until < spec.t_end else ""
    noisy = bool(spec.swarm and spec.swarm.get("noise"))
    if noisy:
        name = "half the time step does not change the motion" + limit
        rough = _integrate(spec, params, t[upto], rtol=1e-5, coarse=True)
        allowed = MAX_SWARM_CHANGE["noisy"]
    elif spec.swarm:
        name = "tighter solver tolerance does not change the motion" + limit
        rough = _integrate(spec, params, t[upto], rtol=1e-5)
        allowed = MAX_SWARM_CHANGE["exact"]
    elif not spec.fields:
        name = "tighter solver tolerance does not change the motion" + limit
        rough = _integrate(spec, params, t[upto], rtol=1e-7)
        allowed = 1e-4
    else:
        name = "a grid twice as fine does not change the fields" + limit
        rough = _integrate(spec, params, t[upto], rtol=1e-5, coarse=True)
        allowed = MAX_GRID_CHANGE[len(fine.space.grid.axes)]
    if not rough.ok:
        return Check(name, False, rough.message)
    change = 0.0
    if spec.state:
        # At a jump the two runs differ for the instant between their event times.
        near = np.zeros(int(upto.sum()), dtype=bool)
        for when in rough.events + fine.events:
            near |= np.abs(t[upto] - when) <= 1e-4 * spec.t_end
        a, b = rough.state[:, ~near], fine.state[:, upto][:, ~near]
        scale = np.maximum(np.max(np.abs(b), axis=1, keepdims=True), 1e-12)
        change = float(np.max(np.abs(a - b) / scale))
    for f in fine.space.values if fine.space else ():
        every = (slice(None),) + (slice(None, None, 2),) * len(fine.space.grid.axes)
        b = fine.space.values[f][every][upto]
        a = rough.space.values[f]
        space = tuple(range(1, b.ndim))
        size = max(float(np.sqrt(np.mean(b ** 2, axis=space)).max()), 1e-12)
        change = max(change, float(np.sqrt(np.mean((a - b) ** 2, axis=space)).max()) / size)
    return Check(name, change <= allowed,
                 f"max relative change {change:.2e} (allowed {allowed:g})")


def theory(spec: SimSpec, name: str, changed: dict[str, float]) -> float | None:
    """A quantity that needs no simulation, with some parameters changed. None if it does."""
    known = {k: float(v["value"]) for k, v in spec.params.items()} | changed
    for key, q in spec.quantities.items():
        if not q.get("reduce") and names_in(q["expr"]) - set(FUNCTIONS) <= set(known):
            known[key] = _scalar(q["expr"], known)
        if key == name:
            break
    return known.get(name)


#: A solution is kept on disk when it took longer than this to compute, in seconds.
WORTH_KEEPING = 2.0
MAX_KEPT = 20


def _solution_key(spec: SimSpec) -> str:
    """Changes with anything that could change the motion: the spec's physics, this
    code, and the libraries. Not with quantities or checks, which always run."""
    physics = [{k: v["value"] for k, v in spec.params.items()}, spec.state, spec.equations,
               spec.fields, spec.grid, spec.swarm, spec.events, spec.t_end, spec.converge_until,
               np.__version__, scipy.__version__, sp.__version__]
    code = b"".join((Path(__file__).parent / name).read_bytes()
                    for name in ("sim.py", "fields.py", "swarm.py"))
    return hashlib.sha256(json.dumps(physics).encode() + code).hexdigest()[:24]


def _load(file: Path, spec: SimSpec, params: dict[str, float]) -> tuple[_Solution, Check] | None:
    try:
        with np.load(file) as saved:
            about = json.loads(str(saved["about"]))
            values = {name: saved[f"space.{name}"] for name in about["space"]}
            state = saved["state"]
        file.touch()  # recently used ones are kept
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None  # missing or damaged: solve it again
    space = None
    if spec.fields:
        space = Space(Grid.build(spec.grid, False), values)
    if spec.swarm:
        space = Crowd(Swarm.build(spec.swarm, params, {*spec.state, *params, "t"}, compile_expr,
                                  _initial), values)
    return (_Solution(True, about["message"], state, space, about["events"]),
            Check(**about["converges"]))


def _keep(file: Path, solution: _Solution, converges: Check) -> None:
    values = solution.space.values if solution.space else {}
    about = {"message": solution.message, "events": [float(e) for e in solution.events],
             "space": list(values), "converges": converges.to_dict()}
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_name(f"{file.stem}.{os.getpid()}.part")
    with part.open("wb") as out:
        np.savez(out, about=json.dumps(about), state=solution.state,
                 **{f"space.{k}": v for k, v in values.items()})
    part.replace(file)
    kept = sorted(file.parent.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in kept[MAX_KEPT:]:
        old.unlink(missing_ok=True)


def run(spec: SimSpec | dict, *, expect: bool = True, keep: Path | None = None) -> SimResult:
    """Integrate the spec and run every check.

    ``expect=False`` leaves out the expect checks, for a parameter sweep: they
    may hold only at the spec's own values, and the sweep draws the theory anyway.
    ``keep`` is a folder for slow solutions, so the same motion is solved only once.
    """
    if isinstance(spec, dict):
        spec = SimSpec.from_dict(spec)
    params = {k: float(v["value"]) for k, v in spec.params.items()}
    if not (spec.state or spec.fields or spec.swarm):
        return _calculate(spec, params, expect)
    n = _samples(spec)
    t = np.linspace(0.0, spec.t_end, n)
    checks: list[Check] = []

    file = Path(keep) / f"{_solution_key(spec)}.npz" if keep else None
    saved = _load(file, spec, params) if file else None
    started = time.thread_time()
    fine = saved[0] if saved else _integrate(spec, params, t, rtol=1e-6 if spec.swarm else 1e-10 if not spec.fields
                      else 1e-6 if "y" in spec.grid else 1e-8)
    checks.append(Check("the solver reaches t_end with finite values", fine.ok,
                        fine.message if not fine.ok else f"{n} samples to t = {spec.t_end:g}"
                        + (f", {len(fine.events)} events" if spec.events else "")
                        + (" (saved solution)" if saved else "")))
    if not fine.ok:
        empty = {k: Series(np.full(n, np.nan), k) for k in spec.state}
        return SimResult(spec, params, t, empty, {}, checks)

    converges = saved[1] if saved else _converges(spec, params, t, fine)
    if file and not saved and time.thread_time() - started > WORTH_KEEPING:
        _keep(file, fine, converges)

    return _measure(spec, params, t, fine, [*checks, converges], expect)


def _calculate(spec: SimSpec, params: dict[str, float], expect: bool) -> SimResult:
    """A spec with nothing to solve: everything follows from the parameters, and from t if
    something is moved by hand. One value of a parameter gives one still picture."""
    t = np.linspace(0.0, spec.t_end, 600)
    nothing = _Solution(True, "", np.empty((0, len(t))), None, [])
    result = _measure(spec, params, t, nothing, [], expect)
    bad = sorted(k for k, s in result.series.items() if not np.isfinite(s.values).all())
    result.checks.insert(0, Check("every series is finite", not bad,
                                  f"not finite: {bad}" if bad else f"{len(result.series)} series"))
    result.kind = "calculated"
    return result


def _measure(spec: SimSpec, params: dict[str, float], t: np.ndarray, fine: _Solution,
             checks: list[Check], expect: bool) -> SimResult:
    """Series, quantities and the remaining checks of a solution."""
    n = len(t)
    base: dict[str, Any] = {"t": t} | params | dict(zip(spec.state, fine.state))
    env = dict(base)
    info = spec.describe()["series"]
    series = {k: Series(fine.state[i], info[k]["label"], info[k]["unit"])
              for i, k in enumerate(spec.state)}
    for name, d in spec.derived.items():
        if "over" in d or "at" in d:
            values = on_grid(d["expr"], base, fine.space, n)
            if "over" in d:
                env[name] = fine.space.over(d["over"], values)
            else:
                env[name] = fine.space.grid.probe(values, [_scalar(c, params) for c in d["at"]])
        else:
            env[name] = _evaluate(d["expr"], env, n)
        series[name] = Series(env[name], d.get("label", name), d.get("unit", ""))

    quantities: dict[str, Quantity] = {}
    for name, q in spec.quantities.items():
        if q.get("reduce"):
            known = params | {k: v.value for k, v in quantities.items()}
            window = ((t >= _scalar(q.get("from", 0), known) - 1e-12)
                      & (t <= _scalar(q.get("to", spec.t_end), known) + 1e-12))
            value = (_reduce(q["reduce"], t[window], _evaluate(q["expr"], env, n)[window])
                     if window.sum() >= 3 else float("nan"))
        else:
            value = _scalar(q["expr"],
                            params | {k: v.value for k, v in quantities.items()})
        quantities[name] = Quantity(value, q.get("unit", ""), q.get("description", name))

    bad = sorted(k for k, q in quantities.items() if not np.isfinite(q.value))
    checks.append(Check("every quantity is a finite number", not bad,
                        f"not finite: {bad} (e.g. a period from under two cycles, or an empty from/to window)"
                        if bad else f"{len(quantities)} quantities", kind="missing"))
    for inv in spec.invariants:
        values = _evaluate(inv["expr"], env, n)
        checks.append(conserved(inv.get("name") or f"{inv['expr']} is conserved", values,
                                rtol=float(inv.get("rtol", 1e-6))))
    q_env = params | {k: q.value for k, q in quantities.items()}
    for ex in spec.expect if expect else ():
        value = quantities[ex["value"]].value
        expected = _scalar(ex["equals"], q_env)
        name = ex.get("name") or f"{ex['value']} matches {ex['equals']}"
        if not (np.isfinite(value) and np.isfinite(expected)):
            checks.append(Check(name, False, f"got {value}, expected {expected}",
                                kind="missing"))
        else:
            # An absolute tolerance is only for a theory value of zero.
            atol = float(ex.get("atol", 0.0)) if expected == 0 else 0.0
            checks.append(close(name, value, expected, rtol=float(ex.get("rtol", 0.02)),
                                atol=atol))
            checks[-1] = replace(checks[-1], kind="theory")
    return SimResult(spec, params, t, series, quantities, checks, space=fine.space)
