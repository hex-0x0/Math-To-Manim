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

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from phy.checks import Check, all_passed, close, conserved
from phy.models.base import Quantity, Series

FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log,
    "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs, "sinh": sp.sinh, "cosh": sp.cosh,
    "tanh": sp.tanh, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "atan2": sp.atan2,
    "Max": sp.Max, "Min": sp.Min, "sign": sp.sign, "floor": sp.floor, "pi": sp.pi,
}
REDUCERS = ("max", "min", "final", "initial", "mean", "growth", "period")
MAX_T_END = 600.0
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
            "has_rig": False,
        }

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True).encode()).hexdigest()[:16]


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
    if not isinstance(state, dict) or not state:
        return ["sim.state must name at least one state variable with its initial value"]
    declared = list(params) + list(state) + list(derived) + list(quantities)
    clash = sorted({n for n in declared if declared.count(n) > 1 or n in _RESERVED
                    or not re.fullmatch(r"[A-Za-z_]\w*", n)})
    if clash:
        errors.append(f"sim: names {clash} are repeated, reserved or not identifiers")
    for name, entry in params.items():
        value = _entry(entry, "value").get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"sim.params.{name}: value must be a number")
    if set(equations) != set(state):
        errors.append(f"sim.equations must give d/dt for exactly the state {sorted(state)}; "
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
    for name, rhs in equations.items():
        need(f"sim.equations.{name}", rhs, series_names - set(derived))
    for name, entry in derived.items():
        need(f"sim.derived.{name}", _entry(entry).get("expr"), series_names - set(derived))
    for name, entry in quantities.items():
        q = _entry(entry)
        reduce = q.get("reduce")
        if reduce is not None and reduce not in REDUCERS:
            errors.append(f"sim.quantities.{name}: reduce must be one of {REDUCERS}")
        need(f"sim.quantities.{name}", q.get("expr"), series_names if reduce else p_names)
    checks = spec.get("checks") or {}
    for i, inv in enumerate(checks.get("invariants") or []):
        need(f"sim.checks.invariants[{i}]", (inv or {}).get("expr"), series_names)
    for i, ex in enumerate(checks.get("expect") or []):
        ex = ex or {}
        if ex.get("value") not in quantities:
            errors.append(f"sim.checks.expect[{i}]: value must name a sim quantity")
        need(f"sim.checks.expect[{i}].equals", ex.get("equals"), p_names | set(quantities))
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


def _lambda(expr: sp.Expr, names: list[str]):
    return sp.lambdify([sp.Symbol(n) for n in names], expr, "numpy")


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
    if kind == "period":
        z = y - np.mean(y)
        up = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
        if len(up) < 2:
            return float("nan")
        times = t[up] - z[up] * (t[up + 1] - t[up]) / (z[up + 1] - z[up])
        return float(np.mean(np.diff(times)))
    raise SpecError(f"unknown reduce {kind!r}")


def _integrate(spec: SimSpec, params: dict[str, float], t_eval: np.ndarray, rtol: float):
    names = list(spec.state)
    order = names + list(params) + ["t"]
    rhs = [_lambda(parse(spec.equations[n], set(order)), order) for n in names]
    pvals = [params[k] for k in params]
    y0 = [_scalar(_initial(spec.state[n]), params) for n in names]

    def f(t, y):
        args = list(y) + pvals + [t]
        return [float(g(*args)) for g in rhs]

    return solve_ivp(f, (0.0, float(t_eval[-1])), y0, method="DOP853", t_eval=t_eval,
                     rtol=rtol, atol=rtol * 1e-3)


def run(spec: SimSpec | dict, *, overrides: dict[str, float] | None = None) -> SimResult:
    """Integrate the spec and run every check."""
    if isinstance(spec, dict):
        spec = SimSpec.from_dict(spec)
    params = {k: float(v["value"]) for k, v in spec.params.items()} | dict(overrides or {})
    n = int(min(8000, max(1500, 200 * spec.t_end)))
    t = np.linspace(0.0, spec.t_end, n)
    checks: list[Check] = []

    fine = _integrate(spec, params, t, rtol=1e-10)
    ok = fine.success and fine.y.shape[1] == n and np.all(np.isfinite(fine.y))
    checks.append(Check("the solver reaches t_end with finite values", bool(ok),
                        fine.message if not ok else f"{n} samples to t = {spec.t_end:g}"))
    if not ok:
        empty = {k: Series(np.full(n, np.nan), k) for k in spec.state}
        return SimResult(spec, params, t, empty, {}, checks)

    env: dict[str, Any] = {"t": t} | params | dict(zip(spec.state, fine.y))
    info = spec.describe()["series"]
    series = {k: Series(fine.y[i], info[k]["label"], info[k]["unit"])
              for i, k in enumerate(spec.state)}
    for name, d in spec.derived.items():
        env[name] = _evaluate(d["expr"], env, n)
        series[name] = Series(env[name], d.get("label", name), d.get("unit", ""))

    # Chaotic motion separates from any perturbation, so a spec may limit this
    # comparison to the time before nearby trajectories diverge.
    until = min(spec.converge_until or spec.t_end, spec.t_end)
    upto = t <= until + 1e-12
    name = "tighter solver tolerance does not change the motion" + (
        f" (to t = {until:g})" if until < spec.t_end else "")
    coarse = _integrate(spec, params, t, rtol=1e-7)
    if coarse.success and coarse.y.shape == fine.y.shape:
        a, b = coarse.y[:, upto], fine.y[:, upto]
        scale = np.maximum(np.max(np.abs(b), axis=1, keepdims=True), 1e-12)
        change = float(np.max(np.abs(a - b) / scale))
        checks.append(Check(name, change <= 1e-4,
                            f"max relative change {change:.2e} (allowed 1e-4)"))
    else:
        checks.append(Check(name, False, coarse.message))

    quantities: dict[str, Quantity] = {}
    for name, q in spec.quantities.items():
        if q.get("reduce"):
            value = _reduce(q["reduce"], t, _evaluate(q["expr"], env, n))
        else:
            value = _scalar(q["expr"], params)
        quantities[name] = Quantity(value, q.get("unit", ""), q.get("description", name))

    bad = sorted(k for k, q in quantities.items() if not np.isfinite(q.value))
    checks.append(Check("every quantity is a finite number", not bad,
                        f"not finite: {bad} (e.g. a period from a run with under two cycles)"
                        if bad else f"{len(quantities)} quantities"))
    for inv in spec.invariants:
        values = _evaluate(inv["expr"], env, n)
        checks.append(conserved(inv.get("name") or f"{inv['expr']} is conserved", values,
                                rtol=float(inv.get("rtol", 1e-6))))
    q_env = params | {k: q.value for k, q in quantities.items()}
    for ex in spec.expect:
        value = quantities[ex["value"]].value
        expected = _scalar(ex["equals"], q_env)
        name = ex.get("name") or f"{ex['value']} matches {ex['equals']}"
        if not (np.isfinite(value) and np.isfinite(expected)):
            checks.append(Check(name, False, f"got {value}, expected {expected}"))
        else:
            checks.append(close(name, value, expected, rtol=float(ex.get("rtol", 0.02)),
                                atol=float(ex.get("atol", 0.0))))
    return SimResult(spec, params, t, series, quantities, checks)
