"""Physics checks: small, explicit assertions a result must pass before it is drawn.

Each helper returns a :class:`Check` instead of raising, so a run can report
every check at once and a renderer can refuse to draw when any failed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Iterable

import numpy as np


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str
    #: "accuracy" is about the solution itself. "theory" compares a measurement with a
    #: formula, which may hold only for some values. "missing" is a number that this run
    #: cannot give, like the period of something that does not repeat.
    kind: str = "accuracy"

    def to_dict(self) -> dict:
        return asdict(self)


def _rel(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / scale


def close(name: str, value: float, expected: float, *, rtol: float = 1e-3,
          atol: float = 0.0) -> Check:
    """``value`` matches ``expected`` (e.g. a simulated period vs the formula)."""
    err = abs(value - expected)
    ok = bool(err <= atol + rtol * abs(expected))
    return Check(name, ok, f"got {value:.6g}, expected {expected:.6g} "
                           f"(rel err {_rel(value, expected):.2e}, rtol {rtol:g})")


def conserved(name: str, series: np.ndarray, *, rtol: float = 1e-4) -> Check:
    """A quantity that should stay constant drifts by at most ``rtol`` of its start."""
    series = np.asarray(series, dtype=float)
    ref = series[0]
    drift = float(np.max(np.abs(series - ref)) / max(abs(ref), 1e-300))
    return Check(name, drift <= rtol, f"max relative drift {drift:.2e} (allowed {rtol:g})")


def non_increasing(name: str, series: np.ndarray, *, tol: float = 1e-9) -> Check:
    """A quantity that can only be lost (e.g. energy with friction) never grows."""
    series = np.asarray(series, dtype=float)
    scale = max(float(np.max(np.abs(series))), 1e-300)
    worst = float(np.max(np.diff(series), initial=0.0)) / scale
    return Check(name, worst <= tol, f"largest relative rise {worst:.2e} (allowed {tol:g})")


def close_series(name: str, value: np.ndarray, expected: np.ndarray, *,
                 atol: float) -> Check:
    """Two curves agree pointwise within ``atol`` (e.g. a limit case)."""
    err = float(np.max(np.abs(np.asarray(value) - np.asarray(expected))))
    return Check(name, err <= atol, f"max abs difference {err:.3e} (allowed {atol:g})")


def converges(name: str, solve: Callable[[float], float], h: float, *,
              rtol: float = 1e-6) -> Check:
    """Halving the step size ``h`` barely changes the answer.

    ``solve(h)`` returns one scalar summary of the result at step size ``h``.
    """
    coarse, fine = solve(h), solve(h / 2)
    change = _rel(coarse, fine)
    return Check(name, change <= rtol,
                 f"h={h:g}: {coarse:.9g}, h/2: {fine:.9g} (rel change {change:.2e}, "
                 f"allowed {rtol:g})")


def dimensionally(name: str, expression: str, expected_units: str, **quantities: str) -> Check:
    """``expression`` built from ``quantities`` (name -> unit string) has ``expected_units``.

    Example: ``dimensionally("period", "2*pi*sqrt(L/g)", "s", L="m", g="m/s^2")``.
    Needs the optional ``pint`` dependency.
    """
    import math

    import pint

    ureg = pint.UnitRegistry()
    env = {k: 1.0 * ureg(v) for k, v in quantities.items()}
    env.update(pi=math.pi, sqrt=lambda q: q ** 0.5, exp=np.exp, sin=np.sin, cos=np.cos)
    result = eval(expression, {"__builtins__": {}}, env)  # noqa: S307 - caller's own formula
    got = ureg.Quantity(1.0, result.units) if hasattr(result, "units") else ureg.Quantity(1.0)
    ok = got.dimensionality == ureg(expected_units).dimensionality
    return Check(name, bool(ok), f"{expression} has units {got.units:~}, expected {expected_units}")


def all_passed(checks: Iterable[Check]) -> bool:
    return all(c.passed for c in checks)


def report(checks: Iterable[Check]) -> str:
    return "\n".join(f"  [{'ok' if c.passed else 'FAIL'}] {c.name}: {c.detail}" for c in checks)
