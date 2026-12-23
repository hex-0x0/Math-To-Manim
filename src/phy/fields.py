"""Fields on a grid: waves, heat, wave functions, anything with u(x, t) or u(x, y, t).

A :class:`Grid` holds evenly spaced axes and gives 4th-order spatial derivatives.
:mod:`phy.sim` integrates the fields in time next to the ordinary state
variables (the method of lines). Boundaries are ``fixed`` (the edge keeps its
starting value), ``free`` (zero slope) or ``periodic``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BOUNDARIES = ("fixed", "free", "periodic")
OVER = ("integral", "max", "min", "argmax")
#: Grid points per axis: (default, largest) in one and two dimensions.
POINTS = {1: (201, 401), 2: (121, 201)}
MIN_POINTS = 41


def derivative_names(fields, axes) -> set[str]:
    return {f"{f}_{a}{b}" for f in fields for a in axes for b in ("", a)}


@dataclass
class Grid:
    axes: dict[str, np.ndarray]       # "x" and, in 2D, "y"
    boundary: dict[str, str]          # per axis

    @classmethod
    def build(cls, spec: dict, coarse: bool = False) -> "Grid":
        """``coarse`` takes every second point, for the resolution check."""
        names = [a for a in ("x", "y") if a in spec]
        n = int(spec.get("points", POINTS[len(names)][0])) | 1  # odd, so the coarse grid nests
        axes, boundary = {}, {}
        for a in names:
            b = spec.get("boundary", "fixed")
            boundary[a] = b.get(a, "fixed") if isinstance(b, dict) else b
            lo, hi = map(float, spec[a])
            axes[a] = np.linspace(lo, hi, n)
            if boundary[a] == "periodic":
                axes[a] = axes[a][:-1]  # the last point is the first one again
            if coarse:
                axes[a] = axes[a][::2]
        return cls(axes, boundary)

    @property
    def shape(self) -> tuple[int, ...]:
        """Field shape: (nx,) or (ny, nx)."""
        return tuple(len(self.axes[a]) for a in reversed(self.axes))

    def step(self, a: str) -> float:
        return float(self.axes[a][1] - self.axes[a][0])

    def coords(self) -> dict[str, np.ndarray]:
        """Axis arrays shaped to broadcast against a field."""
        if len(self.axes) == 1:
            return dict(self.axes)
        return {"x": self.axes["x"][None, :], "y": self.axes["y"][:, None]}

    def derivative(self, u: np.ndarray, a: str, order: int) -> np.ndarray:
        """d/da or d2/da2 of ``u`` (any leading axes), 4th order in the interior."""
        v = u if a == "x" else np.swapaxes(u, -1, -2)
        kind = self.boundary[a]
        if kind == "periodic":
            left, right = v[..., -2:], v[..., :2]
        else:
            left, right = v[..., 2:0:-1], v[..., -2:-4:-1]  # mirrored: zero slope
            if kind == "fixed":  # odd about the edge value
                left, right = 2 * v[..., :1] - left, 2 * v[..., -1:] - right
        p = np.concatenate([left, v, right], axis=-1)
        h = self.step(a)
        if order == 1:
            d = (p[..., :-4] - 8 * p[..., 1:-3] + 8 * p[..., 3:-1] - p[..., 4:]) / (12 * h)
        else:
            d = (16 * (p[..., 1:-3] + p[..., 3:-1]) - 30 * p[..., 2:-2]
                 - p[..., :-4] - p[..., 4:]) / (12 * h * h)
        return d if a == "x" else np.swapaxes(d, -1, -2)

    def derivatives(self, values: dict[str, np.ndarray], wanted: set[str]) -> dict[str, np.ndarray]:
        out = {}
        for name in wanted:
            f, _, d = name.rpartition("_")
            out[name] = self.derivative(values[f], d[0], len(d))
        return out

    def hold_edges(self, rate: np.ndarray) -> np.ndarray:
        """Zero the rate of change on fixed edges (in place)."""
        if self.boundary["x"] == "fixed":
            rate[..., 0] = rate[..., -1] = 0.0
        if self.boundary.get("y") == "fixed":
            rate[..., 0, :] = rate[..., -1, :] = 0.0
        return rate

    def over(self, kind: str, density: np.ndarray) -> np.ndarray:
        """Reduce (n, *shape) to n numbers: integral, max, min, or x of the maximum."""
        space = tuple(range(1, density.ndim))
        if kind == "max":
            return density.max(axis=space)
        if kind == "min":
            return density.min(axis=space)
        if kind == "argmax":
            line = density if density.ndim == 2 else density.max(axis=1)
            return self.axes["x"][line.argmax(axis=1)]
        out = density
        for a in self.axes:  # x is the last axis, then y
            if self.boundary[a] == "periodic":
                out = out.sum(axis=-1) * self.step(a)
            else:
                out = np.trapezoid(out, dx=self.step(a), axis=-1)
        return out

    def probe(self, values: np.ndarray, point: list[float]) -> np.ndarray:
        """``values`` (n, *shape) at one point, linearly interpolated."""
        out = values
        for a, where in zip(self.axes, point):
            ax = self.axes[a]
            s = float(np.clip((where - ax[0]) / self.step(a), 0, len(ax) - 1))
            k = min(int(s), len(ax) - 2)
            out = out[..., k] * (1 - (s - k)) + out[..., k + 1] * (s - k)
        return out


@dataclass
class Space:
    """Solved fields: each array is (n times, *grid.shape)."""

    grid: Grid
    values: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.grid.shape

    def over(self, kind: str, values: np.ndarray) -> np.ndarray:
        return self.grid.over(kind, values)

    def env(self, scalars: dict[str, Any], used: str) -> dict[str, Any]:
        """Names for an expression over the grid: time series are reshaped to broadcast."""
        tail = (1,) * len(self.grid.shape)
        out = {k: (np.asarray(v).reshape(-1, *tail) if np.ndim(v) else v)
               for k, v in scalars.items()}
        wanted = names_in(used) & derivative_names(self.values, self.grid.axes)
        return out | self.grid.coords() | self.values | self.grid.derivatives(self.values, wanted)


def names_in(text: Any) -> set[str]:
    return set(re.findall(r"[A-Za-z_]\w*", str(text)))


def check_grid(grid: Any) -> list[str]:
    if not isinstance(grid, dict) or "x" not in grid:
        return ['sim.grid must give {"x": [lo, hi]} (and "y" for two dimensions)']
    errors = []
    for a in ("x", "y"):
        if a in grid:
            r = grid[a]
            if not (isinstance(r, list) and len(r) == 2
                    and all(isinstance(v, (int, float)) for v in r) and r[0] < r[1]):
                errors.append(f"sim.grid.{a} must be [lo, hi] numbers")
    most = POINTS[2 if "y" in grid else 1][1]
    n = grid.get("points", most)
    if not isinstance(n, int) or not MIN_POINTS <= n <= most:
        errors.append(f"sim.grid.points must be a whole number from {MIN_POINTS} to {most}")
    b = grid.get("boundary", "fixed")
    for kind in (b.values() if isinstance(b, dict) else [b]):
        if kind not in BOUNDARIES:
            errors.append(f"sim.grid.boundary must be one of {BOUNDARIES}")
    return errors
