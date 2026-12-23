"""Many alike bodies: gases, diffusing particles, star clusters, coupled chains.

Every body has the same state variables and equations; each starts from its own
random numbers (fixed by a seed, so a run repeats exactly). Bodies may act on
each other through ``pair`` sums and be pushed about by ``noise``.

Names in a swarm's expressions: its own state, the simulation's parameters,
state and ``t``, the pair sums, and ``i`` (0 to N-1) and ``N``. Initial values
may also use ``u1``..``u4`` (uniform in [0, 1]) and ``g1``..``g4`` (standard
normal), drawn once per body. A pair expression describes the effect of body j
on body i: ``d_x`` is x of j minus x of i, and it is summed over every other j.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

OVER = ("mean", "sum", "max", "min", "std")
MAX_COUNT, MAX_PAIR_COUNT = 1000, 200
RANDOM = tuple(f"{kind}{k}" for kind in "ug" for k in range(1, 5))
KEYS = {"count", "seed", "state", "equations", "pair", "noise"}


def reserved(swarm: dict) -> list[str]:
    """Names a swarm takes: nothing else in the simulation may use them."""
    state = list(swarm.get("state") or {})
    return [*state, *(swarm.get("pair") or {}), *(f"d_{s}" for s in state), "i", "N", *RANDOM]


def check_swarm(swarm: Any, initial: Callable, need: Callable) -> list[str]:
    """Problems with a swarm; ``need`` records those of single expressions."""
    if not isinstance(swarm, dict) or not isinstance(swarm.get("state"), dict) \
            or not swarm["state"]:
        return ["sim.swarm.state must name each body's state variables"]
    errors = []
    parts = {key: swarm.get(key) or {} for key in ("equations", "pair", "noise")}
    if not all(isinstance(p, dict) for p in parts.values()) or not set(swarm) <= KEYS:
        return [f"sim.swarm may have only {sorted(KEYS)}, with equations, pair and noise as objects"]
    state = set(swarm["state"])
    most = MAX_PAIR_COUNT if parts["pair"] else MAX_COUNT
    count = swarm.get("count")
    if not isinstance(count, int) or not 2 <= count <= most:
        errors.append(f"sim.swarm.count must be a whole number from 2 to {most}")
    if not isinstance(swarm.get("seed", 1), int):
        errors.append("sim.swarm.seed must be a whole number")
    if set(parts["equations"]) != state:
        errors.append(f"sim.swarm.equations must give d/dt for exactly {sorted(state)}")
    if not set(parts["noise"]) <= state:
        errors.append(f"sim.swarm.noise may only name {sorted(state)}")
    body = {"i", "N"}
    for name, value in swarm["state"].items():
        need(f"sim.swarm.state.{name}", initial(value), "params", body | set(RANDOM))
    for name, text in parts["pair"].items():
        need(f"sim.swarm.pair.{name}", text, "now", {f"d_{s}" for s in state} | {"N"})
    for key in ("equations", "noise"):
        for name, text in parts[key].items():
            need(f"sim.swarm.{key}.{name}", text, "now", state | body | set(parts["pair"]))
    return errors


@dataclass
class Swarm:
    """Compiled equations for one swarm."""

    names: list[str]
    count: int
    start: np.ndarray                        # (variables, bodies)
    equations: list[tuple]                   # (function, names it uses) per variable
    noise: dict[int, tuple]                  # variable index -> the same
    pair: dict[str, int]                     # name -> place in what ``effects`` returns
    effects: tuple | None                    # (function for all pair terms, names it uses)

    @classmethod
    def build(cls, spec: dict, params: dict[str, float], outer: set[str], compile_expr: Callable,
              initial: Callable) -> "Swarm":
        names, n = list(spec["state"]), int(spec["count"])
        rng = np.random.default_rng(int(spec.get("seed", 1)))
        draws = {r: (rng.random(n) if r[0] == "u" else rng.standard_normal(n)) for r in RANDOM}
        env = params | draws | {"i": np.arange(n, dtype=float), "N": float(n)}
        start = []
        for name in names:
            fn, used = compile_expr(initial(spec["state"][name]), set(env))
            start.append(np.broadcast_to(np.asarray(fn(*[env[u] for u in used]), float), (n,)))
        terms = spec.get("pair") or {}
        pair = {name: k for k, name in enumerate(terms)}
        # Together, so a distance used by several terms is worked out once.
        effects = (compile_expr(list(terms.values()), outer | {f"d_{s}" for s in names} | {"N"})
                   if terms else None)
        body = outer | set(names) | {"i", "N"} | set(pair)
        noise = {names.index(k): compile_expr(v, body) for k, v in (spec.get("noise") or {}).items()}
        return cls(names, n, np.array(start), [compile_expr(spec["equations"][k], body)
                                               for k in names], noise, pair, effects)

    def env(self, outer: dict[str, Any], values: np.ndarray) -> dict[str, Any]:
        """Every name an equation may use at one moment."""
        env = (outer | dict(zip(self.names, values))
               | {"i": np.arange(self.count, dtype=float), "N": float(self.count)})
        if self.effects:
            fn, used = self.effects
            known = env | {f"d_{s}": v[None, :] - v[:, None]
                           for s, v in zip(self.names, values) if f"d_{s}" in used}
            results = fn(*[known[u] for u in used])
            for name, k in self.pair.items():
                effect = np.array(np.broadcast_to(results[k], (self.count, self.count)), float)
                np.fill_diagonal(effect, 0.0)  # a body does not act on itself
                env[name] = effect.sum(axis=1)
        return env

    def rates(self, env: dict[str, Any]) -> np.ndarray:
        return np.array([np.broadcast_to(fn(*[env[u] for u in used]), (self.count,))
                         for fn, used in self.equations], dtype=float)

    def kick(self, env: dict[str, Any], steps: np.ndarray) -> np.ndarray:
        """Random displacement for Brownian increments ``steps`` (variables, bodies)."""
        out = np.zeros_like(steps)
        for k, (fn, used) in self.noise.items():
            out[k] = fn(*[env[u] for u in used]) * steps[k]
        return out


@dataclass
class Crowd:
    """A solved swarm. Stands in for :class:`phy.fields.Space` wherever an expression is
    evaluated over bodies instead of grid points: each array is (n times, bodies)."""

    swarm: Swarm
    values: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int]:
        return (self.swarm.count,)

    @property
    def grid(self):
        return SimpleNamespace(shape=self.shape, axes={})

    def env(self, scalars: dict[str, Any], used: str) -> dict[str, Any]:
        from phy.fields import names_in

        out = {k: (np.asarray(v)[:, None] if np.ndim(v) else v) for k, v in scalars.items()}
        out |= self.values | {"i": np.arange(self.swarm.count, dtype=float),
                              "N": float(self.swarm.count)}
        if names_in(used) & set(self.swarm.pair):
            moments = len(next(iter(self.values.values())))
            sums = {name: np.empty((moments, self.swarm.count)) for name in self.swarm.pair}
            for k in range(moments):
                now = {key: (v[k] if np.ndim(v) else v) for key, v in scalars.items()}
                env = self.swarm.env(now, np.array([self.values[s][k] for s in self.swarm.names]))
                for name in sums:
                    sums[name][k] = env[name]
            out |= sums
        return out

    def over(self, kind: str, values: np.ndarray) -> np.ndarray:
        return getattr(np, kind)(values, axis=1)

    def body(self, k: int) -> dict[str, np.ndarray]:
        """One body's state over time."""
        return {name: v[:, k] for name, v in self.values.items()}
