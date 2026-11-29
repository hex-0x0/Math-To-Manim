"""The model interface: parameters in, arrays and named quantities out, plus checks.

A model never draws anything. Renderers (matplotlib here, Manim components in
the Math-To-Manim lesson profile) only consume a :class:`Result`, and every
number they show comes from ``Result.quantities``, so nothing on screen is
typed by hand.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from phy.checks import Check, all_passed

REGISTRY: dict[str, type["Model"]] = {}


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str
    description: str

    def __format__(self, spec: str) -> str:
        return format(self.value, spec or ".4g")


@dataclass(frozen=True)
class Series:
    """One curve on the shared time axis."""

    values: np.ndarray
    label: str
    unit: str = ""


@dataclass
class Result:
    model: str
    params: dict[str, float]
    t: np.ndarray
    series: dict[str, Series]
    quantities: dict[str, Quantity]
    checks: list[Check] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return bool(self.checks) and all_passed(self.checks)

    def fmt(self, template: str) -> str:
        """Fill ``{name:.3f}`` placeholders from the quantities (and params)."""
        values = {k: q.value for k, q in self.quantities.items()} | self.params
        return template.format(**values)

    def stamp(self) -> dict[str, Any]:
        """Provenance for an output file: what made it and whether it was checked."""
        return {
            "model": self.model,
            "params": self.params,
            "code_hash": model_code_hash(REGISTRY[self.model]),
            "verified": self.verified,
            "checks": [c.to_dict() for c in self.checks],
            "quantities": {k: dataclasses.asdict(q) for k, q in self.quantities.items()},
        }


def model_code_hash(cls: type) -> str:
    source = inspect.getsource(inspect.getmodule(cls))
    return hashlib.sha256(source.encode()).hexdigest()[:12]


class Model:
    """Subclass, set ``name``/``title``/``Params``, implement ``simulate`` and ``checks``."""

    name: ClassVar[str]
    title: ClassVar[str]
    summary: ClassVar[str] = ""
    Params: ClassVar[type]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if getattr(cls, "name", None):
            REGISTRY[cls.name] = cls

    def __init__(self, **overrides: float):
        known = {f.name for f in dataclasses.fields(self.Params)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                             f"known: {sorted(known)}")
        self.p = self.Params(**overrides)

    def simulate(self) -> Result:
        raise NotImplementedError

    def checks(self, result: Result) -> list[Check]:
        raise NotImplementedError

    def run(self, *, check: bool = True) -> Result:
        result = self.simulate()
        if check:
            result.checks = self.checks(result)
        return result

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """What a planner (human or model) needs: parameters and outputs."""
        defaults = cls.Params()
        probe = cls().simulate()
        return {
            "name": cls.name,
            "title": cls.title,
            "summary": cls.summary,
            "params": {f.name: getattr(defaults, f.name) for f in dataclasses.fields(cls.Params)},
            "series": {k: {"label": s.label, "unit": s.unit} for k, s in probe.series.items()},
            "quantities": {k: {"unit": q.unit, "description": q.description}
                           for k, q in probe.quantities.items()},
        }


def get(name: str) -> type[Model]:
    from phy import models  # noqa: F401 - registers the built-in models

    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"no model {name!r}; available: {sorted(REGISTRY)}") from None


def describe_all() -> str:
    from phy import models  # noqa: F401

    return json.dumps([REGISTRY[k].describe() for k in sorted(REGISTRY)], indent=1)
