"""Prompt profiles: which charter and which stage chain a run uses.

- ``math`` (default): the Mythos Cinematic Charter and the six-stage
  explanation chain (:mod:`mythos.stages`). Unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from mythos.charters import math_profile as _math

DEFAULT_PROFILE = "math"


@dataclass(frozen=True)
class Profile:
    name: str
    charter: str
    summary: str


PROFILES: dict[str, Profile] = {
    "math": Profile("math", _math.CHARTER, _math.SUMMARY),
}

PROFILE_NAMES: tuple[str, ...] = tuple(PROFILES)


def get_profile(name: str | None) -> Profile:
    """The profile called ``name`` (None means the default)."""
    key = (name or DEFAULT_PROFILE).strip().lower()
    try:
        return PROFILES[key]
    except KeyError:
        raise ValueError(
            f"unknown profile {name!r}; choose one of: {', '.join(PROFILE_NAMES)}") from None
