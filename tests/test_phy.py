import json
import math
from dataclasses import dataclass

import numpy as np
import pytest

from phy import checks as ck
from phy.models import Model, Quantity, Result, Series, get
from phy.render import Unverified, plot, quick


def test_check_helpers():
    assert ck.close("x", 1.0005, 1.0, rtol=1e-3).passed
    assert not ck.close("x", 1.01, 1.0, rtol=1e-3).passed
    assert ck.conserved("e", np.array([1.0, 1.0 + 1e-9]), rtol=1e-6).passed
    assert not ck.conserved("e", np.array([1.0, 1.1]), rtol=1e-6).passed
    assert ck.non_increasing("e", np.array([3.0, 2.0, 2.0, 1.0])).passed
    assert not ck.non_increasing("e", np.array([3.0, 2.0, 2.5])).passed
    assert ck.converges("c", lambda h: 1.0 + h ** 4, 1e-3, rtol=1e-9).passed
    assert ck.dimensionally("T", "2*pi*sqrt(L/g)", "s", L="m", g="m/s^2").passed
    assert not ck.dimensionally("T", "2*pi*sqrt(L*g)", "s", L="m", g="m/s^2").passed


def test_pendulum_is_verified_and_quantities_are_right():
    r = get("damped_pendulum")().run()
    assert r.verified, ck.report(r.checks)
    q = r.quantities
    assert q["Td"].value == pytest.approx(2.01617, rel=1e-5)
    assert q["tau"].value == pytest.approx(3.19276, rel=1e-5)
    assert q["swing_ratio"].value == pytest.approx(0.531802, rel=1e-5)
    assert r.fmt("{Td:.3f}") == "2.016"


def test_pendulum_parameters_are_validated():
    with pytest.raises(ValueError):
        get("damped_pendulum")(zeta_typo=0.2)


@pytest.mark.parametrize("zeta", [0.0, 0.05, 0.5])
def test_pendulum_verified_across_damping(zeta):
    assert get("damped_pendulum")(zeta=zeta, t_end=10).run().verified


@dataclass(frozen=True)
class _P:
    k: float = 1.0


class _Broken(Model):
    """A deliberately wrong model: claims energy is conserved while it decays."""

    name = "_broken_for_tests"
    title = "broken"
    Params = _P

    def simulate(self):
        t = np.linspace(0, 1, 50)
        return Result(self.name, {"k": self.p.k}, t,
                      {"e": Series(np.exp(-t), "energy", "J")},
                      {"k": Quantity(self.p.k, "", "k")})

    def checks(self, result):
        return [ck.conserved("energy conserved", result.series["e"].values)]


def test_renderer_refuses_unverified_results(tmp_path):
    r = _Broken().run()
    assert not r.verified
    with pytest.raises(Unverified):
        plot(r, ["e"], tmp_path / "x.png")
    out = plot(r, ["e"], tmp_path / "x.png", force=True)
    stamp = json.loads(out.with_suffix(".json").read_text())
    assert stamp["verified"] is False


def test_plot_writes_provenance(tmp_path):
    r = get("damped_pendulum")(t_end=5).run()
    out = plot(r, ["theta", "envelope"], tmp_path / "p.png", notes=["Td={Td:.3f}"])
    stamp = json.loads(out.with_suffix(".json").read_text())
    assert out.exists() and stamp["verified"] is True
    assert stamp["params"]["zeta"] == 0.1 and len(stamp["code_hash"]) == 12


def test_quick_python_and_latex(tmp_path):
    assert quick("exp(-a*t)*cos(3*t)", tmp_path / "a.png", var="t", params={"a": 0.3}).exists()
    assert quick(r"\frac{\sin x}{x}", tmp_path / "b.png", lo=0.1, hi=20).exists()
    with pytest.raises(ValueError):
        quick("a*x", tmp_path / "c.png")


def test_describe_lists_quantities():
    d = get("damped_pendulum").describe()
    assert "Td" in d["quantities"] and "theta" in d["series"]
    assert math.isclose(d["params"]["g"], 9.81)
