"""Damped pendulum: theta'' + 2 zeta w0 theta' + w0^2 sin(theta) = 0, released from rest."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipk

from phy import checks as ck
from phy.models.base import Model, Quantity, Result, Series


@dataclass(frozen=True)
class PendulumParams:
    L: float = 1.0        # m
    g: float = 9.81       # m/s^2
    zeta: float = 0.1     # damping ratio
    theta0: float = 0.3   # rad, released from rest
    t_end: float = 20.0   # s
    fps: float = 200.0    # output samples per second


def integrate(p: PendulumParams, *, zeta: float | None = None, theta0: float | None = None,
              linear: bool = False, rtol: float = 1e-11) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, theta, omega) from a high-accuracy adaptive integrator."""
    zeta = p.zeta if zeta is None else zeta
    theta0 = p.theta0 if theta0 is None else theta0
    w0 = math.sqrt(p.g / p.L)
    restoring = (lambda th: th) if linear else np.sin

    def rhs(_t, y):
        return [y[1], -2 * zeta * w0 * y[1] - w0 ** 2 * restoring(y[0])]

    t = np.linspace(0.0, p.t_end, int(p.t_end * p.fps) + 1)
    sol = solve_ivp(rhs, (0.0, p.t_end), [theta0, 0.0], t_eval=t, method="DOP853",
                    rtol=rtol, atol=rtol * 1e-2)
    return t, sol.y[0], sol.y[1]


def linear_exact(t: np.ndarray, *, w0: float, zeta: float, theta0: float) -> np.ndarray:
    """Exact small-angle solution released from rest, for any damping ratio."""
    if zeta < 1:
        wd = w0 * math.sqrt(1 - zeta ** 2)
        return theta0 * np.exp(-zeta * w0 * t) * (
            np.cos(wd * t) + zeta / math.sqrt(1 - zeta ** 2) * np.sin(wd * t))
    if zeta == 1:
        return theta0 * (1 + w0 * t) * np.exp(-w0 * t)
    root = math.sqrt(zeta ** 2 - 1)
    s_slow, s_fast = w0 * (zeta - root), w0 * (zeta + root)
    return theta0 / (s_fast - s_slow) * (s_fast * np.exp(-s_slow * t) - s_slow * np.exp(-s_fast * t))


def energy(theta: np.ndarray, omega: np.ndarray, p: PendulumParams) -> np.ndarray:
    """Mechanical energy per unit mass, J/kg (zero at rest at the bottom)."""
    return 0.5 * p.L ** 2 * omega ** 2 + p.g * p.L * (1 - np.cos(theta))


def upward_crossings(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Times where x crosses zero going up, linearly interpolated."""
    i = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    return t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i])


def peaks(x: np.ndarray) -> np.ndarray:
    i = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    return x[i]


class DampedPendulum(Model):
    name = "damped_pendulum"
    title = "Damped pendulum"
    summary = ("Pendulum with linear drag released from rest. Compares the true (nonlinear) "
               "motion with the small-angle solution, its decaying envelope and energy, and "
               "the critically damped (zeta=1) and overdamped (zeta=2) cases.")
    Params = PendulumParams

    def simulate(self) -> Result:
        p = self.p
        w0 = math.sqrt(p.g / p.L)
        t, theta, omega = integrate(p)
        series = {
            "theta": Series(theta, "true motion (nonlinear)", "rad"),
            "theta_small": Series(linear_exact(t, w0=w0, zeta=p.zeta, theta0=p.theta0),
                                  "small-angle solution", "rad"),
            "difference": Series(theta - linear_exact(t, w0=w0, zeta=p.zeta, theta0=p.theta0),
                                 "true minus small-angle", "rad"),
            "envelope": Series(p.theta0 * np.exp(-p.zeta * w0 * t), "envelope", "rad"),
            "energy": Series(energy(theta, omega, p), "energy per kg", "J/kg"),
            "energy_envelope": Series(energy(np.array([p.theta0]), np.array([0.0]), p)[0]
                                      * np.exp(-2 * p.zeta * w0 * t),
                                      "energy envelope", "J/kg"),
            "theta_critical": Series(linear_exact(t, w0=w0, zeta=1.0, theta0=p.theta0),
                                     "critically damped ($\\zeta=1$)", "rad"),
            "theta_over": Series(linear_exact(t, w0=w0, zeta=2.0, theta0=p.theta0),
                                 "overdamped ($\\zeta=2$)", "rad"),
        }
        stretch = 2 * ellipk(math.sin(p.theta0 / 2) ** 2) / math.pi
        q = {
            "w0": Quantity(w0, "rad/s", "natural angular frequency sqrt(g/L)"),
            "T0": Quantity(2 * math.pi / w0, "s", "undamped small-angle period"),
            "period_stretch": Quantity(stretch, "", "exact undamped period at theta0 / T0 "
                                                    "(elliptic integral; ~1 + theta0^2/16)"),
            "T_large": Quantity(stretch * 2 * math.pi / w0, "s",
                                "exact undamped period at amplitude theta0"),
            "theta0_deg": Quantity(math.degrees(p.theta0), "deg", "release angle in degrees"),
            "E0": Quantity(series["energy"].values[0], "J/kg", "initial energy per kg"),
        }
        if p.zeta < 1:
            wd = w0 * math.sqrt(1 - p.zeta ** 2)
            delta = 2 * math.pi * p.zeta / math.sqrt(1 - p.zeta ** 2)
            q |= {
                "wd": Quantity(wd, "rad/s", "damped angular frequency"),
                "Td": Quantity(2 * math.pi / wd, "s", "damped period"),
                "log_dec": Quantity(delta, "", "logarithmic decrement per swing"),
                "swing_ratio": Quantity(math.exp(-delta), "", "fraction of the swing ANGLE (amplitude) kept after each full period; not height or energy"),
                "energy_ratio": Quantity(math.exp(-2 * delta), "", "fraction of the ENERGY, and so of the bob's highest point above the bottom, kept after each full period"),
            }
            if p.zeta > 0:
                q["tau"] = Quantity(1 / (p.zeta * w0), "s", "amplitude e-folding time")
                q["tau_E"] = Quantity(1 / (2 * p.zeta * w0), "s", "energy e-folding time")
            crossings = upward_crossings(t, theta)
            if len(crossings) >= 2:
                q["T_measured"] = Quantity(float(np.mean(np.diff(crossings[:2]))), "s",
                                           "first measured period of the true motion")
        return Result(self.name, dict(vars(p)), t, series, q)

    def checks(self, result: Result) -> list[ck.Check]:
        p = self.p
        w0 = math.sqrt(p.g / p.L)
        out = [ck.dimensionally("period has units of time", "2*pi*sqrt(L/g)", "s",
                                L="m", g="m/s^2")]

        # The integrator and the closed-form solution agree on the linear equation.
        for z in (p.zeta, 1.0, 2.0):
            t, th, _ = integrate(p, zeta=z, linear=True)
            out.append(ck.close_series(
                f"closed form solves the linear equation (zeta={z:g})", th,
                linear_exact(t, w0=w0, zeta=z, theta0=p.theta0), atol=1e-8 * p.theta0))

        # Small swings: the true motion approaches the small-angle solution.
        small = 0.01
        t, th, _ = integrate(p, theta0=small)
        out.append(ck.close_series(
            "true motion -> small-angle solution as theta0 -> 0", th,
            linear_exact(t, w0=w0, zeta=p.zeta, theta0=small), atol=1e-3 * small))

        # Without drag, energy is conserved; with drag it only decreases.
        t, th, om = integrate(p, zeta=0.0)
        out.append(ck.conserved("energy conserved without drag", energy(th, om, p), rtol=1e-8))
        out.append(ck.non_increasing("energy never increases with drag",
                                     result.series["energy"].values))

        q = result.quantities
        if "Td" in q:
            t, th, _ = integrate(p, linear=True)
            periods = np.diff(upward_crossings(t, th))
            if len(periods):
                out.append(ck.close("measured period = 2 pi / w_d (linear)",
                                    float(np.mean(periods)), q["Td"].value, rtol=1e-6))
            amps = peaks(th)
            if len(amps) >= 3:
                out.append(ck.close("peak-to-peak ratio = exp(-log decrement)",
                                    float(np.mean(amps[1:4] / amps[0:3])),
                                    q["swing_ratio"].value, rtol=1e-4))

        # Large swings without drag: the period matches the exact elliptic-integral result.
        t, th, _ = integrate(p, zeta=0.0)
        periods = np.diff(upward_crossings(t, th))
        if len(periods):
            out.append(ck.close("undamped large-swing period = 4K(sin(theta0/2))/w0",
                                float(np.mean(periods)), q["T_large"].value, rtol=1e-6))

        out.append(ck.converges(
            "result does not depend on solver tolerance",
            lambda tol: float(integrate(p, rtol=tol)[1][-1]) + 1.0, 1e-9, rtol=1e-7))
        return out


def bob_xy(result: Result, key: str = "theta") -> tuple[np.ndarray, np.ndarray]:
    """Bob position (pivot at the origin, y up) for a picture of the swing."""
    L = result.params["L"]
    th = result.series[key].values
    return L * np.sin(th), -L * np.cos(th)


DampedPendulum.rig = staticmethod(bob_xy)
#: What the swing looks like (see phy.scene): pivot, rod and bob, from the theta series.
DampedPendulum.scene = {
    "items": [
        {"type": "anchor", "at": [0, 0]},
        {"type": "rod", "from": [0, 0], "to": ["L*sin(theta)", "-L*cos(theta)"]},
        {"type": "particle", "at": ["L*sin(theta)", "-L*cos(theta)"], "color": "blue",
         "size": "l", "trail": 0.8},
    ],
}
