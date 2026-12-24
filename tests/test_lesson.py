"""Ask runs: plan validation across levels, number filling, and climbing without Manim."""

import json
import math
import re
from pathlib import Path

import pytest

pytest.importorskip("phy")

from mythos.lesson import plan as plan_mod  # noqa: E402
from mythos.lesson.runner import AskRunner, model_catalog, next_level  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "plans" / "damped_pendulum.json"

GOOD = {
    "title": "t", "claim": "c", "model": "damped_pendulum", "params": {"zeta": 0.1},
    "answer": {"text": "Drag takes energy. Each swing keeps {swing_ratio:.0%} of its angle.",
               "equation": "\\ddot\\theta = 0", "numbers": ["Td", "swing_ratio"]},
    "figure": {"series": ["theta", "envelope"], "t_max": 10, "notes": ["T_d = {Td:.3f} s"]},
    "gif": {"t_max": 3, "speed": 1},
    "video": [{"kind": "rig", "series": "theta", "t_max": 6}],
    "beats": [
        {"kind": "headline", "text": "Why does it stop?"},
        {"kind": "plot", "series": ["theta", "envelope"], "t_max": 10,
         "marks": [{"t": "{tau}", "label": "tau = {tau:.2f} s"}], "caption": "Peaks shrink."},
        {"kind": "value", "text": "Keeps {swing_ratio:.0%} of its angle"},
        {"kind": "rig", "series": "theta", "t_max": 6},
    ],
}

SYMBOLIC = {
    "title": "sinc", "claim": "c", "model": None,
    "answer": {"text": "The sinc function wiggles and decays like one over x."},
    "figure": {"expression": "sin(a*x)/x", "var": "x", "range": [0.1, 20], "params": {"a": 1},
               "title": "The sinc function", "x_label": "x", "y_label": "sin(x)/x"},
    "gif": None,
    "video": None,
    "beats": [{"kind": "equation", "latex": ["\\frac{\\sin x}{x}"]}],
}


@pytest.fixture(scope="module")
def meta():
    return model_catalog()[1]["damped_pendulum"]


def test_good_plans_pass(meta):
    assert plan_mod.validate(GOOD, meta) == []
    assert plan_mod.validate(json.loads(EXAMPLE.read_text()), meta) == []
    assert plan_mod.validate(SYMBOLIC, None) == []


@pytest.mark.parametrize("beat, problem", [
    ({"kind": "value", "text": "Period is 2.016 s"}, "typed number"),
    ({"kind": "value", "text": "Period is {nope:.2f} s"}, "names no model quantity"),
    ({"kind": "value", "text": "Period is {Td:.2q} s"}, "bad format"),
    ({"kind": "plot", "series": ["missing"]}, "not in"),
    ({"kind": "plot", "series": ["theta"], "marks": [{"t": 2, "label": "x"}]}, "placeholder"),
    ({"kind": "dance"}, "kind must be"),
])
def test_bad_beats_are_named(meta, beat, problem):
    plan = {**GOOD, "beats": [beat]}
    assert any(problem in e for e in plan_mod.validate(plan, meta))


@pytest.mark.parametrize("change, problem", [
    ({"answer": None}, "answer.text is required"),
    ({"answer": {"text": "The period is 2.016 s."}}, "typed number"),
    ({"answer": {"text": "ok", "numbers": ["mass"]}}, "not a model quantity"),
    ({"answer": {"text": "word " * 200}}, "words"),
    ({"figure": {"series": ["nope"]}}, "not in"),
    ({"figure": {"series": ["theta", "energy"]}}, "mix units"),
    ({"figure": {"series": ["energy"], "log": "yes"}}, "log must be true or false"),
    ({"gif": "loop"}, "gif must be an object"),
    ({"video": [{"kind": "headline", "text": "x"}] * 3}, "limit is 2"),
    ({"params": {"mass": 2}}, "not a parameter"),
    ({"beats": [{"kind": "headline", "text": "x"}] * 9}, "limit is 8"),
])
def test_bad_levels_are_named(meta, change, problem):
    errors = plan_mod.validate({**GOOD, **change}, meta)
    assert any(problem in e for e in errors), errors


def test_numbers_are_ignored_without_a_model():
    answer = {**SYMBOLIC["answer"], "numbers": ["Alfven speed v_A"]}
    assert plan_mod.validate({**SYMBOLIC, "answer": answer}, None) == []


def test_symbolic_plot_needs_labels():
    figure = {k: v for k, v in SYMBOLIC["figure"].items() if k != "y_label"}
    errors = plan_mod.validate({**SYMBOLIC, "figure": figure}, None)
    assert any("y_label is required" in e for e in errors)


def test_symbolic_expression_needs_values():
    figure = {**SYMBOLIC["figure"], "expression": "sin(b*x)/x"}
    assert any("unknown name" in e for e in plan_mod.validate({**SYMBOLIC, "figure": figure}, None))


@pytest.mark.parametrize("expression", [
    "__import__('os').system('true')", "x.real", "lambda: 1", "exec(1)", "x[0]"])
def test_unsafe_expressions_are_refused(expression):
    figure = {**SYMBOLIC["figure"], "expression": expression}
    assert plan_mod.validate({**SYMBOLIC, "figure": figure}, None)


def test_a_gif_needs_something_that_moves():
    errors = plan_mod.validate({**SYMBOLIC, "gif": {"t_max": 3}}, None)
    assert any("needs a model or sim" in e for e in errors)


def test_fill_uses_computed_values():
    filled = plan_mod.fill(GOOD, {"tau": 3.19276, "swing_ratio": 0.5318, "Td": 2.0161})
    assert filled["beats"][1]["marks"][0] == {"t": 3.19276, "label": "tau = 3.19 s"}
    assert filled["beats"][2]["text"] == "Keeps 53% of its angle"
    assert filled["answer"]["text"].endswith("keeps 53% of its angle.")
    assert filled["figure"]["notes"] == ["T_d = 2.016 s"]


def _runner(tmp_path, replies):
    prompts = []

    def fake_model(prompt, **_):
        prompts.append(prompt)
        return replies[len(prompts) - 1]

    return AskRunner(runs_dir=tmp_path, run_model=fake_model, log=lambda _: None), prompts


def test_ask_text_is_one_call_and_checked(tmp_path):
    runner, prompts = _runner(tmp_path, [json.dumps(GOOD)])
    run_dir, manifest = runner.ask("why does a pendulum stop")
    assert len(prompts) == 1 and "damped_pendulum" in prompts[0]
    assert list(manifest["outputs"]) == ["text"] and next_level(manifest) == "plot"
    answer = (run_dir / "answer.md").read_text()
    assert "keeps 53% of its angle" in answer and "| `Td` |" in answer
    assert "**Checked:** 11/11" in answer
    assert json.loads((run_dir / "checks.json").read_text())["verified"] is True


def test_more_climbs_without_a_model_call(tmp_path):
    runner, prompts = _runner(tmp_path, [json.dumps(GOOD)])
    run_dir, _ = runner.ask("q")
    manifest = runner.more(run_dir)
    assert list(manifest["outputs"]) == ["text", "plot"]
    assert (run_dir / "figure.png").exists()
    assert json.loads((run_dir / "figure.json").read_text())["verified"] is True
    manifest = runner.more(run_dir, to="gif")
    assert (run_dir / "anim.gif").exists() and next_level(manifest) == "video"
    assert len(prompts) == 1


def test_symbolic_plan_is_marked_unchecked_and_skips_missing_levels(tmp_path):
    runner, _ = _runner(tmp_path, [])
    run_dir, manifest = runner.ask("sinc", plan=SYMBOLIC, to="plot")
    assert "**Unchecked:**" in (run_dir / "answer.md").read_text()
    assert json.loads((run_dir / "figure.json").read_text())["verified"] is None
    manifest = runner.more(run_dir, to="video")  # gif and video are null: nothing renders
    assert manifest["skipped"] == ["gif", "video"] and next_level(manifest) == "explainer"


def test_runner_sends_a_bad_plan_back_once(tmp_path):
    bad = {**GOOD, "beats": [{"kind": "value", "text": "T is 2.016 s"}]}
    runner, prompts = _runner(tmp_path, [json.dumps(bad), json.dumps(GOOD)])
    runner.ask("q")
    assert len(prompts) == 2 and "typed number" in prompts[1]


# --------------------------------------------------------------------- #
# Simulated physics: a spec instead of a phy model                      #
# --------------------------------------------------------------------- #

SPRING = {
    "title": "A mass on a spring",
    "params": {"k": {"value": 4.0, "unit": "N/m", "description": "stiffness"},
               "m": {"value": 1.0, "unit": "kg", "description": "mass"},
               "x0": {"value": 1.0, "unit": "m", "description": "release point"}},
    "state": {"x": "x0", "v": 0},
    "equations": {"x": "v", "v": "-k/m*x"},
    "derived": {"E": {"expr": "m*v**2/2 + k*x**2/2", "label": "energy", "unit": "J"}},
    "quantities": {"T_sim": {"expr": "x", "reduce": "period", "unit": "s",
                             "description": "measured period"},
                   "T_theory": {"expr": "2*pi*sqrt(m/k)", "unit": "s",
                                "description": "period from theory"}},
    "checks": {"invariants": [{"name": "energy is conserved", "expr": "E", "rtol": 1e-6}],
               "expect": [{"name": "period matches", "value": "T_sim", "equals": "T_theory",
                           "rtol": 0.005}]},
    "t_end": 8,
}
SPRING_SCENE = {"items": [
    {"type": "anchor", "at": [-2, 0]},
    {"type": "spring", "from": [-2, 0], "to": ["x", 0]},
    {"type": "particle", "at": ["x", 0], "size": "l", "label": "m"},
    {"type": "arrow", "from": ["x", 0.4], "vector": ["-k*x", 0], "scale": 0.1, "color": "red"},
    {"type": "text", "at": [-2, -1], "text": "E = {E:.3f} J"},
]}
SIM_PLAN = {
    "title": "Why a spring oscillates", "claim": "c", "model": None, "params": {},
    "sim": SPRING, "scene": SPRING_SCENE,
    "answer": {"text": "The period is {T_sim:.3f} s.", "numbers": ["T_sim", "T_theory"]},
    "figure": {"series": ["x"], "notes": ["T = {T_sim:.2f} s"]},
    "gif": {"t_max": 2, "speed": 1},
    "video": [{"kind": "sim", "t_max": 4, "caption": "Watch it swing."}],
    "beats": [{"kind": "headline", "text": "Why does a spring bounce?"},
              {"kind": "sim", "t_max": 6, "caption": "Pulled back, every time."}],
}


def test_sim_plan_passes_and_measures_the_period():
    from phy.sim import run

    assert plan_mod.validate(SIM_PLAN, None) == []
    result = run(SPRING)
    assert result.verified, [c for c in result.checks if not c.passed]
    assert result.quantities["T_sim"].value == pytest.approx(3.14159, rel=1e-4)


def test_a_wrong_theory_fails_the_sim():
    from phy.sim import run

    wrong = {**SPRING, "quantities": {**SPRING["quantities"],
                                      "T_theory": {"expr": "pi*sqrt(m/k)", "unit": "s"}}}
    result = run(wrong)
    assert not result.verified
    assert any(not c.passed and c.name == "period matches" for c in result.checks)


@pytest.mark.parametrize("change, problem", [
    ({"scene": None}, "scene is required"),
    ({"sim": {**SPRING, "equations": {"x": "v"}}}, "d/dt for exactly"),
    ({"sim": {**SPRING, "state": {"x": "x0.real", "v": 0}}}, "only numbers"),
    ({"sim": {**SPRING, "checks": {}}}, "at least one"),
    ({"scene": {"items": [{"type": "particle", "at": ["y", 0]}]}}, "unknown name"),
    ({"scene": {"items": [{"type": "blob", "at": [0, 0]}]}}, "type must be"),
    ({"model": "damped_pendulum"}, "not both"),
])
def test_bad_sims_are_named(change, problem):
    errors = plan_mod.validate({**SIM_PLAN, **change}, None)
    assert any(problem in e for e in errors), errors


def test_sim_runs_to_a_gif_of_the_system(tmp_path):
    runner, _ = _runner(tmp_path, [])
    run_dir, manifest = runner.ask("spring", plan=SIM_PLAN, to="gif")
    assert "**Simulated:** 5/5 checks passed" in (run_dir / "answer.md").read_text()
    stamp = json.loads((run_dir / "anim.json").read_text())
    assert stamp["kind"] == "scene animation" and stamp["verified"] is True
    lesson = json.loads((run_dir / "lesson.json").read_text())
    assert [i["type"] for i in lesson["model_meta"]["scene"]["items"]] == \
        ["anchor", "spring", "particle", "arrow", "text"]
    import numpy as np

    data = np.load(run_dir / "data.npz")
    assert data["scene.2.at_x"][0] == pytest.approx(1.0) and "scene.4.text" in data


def test_pendulum_gif_shows_the_pendulum(tmp_path):
    runner, _ = _runner(tmp_path, [json.dumps(GOOD)])
    run_dir, _ = runner.ask("q", to="gif")
    lesson = json.loads((run_dir / "lesson.json").read_text())
    assert [i["type"] for i in lesson["model_meta"]["scene"]["items"]] == \
        ["anchor", "rod", "particle"]


def test_log_figure_plots_magnitudes(tmp_path):
    plan = {**SIM_PLAN, "figure": {"series": ["x"], "log": True}}
    assert plan_mod.validate(plan, None) == []
    runner, _ = _runner(tmp_path, [])
    run_dir, _ = runner.ask("spring", plan=plan, to="plot")
    assert (run_dir / "figure.png").exists()


def test_huge_powers_parse_without_evaluating():
    import time

    from phy.sim import parse

    start = time.time()
    parse("9**9**9", set())
    assert time.time() - start < 1.0


def test_a_quantity_that_cannot_be_measured_blocks_the_render():
    from phy.sim import run

    short = {**SPRING, "t_end": 1.0,
             "checks": {"invariants": SPRING["checks"]["invariants"]}}  # under one period
    result = run(short)
    failed = [c.name for c in result.checks if not c.passed]
    assert failed == ["every quantity is a finite number"]


DOUBLE_PENDULUM = {
    "title": "Double pendulum",
    "params": {"g": {"value": 9.81, "unit": "m/s^2", "description": "gravity"}},
    "state": {"a": {"initial": 2.0, "label": "upper angle", "unit": "rad"}, "b": 2.5,
              "p": 0, "q": 0},
    "equations": {
        "a": "p", "b": "q",
        "p": "(-g*(3*sin(a) + sin(a - 2*b)) - 2*sin(a - b)*(q**2 + p**2*cos(a - b)))"
             " / (3 - cos(2*a - 2*b))",
        "q": "(2*sin(a - b)*(2*p**2 + 2*g*cos(a) + q**2*cos(a - b))) / (3 - cos(2*a - 2*b))"},
    "derived": {"E": {"expr": "p**2 + q**2/2 + p*q*cos(a - b) - 2*g*cos(a) - g*cos(b)",
                      "label": "energy", "unit": "J/kg"}},
    "quantities": {},
    "checks": {"invariants": [{"name": "energy is conserved", "expr": "E", "rtol": 1e-6}]},
    "t_end": 30,
}


def test_chaos_passes_when_convergence_is_limited_to_early_times():
    from phy.sim import run

    assert not run(DOUBLE_PENDULUM).verified  # trajectories separate: unlimited check fails
    limited = {**DOUBLE_PENDULUM, "checks": {**DOUBLE_PENDULUM["checks"], "converge_until": 5}}
    result = run(limited)
    assert result.verified, [c for c in result.checks if not c.passed]
    assert result.series["a"].label == "upper angle" and result.series["a"].unit == "rad"


# --------------------------------------------------------------------- #
# Fields: waves and heat on a grid                                      #
# --------------------------------------------------------------------- #

PULSE = {
    "title": "A pulse on a string",
    "params": {"c": {"value": 1.0, "unit": "m/s"}, "w": 0.6},
    "grid": {"x": [0, 10], "points": 201},
    "fields": {"u": {"initial": "exp(-((x-3)/w)**2)", "label": "height", "unit": "m"},
               "v": "2*c*(x-3)/w**2*exp(-((x-3)/w)**2)"},
    "equations": {"u": "v", "v": "c**2*u_xx"},
    "derived": {"E": {"expr": "(v**2 + c**2*u_x**2)/2", "over": "integral"},
                "peak": {"expr": "u", "over": "argmax"}, "mid": {"expr": "u", "at": [5]}},
    "quantities": {"speed": {"expr": "peak", "reduce": "slope"}},
    "checks": {"invariants": [{"expr": "E", "rtol": 0.01}],
               "expect": [{"name": "speed is c", "value": "speed", "equals": "c", "rtol": 0.02}]},
    "t_end": 4,
}
PULSE_PLAN = {
    **SIM_PLAN, "title": "Pulse", "sim": PULSE,
    "scene": {"items": [{"type": "curve", "x": "x", "y": "u"},
                        {"type": "curve", "s": [-1, 1], "x": 0, "y": "s"},
                        {"type": "heatmap", "value": "u", "y": [-2, -1.5]}]},
    "answer": {"text": "It moves at {speed:.2f} m/s.", "numbers": ["speed"]},
    "figure": {"field": "u", "times": [0, 2, 4]},
}


def test_a_pulse_moves_at_the_wave_speed_and_renders(tmp_path):
    import numpy as np

    assert plan_mod.validate(PULSE_PLAN, None) == []
    runner, _ = _runner(tmp_path, [])
    run_dir, _ = runner.ask("pulse", plan=PULSE_PLAN, to="gif")
    assert "moves at 1.00 m/s" in (run_dir / "answer.md").read_text()
    assert json.loads((run_dir / "figure.json").read_text())["kind"] == "chart"
    data = np.load(run_dir / "data.npz")
    assert data["scene.0.y"].shape == (600, 201) and data["scene.2.value"].shape == (600, 1, 201)


@pytest.mark.parametrize("boundary, start, rate", [
    ("fixed", "sin(pi*x)", "-D*pi**2"), ("free", "cos(pi*x)", "-D*pi**2"),
    ("periodic", "cos(2*pi*x)", "-4*D*pi**2")])
def test_heat_modes_decay_at_the_exact_rate(boundary, start, rate):
    from phy.sim import run

    result = run({"params": {"D": 0.1}, "grid": {"x": [0, 1], "points": 101, "boundary": boundary},
                  "fields": {"T": start}, "equations": {"T": "D*T_xx"},
                  "derived": {"probe": {"expr": "T", "at": [0.3]}},
                  "quantities": {"rate": {"expr": "probe", "reduce": "growth"}},
                  "checks": {"expect": [{"value": "rate", "equals": rate, "rtol": 0.001}]},
                  "t_end": 1})
    assert result.verified, [c for c in result.checks if not c.passed]


def test_two_dimensions_keep_the_axes_straight():
    """A 2D mode with different x and y wavenumbers decays at the sum of their rates."""
    from phy.sim import run

    result = run({"params": {"D": 0.1}, "grid": {"x": [0, 1], "y": [0, 2], "points": 61},
                  "fields": {"T": "sin(2*pi*x)*sin(pi*y/2)"}, "equations": {"T": "D*(T_xx + T_yy)"},
                  "derived": {"probe": {"expr": "T", "at": [0.25, 1.0]}},
                  "quantities": {"rate": {"expr": "probe", "reduce": "growth"},
                                 "start": {"expr": "probe", "reduce": "initial"}},
                  "checks": {"expect": [
                      {"value": "rate", "equals": "-D*pi**2*(4 + 1/4)", "rtol": 0.001},
                      {"value": "start", "equals": "1", "rtol": 0.01}]},
                  "t_end": 0.5})
    assert result.verified, [c for c in result.checks if not c.passed]


def test_an_unresolved_field_fails_the_grid_check():
    from phy.sim import run

    result = run({**PULSE, "params": {"c": 1.0, "w": 0.1}, "grid": {"x": [0, 10], "points": 61}})
    assert any("grid" in c.name and not c.passed for c in result.checks)


@pytest.mark.parametrize("change, problem", [
    ({"grid": None}, "sim.grid must give"),
    ({"grid": {"x": [0, 1], "points": 5000}}, "whole number"),
    ({"grid": {"x": [0, 1], "boundary": "open"}}, "boundary must be"),
    ({"equations": {"u": "v"}}, "d/dt for exactly"),
    ({"derived": {"E": {"expr": "u", "over": "sum"}}}, "over must be"),
    ({"derived": {"E": {"expr": "u"}}}, "unknown name"),
    ({"checks": {"expect": [{"value": "speed", "equals": "speed"}]}}, "compared with itself"),
    ({"checks": {"expect": [{"value": "speed", "equals": "c", "rtol": 0.9}]}}, "rtol must be"),
])
def test_bad_fields_are_named(change, problem):
    from phy.sim import check_spec

    errors = check_spec({**PULSE, **change})
    assert any(problem in e for e in errors), errors


def test_a_quantity_may_use_the_ones_above_it():
    from phy.sim import check_spec, run

    more = {**SPRING["quantities"], "ratio": {"expr": "T_sim/T_theory"}}
    assert run({**SPRING, "quantities": more}).quantities["ratio"].value == pytest.approx(1, rel=1e-3)
    assert check_spec({**SPRING, "quantities": {"a": "b", "b": 1}, "checks": {
        "invariants": SPRING["checks"]["invariants"]}})


@pytest.mark.parametrize("name", ["two_slits", "quantum_tunnelling", "newtons_cradle", "block_on_ramp",
                                  "magnetic_bottle", "maxwell_speeds", "swing_resonance",
                                  "electric_dipole", "spinning_top", "converging_lens", "like_charges",
                                  "magnetorotational_instability"])
def test_example_simulations_still_pass(name):
    from phy.sim import run

    plan = json.loads((EXAMPLE.parent / f"{name}.json").read_text())
    assert plan_mod.validate(plan, None) == []
    result = run(plan["sim"])
    assert result.verified, [c for c in result.checks if not c.passed]


def test_max_and_min_work_on_arrays():
    import numpy as np

    from phy.sim import compile_expr

    fn, used = compile_expr("Max(x, 0) + Min(x, a)", {"x", "a"})
    assert used == ["a", "x"]
    assert np.allclose(fn(1.0, np.array([-2.0, 3.0])), [-2.0, 4.0])


# --------------------------------------------------------------------- #
# Repair, change and the command line                                   #
# --------------------------------------------------------------------- #

WRONG_PLAN = {**SIM_PLAN, "sim": {**SPRING, "quantities": {
    **SPRING["quantities"], "T_theory": {"expr": "pi*sqrt(m/k)", "unit": "s"}}}}


def test_failed_physics_goes_back_to_the_model_once(tmp_path):
    runner, prompts = _runner(tmp_path, [json.dumps(WRONG_PLAN), json.dumps(SIM_PLAN)])
    run_dir, manifest = runner.ask("spring")
    assert len(prompts) == 2 and "period matches: got" in prompts[1]
    assert manifest["repaired"] and (run_dir / "plan.failed.json").exists()
    assert "**Corrected once:**" in (run_dir / "answer.md").read_text()


def test_physics_that_fails_twice_renders_nothing(tmp_path):
    from mythos.lesson.runner import PhysicsCheckFailed

    runner, prompts = _runner(tmp_path, [json.dumps(WRONG_PLAN)] * 2)
    with pytest.raises(PhysicsCheckFailed):
        runner.ask("spring")
    assert len(prompts) == 2 and not list(tmp_path.glob("*/answer.md"))


def test_changing_a_parameter_needs_no_model_call(tmp_path):
    runner, prompts = _runner(tmp_path, [])
    first, _ = runner.ask("spring", plan=SIM_PLAN, to="plot")
    second, manifest = runner.change(first, params={"k": 2.0})
    assert not prompts and second != first and list(manifest["outputs"]) == ["text", "plot"]
    answer = (second / "answer.md").read_text()
    assert "The period is 4.443 s" in answer and "**What if:** `k` = 2" in answer
    assert "3.142" in (first / "answer.md").read_text()  # the original is untouched
    with pytest.raises(ValueError, match="no parameter zz"):
        runner.change(first, params={"zz": 1})


def test_changing_a_model_parameter(tmp_path):
    runner, prompts = _runner(tmp_path, [])
    first, _ = runner.ask("q", plan=GOOD)
    second, _ = runner.change(first, params={"zeta": 0.2})
    assert json.loads((second / "plan.json").read_text())["params"] == {"zeta": 0.2}


def test_a_change_in_words_revises_the_plan(tmp_path):
    runner, prompts = _runner(tmp_path, [json.dumps(SIM_PLAN)])
    first, _ = runner.ask("spring", plan=SIM_PLAN)
    _, manifest = runner.change(first, request="make the spring softer")
    assert len(prompts) == 1 and "make the spring softer" in prompts[0]
    assert "YOU ALREADY MADE THIS PLAN" in prompts[0] and manifest["changed_from"] == first.name


def test_change_words_and_values_are_told_apart():
    from mythos.cli import _parse_change

    assert _parse_change(["k=2", "m=0.5"]) == ({"k": 2.0, "m": 0.5}, None)
    assert _parse_change(["use k=2 instead"]) == ({}, "use k=2 instead")
    with pytest.raises(ValueError, match="must be numbers"):
        _parse_change(["k=big"])


def test_a_bare_question_means_ask_but_a_typo_does_not(monkeypatch):
    from mythos import cli

    seen = []
    monkeypatch.setattr(cli, "_cmd_ask", lambda args: seen.append(args.prompt) or 0)
    assert cli.main(["why is the sky blue"]) == 0 and seen == ["why is the sky blue"]
    with pytest.raises(SystemExit):
        cli.main(["dotcor"])


def test_the_terminal_prompt_climbs_changes_and_stops(tmp_path, monkeypatch, capsys):
    from mythos import cli

    runner, _ = _runner(tmp_path, [])
    run_dir, manifest = runner.ask("spring", plan=SIM_PLAN)
    replies = iter(["", "nonsense", "zz=1", "k=2", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    cli._climb_prompt(runner, run_dir, manifest, "l")
    out, err = capsys.readouterr()
    assert "Enter = plot" in err and "'nonsense'?" in err and "no parameter zz" in err
    assert (run_dir / "figure.png").exists() and "4.443" in out


# --------------------------------------------------------------------- #
# Events, 3D scenes and comparisons                                     #
# --------------------------------------------------------------------- #

BALL = {
    "params": {"g": 9.81, "h": 1.0, "e": 0.8}, "state": {"y": "h", "v": 0, "n": 0},
    "equations": {"y": "v", "v": "-g", "n": 0},
    "events": [{"when": "y", "set": {"y": 0, "v": "-e*v", "n": "n + 1"}}],
    "quantities": {"t1": "sqrt(2*h/g)", "t2": "t1*(1 + 2*e)",
                   "peak": {"expr": "y", "reduce": "max", "from": "t1", "to": "t2"},
                   "bounces": {"expr": "n", "reduce": "final"}},
    "checks": {"expect": [{"value": "peak", "equals": "e**2*h", "rtol": 0.001},
                          {"value": "bounces", "equals": "4", "rtol": 0}]},
    "t_end": 2.5,
}


def test_a_ball_bounces_to_the_right_height():
    from phy.sim import run

    result = run(BALL)
    assert result.verified, [c for c in result.checks if not c.passed]
    assert result.series["y"].values.min() > -1e-9


def test_endless_bounces_are_refused_not_dropped_through_the_floor():
    from phy.sim import run

    first = run({**BALL, "t_end": 12}).checks[0]
    assert not first.passed and ("pile up" in first.detail or "events" in first.detail)


def test_newtons_cradle_passes_the_swing_along():
    from phy.sim import run

    balls = range(4)  # they start in contact, at rest, except the first
    result = run({
        "state": {f"a{i}": -0.5 if i == 0 else 0 for i in balls} | {f"w{i}": 0 for i in balls},
        "equations": {f"a{i}": f"w{i}" for i in balls} | {f"w{i}": f"-9.81*sin(a{i})" for i in balls},
        "events": [{"when": f"a{i + 1} - a{i}", "set": {f"w{i}": f"w{i + 1}", f"w{i + 1}": f"w{i}"}}
                   for i in balls if i < 3],
        "derived": {"E": " + ".join(f"w{i}**2/2 - 9.81*cos(a{i})" for i in balls)},
        "quantities": {"out": {"expr": "a3", "reduce": "max"}, "mid": {"expr": "a1", "reduce": "max"}},
        "checks": {"invariants": [{"expr": "E"}],
                   "expect": [{"value": "out", "equals": "0.5", "rtol": 0.001}]},
        "t_end": 4})
    assert result.verified, [c for c in result.checks if not c.passed]
    assert result.quantities["mid"].value < 1e-5


def test_an_event_that_does_not_turn_back_fires_once_per_crossing():
    from phy.sim import run

    result = run({"state": {"x": 1, "v": 0, "n": 0}, "equations": {"x": "v", "v": "-x", "n": 0},
                  "events": [{"when": "x", "set": {"n": "n + 1"}}],
                  "quantities": {"count": {"expr": "n", "reduce": "final"}},
                  "checks": {"expect": [{"value": "count", "equals": "3", "rtol": 0}]},
                  "t_end": 18})  # falls through zero at pi/2, 5 pi/2 and 9 pi/2
    assert result.verified, [c for c in result.checks if not c.passed]


@pytest.mark.parametrize("change, problem", [
    ({"events": [{"when": "y", "set": {}}]}, "set must give"),
    ({"events": [{"when": "y", "set": {"q": 1}}]}, "set must give"),
    ({"events": [{"when": "zz", "set": {"v": 0}}]}, "unknown name"),
    ({"events": [{"when": "y", "direction": "both", "set": {"v": 0}}]}, "direction must be"),
    ({"quantities": {"a": {"expr": "1", "from": 1}}}, "needs a reduce"),
])
def test_bad_events_are_named(change, problem):
    from phy.sim import check_spec

    assert any(problem in e for e in check_spec({**BALL, **change}))


def test_a_3d_scene_is_projected():
    import numpy as np

    from phy.scene import check_scene, evaluate

    scene = {"camera": {"azimuth": 0, "elevation": 0}, "items": [
        {"type": "floor", "size": 2}, {"type": "particle", "at": ["x", 1, "t"]},
        {"type": "curve", "s": [0, 1], "x": 0, "y": "s", "z": "2*s"},
        {"type": "text", "at": [0, 1], "text": "top left"}]}
    assert check_scene(scene, {"x"}) == []
    t = np.linspace(0, 3, 5)
    meta, arrays = evaluate(scene, {"t": t, "x": t * 7}, 5)
    # Seen along x: the picture's axes are y and z, and x does not matter.
    assert np.allclose(arrays["1.at_x"], 1) and np.allclose(arrays["1.at_y"], t)
    assert np.allclose(arrays["2.y"][0], 2 * arrays["2.x"][0])
    assert arrays["3.at_x"][0] == pytest.approx(meta["view"][0])
    assert arrays["3.at_y"][0] == pytest.approx(meta["view"][3])
    assert meta["items"][0]["type"] == "curve"

    scene["items"].append({"type": "particle", "at": [0, 0]})
    assert any("[x, y, z]" in e for e in check_scene(scene, {"x"}))


def test_a_given_view_grows_to_show_the_whole_wave():
    from phy.scene import evaluate
    from phy.sim import run

    result = run(PULSE)
    meta, _ = evaluate({"items": [{"type": "curve", "x": "x", "y": "3*u"}], "view": [0, 10, -1, 1]},
                       result.namespace(), len(result.t), result.space)
    assert meta["view"][:3] == [0, 10, -1] and 3 < meta["view"][3] < 3.5


def test_the_floor_is_a_full_grid():
    import numpy as np

    from phy.scene import _floor_path

    x, y = _floor_path(1.0, lines=2)
    steps = {(tuple(np.round(a, 9)), tuple(np.round(b, 9)))
             for a, b in zip(np.c_[x, y][:-1], np.c_[x, y][1:])}
    assert all((a[0] == b[0]) or (a[1] == b[1]) for a, b in steps)  # never a diagonal
    full = {a[1] for a, b in steps if abs(a[0] - b[0]) == 2} , {a[0] for a, b in steps
                                                               if abs(a[1] - b[1]) == 2}
    assert full == ({-1, 0, 1}, {-1, 0, 1})


def test_comparing_values_draws_them_together(tmp_path, capsys):
    from mythos.cli import _apply_change

    runner, prompts = _runner(tmp_path, [])
    run_dir, _ = runner.ask("spring", plan=SIM_PLAN)
    assert _apply_change(runner, run_dir, ["k=2,8"]) is None
    assert not prompts and (run_dir / "compare-k-2-8.png").exists()
    stamp = json.loads((run_dir / "compare-k-2-8.json").read_text())
    assert [s["params"]["k"] for s in stamp["systems"]] == [2.0, 8.0]
    assert "compare-k-2-8.gif" in capsys.readouterr().out
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["comparisons"][0]["values"] == [2.0, 8.0] and next_level(manifest) == "plot"
    for bad in (["k=1,2", "m=1,2"], ["k=1,1"], ["zz=1,2"]):
        with pytest.raises(ValueError):
            _apply_change(runner, run_dir, bad)


# --------------------------------------------------------------------- #
# Swarms, charts, and the beats that show them                          #
# --------------------------------------------------------------------- #

RESONANCE = {
    "title": "Resonance",
    "params": {"w": {"value": 1.0, "unit": "rad/s", "description": "driving frequency"},
               "c": {"value": 0.2, "unit": "1/s", "description": "damping"}, "F": 0.3},
    "state": {"x": {"initial": 0, "label": "position", "unit": "m"}, "v": 0},
    "equations": {"x": "v", "v": "F*cos(w*t) - c*v - x"},
    "quantities": {"amp": {"expr": "x", "reduce": "max", "from": 60, "unit": "m",
                           "description": "steady amplitude"},
                   "amp_theory": {"expr": "F/sqrt((1 - w**2)**2 + (c*w)**2)", "unit": "m",
                                  "description": "amplitude from theory"}},
    "checks": {"expect": [{"value": "amp", "equals": "amp_theory", "rtol": 0.02}]},
    "t_end": 90,
}
RESONANCE_PLAN = {
    **SIM_PLAN, "title": "Resonance", "sim": RESONANCE,
    "scene": {"items": [{"type": "anchor", "at": [-4, 0]},
                        {"type": "spring", "from": [-4, 0], "to": ["x", 0]},
                        {"type": "particle", "at": ["x", 0], "size": "l"}]},
    "answer": {"text": "The swing settles at {amp:.2f} m.", "numbers": ["amp"]},
    "figure": {"sweep": "w", "range": [0.4, 1.8], "points": 9, "quantity": "amp",
               "theory": "amp_theory"},
    "video": [{"kind": "compare", "param": "w", "values": [0.5, 1.0], "t_max": 60, "speed": 12,
               "caption": "Only the right rhythm builds up."}],
    "beats": [{"kind": "headline", "text": "When does a push add up?"},
              {"kind": "chart", "caption": "The peak sits at the natural frequency."}],
}
BROWNIAN = {
    "title": "Brownian motion", "params": {"D": {"value": 0.5, "unit": "m^2/s"}},
    "swarm": {"count": 1000, "seed": 3, "state": {"x": 0, "y": 0}, "equations": {"x": 0, "y": 0},
              "noise": {"x": "sqrt(2*D)", "y": "sqrt(2*D)"}},
    "derived": {"msd": {"expr": "x**2 + y**2", "over": "mean", "label": "mean square distance",
                        "unit": "m^2"}},
    "quantities": {"rate": {"expr": "msd", "reduce": "slope", "description": "spreading rate"}},
    "checks": {"expect": [{"value": "rate", "equals": "4*D", "rtol": 0.1}]}, "t_end": 5,
}
BROWNIAN_PLAN = {
    **SIM_PLAN, "title": "Brownian motion", "sim": BROWNIAN,
    "scene": {"items": [{"type": "swarm", "at": ["x", "y"], "size": "s"},
                        {"type": "particle", "body": 0, "at": ["x", "y"], "color": "red",
                         "trail": 5}]},
    "answer": {"text": "It spreads at {rate:.2f} square metres a second.", "numbers": ["rate"]},
    "figure": {"histogram": "x", "theory": "exp(-q**2/(20*D))/sqrt(20*pi*D)",
               "x_label": "distance (m)"},
    "video": [{"kind": "sim", "t_max": 5}],
    "beats": [{"kind": "chart", "caption": "A bell curve."}],
}


@pytest.mark.parametrize("plan", [RESONANCE_PLAN, BROWNIAN_PLAN], ids=["sweep", "swarm"])
def test_charts_match_their_theory(plan, tmp_path):
    import numpy as np

    assert plan_mod.validate(plan, None) == []
    runner, _ = _runner(tmp_path, [])
    run_dir, _ = runner.ask("q", plan=plan, to="plot")
    chart = json.loads((run_dir / "chart.json").read_text())
    lines = {line["label"]: line for line in chart["lines"]}
    found, theory = lines["simulated"], lines["theory"]
    if found["style"] == "points":
        assert len(found["x"]) == 9 and np.allclose(
            found["y"], np.interp(found["x"], theory["x"], theory["y"]), rtol=0.03)
    else:
        middles = np.add(found["x"][1:], found["x"][:-1]) / 2
        expected = np.interp(middles, theory["x"], theory["y"])
        assert np.abs(np.array(found["y"]) - expected).max() < 0.05
        assert np.sum(np.diff(found["x"]) * found["y"]) == pytest.approx(1)


def test_axes_that_skip_zero_start_on_a_round_number():
    pytest.importorskip("manim")
    from mythos.lesson.components import _on_tick

    assert _on_tick(0.04, 1.3, 0.5) == 0 and _on_tick(100.3, 102, 0.5) == 100
    assert _on_tick(-0.3, 1.0, 0.5) == -0.3  # ticks count from zero here
    assert _on_tick(-1.3, -0.2, 0.5) == -1.5


def test_a_phase_portrait_is_a_chart(tmp_path):
    plan = {**SIM_PLAN, "figure": {"series": ["v"], "against": "x"},
            "beats": [{"kind": "chart"}]}
    assert plan_mod.validate(plan, None) == []
    runner, _ = _runner(tmp_path, [])
    run_dir, _ = runner.ask("q", plan=plan, to="plot")
    line, = json.loads((run_dir / "chart.json").read_text())["lines"]
    assert max(line["x"]) == pytest.approx(1, abs=1e-3)
    assert max(line["y"]) == pytest.approx(2, abs=1e-3)  # x0 * sqrt(k/m)


def test_compare_beats_are_solved_before_manim(tmp_path):
    import numpy as np

    runner, _ = _runner(tmp_path, [])
    lesson = plan_mod.fill(RESONANCE_PLAN, {"amp": 1.0})
    runner._prepare_beats(tmp_path, lesson, "video")
    data = np.load(tmp_path / "compare-beat-video-0.npz")
    late = data["0.t"] > 60
    small, large = (np.abs(data[f"{k}.scene.2.at_x"][late]).max() for k in (0, 1))
    assert large > 3 * small


def test_gravity_between_bodies_keeps_their_momentum_and_energy():
    from phy.sim import run

    result = run({
        "swarm": {"count": 20, "state": {"x": "g1", "y": "g2", "vx": "g3/2", "vy": "g4/2"},
                  "pair": {"fx": "d_x/(d_x**2+d_y**2+0.1)**1.5/N",
                           "fy": "d_y/(d_x**2+d_y**2+0.1)**1.5/N",
                           "pe": "-1/sqrt(d_x**2+d_y**2+0.1)/N/2"},
                  "equations": {"x": "vx", "y": "vy", "vx": "fx", "vy": "fy"}},
        "derived": {"E": {"expr": "(vx**2+vy**2)/2 + pe", "over": "sum"},
                    "p": {"expr": "vx", "over": "sum"}},
        "checks": {"invariants": [{"expr": "E", "rtol": 1e-4}, {"expr": "p", "rtol": 1e-6}]},
        "t_end": 4})
    assert result.verified, [c for c in result.checks if not c.passed]


def test_a_swarm_repeats_exactly_and_the_seed_matters():
    from phy.sim import run

    def last(seed):
        spec = {**BROWNIAN, "swarm": {**BROWNIAN["swarm"], "seed": seed, "count": 5}, "t_end": 1}
        return run(spec).space.values["x"][-1].tolist()

    assert last(1) == last(1) != last(2)


@pytest.mark.parametrize("swarm, problem", [
    ({"count": 5000}, "whole number from 2 to 1000"),
    ({"pair": {"f": "d_x"}, "count": 500}, "whole number from 2 to 200"),
    ({"equations": {"x": 0}}, "d/dt for exactly"),
    ({"noise": {"q": 1}}, "noise may only name"),
    ({"state": {"x": "z1", "y": 0}}, "unknown name"),
    ({"walls": 1}, "may have only"),
])
def test_bad_swarms_are_named(swarm, problem):
    from phy.sim import check_spec

    errors = check_spec({**BROWNIAN, "swarm": {**BROWNIAN["swarm"], **swarm}})
    assert any(problem in e for e in errors), errors


@pytest.mark.parametrize("change, problem", [
    ({"figure": {**RESONANCE_PLAN["figure"], "sweep": "q"}}, "must name a parameter"),
    ({"figure": {**RESONANCE_PLAN["figure"], "quantity": "x"}}, "is not a quantity"),
    ({"figure": {**RESONANCE_PLAN["figure"], "points": 500}}, "whole number from 5"),
    ({"figure": {"histogram": "x", "x_label": "x"}}, "needs sim.swarm"),
    ({"figure": {"series": ["x"]}}, "a chart beat shows the figure"),
    ({"video": [{"kind": "compare", "param": "w", "values": [1]}]}, "2 or 3 different"),
    ({"video": [{"kind": "compare", "param": "q", "values": [1, 2]}]}, "is not a parameter"),
])
def test_bad_charts_and_comparisons_are_named(change, problem):
    errors = plan_mod.validate({**RESONANCE_PLAN, **change}, None)
    assert any(problem in e for e in errors), errors


# --------------------------------------------------------------------- #
# Fields of arrows, turning cameras, live graphs and kept solutions     #
# --------------------------------------------------------------------- #

VORTEX = {"type": "vectors", "vector": ["-(Y-b)/((X-a)**2+(Y-b)**2)", "(X-a)/((X-a)**2+(Y-b)**2)"],
          "x": [-3, 3], "y": [-2, 2], "count": 15}


def test_vectors_follow_the_field_and_cap_their_length():
    import numpy as np

    from phy.scene import check_scene, drawn_vectors, evaluate

    scene = {"items": [VORTEX]}
    assert check_scene(scene, {"a", "b"}) == []
    t = np.linspace(0, 1, 5)
    meta, arrays = evaluate(scene, {"t": t, "a": t, "b": 0.0}, 5)
    for centre in (0.0, 1.0):  # it moves from 0 to 1 while t does
        tails, v = drawn_vectors(meta["items"][0], arrays, 0, t, centre)
        x, y = tails + v / 2
        length = np.hypot(*v)
        assert len(x) == 150 and np.isfinite(v).all()
        assert np.allclose(v[0] * (x - centre) + v[1] * y, 0, atol=1e-6)  # round the centre
        assert length.max() <= 6 / 15
        assert length[np.argmax(np.hypot(x - centre, y))] < 0.8 * length.max()


def test_an_infinite_field_has_no_arrow():
    import numpy as np

    from phy.scene import evaluate

    item = VORTEX | {"vector": ["X/(X**2+Y**2)", 0], "x": [-1, 1], "y": [-1, 1], "count": 5}
    _, arrays = evaluate({"items": [item]}, {"t": np.linspace(0, 1, 3)}, 3)
    assert np.isfinite(arrays["0.vx"]).all() and arrays["0.vx"][0, 12] == 0


@pytest.mark.parametrize("change, problem", [
    ({"vector": ["X"]}, "must be [vx, vy]"), ({"vector": ["q", 0]}, "unknown name"),
    ({"x": None}, "need x: [lo, hi]"), ({"count": 60}, "at most 900"), ({"full": 0}, "positive"),
])
def test_bad_vectors_are_named(change, problem):
    from phy.scene import check_scene

    errors = check_scene({"items": [VORTEX | change]}, {"a", "b"})
    assert any(problem in e for e in errors), errors


def test_grid_names_may_not_be_taken():
    from phy.scene import check_scene

    assert any("those names" in e for e in check_scene({"items": [VORTEX]}, {"a", "b", "X"}))


def test_compared_systems_share_their_scales():
    from phy.scene import share_scales

    a, b = ([{"type": "vectors", "full": f}, {"type": "heatmap", "range": r}]
            for f, r in ((1, [0, 2]), (3, [-1, 1])))
    share_scales([a, b])
    assert a == b == [{"type": "vectors", "full": 3}, {"type": "heatmap", "range": [-1, 2]}]


def test_a_turning_camera_leaves_a_still_body_without_a_trail():
    import numpy as np

    from phy.scene import check_scene, evaluate
    from phy.solid import paint

    scene = {"camera": {"azimuth": 0, "elevation": 0, "turn": 90}, "items": [
        {"type": "particle", "at": [1, 2, 3], "trail": 10}, {"type": "floor", "size": 1},
        {"type": "curve", "s": [0, 1], "x": 1, "y": 2, "z": "3*s"}]}
    assert check_scene(scene, set()) == []
    t = np.linspace(0, 1, 11)
    meta, arrays = evaluate(scene, {"t": t}, 11)
    # From along x the picture's horizontal is y; a quarter turn later it is -x.
    assert arrays["0.at_x"][[0, -1]] == pytest.approx([2, -1])
    assert np.allclose(arrays["2.x"][[0, -1]], [[2], [-1]], atol=1e-6)
    trail = [p for (how, *_, opacity), paths in paint(
        meta, arrays, t, 1.0, dot=lambda item: 0.1, head=0.1, span=3)
        if how == "line" and opacity == 0.5 for p in paths]
    assert trail and np.allclose(np.concatenate(trail), [-1, 3], atol=1e-5)


def test_a_sim_beat_may_draw_its_graph():
    def errors(plot):
        return plan_mod.validate({**SIM_PLAN, "video": [
            {"kind": "sim", "t_max": 3, "plot": plot}]}, None)

    assert errors(["x"]) == []
    assert any("not in" in e for e in errors(["nope"]))
    assert any("at most 3" in e for e in errors(["x"] * 4))


@pytest.mark.parametrize("spec", [SPRING, BROWNIAN, PULSE], ids=["ode", "swarm", "field"])
def test_a_slow_solution_is_kept_and_reused(spec, tmp_path, monkeypatch):
    import copy

    import numpy as np

    from phy import sim

    monkeypatch.setattr(sim, "WORTH_KEEPING", -1)
    first = sim.run(spec, keep=tmp_path)
    file, = tmp_path.iterdir()
    solve = sim._integrate
    monkeypatch.setattr(sim, "_integrate", None)  # solving again would fail
    again = sim.run(spec, keep=tmp_path)
    assert {k: q.value for k, q in again.quantities.items()} == \
        {k: q.value for k, q in first.quantities.items()}
    assert [(c.name, c.passed) for c in again.checks] == [(c.name, c.passed) for c in first.checks]
    if first.space:
        for name, values in first.space.values.items():
            assert np.array_equal(values, again.space.values[name])

    # Other checks reuse the motion, and still run.
    strict = copy.deepcopy(spec)
    strict["checks"]["expect"] = [{"value": next(iter(spec["quantities"])), "equals": "10**9"}]
    assert not sim.run(strict, keep=tmp_path).verified

    # Other physics is solved afresh, and so is a damaged file.
    with pytest.raises(TypeError):
        sim.run(spec | {"t_end": spec.get("t_end", 20) * 0.9}, keep=tmp_path)
    monkeypatch.setattr(sim, "_integrate", solve)
    file.write_bytes(b"damaged")
    assert sim.run(spec, keep=tmp_path).verified


def test_only_recent_solutions_are_kept(tmp_path, monkeypatch):
    from phy import sim

    monkeypatch.setattr(sim, "WORTH_KEEPING", -1)
    monkeypatch.setattr(sim, "MAX_KEPT", 2)
    for t_end in (10, 11, 12):
        sim.run(SPRING | {"t_end": t_end}, keep=tmp_path)
    assert len(list(tmp_path.iterdir())) == 2


def test_live_text_is_set_like_manims_own():
    pytest.importorskip("manim")
    import numpy as np
    from manim import Text

    from mythos.lesson.components import _write

    for text in ("speed 12.75 m/s", "θ = -0.5", "gap"):
        ours, real = _write(text, 22, 0.0), Text(text, font_size=22)
        assert np.ptp(ours[:, 0]) == pytest.approx(real.width, rel=0.03)
        assert np.ptp(ours[:, 1]) == pytest.approx(real.height, rel=0.03)
    one, two = _write("a", 22, 0.0), _write("a\na", 22, 0.0)
    assert len(two) == 2 * len(one) and np.ptp(two[:, 1]) > 2 * np.ptp(one[:, 1])


def test_every_kind_of_item_moves_in_manim():
    pytest.importorskip("manim")
    import numpy as np
    from manim import ValueTracker

    from mythos.lesson.components import _system
    from phy.scene import evaluate

    t = np.linspace(0, 1, 21)
    items = [
        {"type": "particle", "at": ["t", 0], "trail": 1, "label": "ball"},
        {"type": "rod", "from": [0, 0], "to": ["t", 1]},
        {"type": "spring", "from": [0, 0], "to": ["1+t", 1]},
        {"type": "arrow", "from": ["t", 0], "vector": [1, 1]},
        {"type": "circle", "center": ["t", 0], "radius": 1, "dashed": True},
        {"type": "disk", "center": [0, 0], "radius": 1, "angle": "t"},
        {"type": "anchor", "at": ["t", 1]}, {"type": "text", "at": [0, 1], "text": "{t:.1f}"},
        {"type": "curve", "s": [0, 1], "x": "s", "y": "s*t"},
        {"type": "vectors", "vector": ["1+t", "X"], "x": [-1, 1], "y": [-1, 1]},
        {"type": "box", "at": ["t", 0], "width": 1, "height": 1},
        {"type": "rod", "from": [0, 0], "to": [1, 1]}]
    look, arrays = evaluate({"items": items}, {"t": t}, len(t))
    clock = ValueTracker(0.0)
    mobs = _system(look, {"t": t} | {f"scene.{k}": v for k, v in arrays.items()}, clock)
    before = [mob.points.copy() for mob in mobs]
    clock.set_value(0.8)
    for mob in mobs:
        mob.update()
        assert len(mob.points) and len(mob.points) % 4 == 0 and np.isfinite(mob.points).all()
    changed = [not np.array_equal(a, mob.points) for a, mob in zip(before, mobs)]
    # Only the rim of the turning disk and the last rod stand still; the ball's label comes last.
    assert changed.count(False) == 2 and not mobs[-2].get_updaters()


# --------------------------------------------------------------------- #
# Follow-up questions, field lines and label places                     #
# --------------------------------------------------------------------- #

def test_a_follow_up_measures_what_it_needs(tmp_path):
    reply = {"text": "It is fastest at {fast:.2f}, with period {T_sim:.3f}.",
             "quantities": {"fast": {"expr": "v", "reduce": "max", "description": "top speed"}},
             "next": {"do": "ask", "text": "Why does friction heat things?"}}
    runner, prompts = _runner(tmp_path, [json.dumps(reply)] * 2)
    run_dir, manifest = runner.ask("spring", plan=SIM_PLAN)
    shown = runner.follow(run_dir, "How fast does it get?")
    fast = float(re.search(r"fastest at ([\d.]+)", shown)[1])
    assert fast == pytest.approx(2, abs=0.01) and 'm2m "Why does friction' in shown
    assert "How fast does it get?" in prompts[0] and "{T_sim:.2f}" in prompts[0]
    assert "{{" not in plan_mod.FOLLOW_CHARTER

    runner.follow(run_dir, "Are you sure?")
    assert "Q: How fast does it get?" in prompts[1]
    saved = json.loads((run_dir / "manifest.json").read_text())
    assert [f["question"] for f in saved["followups"]] == ["How fast does it get?", "Are you sure?"]
    assert saved["outputs"] == manifest["outputs"]
    assert (run_dir / "followups.md").read_text().count("## ") == 2


def test_a_what_if_follow_up_compares_before_and_after(tmp_path):
    reply = {"text": "From {was_T_sim:.3f} to {T_sim:.3f}.", "params": {"k": 8}}
    runner, _ = _runner(tmp_path, [json.dumps(reply)])
    run_dir, _ = runner.ask("spring", plan=SIM_PLAN)
    shown = runner.follow(run_dir, "What if the spring is stiffer?")
    was, now = map(float, re.search(r"From ([\d.]+) to ([\d.]+)\.", shown).groups())
    k = SPRING["params"]["k"]
    k = k["value"] if isinstance(k, dict) else k
    assert was / now == pytest.approx(math.sqrt(8 / k), rel=0.01)
    assert "`m2m change k=8`" in shown
    assert json.loads((run_dir / "plan.json").read_text())["sim"] == SPRING  # untouched


@pytest.mark.parametrize("bad, problem", [
    ({"text": "It takes 4.44 s."}, "typed number"), ({"text": "{nope:.2f}"}, "names no"),
    ({"text": "{was_T_sim:.2f}"}, "names no"), ({"text": "x", "params": {"zz": 1}}, "no parameter zz"),
    ({"text": "x", "quantities": {"T_sim": {"expr": "x", "reduce": "max"}}}, "already exist"),
    ({"text": "x", "quantities": {"q": {"expr": "qq", "reduce": "max"}}}, "unknown name"),
    ({"text": "x", "next": {"do": "dance"}}, "next must be"), ({}, "text is required"),
])
def test_a_bad_follow_up_goes_back_once(bad, problem, tmp_path):
    runner, prompts = _runner(tmp_path, [json.dumps(bad), json.dumps({"text": "Fine."})])
    run_dir, _ = runner.ask("spring", plan=SIM_PLAN)
    assert "Fine." in runner.follow(run_dir, "why?")
    assert problem in prompts[1]


def test_a_question_at_the_prompt_is_a_follow_up(tmp_path, monkeypatch, capsys):
    from mythos import cli

    runner, _ = _runner(tmp_path, [json.dumps({"text": "Because."})])
    run_dir, manifest = runner.ask("spring", plan=SIM_PLAN)
    replies = iter(["why is that?", "plot", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    cli._climb_prompt(runner, run_dir, manifest, "l")
    assert "Because." in capsys.readouterr().out
    saved = json.loads((run_dir / "manifest.json").read_text())
    assert saved["followups"] and "plot" in saved["outputs"]


CHARGES = {"type": "lines", "x": [-3, 3], "y": [-2, 2], "around": [["-a", 0]], "count": 8,
           "vector": ["(X+a)/((X+a)**2+Y**2)-(X-a)/((X-a)**2+Y**2)",
                      "Y/((X+a)**2+Y**2)-Y/((X-a)**2+Y**2)"]}


def test_field_lines_run_from_charge_to_charge():
    import numpy as np

    from phy.scene import check_scene, drawn_lines, evaluate

    assert check_scene({"items": [CHARGES]}, {"a"}) == []
    t = np.linspace(0, 1, 50)
    for a in (1.0, 1 + t / 2):
        meta, arrays = evaluate({"items": [CHARGES]}, {"t": t, "a": a}, 50)
        assert len(arrays["0.moments"]) == (1 if np.ndim(a) == 0 else 50)
        at = float(np.ravel(a)[-1])
        lines, places, ways = drawn_lines(arrays, 0, t, 1.0)
        assert len(lines) == 8 and np.isfinite(lines).all()
        ends = np.hypot(lines[:, -1, 0] - at, lines[:, -1, 1])
        # Lines of a line-charge pair are circles through both; the inner ones stay in view.
        assert (ends < 0.15).sum() >= 4
        inner = lines[np.argmin(ends)]
        x, y = inner[(np.hypot(inner[:, 0] - at, inner[:, 1]) > 0.2)
                     & (np.hypot(inner[:, 0] + at, inner[:, 1]) > 0.2)].T
        flux = np.arctan2(y, x + at) - np.arctan2(y, x - at)  # constant along a line
        assert np.ptp(np.unwrap(flux)) < 0.05
        assert (np.hypot(*ways.T) > 0).all()


@pytest.mark.parametrize("change, problem", [
    ({"around": None}, "must be a list"), ({"count": 90}, "at most 40"), ({"y": 3}, "need x: [lo, hi]"),
    ({"around": [["zz", 0]]}, "unknown name"), ({"vector": [1]}, "must be [vx, vy]"),
])
def test_bad_field_lines_are_named(change, problem):
    from phy.scene import check_scene

    errors = check_scene({"items": [CHARGES | change]}, {"a"})
    assert any(problem in e for e in errors), errors


def test_labels_keep_clear_of_each_other():
    import numpy as np

    from phy.scene import place_labels

    s = np.linspace(-3, 3, 60)
    zero = np.zeros_like(s)
    bodies = np.array([np.c_[s, zero], np.c_[-s, zero], np.c_[zero + 0.1, zero]])
    size = np.array([[1.0, 0.3]] * 3)
    offsets = place_labels(bodies, size, np.full(3, 0.1),
                           [(b, np.array([0.2, 0.2])) for b in bodies], [-5, 5, -2, 2])
    centres = bodies + offsets
    covered = 0
    for a, b in ((0, 1), (0, 2), (1, 2)):
        covered += (np.abs(centres[a] - centres[b]) < size[0] * 0.98).all(axis=1).sum()
    assert covered <= 6  # of 180: they all meet in the middle
    turns = (np.diff(offsets, axis=1) != 0).any(axis=2).sum()
    assert turns <= 6  # and they do not flicker


# --------------------------------------------------------------------- #
# The interactive page                                                  #
# --------------------------------------------------------------------- #

def _page_data(path):
    text = path.read_text()
    return text, json.loads(re.search(r"const D = (.*);\n", text)[1].replace("<\\/", "</"))


def _unpack(packed):
    import base64

    import numpy as np

    whole = np.frombuffer(base64.b64decode(packed["data"]), "<u1" if packed["bits"] == 8 else "<u2")
    top = 255 if packed["bits"] == 8 else 65535
    return (packed["lo"] + whole / top * (packed["hi"] - packed["lo"])).reshape(packed["shape"])


def test_the_page_holds_every_solved_value(tmp_path):
    import numpy as np

    runner, prompts = _runner(tmp_path, [])
    plan = {**SIM_PLAN, "title": "A </script> & title"}
    run_dir, _ = runner.ask("spring?", plan=plan, to="plot")
    path = runner.explore(run_dir, {"k": [1.0, 2.0, 8.0]})
    text, data = _page_data(path)
    assert not prompts and text.count("</script>") == 1 and "@@" not in text
    assert 'src="figure.png"' in text and "http" not in re.sub(r"http://www\.w3\.org|http://purl\.org"
                                                               r"|https://matplotlib\.org|http://creativecommons\.org", "", text)
    slider, = data["sliders"]
    own = SPRING["params"]["k"]
    own = own["value"] if isinstance(own, dict) else own
    assert slider["values"] == sorted({1.0, 2.0, 8.0, own}) and not slider["leftOut"]
    systems = [data["grid"][str(k)] for k in range(len(slider["values"]))]
    assert systems[slider["values"].index(own)] == 0 and slider["values"][slider["own"]] == own
    m = SPRING["params"]["m"]
    m = m["value"] if isinstance(m, dict) else m
    for k, which in zip(slider["values"], systems):
        x = _unpack(data["systems"][which]["series"]["x"])
        t = np.linspace(0, data["tMax"], len(x))
        assert np.allclose(x, x[0] * np.cos(np.sqrt(k / m) * t), atol=0.004 * np.ptp(x))
        period = data["systems"][which]["values"]["T_sim"]  # t_end holds one cycle at k = 1
        assert period == (None if k == 1 else pytest.approx(2 * math.pi / math.sqrt(k / m), rel=0.01))
        assert not data["systems"][which]["differs"]


def test_theory_for_one_value_does_not_hide_the_others(tmp_path):
    sim = {**SPRING, "checks": {**SPRING["checks"], "expect": [
        *SPRING["checks"]["expect"],
        {"name": "only here", "value": "T_sim", "equals": str(math.pi), "rtol": 0.01}]}}
    runner, _ = _runner(tmp_path, [])
    run_dir, _ = runner.ask("spring", plan={**SIM_PLAN, "sim": sim})
    _, data = _page_data(runner.explore(run_dir, {"k": [8.0]}))
    assert [s["differs"] for s in data["systems"]] == [[], ["only here"]]


def test_failed_values_are_left_out_and_named(tmp_path, monkeypatch):
    from mythos.lesson import runner as runner_mod

    runner, _ = _runner(tmp_path, [])
    run_dir, _ = runner.ask("spring", plan=SIM_PLAN)
    solve = runner._solve

    def fails_at_8(plan, *args, **kwargs):
        k = plan["sim"]["params"]["k"]
        if (k["value"] if isinstance(k, dict) else k) == 8:
            raise runner_mod.PhysicsCheckFailed("no", ["no"])
        return solve(plan, *args, **kwargs)

    monkeypatch.setattr(runner, "_solve", fails_at_8)
    _, data = _page_data(runner.explore(run_dir, {"k": [2.0, 8.0]}))
    assert data["sliders"][0]["leftOut"] == [8.0] and 8.0 not in data["sliders"][0]["values"]
    with pytest.raises(ValueError, match="no parameter zz"):
        runner.explore(run_dir, {"zz": [1.0]})


def test_sliders_follow_what_the_plan_shows():
    from mythos.lesson.explore import VALUES, _coarse_first, choices

    picked = choices(RESONANCE_PLAN, {"w": 1.0, "c": 0.2, "F": 0.3})
    assert list(picked)[0] == "w" and picked["w"][0] == 0.4 and picked["w"][-1] == 1.8
    assert all(len(v) == VALUES for v in picked.values()) and 0.2 in picked["c"]
    values = list(range(9))
    assert _coarse_first(values)[:3] == [0, 8, 4] and sorted(_coarse_first(values)) == values


def test_a_runaway_system_does_not_shrink_the_view():
    import numpy as np

    from mythos.lesson.explore import _shared_view

    def one(size):
        return None, ({"view": [-1, 1, -2, 2], "items": [{"type": "particle"}]},
                      {"0.at_x": np.array([-size, size]), "0.at_y": np.zeros(2)})

    assert _shared_view([one(1)]) == [-1, 1, -2, 2]
    x0, x1, y0, y1 = _shared_view([one(1), one(1e6)])
    assert [x0, x1] == pytest.approx([-1.8, 1.8]) and y1 <= 3.6


def test_every_kind_of_item_reaches_the_page():
    import numpy as np

    from mythos.lesson.explore import _item
    from phy.scene import evaluate

    items = [CHARGES | {"vector": ["X", "Y"], "around": [[0, 0]]}, VORTEX | {"vector": ["X", "t"]},
             {"type": "disk", "center": [0, 0], "radius": 1, "angle": "t"},
             {"type": "curve", "s": [0, 1], "x": "s", "y": "s*t"},
             {"type": "text", "at": [0, 0], "text": "{t:.1f}"}]
    t = np.linspace(0, 2, 40)
    look, arrays = evaluate({"items": items}, {"t": t}, 40)
    out = [_item(item, arrays, i, t, 1.0) for i, item in enumerate(look["items"])]
    json.dumps(out, allow_nan=False)
    assert out[0]["points"]["shape"][0] == 1 and out[0]["heads"]["shape"][2] == 4  # it stands still
    assert out[1]["arrows"]["shape"][2] == 4
    assert out[2]["angle"]["hi"] == pytest.approx(1.0) and out[4]["text"][-1] == "1.0"


def test_ranges_on_the_command_line():
    from mythos.cli import _parse_sweep

    assert _parse_sweep(["k=1..5", "m=1,2"]) == {"k": [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5], "m": [1, 2]}
    with pytest.raises(ValueError, match="give a range"):
        _parse_sweep(["faster"])


def test_a_value_with_nothing_to_draw_is_left_out(tmp_path):
    scene = {"items": [*SPRING_SCENE["items"], {"type": "circle", "center": [0, 0], "radius": "sqrt(k - 2)"}]}
    runner, _ = _runner(tmp_path, [])
    run_dir, _ = runner.ask("spring", plan={**SIM_PLAN, "scene": scene})
    _, data = _page_data(runner.explore(run_dir, {"k": [1.0, 8.0]}))
    assert data["sliders"][0]["values"] == [4.0, 8.0] and data["sliders"][0]["leftOut"] == [1.0]


# --------------------------------------------------------------------- #
# Solid shapes and labels                                               #
# --------------------------------------------------------------------- #

def test_a_box_turns_about_its_centre_and_a_polygon_keeps_its_corners():
    import numpy as np

    from phy.scene import evaluate

    t = np.linspace(0, math.pi / 2, 10)
    look, arrays = evaluate({"items": [
        {"type": "box", "at": [1, "t"], "width": 4, "height": 2, "angle": "t"},
        {"type": "polygon", "points": [[0, 0], ["3 + t", 0], [0, 1]]}]}, {"t": t}, 10)
    assert [item["type"] for item in look["items"]] == ["polygon", "polygon"]
    corners = np.stack([arrays["0.x"], arrays["0.y"]], axis=-1)
    assert np.allclose(corners[0], [[-1, -1], [3, -1], [3, 1], [-1, 1]])
    assert np.allclose(corners[-1] - [1, t[-1]], [[1, -2], [1, 2], [-1, 2], [-1, -2]])
    assert np.allclose(arrays["1.x"][-1], [0, 3 + t[-1], 0])
    x0, x1, y0, y1 = look["view"]
    assert x0 < -1 and x1 > 3 + t[-1] and y0 < -1 and y1 > t[-1] + 2


@pytest.mark.parametrize("item, words", [
    ({"type": "box", "at": [0, 0], "width": 1}, "a width and a height"),
    ({"type": "box", "at": [0, 0], "width": "zz", "height": 1}, "zz"),
    ({"type": "polygon", "points": [[0, 0], [1, 0]]}, "3 to 40 corners"),
    ({"type": "polygon", "points": [[0, 0], [1, 0], [1, "zz"]]}, "zz"),
    ({"type": "box", "at": [0, 0, 1], "width": 1, "height": 1}, "a 3D box needs depth"),
    ({"type": "cylinder", "from": [0, 0], "to": [1, 0], "radius": 1}, "for 3D scenes"),
    ({"type": "cylinder", "from": [0, 0, 0], "to": [1, 0, 0]}, "needs radius"),
    ({"type": "ball", "center": [0, 0, 0]}, "radius"),
    ({"type": "polygon", "points": [[0, 0, 0], [1, 0, 0], [1, 1]]}, "each [x, y, z]"),
])
def test_bad_shapes_are_named(item, words):
    from phy.scene import check_scene

    assert any(words in e for e in check_scene({"items": [item]}, set()))


def _offsets(items, view, t=None, **env):
    import numpy as np

    from phy.scene import evaluate, label_offsets

    t = np.linspace(0, 1, 50) if t is None else t
    look, arrays = evaluate({"items": items, "view": view}, {"t": t} | env, len(t))
    return look, arrays, label_offsets(
        look, arrays, t, to_page=lambda p: p, scale=1.0, measure=lambda s: (0.2 * len(s), 0.3),
        dot=lambda item: 0.2, gap=lambda item: 0.1, frame=view)


def test_arrow_labels_sit_at_the_tip_and_off_the_shafts():
    import numpy as np

    arrows = [{"type": "arrow", "from": [0, 0], "vector": v, "label": "force"}
              for v in ([2, 0], [0, 2], [-2, 0], [0, -2], [1.5, 1.5])]
    look, arrays, found = _offsets(arrows, [-4, 4, -4, 4])
    assert sorted(found) == [0, 1, 2, 3, 4]
    for i, item in enumerate(arrows):
        tip = np.array(item["vector"], dtype=float)
        assert np.abs(found[i]).max() < 1.0  # close to its own tip
        for other in arrows:
            shaft = np.linspace(0, 1, 100)[:, None] * other["vector"]
            inside = np.abs(shaft - (tip + found[i][0])) < [0.45, 0.13]
            assert not inside.all(axis=1).any()


def test_a_label_sits_inside_a_shape_only_if_it_fits():
    big = {"type": "box", "at": [0, 0], "width": 4, "height": 2, "label": "crate"}
    _, _, found = _offsets([big], [-5, 5, -5, 5])
    assert (found[0] == 0).all()
    _, _, found = _offsets([big | {"width": 0.5, "height": 0.5}], [-5, 5, -5, 5])
    assert (abs(found[0]) > 0.25).all()  # beside it


def test_a_vanished_arrow_loses_its_label():
    from phy.scene import label_shown

    look, arrays, _ = _offsets([{"type": "arrow", "from": [0, 0], "vector": ["Max(0, 1 - 2*t)", 0],
                                 "label": "push"}], [-2, 2, -2, 2])
    shown = label_shown(look["items"][0], arrays, 0, look["view"])
    assert shown[0] and not shown[-1]


def test_shapes_and_labels_reach_every_renderer(tmp_path):
    import numpy as np
    from manim import ValueTracker

    from mythos.lesson.components import _system
    from mythos.lesson.explore import _item, _labels
    from phy.scene import animate

    items = [{"type": "box", "at": ["t", 0], "width": 1, "height": 1, "angle": "t", "label": "b"},
             {"type": "arrow", "from": [0, 0], "vector": ["1 - t", 0], "label": "push"},
             {"type": "disk", "center": [0, 2], "radius": 0.5, "label": "wheel"}]
    t = np.linspace(0, 1, 50)
    look, arrays, _ = _offsets(items, [-3, 3, -3, 3])
    animate(look, arrays, t, tmp_path / "a.gif", fps=5)
    assert (tmp_path / "a.gif").stat().st_size > 1000
    clock = ValueTracker(0)
    mobs = _system(look, {"t": t} | {f"scene.{k}": v for k, v in arrays.items()}, clock)
    assert len(mobs) == 4 + 3  # a disk is two; then the labels
    clock.set_value(1)
    for mob in mobs:
        mob.update()
    assert len(mobs[5].points) == 0 and len(mobs[4].points)  # the arrow and its label are gone
    page = _item(look["items"][0], arrays, 0, t, 1.0)
    assert page["points"]["shape"][1:] == [4, 2] and page["fill"].startswith("#")
    labels = _labels(look, arrays, t, 1.0, look["view"])
    assert "shown" in labels[1] and "shown" not in labels[0] and labels[2]["label"] == "wheel"
    json.dumps(labels, allow_nan=False)


# --------------------------------------------------------------------- #
# Three dimensions, still pictures, sliders together, the gallery
# --------------------------------------------------------------------- #

def _painted(items, when=0.0, **camera):
    import numpy as np

    from phy.scene import check_scene, evaluate
    from phy.solid import paint

    scene = {"items": items, "camera": {"azimuth": 0, "elevation": 0} | camera}
    assert check_scene(scene, set()) == []
    t = np.linspace(0, 1, 11)
    look, arrays = evaluate(scene, {"t": t}, 11)
    return look, arrays, paint(look, arrays, t, when, dot=lambda item: 0.05, head=0.1, span=4)


def test_what_is_nearer_is_drawn_later():
    # Seen from along x, a ball that goes from behind a box to its front.
    items = [{"type": "ball", "center": ["6*t - 3", 0, 0], "radius": 0.4, "color": "red"},
             {"type": "box", "at": [0, 0, 0], "width": 2, "depth": 2, "height": 2, "color": "blue"}]
    for when, ball_last in ((0.0, False), (1.0, True)):
        _, _, painted = _painted(items, when)
        reds = [int(c[1:3], 16) > int(c[5:7], 16) for (_, c, _, _), _ in painted]
        assert reds[-1] is ball_last and reds[0] is not ball_last


def test_a_line_through_a_box_is_hidden_inside_and_behind_it():
    _, _, painted = _painted([
        {"type": "box", "at": [0, 0, 0], "width": 1, "depth": 1, "height": 1},
        {"type": "rod", "from": [-3, 0, 0], "to": [3, 0, 0], "color": "red"}])
    solid = [k for k, ((how, *_), _) in enumerate(painted) if how == "fill"]
    rods = [k for k, ((how, _, wide, _), _) in enumerate(painted) if how == "line" and wide == 2.5]
    assert min(rods) < min(solid) and max(rods) > max(solid)


def test_solids_have_the_right_corners():
    import numpy as np

    look, arrays, _ = _painted([
        {"type": "box", "at": [1, 0, 0], "width": 2, "depth": 4, "height": 6, "axis": [1, 0, 0]},
        {"type": "cylinder", "from": [0, 0, 0], "to": [0, 0, "1 + t"], "radius": 2, "end_radius": 0,
         "angle": "t"}])
    box, cone = (np.array(look["items"][i]["shape"]["mix"]) @ arrays[f"{i}.world"] for i in (0, 1))
    assert np.allclose(np.ptp(box[0], axis=0), [6, 4, 2])  # its height now points along x
    assert np.allclose(box[0].mean(axis=0), [1, 0, 0])
    assert np.allclose(np.linalg.norm(cone[-1, :24, :2], axis=1), 2, atol=1e-4)
    assert np.allclose(cone[-1, 24:48], [0, 0, 2])
    # Every face of a closed body looks outwards.
    for corners, i in ((box[0], 0), (cone[0], 1)):
        faces = corners[np.array(look["items"][i]["shape"]["faces"])]
        normal = np.cross(faces[:, 2] - faces[:, 0], faces[:, 3] - faces[:, 1])
        out = faces.mean(axis=1) - corners.mean(axis=0)
        real = np.linalg.norm(normal, axis=1) > 1e-6
        assert ((normal * out).sum(axis=1)[real] > 0).all()


def _lens():
    return json.loads((Path(__file__).parents[1] / "examples/plans/converging_lens.json").read_text())


def test_a_still_picture_needs_no_motion(tmp_path):
    runner = AskRunner(runs_dir=tmp_path)
    run_dir, manifest = runner.ask("lens", plan=_lens(), to="gif")
    assert manifest["status"] == "completed" and manifest["skipped"] == ["gif"]
    assert (run_dir / "figure.png").exists() and not (run_dir / "anim.gif").exists()
    assert "**Calculated:**" in (run_dir / "answer.md").read_text()
    _, data = _page_data(runner.explore(run_dir, {"do": [3, 5], "h": [1, 2]}))
    assert data["still"] and data["together"] == [0, 1] and data["gaps"] == 0
    for key, k in data["grid"].items():  # 1/f = 1/do + 1/di
        do = data["sliders"][0]["values"][int(key.split(",")[0])]
        assert data["systems"][k]["values"]["di_rays"] == pytest.approx(2 * do / (do - 2))


def test_wrong_optics_are_caught(tmp_path):
    from mythos.lesson.runner import PhysicsCheckFailed

    plan = _lens()
    plan["sim"]["quantities"]["di_theory"]["expr"] = "1/(1/f + 1/do)"
    with pytest.raises(PhysicsCheckFailed):
        AskRunner(runs_dir=tmp_path).ask("lens", plan=plan, to="text")


def test_sliders_are_combined_as_far_as_time_allows():
    from mythos.lesson.explore import layout

    nine = {k: [float(v) for v in range(1, 10)] for k in "abc"}
    own = {"a": 5.0, "b": 2.0, "c": 5.0}
    values, together = layout(nine, own, 0.05)
    assert together == ["a", "b", "c"] and [len(v) for v in values.values()] == [5, 5, 5]
    assert all(v[0] == 1 and v[-1] == 9 and own[k] in v for k, v in values.items())
    values, together = layout(nine, own, 0.5)
    assert together == ["a", "b"] and [len(v) for v in values.values()] == [7, 7, 9]
    assert layout(nine, own, 5.0) == (nine, [])
    chosen = {"a": nine["a"], "b": nine["b"]}
    assert layout(chosen, own, 0.1, chosen=True) == (chosen, ["a", "b"])


def test_a_failed_combination_is_a_gap_not_a_lost_slider():
    from types import SimpleNamespace

    from mythos.lesson.explore import _solve_all

    def system(**params):
        return SimpleNamespace(params={"a": 1.0, "b": 1.0} | params, param_info={}), ({}, {})

    asked = []

    def solve(changed):
        asked.append(changed)
        return None if changed == {"a": 2.0, "b": 2.0} else system(**changed)

    import mythos.lesson.explore as page
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(page, "_drawable", lambda *a: True)
        patch.setattr(page, "_about", lambda result, name: (name, ""))
        solved, offered = _solve_all(system(), solve, {"a": [1.0, 2.0], "b": [1.0, 2.0]}, lambda: 0.0, False)
    assert len(solved) == 3 and offered["gaps"] == 1 and offered["together"] == [0, 1]
    assert "1,1" not in offered["grid"] and set(offered["grid"]) == {"0,0", "1,0", "0,1"}
    assert len(asked) == 3 and not any(s["leftOut"] for s in offered["sliders"])


def test_packed_values_keep_their_shape_when_thinned():
    import numpy as np

    from mythos.lesson.explore import MOMENTS, pack

    t = np.linspace(0, 1, MOMENTS)
    for values, most in ((np.sin(3 * t), 151), (np.sin(300 * t), MOMENTS), (0 * t + 2, 1)):
        back = _unpack(pack(values))
        assert len(back) <= most
        again = np.interp(t, np.linspace(0, 1, len(back)), back) if len(back) > 1 else back
        assert np.abs(again - values).max() < 0.0065


def test_the_gallery_lists_runs_and_keeps_itself_current(tmp_path):
    from mythos.lesson import gallery

    with pytest.raises(ValueError, match="no runs"):
        gallery.write(tmp_path)
    runner = AskRunner(runs_dir=tmp_path)
    runner.ask("First <b>question</b>", plan=_lens(), to="text")
    assert not (tmp_path / gallery.FILE).exists()  # only once the user asks for it
    text = gallery.write(tmp_path).read_text()
    assert text.count("<li ") == 1 and "First &lt;b&gt;" in text and "<b>question" not in text
    broken = tmp_path / "20200101-000000-broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{")
    run_dir, _ = runner.ask("Second", plan=_lens(), to="plot")
    text = (tmp_path / gallery.FILE).read_text()
    assert text.count("<li ") == 3 and "Unfinished" in text
    assert f'src="{run_dir.name}/figure.png"' in text
    assert text.index("Second") < text.index("First &lt;") < text.index("broken")


def test_a_hidden_thing_loses_its_label():
    from phy.scene import label_shown

    look, arrays, _ = _painted([
        {"type": "ball", "center": ["6*t - 3", 0, 0], "radius": 0.4, "label": "ball"},
        {"type": "box", "at": [0, 0, 0], "width": 2, "depth": 2, "height": 2, "label": "box"},
        {"type": "arrow", "from": [-3, 0, 0], "vector": [0, 0, "4*t"], "label": "up"}])
    ball, box, arrow = (label_shown(look["items"][i], arrays, i, look["view"]) for i in range(3))
    assert not ball[0] and ball[-1] and box.all()
    assert not arrow[2] and arrow[-1]  # its tip comes out above the box


def test_a_label_keeps_off_another_named_thing():
    import numpy as np

    from phy.scene import place_labels

    # A big plate all round makes every corner bad; the other ball must still count.
    here = np.zeros((1, 30, 2))
    plate, other = (np.zeros((30, 2)), np.full(2, 9.0), 1.0), (np.full((30, 2), 0.8), np.full(2, 0.6), 20.0)
    offset = place_labels(here, np.array([[1.0, 0.4]]), np.array([0.2]), [], [-9, 9, -9, 9],
                          also=[[plate, other]])[0]
    assert (offset == offset[0]).all() and not (offset[0] > 0).all()
    hidden = place_labels(here, np.array([[1.0, 0.4]]), np.array([0.2]), [], [-9, 9, -9, 9],
                          also=[[plate, other]], shown=np.zeros((1, 30)))[0]
    assert (hidden[0] > 0).all()  # nothing to avoid while nobody sees it
