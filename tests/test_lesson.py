"""Ask runs: plan validation across levels, number filling, and climbing without Manim."""

import json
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
    "gif": {"series": ["theta"], "t_max": 3},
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
    "gif": {"expression": "sin(a*x)/x", "var": "x", "range": [0.1, 20], "params": {},
            "sweep": ["a", 0.5, 2], "title": "Stretching sinc", "x_label": "x",
            "y_label": "sin(ax)/x"},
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
    ({"gif": {"series": []}}, "non-empty"),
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
    gif = {**SYMBOLIC["gif"], "sweep": ["b", 0, 1]}
    assert any("give values" in e for e in plan_mod.validate({**SYMBOLIC, "gif": gif}, None))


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
    run_dir, manifest = runner.ask("sinc", plan=SYMBOLIC, to="gif")
    assert "**Unchecked:**" in (run_dir / "answer.md").read_text()
    assert json.loads((run_dir / "figure.json").read_text())["verified"] is None
    assert (run_dir / "anim.gif").exists()
    runner.render_timeout = 1  # video is null, so nothing renders
    manifest = runner.more(run_dir)
    assert manifest["skipped"] == ["video"] and next_level(manifest) == "explainer"


def test_runner_sends_a_bad_plan_back_once(tmp_path):
    bad = {**GOOD, "beats": [{"kind": "value", "text": "T is 2.016 s"}]}
    runner, prompts = _runner(tmp_path, [json.dumps(bad), json.dumps(GOOD)])
    runner.ask("q")
    assert len(prompts) == 2 and "typed number" in prompts[1]
