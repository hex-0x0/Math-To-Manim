"""Lesson profile: plan validation, number filling, and the runner without rendering."""

import json

import pytest

pytest.importorskip("phy")

from mythos.lesson import plan as plan_mod  # noqa: E402
from mythos.lesson.runner import LessonRunner, model_catalog  # noqa: E402

GOOD = {
    "title": "t", "claim": "c", "model": "damped_pendulum", "params": {"zeta": 0.1},
    "beats": [
        {"kind": "headline", "text": "Why does it stop?"},
        {"kind": "plot", "series": ["theta", "envelope"], "t_max": 10,
         "marks": [{"t": "{tau}", "label": "tau = {tau:.2f} s"}], "caption": "Peaks shrink."},
        {"kind": "value", "text": "Keeps {swing_ratio:.0%} of its angle"},
        {"kind": "rig", "series": "theta", "t_max": 6},
    ],
}


@pytest.fixture(scope="module")
def meta():
    return model_catalog()[1]["damped_pendulum"]


def test_good_plan_passes(meta):
    assert plan_mod.validate(GOOD, meta) == []


@pytest.mark.parametrize("beat, problem", [
    ({"kind": "value", "text": "Period is 2.016 s"}, "typed number"),
    ({"kind": "value", "text": "Period is {nope:.2f} s"}, "names no model quantity"),
    ({"kind": "plot", "series": ["missing"]}, "not in"),
    ({"kind": "plot", "series": ["theta"], "marks": [{"t": 2, "label": "x"}]}, "placeholder"),
    ({"kind": "dance"}, "kind must be"),
])
def test_bad_beats_are_named(meta, beat, problem):
    plan = {**GOOD, "beats": [beat]}
    assert any(problem in e for e in plan_mod.validate(plan, meta))


def test_limits_and_params(meta):
    many = {**GOOD, "beats": [{"kind": "headline", "text": "x"}] * 9}
    assert any("limit is" in e for e in plan_mod.validate(many, meta))
    bad = {**GOOD, "params": {"mass": 2}}
    assert any("not a parameter" in e for e in plan_mod.validate(bad, meta))


def test_fill_uses_computed_values():
    filled = plan_mod.fill(GOOD, {"tau": 3.19276, "swing_ratio": 0.5318})
    assert filled["beats"][1]["marks"][0] == {"t": 3.19276, "label": "tau = 3.19 s"}
    assert filled["beats"][2]["text"] == "Keeps 53% of its angle"


def test_runner_one_call_then_physics(tmp_path):
    calls = []

    def fake_model(prompt, **_):
        calls.append(prompt)
        return json.dumps(GOOD)

    runner = LessonRunner(runs_dir=tmp_path, run_model=fake_model, log=lambda _: None)
    manifest = runner.run("why does a pendulum stop", render=False)
    run_dir = tmp_path / manifest["run_id"]
    assert len(calls) == 1 and "damped_pendulum" in calls[0]
    lesson = json.loads((run_dir / "lesson.json").read_text())
    assert lesson["beats"][2]["text"] == "Keeps 53% of its angle"
    assert json.loads((run_dir / "checks.json").read_text())["verified"] is True
    assert (run_dir / "data.npz").exists() and (run_dir / "lesson_scene.py").exists()


def test_runner_sends_a_bad_plan_back_once(tmp_path):
    replies = [json.dumps({**GOOD, "beats": [{"kind": "value", "text": "T is 2.016 s"}]}),
               json.dumps(GOOD)]
    prompts = []

    def fake_model(prompt, **_):
        prompts.append(prompt)
        return replies[len(prompts) - 1]

    LessonRunner(runs_dir=tmp_path, run_model=fake_model, log=lambda _: None).run(
        "q", render=False)
    assert len(prompts) == 2 and "typed number" in prompts[1]
