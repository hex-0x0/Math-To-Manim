"""Resuming a Mythos run from the artifacts an earlier run left on disk."""

import json

import pytest

from mythos.harness import MythosHarness, plan_resume
from mythos.layout import read_manifest
from mythos.lifecycle import mark_run_failed
from mythos.layout import write_manifest
from mythos.stages import OFFLINE_SCENE, STAGES

STAGE_REPLY = json.dumps({
    "formulas": [{"id": "F1", "latex_parts": ["x"]}],
    "shots": [{"beat": i, "move": "HOLD"} for i in range(8)],
    "notes": "x" * 600,
})


class FakeModel:
    """Stands in for the Claude CLI and records which steps it was asked for."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, prompt, *, system_extra, command, model, timeout):
        if prompt.startswith("You are the Mythos scene composer's hands"):
            self.calls.append("codegen")
            return f"```python\n{OFFLINE_SCENE}\n```"
        self.calls.append("stage")
        return STAGE_REPLY


def _failed_run(tmp_path, *, drop: tuple[str, ...]):
    """An offline run, then delete ``drop`` files and mark it failed."""
    manifest = MythosHarness(offline=True, runs_dir=tmp_path).run("resume me")
    run_dir = tmp_path / manifest["run_id"]
    # Offline stand-ins are too small to pass the health check; use real-sized ones.
    for stage in STAGES:
        payload = json.loads(STAGE_REPLY) | {"stage": stage.slug}
        (run_dir / stage.artifact).write_text(json.dumps(payload), encoding="utf-8")
    for name in drop:
        (run_dir / name).unlink()
    manifest = read_manifest(run_dir)
    mark_run_failed(manifest, TimeoutError("scene-composer timed out"))
    write_manifest(run_dir, manifest)
    return run_dir


def test_plan_starts_at_first_missing_artifact(tmp_path):
    run_dir = _failed_run(tmp_path, drop=("06_scene_spec.json", "mythos_scene.py"))
    assert plan_resume(run_dir) == (5, False)
    assert plan_resume(run_dir, "curriculum") == (2, False)


def test_plan_rejects_degenerate_artifact(tmp_path):
    run_dir = _failed_run(tmp_path, drop=("mythos_scene.py",))
    (run_dir / "04_math_dossier.json").write_text('{"formulas": []}', encoding="utf-8")
    assert plan_resume(run_dir) == (3, False)


def test_plan_reuses_code_unless_forced(tmp_path):
    run_dir = _failed_run(tmp_path, drop=())
    assert plan_resume(run_dir) == (len(STAGES), True)
    assert plan_resume(run_dir, "codegen") == (len(STAGES), False)
    assert plan_resume(run_dir, "render") == (len(STAGES), True)


def test_plan_render_needs_a_scene(tmp_path):
    run_dir = _failed_run(tmp_path, drop=("mythos_scene.py",))
    with pytest.raises(ValueError):
        plan_resume(run_dir, "render")


def test_plan_rejects_unknown_step(tmp_path):
    run_dir = _failed_run(tmp_path, drop=())
    with pytest.raises(ValueError):
        plan_resume(run_dir, "nope")


def test_resume_runs_only_the_missing_steps(tmp_path):
    run_dir = _failed_run(tmp_path, drop=("06_scene_spec.json", "mythos_scene.py"))
    kept = {s.artifact: (run_dir / s.artifact).read_text(encoding="utf-8")
            for s in STAGES[:5]}
    fake = FakeModel()
    harness = MythosHarness(runs_dir=tmp_path, run_model=fake, log=lambda _: None)

    manifest = harness.resume(run_dir)

    assert fake.calls == ["stage", "codegen"]
    for name, text in kept.items():
        assert (run_dir / name).read_text(encoding="utf-8") == text
    assert (run_dir / "06_scene_spec.json").exists()
    assert manifest["status"]["run"] == "completed"
    assert "error" not in manifest and "failed_utc" not in manifest
    assert manifest["resumes"][-1]["from"] == "scene-composer"
    slugs = [r["stage"] for r in manifest["stages"]]
    assert slugs[:6] == [s.slug for s in STAGES]
    assert slugs.count("scene-composer") == 1


def test_resume_feeds_the_saved_prior_artifact(tmp_path):
    run_dir = _failed_run(tmp_path, drop=("06_scene_spec.json", "mythos_scene.py"))
    seen = []

    def model(prompt, **_):
        seen.append(prompt)
        if prompt.startswith("You are the Mythos scene composer's hands"):
            return f"```python\n{OFFLINE_SCENE}\n```"
        return STAGE_REPLY

    MythosHarness(runs_dir=tmp_path, run_model=model, log=lambda _: None).resume(run_dir)
    shot_list = json.loads((run_dir / "05_shot_list.json").read_text(encoding="utf-8"))
    assert json.dumps(shot_list, indent=2) in seen[0]


def test_resume_with_complete_run_makes_no_model_calls(tmp_path):
    run_dir = _failed_run(tmp_path, drop=())
    fake = FakeModel()
    manifest = MythosHarness(runs_dir=tmp_path, run_model=fake,
                             log=lambda _: None).resume(run_dir)
    assert fake.calls == []
    assert manifest["status"]["run"] == "completed"
