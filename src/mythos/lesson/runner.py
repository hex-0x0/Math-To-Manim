"""The lesson pipeline: plan (1 model call) -> simulate + check -> assemble -> render.

Files in the run directory:
    question.txt      what the learner asked
    plan.raw.txt      the model's reply (plan.retry.raw.txt if it was sent back once)
    plan.json         the plan as written (placeholders intact)
    checks.json       the physics checks and quantities (phy provenance stamp)
    data.npz          the model's arrays
    lesson.json       the plan with every number filled in
    lesson_scene.py   a fixed 6-line scene that plays lesson.json
    lesson.mp4        the video (copied out of media/)
    manifest.json     timings and status

Nothing is rendered when a physics check fails.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from mythos import backends
from mythos.charter import extract_json_object
from mythos.layout import create_run_dir
from mythos.lesson import plan as plan_mod
from mythos.render import render_scene_file
from mythos.settings import DEFAULT_COMMAND, DEFAULT_MODEL, DEFAULT_TIMEOUT, default_runs_dir

SCENE_FILE = "lesson_scene.py"
SCENE_NAME = "Lesson"
SCENE_SOURCE = '''from pathlib import Path
from manim import Scene
from mythos.lesson.components import run_lesson

class Lesson(Scene):
    def construct(self):
        run_lesson(self, Path(__file__).resolve().parent)
'''


class PhysicsCheckFailed(RuntimeError):
    pass


def _log(message: str) -> None:
    print(f"  [lesson] {message}", file=sys.stderr, flush=True)


def model_catalog() -> tuple[str, dict[str, dict]]:
    """The planner's view of every phy model, and the same data keyed by name."""
    from phy.models import REGISTRY, get  # noqa: F401 - registers models

    metas = {}
    for name in sorted(REGISTRY):
        cls = REGISTRY[name]
        meta = cls.describe()
        meta["has_rig"] = hasattr(cls, "rig")
        metas[name] = meta
    return json.dumps(list(metas.values()), separators=(",", ":")), metas


class LessonRunner:
    def __init__(self, *, command: str = DEFAULT_COMMAND, model: str = DEFAULT_MODEL,
                 timeout: float = DEFAULT_TIMEOUT, render_timeout: float = 900.0,
                 runs_dir: Path | None = None,
                 run_model: Callable[..., str] = backends.run_model,
                 log: Callable[[str], None] = _log):
        self.command, self.model, self.timeout = command, model, timeout
        self.render_timeout = render_timeout
        self.runs_dir = Path(runs_dir) if runs_dir else default_runs_dir().parent / "lessons"
        self.run_model = run_model
        self.log = log

    # ------------------------------------------------------------------ #

    def run(self, question: str, *, render: bool = True, quality: str = "l",
            plan: dict | None = None) -> dict:
        run_dir = create_run_dir(self.runs_dir, question)
        (run_dir / "question.txt").write_text(question, encoding="utf-8")
        manifest = {"run_id": run_dir.name, "question": question, "model": self.model,
                    "created_utc": datetime.now(timezone.utc).isoformat(), "steps": []}
        self._save(run_dir, manifest)
        try:
            self._run(run_dir, manifest, question, render=render, quality=quality, plan=plan)
            manifest["status"] = "completed"
        except BaseException as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"[:3000]
            self._save(run_dir, manifest)
            raise
        self._save(run_dir, manifest)
        return manifest

    def resume(self, run_dir: Path, *, render: bool = True, quality: str = "l") -> dict:
        """Re-use a saved plan.json: re-check, re-assemble and re-render. No model call."""
        run_dir = Path(run_dir)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        manifest["steps"] = [s for s in manifest.get("steps", []) if s["step"] == "plan"]
        manifest.pop("error", None)
        self._run(run_dir, manifest, manifest["question"], render=render, quality=quality,
                  plan=plan, replan=False)
        manifest["status"] = "completed"
        self._save(run_dir, manifest)
        return manifest

    # ------------------------------------------------------------------ #

    def _run(self, run_dir: Path, manifest: dict, question: str, *, render: bool,
             quality: str, plan: dict | None, replan: bool = True) -> None:
        catalog, metas = model_catalog()

        started = time.time()
        if plan is None:
            plan = self._plan(run_dir, question, catalog, metas)
        elif replan:
            problems = plan_mod.validate(plan, metas.get(plan.get("model") or ""))
            if problems:
                raise ValueError("the given plan is invalid:\n- " + "\n- ".join(problems))
        (run_dir / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
        if replan:
            self._step(run_dir, manifest, "plan", started)
        self.log(f"plan: {len(plan['beats'])} beats, model {plan.get('model')!r}")

        started = time.time()
        values: dict[str, float] = {}
        meta = None
        if plan.get("model"):
            from phy.checks import report
            from phy.models import get

            result = get(plan["model"])(**(plan.get("params") or {})).run()
            stamp = result.stamp()
            (run_dir / "checks.json").write_text(json.dumps(stamp, indent=1, default=float),
                                                 encoding="utf-8")
            if not result.verified:
                raise PhysicsCheckFailed("physics checks failed; not rendering:\n"
                                         + report(result.checks))
            np.savez_compressed(run_dir / "data.npz", t=result.t,
                                **{k: s.values for k, s in result.series.items()})
            values = {k: q.value for k, q in result.quantities.items()} | result.params
            meta = metas[plan["model"]] | {"params": result.params}
            self.log(f"physics: {len(result.checks)} checks passed")
        self._step(run_dir, manifest, "physics", started)

        lesson = plan_mod.fill(plan, values) | {"model_meta": meta}
        (run_dir / "lesson.json").write_text(json.dumps(lesson, indent=1), encoding="utf-8")
        (run_dir / SCENE_FILE).write_text(SCENE_SOURCE, encoding="utf-8")
        if not render:
            return

        started = time.time()
        self.log(f"rendering -q{quality}")
        outcome = render_scene_file(run_dir, scene_file=run_dir / SCENE_FILE,
                                    scene_name=SCENE_NAME, quality=quality,
                                    timeout=self.render_timeout)
        (run_dir / "render.log").write_text(outcome.output, encoding="utf-8")
        self._step(run_dir, manifest, "render", started)
        if outcome.exit_code != 0:
            raise RuntimeError(f"render failed (exit {outcome.exit_code}); see "
                               f"{run_dir / 'render.log'}\n{outcome.output[-2000:]}")
        videos = sorted((run_dir / "media").rglob(f"{SCENE_NAME}.mp4"),
                        key=lambda p: p.stat().st_mtime)
        if videos:
            shutil.copy2(videos[-1], run_dir / "lesson.mp4")
            manifest["video"] = str(run_dir / "lesson.mp4")
            self.log(f"video -> {run_dir / 'lesson.mp4'}")

    def _plan(self, run_dir: Path, question: str, catalog: str, metas: dict) -> dict:
        prompt = plan_mod.planner_prompt(question, catalog)
        raw = self._call(prompt)
        (run_dir / "plan.raw.txt").write_text(raw, encoding="utf-8")
        plan = extract_json_object(raw)
        problems = plan_mod.validate(plan, metas.get(plan.get("model") or ""))
        if not problems:
            return plan
        self.log("plan rejected, sending it back once: " + "; ".join(problems)[:300])
        retry = (f"{prompt}\nYOUR PREVIOUS PLAN:\n{json.dumps(plan)}\n\n"
                 "IT WAS REJECTED FOR:\n- " + "\n- ".join(problems)
                 + "\nReturn a corrected plan (the whole JSON object).")
        raw = self._call(retry)
        (run_dir / "plan.retry.raw.txt").write_text(raw, encoding="utf-8")
        plan = extract_json_object(raw)
        problems = plan_mod.validate(plan, metas.get(plan.get("model") or ""))
        if problems:
            raise ValueError("plan rejected twice:\n- " + "\n- ".join(problems))
        return plan

    def _call(self, prompt: str) -> str:
        return self.run_model(prompt, system_extra=None, command=self.command,
                              model=self.model, timeout=self.timeout)

    def _step(self, run_dir: Path, manifest: dict, name: str, started: float) -> None:
        manifest["steps"].append({"step": name, "seconds": round(time.time() - started, 2)})
        self._save(run_dir, manifest)

    @staticmethod
    def _save(run_dir: Path, manifest: dict) -> None:
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
