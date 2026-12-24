"""Ask a question, get the level you want: text -> plot -> gif -> video -> explainer.

One model call writes a plan for every level. The physics model runs and its
checks must pass before anything is written. Then each level up to the one
asked for is rendered from that same plan, so a later level never needs the
model again and never disagrees with an earlier one. ``more`` climbs a saved
run further.

Files in the run directory:
    question.txt      what the learner asked
    plan.raw.txt      the model's reply (plan.retry.raw.txt if it was sent back once)
    plan.json         the plan as written (placeholders intact)
    plan.failed.json  the first plan, if its physics failed and the model corrected it once
    checks.json       the physics checks and quantities (phy provenance stamp)
    data.npz          the model's arrays
    lesson.json       the plan with every number filled in
    answer.md         level 1, text
    figure.png        level 2, plot          (figure.json: its provenance)
    anim.gif          level 3, gif           (anim.json: its provenance)
    video.mp4         level 4, video         (render-video.log)
    explainer.mp4     level 5, explainer     (render-explainer.log)
    lesson_scene.py   the fixed Manim template for levels 4 and 5
    explore.html      the interactive page, if it was asked for
    followups.md      follow-up questions and their answers, if any were asked
    manifest.json     timings, outputs and status

Nothing is written past plan.json when a physics check fails.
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
from mythos.lesson.plan import LEVEL_KEYS, LEVELS
from mythos.render import render_scene_file
from mythos.settings import DEFAULT_COMMAND, DEFAULT_MODEL, DEFAULT_TIMEOUT, default_runs_dir

OUTPUTS = {"text": "answer.md", "plot": "figure.png", "gif": "anim.gif",
           "video": "video.mp4", "explainer": "explainer.mp4"}
SCENES = {"video": "Video", "explainer": "Explainer"}  # classes in SCENE_SOURCE
MAX_COMPARED = 4  # systems side by side
CHART_FILE = "chart.json"  # the figure's curves, for the chart beat
EXPLORE_FILE = "explore.html"
FOLLOW_FILE = "followups.md"
SOLVED_DIR = ".solved"  # slow solutions, shared by every run
SCENE_FILE = "lesson_scene.py"
SCENE_SOURCE = '''from pathlib import Path
from manim import Scene
from mythos.lesson.components import run_lesson

HERE = Path(__file__).resolve().parent


class Video(Scene):
    def construct(self):
        run_lesson(self, HERE, "video")


class Explainer(Scene):
    def construct(self):
        run_lesson(self, HERE, "beats")
'''


class PhysicsCheckFailed(RuntimeError):
    """The physics ran and failed; ``problems`` names each failure."""

    def __init__(self, message: str, problems: list[str]):
        super().__init__(message)
        self.problems = problems


def _log(message: str) -> None:
    print(f"  [ask] {message}", file=sys.stderr, flush=True)


def model_catalog() -> tuple[str, dict[str, dict]]:
    """The planner's view of every phy model, and the same data keyed by name."""
    from phy.models import REGISTRY

    metas = {}
    for name in sorted(REGISTRY):
        cls = REGISTRY[name]
        meta = cls.describe()
        meta["has_rig"] = hasattr(cls, "rig")
        meta["has_scene"] = hasattr(cls, "scene")
        metas[name] = meta
    return json.dumps(list(metas.values()), separators=(",", ":")), metas


def default_ask_dir() -> Path:
    return default_runs_dir().parent / "ask"


def latest_run(runs_dir: Path | None = None) -> Path:
    runs_dir = Path(runs_dir or default_ask_dir())
    runs = sorted(p for p in runs_dir.glob("*") if (p / "manifest.json").exists())
    if not runs:
        raise SystemExit(f"no runs in {runs_dir}")
    return runs[-1]


def next_level(manifest: dict) -> str | None:
    """The cheapest level above everything this run already has."""
    done = [LEVELS.index(lv) for lv in manifest.get("outputs", {})] + \
           [LEVELS.index(lv) for lv in manifest.get("skipped", [])]
    top = max(done, default=-1)
    return LEVELS[top + 1] if top + 1 < len(LEVELS) else None


class AskRunner:
    def __init__(self, *, command: str = DEFAULT_COMMAND, model: str = DEFAULT_MODEL,
                 timeout: float = DEFAULT_TIMEOUT, render_timeout: float = 900.0,
                 runs_dir: Path | None = None,
                 run_model: Callable[..., str] = backends.run_model,
                 log: Callable[[str], None] = _log):
        self.command, self.model, self.timeout = command, model, timeout
        self.render_timeout = render_timeout
        self.runs_dir = Path(runs_dir) if runs_dir else default_ask_dir()
        self.run_model = run_model
        self.log = log

    # ------------------------------------------------------------------ #

    def ask(self, question: str, *, to: str = "text", quality: str = "l",
            plan: dict | None = None) -> tuple[Path, dict]:
        """Plan (one model call, or ``plan`` as given), check the physics, render up to ``to``."""
        catalog, metas = model_catalog()
        prompt = plan_mod.planner_prompt(question, catalog)
        return self._start(question, prompt, metas, to, quality, plan=plan)

    def change(self, run_dir: Path, *, params: dict[str, float] | None = None,
               request: str | None = None, to: str | None = None,
               quality: str = "l") -> tuple[Path, dict]:
        """A new run from a saved one: other parameter values, or a change in words.

        New values alone need no model call, unless the physics checks fail
        with them; a request in words takes one call. Renders to the level the
        saved run had reached unless ``to`` is given.
        """
        run_dir = Path(run_dir)
        old = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        question = old["question"]
        catalog, metas = model_catalog()
        prompt = plan_mod.planner_prompt(question, catalog)
        if params:
            plan = plan_mod.with_params(plan, params)
            listed = ", ".join(f"{k} = {v:g}" for k, v in params.items())
            prompt += f"\nUse these parameter values, chosen by the learner: {listed}\n"
        if request:
            prompt = plan_mod.change_prompt(prompt, plan, request)
        target = to or max(old.get("outputs") or ["text"], key=LEVELS.index)
        return self._start(question, prompt, metas, target, quality,
                           plan=None if request else plan, repair=True,
                           extra={"changed_from": run_dir.name, "changed_params": params or {},
                                  "change_request": request})

    def compare(self, run_dir: Path, name: str, values: list[float],
                params: dict[str, float] | None = None) -> list[Path]:
        """The same system with several values of one parameter, side by side. No model call.

        Adds ``compare-<name>.png`` (one curve per value) and, when there is a
        scene, ``compare-<name>.gif`` (all of them moving on one clock) to the run.
        """
        from phy import render as phy_render
        from phy import scene as phy_scene

        run_dir = Path(run_dir)
        if not 2 <= len(set(values)) == len(values) <= MAX_COMPARED:
            raise ValueError(f"compare 2 to {MAX_COMPARED} different values of a parameter")
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        _, metas = model_catalog()
        started = time.time()
        solved = []
        for value in values:
            label = f"{name} = {value:g}"
            variant = plan_mod.with_params(plan, (params or {}) | {name: value})
            problems = self._problems(variant, metas)
            if problems:
                raise ValueError(f"{label}: " + "; ".join(problems))
            try:
                result, _, scene = self._solve(variant, metas)
            except PhysicsCheckFailed as exc:
                raise PhysicsCheckFailed(f"with {label}, {exc}", exc.problems) from None
            solved.append((label, result, scene))
            self.log(f"{label}: {len(result.checks)} checks passed")
        # What the comparison shows is part of its name, so another one does not replace it.
        fixed = "".join(f"-{k}-{v:g}" for k, v in (params or {}).items())
        stem = f"compare-{name}-" + "-".join(f"{v:g}" for v in values) + fixed
        title = plan.get("title")
        outputs = [phy_render.compare([(label, r) for label, r, _ in solved],
                                      plan.get("figure") or {}, run_dir / f"{stem}.png",
                                      title=title)]
        if all(scene for *_, scene in solved):
            gif = plan.get("gif") or {}
            outputs.append(phy_scene.animate_side_by_side(
                [(label, *scene, r.t) for label, r, scene in solved], run_dir / f"{stem}.gif",
                t_max=gif.get("t_max"), speed=float(gif.get("speed", 1.0)), title=title,
                stamp={"compared": name, "systems": [r.stamp() for _, r, _ in solved]}))
        manifest.setdefault("comparisons", []).append(
            {"parameter": name, "values": values, "params": params or {},
             "outputs": [str(p) for p in outputs]})
        self._step(run_dir, manifest, "compare", started)
        return outputs

    def explore(self, run_dir: Path, swept: dict[str, list[float]] | None = None) -> Path:
        """An interactive page of a saved run, with a slider for each parameter in ``swept``
        (name to values; by default the ones the plan makes most of). No model call."""
        from mythos.lesson import explore as page

        run_dir = Path(run_dir)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        _, metas = model_catalog()
        started = time.time()
        result, meta, scene = self._solve(plan, metas)
        if scene is None:
            raise ValueError("this run has no scene, so there is nothing to explore")
        for name, values in (swept or {}).items():
            plan_mod.with_params(plan, {name: values[0]})  # says so if there is no such parameter
        chosen = bool(swept)
        swept = page.choices(plan, result.params, swept)
        self.log("solving for other values of " + ", ".join(swept))

        def solve(changed: dict[str, float]):
            variant = plan_mod.with_params(plan, changed)
            if self._problems(variant, metas):
                return None
            try:
                with np.errstate(invalid="ignore", divide="ignore"):  # the page shows a dash
                    other, _, drawn = self._solve(variant, metas, theory=False)
            except (PhysicsCheckFailed, ValueError):  # or there is nothing finite to draw
                return None
            return other, drawn

        lesson = plan_mod.fill(plan, _values(result)) | {"model_meta": meta}
        data = page.build(plan, lesson, (result, scene), solve, swept, time.time, chosen)
        kind = {"simulated": "simulation", "calculated": "calculation"}.get(
            getattr(result, "kind", ""), "physics model")
        note = (f"Every system here was solved in Python by the {kind}, and passed its "
                "accuracy checks. This page only draws them.")
        media = [run_dir / OUTPUTS[level] for level in ("plot", "video", "explainer")
                 if (run_dir / OUTPUTS[level]).exists()]
        out = run_dir / EXPLORE_FILE
        out.write_text(page.page(data, lesson, manifest["question"], note, media,
                                 manifest.get("followups") or []), encoding="utf-8")
        self._step(run_dir, manifest, "explore", started)
        self._refresh_gallery(run_dir)
        return out

    def follow(self, run_dir: Path, question: str) -> str:
        """Answer a question about a saved run, in text. One model call.

        The model may ask for more measurements or other parameter values. They are
        computed here, and the checks must pass, before its text is filled in.
        """
        run_dir = Path(run_dir)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        _, metas = model_catalog()
        started = time.time()
        result, *_ = self._solve(plan, metas)
        before = _values(result)
        listed = [f"{name} = {_number(q.value, q.unit)}: {q.description}"
                  for name, q in (result.quantities if result else {}).items()]
        listed += [f"{name} = {value:g} (parameter)"
                   for name, value in (result.params if result else {}).items()]
        earlier = manifest.setdefault("followups", [])
        prompt = plan_mod.follow_prompt(question, plan, listed or ["nothing: it has no physics"],
                                        plan_mod.fill(plan, before)["answer"]["text"], earlier)

        def attempt(raw: str):
            """The reply, its result and its problems."""
            reply = extract_json_object(raw)
            problems = plan_mod.check_follow(reply, plan, metas.get(plan.get("model") or ""))
            if problems:
                return reply, None, problems
            if not (reply.get("params") or reply.get("quantities")):
                return reply, result, []
            try:
                return reply, self._solve(plan_mod.followed(plan, reply), metas)[0], []
            except PhysicsCheckFailed as exc:
                return reply, None, exc.problems

        self.log("answering (one model call)")
        reply, found, problems = attempt(self._call(prompt))
        if problems:
            self.log("answer rejected, sending it back once: " + "; ".join(problems)[:300])
            reply, found, problems = attempt(self._call(
                f"{prompt}\nYOUR PREVIOUS REPLY:\n{json.dumps(reply)}\n\nIT WAS REJECTED FOR:\n- "
                + "\n- ".join(problems) + "\nReturn a corrected reply (the whole JSON object)."))
            if problems:
                raise ValueError("answer rejected twice:\n- " + "\n- ".join(problems))
        params = reply.get("params") or {}
        values = _values(found) | ({f"was_{k}": v for k, v in before.items()} if params else {})
        text = plan_mod.fill_text(reply["text"], values).strip()
        parts = [f"## {question}", "", text, ""]
        if reply.get("equation"):
            parts += ["$$", str(reply["equation"]), "$$", ""]
        if params:
            pairs = " ".join(f"{k}={v:g}" for k, v in params.items())
            parts += [f"Computed with `{pairs}`; every check passed. To see it move: "
                      f"`m2m change {pairs}`", ""]
        if reply.get("next"):
            verb = "change " if reply["next"]["do"] == "change" else ""
            asked = reply["next"]["text"].replace('"', "'")
            parts += [f'This run cannot show that. Try: `m2m {verb}"{asked}"`', ""]
        shown = "\n".join(parts)
        with (run_dir / FOLLOW_FILE).open("a", encoding="utf-8") as out:
            out.write(shown + "\n")
        earlier.append({"question": question, "text": text, "params": params,
                        "quantities": reply.get("quantities") or {}})
        self._step(run_dir, manifest, "follow", started)
        return shown

    def _start(self, question: str, prompt: str, metas: dict, to: str, quality: str, *,
               plan: dict | None, repair: bool | None = None,
               extra: dict | None = None) -> tuple[Path, dict]:
        """A new run directory, planned (unless ``plan`` is given) and rendered up to ``to``.

        With ``repair`` (default: when the model wrote the plan), a plan whose
        physics fails its checks goes back to the model once.
        """
        if to not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        repair = plan is None if repair is None else repair
        run_dir = create_run_dir(self.runs_dir, question)
        (run_dir / "question.txt").write_text(question, encoding="utf-8")
        manifest = {"run_id": run_dir.name, "question": question,
                    "model": self.model if plan is None else None,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "steps": [], "outputs": {}, "skipped": []} | (extra or {})
        self._save(run_dir, manifest)

        def save_plan(chosen: dict) -> None:
            (run_dir / "plan.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")

        def work():
            chosen = plan
            if chosen is None:
                started = time.time()
                self.log("planning (one model call, usually 20-80 s)")
                chosen = self._plan(run_dir, prompt, metas)
                self._step(run_dir, manifest, "plan", started)
            else:
                problems = self._problems(chosen, metas)
                if problems:
                    raise ValueError("the given plan is invalid:\n- " + "\n- ".join(problems))
            save_plan(chosen)
            try:
                physics = self._physics(run_dir, manifest, chosen, metas)
            except PhysicsCheckFailed as exc:
                if not repair:
                    raise
                self.log("the physics checks failed, sending the plan back once:\n"
                         + "\n".join(f"      {p}" for p in exc.problems))
                started = time.time()
                manifest["repaired"] = exc.problems
                manifest["model"] = self.model
                (run_dir / "plan.failed.json").write_text(json.dumps(chosen, indent=1),
                                                          encoding="utf-8")
                chosen = self._plan(run_dir, plan_mod.retry_prompt(prompt, chosen, exc.problems),
                                    metas, name="plan.repair")
                self._step(run_dir, manifest, "repair", started)
                save_plan(chosen)
                physics = self._physics(run_dir, manifest, chosen, metas)
            self._climb(run_dir, manifest, physics, to, quality)

        return run_dir, self._guard(run_dir, manifest, work)

    def more(self, run_dir: Path, *, to: str | None = None, quality: str = "l") -> dict:
        """Render a saved run up to ``to`` (default: one level higher). No model call."""
        run_dir = Path(run_dir)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest.setdefault("outputs", {})
        manifest.setdefault("skipped", [])
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        target = to or next_level(manifest)
        if target is None:
            self.log("this run already has every level")
            return manifest
        _, metas = model_catalog()
        if target not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")

        def work():
            physics = self._physics(run_dir, manifest, plan, metas)
            self._climb(run_dir, manifest, physics, target, quality)

        return self._guard(run_dir, manifest, work)

    # ------------------------------------------------------------------ #

    def _guard(self, run_dir: Path, manifest: dict, work: Callable[[], None]) -> dict:
        manifest.pop("error", None)
        try:
            work()
            manifest["status"] = "completed"
        except BaseException as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"[:3000]
            raise
        finally:
            self._save(run_dir, manifest)
            self._refresh_gallery(run_dir)
        return manifest

    @staticmethod
    def _refresh_gallery(run_dir: Path) -> None:
        """Keep the page of all runs current, if the user has made one."""
        from mythos.lesson import gallery

        if (run_dir.parent / gallery.FILE).exists():
            gallery.write(run_dir.parent)

    def _climb(self, run_dir: Path, manifest: dict, physics: tuple, to: str,
               quality: str) -> None:
        result, lesson, scene = physics
        for level in LEVELS[:LEVELS.index(to) + 1]:
            out = run_dir / OUTPUTS[level]
            if level in manifest["outputs"] and out.exists():
                continue
            still = level == "gif" and scene and scene[0].get("still")
            if still or not lesson.get(LEVEL_KEYS[level]):
                if level not in manifest["skipped"]:
                    manifest["skipped"].append(level)
                self.log(f"{level}: " + ("nothing in this picture moves" if still else
                                         "the plan has none for this question") + ", skipping")
                continue
            started = time.time()
            self.log(f"{level}: rendering")
            self._render(level, run_dir, lesson, result, scene, quality, manifest)
            manifest["outputs"][level] = str(out)
            self._step(run_dir, manifest, level, started)
        manifest["level"] = max((lv for lv in manifest["outputs"]), key=LEVELS.index,
                                default=None)

    def _physics(self, run_dir: Path, manifest: dict, plan: dict, metas: dict):
        """Run and check the model or sim; write checks.json, data.npz, lesson.json.

        Returns the result (None without physics), the filled lesson, and the
        evaluated scene ``(meta, arrays)`` (None without one).
        """
        started = time.time()
        result, meta, scene = self._solve(plan, metas, run_dir / "checks.json")
        values = {}
        if result is not None:
            arrays = {k: s.values for k, s in result.series.items()}
            if scene:
                arrays |= {f"scene.{k}": v for k, v in scene[1].items()}
            np.savez_compressed(run_dir / "data.npz", t=result.t, **arrays)
            values = _values(result)
            self.log(f"physics: {len(result.checks)} checks passed"
                     + (f" ({result.kind})" if plan.get("sim") else ""))
        lesson = plan_mod.fill(plan, values) | {"model_meta": meta}
        (run_dir / "lesson.json").write_text(json.dumps(lesson, indent=1), encoding="utf-8")
        self._step(run_dir, manifest, "physics", started)
        return result, lesson, scene

    def _solve(self, plan: dict, metas: dict, stamp: Path | None = None, theory: bool = True):
        """Run the plan's physics: ``(result, meta, scene)``, all None without any.

        Raises :class:`PhysicsCheckFailed` unless every check passes; ``stamp``
        gets the checks either way. Without ``theory``, a mismatch with the plan's formulas
        or a number that cannot be measured is allowed: only the motion must be right.
        """
        from phy import scene as phy_scene
        from phy.checks import report

        result, meta, scene = None, None, None
        if plan.get("model") or plan.get("sim"):
            if plan.get("model"):
                from phy.models import REGISTRY, get

                result = get(plan["model"])(**(plan.get("params") or {})).run()
                meta = metas[plan["model"]] | {"params": result.params}
                look = plan.get("scene") or getattr(REGISTRY[plan["model"]], "scene", None)
            else:
                from phy.sim import SimSpec
                from phy.sim import run as run_sim

                try:
                    result = run_sim(SimSpec.from_dict(plan["sim"]),
                                     keep=self.runs_dir / SOLVED_DIR)
                except (ArithmeticError, TypeError, ValueError) as exc:
                    problem = f"the simulation could not run: {type(exc).__name__}: {exc}"
                    raise PhysicsCheckFailed(problem, [problem]) from exc
                meta = result.spec.describe() | {"has_scene": True}
                look = plan["scene"]
            if stamp:
                stamp.write_text(json.dumps(result.stamp(), indent=1, default=float),
                                 encoding="utf-8")
            if not result.verified and (theory or any(
                    not c.passed and c.kind == "accuracy" for c in result.checks)):
                raise PhysicsCheckFailed("physics checks failed; not rendering:\n"
                                         + report(result.checks),
                                         [f"{c.name}: {c.detail}" for c in result.checks
                                          if not c.passed])
            if look:
                env = ({"t": result.t} | {k: s.values for k, s in result.series.items()}
                       | result.params)
                scene = phy_scene.evaluate(look, env, len(result.t),
                                           getattr(result, "space", None))
                meta["scene"] = scene[0]
        return result, meta, scene

    def _render(self, level: str, run_dir: Path, lesson: dict, result, scene,
                quality: str, manifest: dict) -> None:
        out = run_dir / OUTPUTS[level]
        if level == "text":
            out.write_text(answer_markdown(lesson, result, manifest), encoding="utf-8")
            return

        from phy import render as phy_render

        title = lesson.get("title")
        if level == "plot":
            spec = lesson["figure"]
            if result is None:
                lo, hi = spec["range"]
                phy_render.quick(spec["expression"], out, var=spec.get("var", "x"),
                                 lo=lo, hi=hi, params=spec.get("params") or {},
                                 title=spec.get("title") or title,
                                 x_label=spec.get("x_label"), y_label=spec.get("y_label"))
            elif spec.get("scene"):
                from phy import scene as phy_scene

                phy_scene.picture(scene[0], scene[1], result.t, out, when=float(spec.get("t", 0.0)),
                                  title=title, notes=spec.get("notes") or (), stamp=result.stamp())
            elif plan_mod.is_chart(spec, lesson["model_meta"]):
                data = phy_render.chart_data(result, spec, solve=lambda value: self._quantities(
                    lesson, spec["sweep"], value))
                (run_dir / CHART_FILE).write_text(json.dumps(data), encoding="utf-8")
                phy_render.chart(result, data, out, title=title, notes=spec.get("notes") or ())
            elif spec.get("field"):
                phy_render.field_maps(result, spec["field"], spec["times"], out, title=title,
                                    notes=spec.get("notes") or ())
            else:
                phy_render.plot(result, spec["series"], out, title=title,
                                notes=spec.get("notes") or (), t_max=spec.get("t_max"),
                                log=bool(spec.get("log")))
            return
        if level == "gif":
            from phy import scene as phy_scene

            if scene is None:
                raise RuntimeError("gif: this run has no scene to animate")
            spec = lesson["gif"]
            phy_scene.animate(scene[0], scene[1], result.t, out, t_max=spec.get("t_max"),
                              speed=float(spec.get("speed", 1.0)), title=title,
                              verified=result.verified, stamp=result.stamp())
            return

        self._prepare_beats(run_dir, lesson, LEVEL_KEYS[level])
        scene_name = SCENES[level]
        (run_dir / SCENE_FILE).write_text(SCENE_SOURCE, encoding="utf-8")
        outcome = render_scene_file(run_dir, scene_file=run_dir / SCENE_FILE,
                                    scene_name=scene_name, quality=quality,
                                    timeout=self.render_timeout)
        log = run_dir / f"render-{level}.log"
        log.write_text(outcome.output, encoding="utf-8")
        if outcome.exit_code != 0:
            raise RuntimeError(f"{level} render failed (exit {outcome.exit_code}); see {log}\n"
                               f"{outcome.output[-2000:]}")
        videos = sorted((run_dir / "media").rglob(f"{scene_name}.mp4"),
                        key=lambda p: p.stat().st_mtime)
        if not videos:
            raise RuntimeError(f"{level}: Manim finished but wrote no {scene_name}.mp4")
        shutil.copy2(videos[-1], out)

    @staticmethod
    def _quantities(plan: dict, name: str, value: float) -> dict | None:
        """The plan's quantities with one parameter changed, or None if the checks fail."""
        variant = plan_mod.with_params(plan, {name: value})
        try:
            if variant.get("model"):
                from phy.models import get

                result = get(variant["model"])(**variant["params"]).run()
            else:
                from phy.sim import run

                result = run(variant["sim"], expect=False)
        except (ArithmeticError, TypeError, ValueError):
            return None
        return result.quantities if result.verified else None

    def _prepare_beats(self, run_dir: Path, lesson: dict, key: str) -> None:
        """Solve what the beats compare: Manim only draws, so its arrays must be on disk."""
        from phy.scene import bounds

        _, metas = model_catalog()
        for i, beat in enumerate(lesson[key]):
            if beat["kind"] != "compare":
                continue
            systems, arrays = [], {}
            for k, value in enumerate(beat["values"]):
                label = f"{beat['param']} = {value:g}"
                try:
                    result, _, (look, drawn) = self._solve(
                        plan_mod.with_params(lesson, {beat["param"]: value}), metas)
                except PhysicsCheckFailed as exc:
                    raise PhysicsCheckFailed(f"compare beat, with {label}: {exc}",
                                             exc.problems) from None
                # Manim does not crop, so whatever leaves the view would run into the next system.
                view, full = look["view"], bounds(look["items"], drawn)
                look["view"] = [min(view[0], full[0]), max(view[1], full[1]),
                                min(view[2], full[2]), max(view[3], full[3])]
                systems.append({"label": label, "scene": look})
                arrays |= {f"{k}.scene.{name}": v for name, v in drawn.items()}
                arrays[f"{k}.t"] = result.t
            stem = run_dir / f"compare-beat-{key}-{i}"
            stem.with_suffix(".json").write_text(json.dumps(systems), encoding="utf-8")
            np.savez_compressed(stem.with_suffix(".npz"), **arrays)

    # ------------------------------------------------------------------ #

    @staticmethod
    def _problems(plan: dict, metas: dict) -> list[str]:
        name = plan.get("model") if isinstance(plan, dict) else None
        return plan_mod.validate(plan, metas.get(name or ""))

    def _plan(self, run_dir: Path, prompt: str, metas: dict, name: str = "plan") -> dict:
        """A valid plan from the model; one that breaks the format goes back once."""
        raw = self._call(prompt)
        (run_dir / f"{name}.raw.txt").write_text(raw, encoding="utf-8")
        plan = extract_json_object(raw)
        problems = self._problems(plan, metas)
        if not problems:
            return plan
        self.log("plan rejected, sending it back once: " + "; ".join(problems)[:300])
        raw = self._call(plan_mod.retry_prompt(prompt, plan, problems))
        (run_dir / f"{name}.retry.raw.txt").write_text(raw, encoding="utf-8")
        plan = extract_json_object(raw)
        problems = self._problems(plan, metas)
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


def _values(result) -> dict[str, float]:
    """Everything a placeholder may name."""
    return ({k: q.value for k, q in result.quantities.items()} | result.params
            if result is not None else {})


def _number(value: float, unit: str) -> str:
    unit = "" if unit in ("", "1", "dimensionless") else f" {unit}"
    return f"{value:.4g}{unit}"


def answer_markdown(lesson: dict, result, manifest: dict | None = None) -> str:
    """Level 1: the answer, the key equation, the numbers and whether they were checked."""
    answer = lesson["answer"]
    parts = [f"# {lesson.get('title') or 'Answer'}", "", answer["text"].strip(), ""]
    if answer.get("equation"):
        parts += ["$$", answer["equation"], "$$", ""]
    names = answer.get("numbers") or []
    if result is not None and names:
        parts += ["| Quantity | Value | What it is |", "|---|---|---|"]
        for name in names:
            if name in result.quantities:
                q = result.quantities[name]
                parts.append(f"| `{name}` | {_number(q.value, q.unit)} | {q.description} |")
            elif name in result.params:
                parts.append(f"| `{name}` | {result.params[name]:.4g} | model parameter |")
        parts.append("")
    if result is not None and getattr(result, "kind", "") == "simulated":
        passed = sum(c.passed for c in result.checks)
        parts.append(f"**Simulated:** {passed}/{len(result.checks)} checks passed (see "
                     "`checks.json`): the motion solves the stated equations accurately and "
                     "the measured values match the stated theory. Whether those equations are "
                     "the right physics is not checked.")
    elif result is not None and getattr(result, "kind", "") == "calculated":
        passed = sum(c.passed for c in result.checks)
        parts.append(f"**Calculated:** {passed}/{len(result.checks)} checks passed (see "
                     "`checks.json`): the numbers in the picture match the stated theory. "
                     "Whether that theory is the right physics is not checked.")
    elif result is not None:
        passed = sum(c.passed for c in result.checks)
        parts.append(f"**Checked:** {passed}/{len(result.checks)} physics checks of "
                     f"`{result.model}` passed (see `checks.json`).")
    else:
        parts.append("**Unchecked:** no physics model fits this question, so nothing here "
                     "was computed or checked.")
    manifest = manifest or {}
    if manifest.get("changed_params") and not manifest.get("model"):
        listed = ", ".join(f"`{k}` = {v:g}" for k, v in manifest["changed_params"].items())
        parts += ["", f"**What if:** {listed}. Every number above is recomputed, but the wording "
                      "was written for the original values."]
    if manifest.get("repaired"):
        parts += ["", "**Corrected once:** the first plan failed these checks and was rewritten "
                      "(see `plan.failed.json`): " + "; ".join(manifest["repaired"]) + "."]
    return "\n".join(parts) + "\n"
