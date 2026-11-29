"""The math-to-manim-mythos command line.

    m2m ask "why does a pendulum slow down?"      # level 1: a checked text answer
    m2m more                                     # next level: plot, gif, video, explainer
    m2m ask "..." --to gif                       # straight to a level
    math-to-manim-mythos run "explain quantum field theory" --render -q m
    math-to-manim-mythos run "the heat equation" --offline
    math-to-manim-mythos runs                # list on-disk runs
    math-to-manim-mythos doctor --ping       # preflight: config, auth, toolchain
    math-to-manim-mythos gif <run id>        # showcase GIF from a rendered run
    math-to-manim-mythos serve-api           # REST API on :8642
    math-to-manim-mythos serve-mcp           # Mythos MCP server on stdio

Configuration comes from the environment (or a local, gitignored .env); see
:mod:`mythos.settings` for every variable.
"""

from __future__ import annotations

import argparse
import json
import sys

from mythos import __version__
from mythos.settings import (
    DEFAULT_COMMAND,
    DEFAULT_MODEL,
    DEFAULT_RENDER_TIMEOUT,
    DEFAULT_TIMEOUT,
)


def _read_prompt(args: argparse.Namespace) -> str:
    if args.brief_file:
        if args.prompt:
            raise SystemExit("give a prompt or --brief-file, not both")
        # The brief goes into the chain exactly as written.
        with open(args.brief_file, encoding="utf-8") as handle:
            return handle.read()
    if not args.prompt:
        raise SystemExit("a prompt (or --brief-file) is required")
    return args.prompt


def _cmd_run(args: argparse.Namespace) -> int:
    from mythos.charters import get_profile

    profile = get_profile(args.profile).name
    prompt = _read_prompt(args)
    fallbacks = (tuple(m.strip() for m in args.fallbacks.split(",") if m.strip())
                 if args.fallbacks is not None else None)
    options = dict(command=args.command, model=args.model, timeout=args.timeout,
                   render_timeout=args.render_timeout, offline=args.offline,
                   model_fallbacks=fallbacks)
    if profile == "motion":
        from pathlib import Path

        from mythos.motion import MotionHarness

        max_repairs = 4 if args.max_repairs is None else args.max_repairs
        manifest = MotionHarness(**options).run(
            prompt, render=args.render, quality=args.quality, max_repairs=max_repairs,
            task_id=args.task_id, run_dir=Path(args.out) if args.out else None)
        return 0 if manifest.get("motion_status") in {"passed", "scene_ready"} else 1
    from mythos.harness import MythosHarness

    from mythos.companions import parse_companions

    try:
        companions = parse_companions(args.companions)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    harness = MythosHarness(**options)
    max_repairs = 3 if args.max_repairs is None else args.max_repairs
    manifest = harness.run(prompt, render=args.render, quality=args.quality,
                           max_repairs=max_repairs, companions=companions)
    return 1 if manifest.get("render_error") else 0


def _resolve_run_dir(target: str):
    from pathlib import Path

    from mythos.settings import default_runs_dir

    path = Path(target)
    if path.is_dir():
        return path
    runs_dir = default_runs_dir()
    if target == "last":
        candidates = sorted((p for p in runs_dir.iterdir()
                             if (p / "manifest.json").exists()), reverse=True)
        if not candidates:
            raise SystemExit(f"no runs under {runs_dir}")
        return candidates[0]
    if (runs_dir / target).is_dir():
        return runs_dir / target
    raise SystemExit(f"no run {target!r} (looked for a directory and under {runs_dir})")


def _cmd_resume(args: argparse.Namespace) -> int:
    from mythos.companions import parse_companions
    from mythos.harness import MythosHarness

    run_dir = _resolve_run_dir(args.target)
    fallbacks = (tuple(m.strip() for m in args.fallbacks.split(",") if m.strip())
                 if args.fallbacks is not None else None)
    try:
        companions = parse_companions(args.companions)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    harness = MythosHarness(command=args.command, model=args.model,
                            timeout=args.timeout, render_timeout=args.render_timeout,
                            runs_dir=run_dir.parent, model_fallbacks=fallbacks)
    try:
        manifest = harness.resume(run_dir, render=args.render, quality=args.quality,
                                  max_repairs=args.max_repairs, from_stage=args.from_stage,
                                  companions=companions)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    return 1 if manifest.get("render_error") else 0


def _show(run_dir, manifest: dict, before: dict) -> None:
    """Print the answer (when it is new) and every output this call added."""
    from pathlib import Path

    from mythos.lesson.runner import next_level

    outputs = manifest.get("outputs", {})
    if "text" in outputs and "text" not in before:
        print(Path(outputs["text"]).read_text(encoding="utf-8"))
    for level, path in outputs.items():
        if level != "text" and level not in before:
            print(f"{level:<10} {path}")
    for level in manifest.get("skipped", []):
        print(f"{level:<10} (none planned for this question)")
    nxt = next_level(manifest)
    sys.stdout.flush()
    if nxt:
        print(f"\nmore: m2m more {run_dir}   # next level: {nxt}", file=sys.stderr)


def _cmd_ask(args: argparse.Namespace) -> int:
    from mythos.lesson.runner import AskRunner

    plan = None
    if args.plan_file:
        with open(args.plan_file, encoding="utf-8") as handle:
            plan = json.load(handle)
    prompt = args.prompt or (plan or {}).get("title")
    if not prompt:
        raise SystemExit("a question (or --plan-file) is required")
    runner = AskRunner(command=args.command, model=args.model, timeout=args.timeout)
    run_dir, manifest = runner.ask(prompt, to=args.to, quality=args.quality, plan=plan)
    _show(run_dir, manifest, {})
    return 0


def _cmd_more(args: argparse.Namespace) -> int:
    from pathlib import Path

    from mythos.lesson.runner import AskRunner, latest_run

    run_dir = latest_run() if args.run in (None, "last") else Path(args.run)
    if not run_dir.exists():
        from mythos.lesson.runner import default_ask_dir

        run_dir = default_ask_dir() / args.run
    before = dict(json.loads((run_dir / "manifest.json").read_text()).get("outputs", {}))
    manifest = AskRunner().more(run_dir, to=args.to, quality=args.quality)
    _show(run_dir, manifest, before)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from mythos.doctor import run_doctor

    return run_doctor(command=args.command, model=args.model, ping=args.ping,
                      no_latex=args.no_latex)


def _cmd_gif(args: argparse.Namespace) -> int:
    from mythos.gifs import make_gif

    make_gif(args.target, args.output, fps=args.fps, width=args.width)
    return 0


def _cmd_runs(args: argparse.Namespace) -> int:
    from mythos.service import MythosService

    summaries = MythosService().list_runs(limit=args.limit)
    print(json.dumps(summaries, indent=2))
    return 0


def _cmd_serve_api(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("The REST API requires the 'api' extra: pip install -e '.[api]'",
              file=sys.stderr)
        return 1
    uvicorn.run("mythos.api:app", host=args.host, port=args.port,
                reload=args.reload)
    return 0


def _cmd_serve_mcp(args: argparse.Namespace) -> int:
    from mythos.mcp_server import main as mcp_main

    mcp_main(transport=args.transport, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="math-to-manim-mythos",
        description="Ask a question -> get a freakin' movie.",
    )
    parser.add_argument("--version", action="version",
                        version=f"math-to-manim-mythos {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run the Mythos 6-agent chain on a prompt")
    run.add_argument("prompt", nargs="?", default=None)
    run.add_argument("--brief-file", default=None,
                     help="read the prompt or brief from this file, unchanged")
    run.add_argument("--profile", default="math", choices=["math", "motion"],
                     help="prompt profile: math (explain an idea, default) or motion "
                          "(meet a motion-design brief)")
    run.add_argument("--task-id", default=None,
                     help="motion profile: task id recorded in the trace")
    run.add_argument("--out", default=None,
                     help="motion profile: run directory (default: a new one under runs/mythos)")
    run.add_argument("--render", action="store_true")
    run.add_argument("--companions", default="",
                     help="math profile: also write companions after the film, "
                          "comma-separated: paper (LaTeX), lean (Lean 4 + Mathlib)")
    run.add_argument("-q", "--quality", default="l", choices=list("lmhpk"))
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--command", default=DEFAULT_COMMAND)
    run.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    run.add_argument("--render-timeout", type=float, default=DEFAULT_RENDER_TIMEOUT,
                     help="render wall-clock budget in seconds "
                          "(default: M2M_RENDER_TIMEOUT or 1800)")
    run.add_argument("--fallbacks", default=None,
                     help="comma-separated Anthropic fallback models via the "
                          "same CLI login (default: M2M_MODEL_FALLBACKS or "
                          "claude-sonnet-5-5; '' disables)")
    run.add_argument("--offline", action="store_true")
    run.add_argument("--max-repairs", type=int, default=None,
                     help="repair attempts (default: 3 for math, 4 for motion; "
                          "motion is capped at 4)")
    run.set_defaults(func=_cmd_run)

    from mythos.stages import RESUME_POINTS

    levels = ["text", "plot", "gif", "video", "explainer"]
    ask = sub.add_parser(
        "ask", help="Answer a question at a level: text, plot, gif, video or explainer")
    ask.add_argument("prompt", nargs="?", default=None)
    ask.add_argument("--to", default="text", choices=levels,
                     help="highest level to make now (default text); every lower one is made too")
    ask.add_argument("--plan-file", default=None,
                     help="use this plan instead of calling the model")
    ask.add_argument("-q", "--quality", default="l", choices=list("lmhpk"),
                     help="Manim quality for video and explainer")
    ask.add_argument("--model", default=DEFAULT_MODEL)
    ask.add_argument("--command", default=DEFAULT_COMMAND)
    ask.add_argument("--timeout", type=float, default=600.0)
    ask.set_defaults(func=_cmd_ask)

    more = sub.add_parser(
        "more", help="Take a saved ask run up a level (no model call)")
    more.add_argument("run", nargs="?", default=None,
                      help="run id, path or 'last' (default)")
    more.add_argument("--to", default=None, choices=levels,
                      help="level to reach (default: the next one)")
    more.add_argument("-q", "--quality", default="l", choices=list("lmhpk"))
    more.set_defaults(func=_cmd_more)

    resume = sub.add_parser(
        "resume", help="Continue an earlier math-profile run from its saved files")
    resume.add_argument("target", help="run id under runs/mythos/, a run directory, "
                                       "or 'last' for the newest run")
    resume.add_argument("--from", dest="from_stage", default=None, choices=RESUME_POINTS,
                        help="restart no later than this step (default: the first "
                             "missing or unhealthy artifact)")
    resume.add_argument("--render", action="store_true")
    resume.add_argument("--companions", default="")
    resume.add_argument("-q", "--quality", default="l", choices=list("lmhpk"))
    resume.add_argument("--model", default=DEFAULT_MODEL)
    resume.add_argument("--command", default=DEFAULT_COMMAND)
    resume.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    resume.add_argument("--render-timeout", type=float, default=DEFAULT_RENDER_TIMEOUT)
    resume.add_argument("--fallbacks", default=None)
    resume.add_argument("--max-repairs", type=int, default=3)
    resume.set_defaults(func=_cmd_resume)

    runs = sub.add_parser("runs", help="List on-disk runs, newest first")
    runs.add_argument("--limit", type=int, default=20)
    runs.set_defaults(func=_cmd_runs)

    doctor = sub.add_parser(
        "doctor", help="Preflight: configuration, backend auth, toolchain")
    doctor.add_argument("--command", default=DEFAULT_COMMAND)
    doctor.add_argument("--model", default=DEFAULT_MODEL)
    doctor.add_argument("--ping", action="store_true",
                        help="make one tiny model call to verify login")
    doctor.add_argument("--no-latex", action="store_true",
                        help="allow missing TeX tools for scenes that do not use LaTeX")
    doctor.set_defaults(func=_cmd_doctor)

    gif = sub.add_parser(
        "gif", help="Palette-optimized GIF from a run id or an .mp4 "
                    "(the showcase recipe)")
    gif.add_argument("target", help="run id under runs/mythos/ or a path "
                                    "to a rendered .mp4")
    gif.add_argument("-o", "--output", default=None,
                     help="output path (default: next to the source)")
    gif.add_argument("--fps", type=int, default=12)
    gif.add_argument("--width", type=int, default=640)
    gif.set_defaults(func=_cmd_gif)

    api = sub.add_parser("serve-api", help="Serve the REST API (FastAPI)")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8642)
    api.add_argument("--reload", action="store_true")
    api.set_defaults(func=_cmd_serve_api)

    mcp = sub.add_parser(
        "serve-mcp",
        help="Serve the Mythos MCP server (Mythos chain on every tool)",
    )
    mcp.add_argument("--transport", default="stdio",
                     choices=["stdio", "streamable-http"])
    mcp.add_argument("--port", type=int, default=8643)
    mcp.set_defaults(func=_cmd_serve_mcp)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
