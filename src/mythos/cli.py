"""The math-to-manim-mythos command line.

    m2m "why does a pendulum slow down?"          # text, then offers each next level
    m2m "..." --to gif                           # straight to a level
    m2m more                                     # next level for the last run
    m2m change zeta=0.5                          # what if? (no model call)
    m2m change zeta=0.05,0.3                     # both, side by side
    m2m change "show two pendulums"              # revise it in words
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
import re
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
    prompt = _read_prompt(args)
    fallbacks = (tuple(m.strip() for m in args.fallbacks.split(",") if m.strip())
                 if args.fallbacks is not None else None)
    options = dict(command=args.command, model=args.model, timeout=args.timeout,
                   render_timeout=args.render_timeout, offline=args.offline,
                   model_fallbacks=fallbacks)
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


def _show(run_dir, manifest: dict, before: dict, hint: bool = True) -> None:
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
    if nxt and hint:
        print(f"\nmore: m2m more {run_dir}   # next level: {nxt}", file=sys.stderr)


def _existing(manifest: dict) -> dict:
    """Outputs still on disk (a deleted one is rendered again, so it counts as new)."""
    from pathlib import Path

    return {level: path for level, path in manifest.get("outputs", {}).items()
            if Path(path).exists()}


def _ask_run_dir(target: str | None):
    from pathlib import Path

    from mythos.lesson.runner import default_ask_dir, latest_run

    if target in (None, "last"):
        return latest_run()
    for path in (Path(target), default_ask_dir() / target):
        if (path / "manifest.json").exists():
            return path
    raise SystemExit(f"no ask run {target!r} (see: m2m runs)")


_ASSIGN = re.compile(r"([A-Za-z_]\w*)=(\S+)")


def _parse_change(words: list[str]) -> tuple[dict, str | None]:
    """``k=2 m=0.5`` sets parameters, ``k=1,2`` lists values to compare; the rest is words."""
    pairs = [_ASSIGN.fullmatch(w) for w in " ".join(words).split()]
    if pairs and all(pairs):
        try:
            return {p[1]: ([float(v) for v in p[2].split(",")] if "," in p[2] else float(p[2]))
                    for p in pairs}, None
        except ValueError as exc:
            raise ValueError(f"parameter values must be numbers: {exc}") from None
    return {}, " ".join(words)


def _apply_change(runner, run_dir, words: list[str], **options):
    """A changed run ``(run_dir, manifest)``, or None after a comparison (added to the run)."""
    params, request = _parse_change(words)
    lists = {k: v for k, v in params.items() if isinstance(v, list)}
    if not lists:
        return runner.change(run_dir, params=params, request=request, **options)
    if len(lists) > 1:
        raise ValueError("list values for one parameter at a time")
    (name, values), = lists.items()
    fixed = {k: v for k, v in params.items() if k != name}
    for path in runner.compare(run_dir, name, values, fixed):
        print(f"{'compare':<10} {path}")
    return None


def _parse_sweep(words: list[str]) -> dict[str, list[float]]:
    """``k=1..5`` is nine values from 1 to 5; ``k=1,2,5`` is those values."""
    from mythos.lesson.explore import VALUES

    swept = {}
    for word in " ".join(words).split():
        match = _ASSIGN.fullmatch(word)
        try:
            if ".." in match[2]:
                lo, hi = map(float, match[2].split(".."))
                swept[match[1]] = [float(f"{lo + (hi - lo) * k / (VALUES - 1):.3g}")
                                   for k in range(VALUES)]
            else:
                swept[match[1]] = [float(v) for v in match[2].split(",")]
        except (TypeError, ValueError):
            raise ValueError(f"{word!r}: give a range like k=1..5 or values like k=1,2,5") from None
    return swept


def _climb_prompt(runner, run_dir, manifest: dict, quality: str) -> None:
    """At a terminal: offer the next level, a what-if or a change until the user stops."""
    from mythos.lesson.runner import LEVELS, next_level

    while True:
        nxt = next_level(manifest)
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        example = next(iter((plan.get("sim") or {}).get("params") or plan.get("params") or []), None)
        offer = [f"Enter = {nxt}"] if nxt else []
        offer += [lv for lv in LEVELS[LEVELS.index(nxt) + 1:]] if nxt else []
        offer += [f"{example}=<value>", f"{example}=<a>,<b> to compare"] if example else []
        print(f"\n[{' | '.join([*offer, 'describe a change', 'ask a question?', 'explore', 'q'])}]", file=sys.stderr)
        try:
            reply = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return
        if reply in ("q", "quit", "exit") or (not reply and not nxt):
            return
        try:
            if not reply or reply in LEVELS:
                before = _existing(manifest)
                manifest = runner.more(run_dir, to=reply or None, quality=quality)
            elif reply.split()[0] == "explore":
                print(f"{'explore':<10} {runner.explore(run_dir, _parse_sweep(reply.split()[1:]))}")
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                continue
            elif reply.endswith("?") and " " in reply:
                print("\n" + runner.follow(run_dir, reply))
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                continue
            elif "=" not in reply and " " not in reply:
                print(f"{reply!r}? Type a level, name=value, a change in a few words, "
                      "a question ending in ?, or q.",
                      file=sys.stderr)
                continue
            else:
                changed = _apply_change(runner, run_dir, [reply], quality=quality)
                if changed is None:
                    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                    continue
                before, (run_dir, manifest) = {}, changed
        except (ValueError, RuntimeError) as exc:  # say what went wrong and keep going
            print(f"error: {exc}", file=sys.stderr)
            continue
        _show(run_dir, manifest, before, hint=False)


def _interactive(args: argparse.Namespace) -> bool:
    return args.to is None and sys.stdin.isatty() and sys.stdout.isatty()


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
    talk = _interactive(args)
    try:
        run_dir, manifest = runner.ask(prompt, to=args.to or "text", quality=args.quality,
                                       plan=plan)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"error: {exc}") from None
    _show(run_dir, manifest, {}, hint=not talk)
    if talk:
        _climb_prompt(runner, run_dir, manifest, args.quality)
    return 0


def _cmd_more(args: argparse.Namespace) -> int:
    from mythos.lesson.runner import AskRunner

    run_dir = _ask_run_dir(args.run)
    before = _existing(json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")))
    try:
        manifest = AskRunner().more(run_dir, to=args.to, quality=args.quality)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"error: {exc}") from None
    _show(run_dir, manifest, before)
    return 0


def _cmd_change(args: argparse.Namespace) -> int:
    from mythos.lesson.runner import AskRunner

    runner = AskRunner(command=args.command, model=args.model, timeout=args.timeout)
    try:
        changed = _apply_change(runner, _ask_run_dir(args.run), args.change, to=args.to,
                                quality=args.quality)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"error: {exc}") from None
    if changed:
        _show(*changed, {})
    return 0


def _cmd_explore(args: argparse.Namespace) -> int:
    from mythos.lesson.runner import AskRunner

    try:
        path = AskRunner().explore(_ask_run_dir(args.run), _parse_sweep(args.vary))
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"{'explore':<10} {path}")
    if args.open:
        import webbrowser

        webbrowser.open(path.resolve().as_uri())
    return 0


def _cmd_gallery(args: argparse.Namespace) -> int:
    from mythos.lesson import gallery
    from mythos.lesson.runner import default_ask_dir

    try:
        path = gallery.write(default_ask_dir())
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"{'gallery':<10} {path}")
    if args.open:
        import webbrowser

        webbrowser.open(path.resolve().as_uri())
    return 0


def _cmd_follow(args: argparse.Namespace) -> int:
    from mythos.lesson.runner import AskRunner

    runner = AskRunner(command=args.command, model=args.model, timeout=args.timeout)
    try:
        print(runner.follow(_ask_run_dir(args.run), " ".join(args.question)))
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"error: {exc}") from None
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
    if args.film:
        from mythos.service import MythosService

        print(json.dumps(MythosService().list_runs(limit=args.limit), indent=2))
        return 0
    from mythos.lesson.runner import default_ask_dir

    manifests = sorted(default_ask_dir().glob("*/manifest.json"), reverse=True)[:args.limit]
    if not manifests:
        print(f"no ask runs in {default_ask_dir()}", file=sys.stderr)
    for path in manifests:
        m = json.loads(path.read_text(encoding="utf-8"))
        level = (list(m.get("outputs") or {}) or ["-"])[-1]
        note = " ".join(f"{k}={v:g}" for k, v in (m.get("changed_params") or {}).items()) \
            or m.get("change_request") or ""
        print(f"{path.parent.name}\n    {m.get('status', 'unfinished'):<10} {level:<10} "
              f"{m.get('question', '')}" + (f"  [{note}]" if note else ""))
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
    run.add_argument("--render", action="store_true")
    run.add_argument("--companions", default="",
                     help="also write companions after the film, "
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
                          "claude-opus-5-5; '' disables)")
    run.add_argument("--offline", action="store_true")
    run.add_argument("--max-repairs", type=int, default=None,
                     help="repair attempts (default: 3)")
    run.set_defaults(func=_cmd_run)

    from mythos.stages import RESUME_POINTS

    levels = ["text", "plot", "gif", "video", "explainer"]
    ask = sub.add_parser(
        "ask", help="Answer a question at a level: text, plot, gif, video or explainer")
    ask.add_argument("prompt", nargs="?", default=None)
    ask.add_argument("--to", default=None, choices=levels,
                     help="highest level to make now; every lower one is made too. Without it "
                          "you get the text, and at a terminal are offered the next levels")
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

    change = sub.add_parser(
        "change", help="New run from a saved one: k=2 (no model call) or a change in words")
    change.add_argument("change", nargs="+",
                        help="parameter values (k=2 m=0.5), values to compare side by side "
                             "(k=1,2,4), or a request in words")
    change.add_argument("--run", default=None, help="run id, path or 'last' (default)")
    change.add_argument("--to", default=None, choices=levels,
                        help="level to render (default: the level the saved run reached)")
    change.add_argument("-q", "--quality", default="l", choices=list("lmhpk"))
    change.add_argument("--model", default=DEFAULT_MODEL)
    change.add_argument("--command", default=DEFAULT_COMMAND)
    change.add_argument("--timeout", type=float, default=600.0)
    change.set_defaults(func=_cmd_change)

    explore = sub.add_parser(
        "explore", help="Interactive page of a run, with sliders for its parameters (no model call)")
    explore.add_argument("vary", nargs="*",
                         help="what the sliders change: k=1..5 or k=1,2,5 (default: the "
                              "parameters the run makes most of)")
    explore.add_argument("--run", default=None, help="run id, path or 'last' (default)")
    explore.add_argument("--open", action="store_true", help="open it in the browser")
    explore.set_defaults(func=_cmd_explore)

    follow = sub.add_parser(
        "follow", help="Ask a follow-up question about a run (text, one model call)")
    follow.add_argument("question", nargs="+", help='e.g. "what if it is twice as heavy?"')
    follow.add_argument("--run", default=None, help="run id, path or 'last' (default)")
    follow.add_argument("--model", default=DEFAULT_MODEL)
    follow.add_argument("--command", default=DEFAULT_COMMAND)
    follow.add_argument("--timeout", type=float, default=600.0)
    follow.set_defaults(func=_cmd_follow)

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

    runs = sub.add_parser("runs", help="List ask runs, newest first")
    runs.add_argument("--limit", type=int, default=20)
    runs.add_argument("--film", action="store_true", help="list film runs instead (JSON)")
    runs.set_defaults(func=_cmd_runs)

    gallery = sub.add_parser(
        "gallery", help="One page with every ask run; later runs add themselves (no model call)")
    gallery.add_argument("--open", action="store_true", help="open it in the browser")
    gallery.set_defaults(func=_cmd_gallery)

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
    argv = list(sys.argv[1:] if argv is None else argv)
    # m2m "why is the sky blue?" is short for m2m ask "...". Only text with a
    # space counts, so a mistyped command is still an error, not a model call.
    if argv and not argv[0].startswith("-") and " " in argv[0].strip():
        argv.insert(0, "ask")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
