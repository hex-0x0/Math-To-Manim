"""``phy``: list models, run their checks, plot or animate them, or quick-plot an expression.

    phy list
    phy describe damped_pendulum
    phy check damped_pendulum -p zeta=0.2
    phy plot damped_pendulum -s theta,theta_small,envelope
    phy animate damped_pendulum --t-max 8 -o out/swing.gif   # the system itself moving
    phy quick "exp(-a*t)*cos(3*t)" --var t --range 0 10 -p a=0.3
    phy quick "\\frac{\\sin x}{x}" --range -20 20
    phy quick "exp(-a*t)*cos(3*t)" --var t --sweep a 0 1 -o out/sweep.gif
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

OUT = Path.cwd() / "out"


def _params(pairs: list[str]) -> dict[str, float]:
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        if not value:
            raise SystemExit(f"bad parameter {pair!r}; use name=value")
        out[key.strip()] = float(value)
    return out


def _run(args):
    from phy.models import get

    return get(args.model)(**_params(args.param)).run()


def _series(args, result) -> list[str]:
    keys = [k.strip() for k in (args.series or "").split(",") if k.strip()]
    keys = keys or list(result.series)[:2]
    unknown = [k for k in keys if k not in result.series]
    if unknown:
        raise SystemExit(f"unknown series {unknown}; have {list(result.series)}")
    return keys


def cmd_list(_args) -> int:
    from phy.models import REGISTRY, get  # noqa: F401

    for name, cls in sorted(REGISTRY.items()):
        print(f"{name:22} {cls.title}")
    return 0


def cmd_describe(args) -> int:
    from phy.models import get

    print(json.dumps(get(args.model).describe(), indent=1))
    return 0


def cmd_check(args) -> int:
    from phy.checks import report

    result = _run(args)
    print(report(result.checks))
    for name, q in result.quantities.items():
        print(f"  {name:16} {q.value:12.6g} {q.unit:6}  {q.description}")
    print("verified" if result.verified else "NOT verified")
    return 0 if result.verified else 1


def cmd_plot(args) -> int:
    from phy.render import Unverified, plot

    result = _run(args)
    out = Path(args.out or OUT / args.model / "plot.png")
    try:
        plot(result, _series(args, result), out, title=args.title, notes=args.note or (),
             force=args.force)
    except Unverified as exc:
        print(exc, file=sys.stderr)
        return 1
    print(out)
    return 0


def cmd_animate(args) -> int:
    """The system moving (the model's scene), drawn from the checked simulation."""
    from phy import scene
    from phy.checks import report
    from phy.models import REGISTRY

    result = _run(args)
    look = getattr(REGISTRY[args.model], "scene", None)
    if look is None:
        raise SystemExit(f"{args.model} has no scene to animate; try `phy plot`")
    if not result.verified and not args.force:
        print(f"{args.model}: checks failed, refusing to animate (--force draws it marked "
              f"UNVERIFIED)\n{report(result.checks)}", file=sys.stderr)
        return 1
    meta, arrays = scene.evaluate(look, {"t": result.t} | {k: s.values for k, s in
                                  result.series.items()} | result.params, len(result.t))
    out = Path(args.out or OUT / args.model / "system.gif")
    scene.animate(meta, arrays, result.t, out, t_max=args.t_max, speed=args.speed,
                  fps=args.fps, title=args.title, verified=result.verified,
                  stamp=result.stamp())
    print(out)
    return 0


def cmd_quick(args) -> int:
    from phy.render import quick

    sweep = (args.sweep[0], float(args.sweep[1]), float(args.sweep[2])) if args.sweep else None
    default = OUT / "quick" / ("sweep.gif" if sweep else "plot.png")
    out = quick(args.expression, Path(args.out or default), var=args.var,
                lo=args.range[0], hi=args.range[1], params=_params(args.param), sweep=sweep,
                title=args.title, x_label=args.xlabel, y_label=args.ylabel)
    print(out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list models").set_defaults(func=cmd_list)

    d = sub.add_parser("describe", help="parameters, series and quantities of a model")
    d.add_argument("model")
    d.set_defaults(func=cmd_describe)

    def model_cmd(name, func, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("model")
        p.add_argument("-p", "--param", action="append", help="name=value (repeatable)")
        p.set_defaults(func=func)
        return p

    model_cmd("check", cmd_check, "run a model's physics checks and print its quantities")
    for name, func, help_ in (("plot", cmd_plot, "static figure (checked)"),
                              ("animate", cmd_animate, "the system moving, GIF or MP4 (checked)")):
        p = model_cmd(name, func, help_)
        if name == "plot":
            p.add_argument("-s", "--series", help="comma-separated series to draw")
        p.add_argument("-o", "--out")
        p.add_argument("--title")
        p.add_argument("--force", action="store_true",
                       help="draw even if checks fail (watermarked UNVERIFIED)")
        if name == "plot":
            p.add_argument("--note", action="append",
                           help="text box line; {quantity:.3f} is filled from the model")
        else:
            p.add_argument("--speed", type=float, default=1.0, help="simulated s per video s")
            p.add_argument("--fps", type=int, default=15)
            p.add_argument("--t-max", type=float, default=None,
                           help="simulated seconds to show (default: the whole run)")

    q = sub.add_parser("quick", help="plot an expression as written (no physics checks)")
    q.add_argument("expression", help="Python syntax or LaTeX")
    q.add_argument("--var", default="x")
    q.add_argument("--range", nargs=2, type=float, default=[0.0, 10.0], metavar=("LO", "HI"))
    q.add_argument("-p", "--param", action="append", help="name=value (repeatable)")
    q.add_argument("--sweep", nargs=3, metavar=("PARAM", "FROM", "TO"),
                   help="animate one parameter (output .gif or .mp4)")
    q.add_argument("--title")
    q.add_argument("--xlabel")
    q.add_argument("--ylabel")
    q.add_argument("-o", "--out")
    q.set_defaults(func=cmd_quick)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
