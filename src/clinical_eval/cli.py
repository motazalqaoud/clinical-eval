"""Command line: run a config, or ask how big a suite needs to be."""

from __future__ import annotations

import argparse
import sys

from clinical_eval import __version__, stats


def cmd_run(args: argparse.Namespace) -> int:
    from clinical_eval.runner import run

    report = run(args.config, args.out)
    from clinical_eval.report import render_markdown

    print(render_markdown(report))
    return 0


def cmd_power(args: argparse.Namespace) -> int:
    mdd = stats.mdd_unpaired(args.n, args.p, alpha=args.alpha, power=args.power)
    print(f"n={args.n} items, accuracy near {args.p}: detectable difference {mdd:.3f} (unpaired)")
    if args.target:
        need = stats.items_needed(args.target, args.p, alpha=args.alpha, power=args.power)
        print(f"to detect {args.target:.3f}: about {need} items per system (unpaired)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clinical-eval", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run every system in a config on its suite")
    p.add_argument("config")
    p.add_argument("--out", default=None, help="output directory (default: config 'out')")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("power", help="detectable difference for a suite size")
    p.add_argument("--n", type=int, required=True, help="items in the suite")
    p.add_argument("--p", type=float, default=0.7, help="expected accuracy")
    p.add_argument("--target", type=float, default=None, help="difference you want to detect")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.set_defaults(func=cmd_power)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
