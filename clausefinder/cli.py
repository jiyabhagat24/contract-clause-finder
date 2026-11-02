"""Command line interface.

  python -m clausefinder search "Can the licensee sublicense?" --config configs/final.yaml -k 5
  python -m clausefinder eval   --config configs/final.yaml --split train
  python -m clausefinder loop
  python -m clausefinder report
"""
from __future__ import annotations

import argparse
import json
import sys

from . import evaluate, improve, report
from .service import format_text, load_pipeline, result_to_dict


def cmd_search(args) -> int:
    pipe, _, info = load_pipeline(args.config)
    res = pipe.search(args.query, args.k)
    if args.json:
        print(json.dumps(result_to_dict(res), indent=2))
    else:
        if res.scope:
            print(f"[contract scope detected] {res.scope}\n")
        print(format_text(res, args.width))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="clausefinder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="ask a question; get ranked clauses or an explicit 'no answer'")
    s.add_argument("query")
    s.add_argument("--config", default="configs/final.yaml")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--json", action="store_true")
    s.add_argument("--width", type=int, default=600, help="characters of each passage to print")
    s.set_defaults(fn=cmd_search)
    for name, mod, hlp in (("eval", evaluate, "evaluate a configuration"), ("loop", improve, "run the self-improvement loop"),
                           ("report", report, "regenerate REPORT.md from results/ and experiments/")):
        p = sub.add_parser(name, help=hlp, add_help=False)
        p.set_defaults(fn=(lambda a, m=mod: m.main(a.rest) or 0), rest=[])
    args, rest = ap.parse_known_args(argv)
    if args.cmd in ("eval", "loop", "report"):
        args.rest = rest
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
