#!/usr/bin/env python3
"""Serve the after-sales environment on the AgentGym HTTP routes.

The default case file is the train split. Pass --cases data/eval.json to
evaluate. This process does not write traces and does not call a model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.agentgym_server import make_server  # noqa: E402
from after_sales.traces import DEFAULT_TRAIN, load_cases  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AgentGym-style after-sales env server.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args(argv)
    if not args.cases.exists():
        sys.stderr.write(f"case file not found: {args.cases}\n")
        return 1
    cases = load_cases(args.cases)
    httpd = make_server(cases, args.host, args.port, max_steps=args.max_steps)
    sys.stdout.write(
        f"# AgentGym after-sales env http://{args.host}:{args.port} "
        f"cases={args.cases} n={len(cases)}\n"
    )
    sys.stdout.write("# routes: POST /create /reset /step /close  GET /observation\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        sys.stdout.write("\n# stopped\n")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
