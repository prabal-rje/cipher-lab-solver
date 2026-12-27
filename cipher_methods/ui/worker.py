"""Run one isolated solve with JSON stdin and stdout and no request logging."""

from __future__ import annotations

import json
import os
import sys
from contextlib import redirect_stdout

from .protocol import MAX_BODY, Progress, load_json, parse_request, run_solver


def _main() -> int:
    stream = sys.stdout

    def publish(progress: Progress) -> None:
        line = json.dumps(progress, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        print(line, file=stream, flush=True)

    try:
        request = parse_request(load_json(sys.stdin.buffer.read(MAX_BODY + 1)))
        with redirect_stdout(sys.stderr):
            if sys.argv[1:] == ["--modal"]:
                from .modal_app import solve_via_modal

                progress = solve_via_modal(request, report=publish)
            else:
                progress = run_solver(request, report=publish)
        publish(progress)
        return 0
    except (Exception, KeyboardInterrupt):
        # Optional compute libraries can put secrets or input text in exceptions.
        return 1
    finally:
        os.environ.pop("MODAL_TOKEN_ID", None)
        os.environ.pop("MODAL_TOKEN_SECRET", None)


if __name__ == "__main__":
    raise SystemExit(_main())
