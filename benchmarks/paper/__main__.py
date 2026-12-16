"""Package entry point for ``python -m benchmarks.paper``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
