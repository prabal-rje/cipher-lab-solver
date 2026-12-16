"""Command-line entry point for Cipher Lab (``solve``, ``qualify`` and ``ui``).

File map:
- Version lookup: read installed package metadata with a clean source-tree fallback.
- Parser & entry point: dispatch ``solve``, ``qualify`` and ``ui`` lazily.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

_FALLBACK_VERSION = "0.6.0"


# === Version lookup ===


def _package_version() -> str:
    try:
        return _pkg_version("cipher-lab-solver")
    except PackageNotFoundError:
        return _FALLBACK_VERSION


# === Parser & entry point ===


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cipher-lab",
        description=(
            "Pure-FP64 CPU/CUDA solver and qualification check for "
            "spaced and unspaced variable-length homophonic substitution ciphers."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_package_version()}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "solve",
        help="Solve a spaced or unspaced variable-length homophonic cipher (widths 1..20)",
    )
    sub.add_parser(
        "qualify",
        help="Verify independent exact FP64 parity for order-6 n-gram, PR1, KKT, and Viterbi",
    )
    sub.add_parser("ui", help="Serve the interactive Cipher Lab web interface")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``cipher-lab`` command-line interface.

    Args:
        argv: Explicit arguments, or ``None`` to read ``sys.argv[1:]``.

    Returns:
        Zero on success, or ``2`` on declared input or missing-dependency errors.

    Examples:
        >>> callable(main)
        True
    """
    arguments = tuple(sys.argv[1:] if argv is None else argv)
    try:
        if arguments[:1] in (("solve",), ("qualify",)):
            from .fast_gpu.__main__ import main as fast_gpu_main

            return fast_gpu_main(list(arguments), prog="cipher-lab")
        if arguments[:1] == ("ui",):
            from .ui.server import main as ui_main

            return ui_main(arguments[1:])
        _parser().parse_args(arguments)
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        if isinstance(error, ModuleNotFoundError) and error.name == "torch":
            print(
                "cipher-lab: install the PyTorch backend with "
                "python -m pip install '.[fast-gpu]'",
                file=sys.stderr,
            )
            return 2
        print(f"cipher-lab: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
