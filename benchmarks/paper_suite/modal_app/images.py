"""Container images of the six functions, built from repository files only.

- ``solver``: Debian slim with Python 3.12, ``g++`` (the lattice readout compiles at run
  time) and the ``uv.lock`` versions of attrs, NumPy and PyTorch. It carries
  ``cipher_methods`` (Python and the CUDA kernels) and the paper suite.
- ``ctts`` and ``ct2``: the two Dockerfiles in ``containers/`` (pinned base tags and
  solver commits) plus Modal's Python 3.12. They carry the paper suite only; the
  baseline worker uses the standard library.

Every carried folder is a ``Source``: a folder of this repository and the file patterns
that the image keeps. No image carries the evaluation side, the tests or a data root.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, NamedTuple

import modal

__all__ = [
    "BASELINE_SOURCES",
    "DOCKERFILES",
    "PINNED_PACKAGES",
    "REPO_ROOT",
    "SOLVER_SOURCES",
    "Source",
    "baseline_image",
    "solver_image",
]

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_CONTAINERS: Final = REPO_ROOT / "benchmarks" / "paper_suite" / "containers"
PINNED_PACKAGES: Final = ("attrs==26.1.0", "numpy==2.5.5", "torch==2.15.0")
DOCKERFILES: Final = {"ctts": "Dockerfile.ctts", "ct2": "Dockerfile.cryptool2"}


class Source(NamedTuple):
    """One repository folder that an image carries, and the files it keeps."""

    local: str
    remote: str
    include: tuple[str, ...]


_SUITE = Source("benchmarks/paper_suite", "/root/benchmarks/paper_suite", ("**/*.py", "**/*.cpp"))
_LIBRARY = Source("cipher_methods", "/root/cipher_methods", ("**/*.py", "**/*.cu"))
SOLVER_SOURCES: Final = (_LIBRARY, _SUITE)
BASELINE_SOURCES: Final = (_SUITE,)


def _with_sources(image: modal.Image, sources: tuple[Source, ...]) -> modal.Image:
    for source in sources:
        image = image.add_local_dir(
            REPO_ROOT / source.local,
            remote_path=source.remote,
            ignore=~modal.FilePatternMatcher(*source.include),
        )
    return image


def solver_image() -> modal.Image:
    """Return the image of the EM and decode functions."""
    base = (
        modal.Image.debian_slim(python_version="3.12")
        .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        .apt_install("g++")
        .pip_install(*PINNED_PACKAGES)
    )
    return _with_sources(base, SOLVER_SOURCES)


def baseline_image(solver: str) -> modal.Image:
    """Return the image of one baseline (``ctts`` or ``ct2``)."""
    dockerfile = _CONTAINERS / DOCKERFILES[solver]
    base = modal.Image.from_dockerfile(dockerfile, context_dir=_CONTAINERS, add_python="3.12")
    return _with_sources(base, BASELINE_SOURCES)
