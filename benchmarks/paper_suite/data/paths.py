"""Data roots from the command line or the environment, and the source file names.

File map:

- ``DataRoots`` and ``resolve_roots``: the four roots and the two layouts.
- Source names: relative paths below the cipher and corpus roots.
- ``read_target``: a file of the CypherSolver repository at the frozen commit.

Layouts:

- Normalized: ``$CIPHERLAB_DATA/ciphers/`` and ``$CIPHERLAB_DATA/corpora/`` hold the dated
  source folders. ``ciphers/transcriptions/`` and ``ciphers/cyphersolver/`` hold the two
  repositories when present.
- Sources: one folder holds every dated source folder (both roots point at it). The two
  repositories come from ``--transcriptions-repo`` and ``--cyphersolver-repo`` or from
  ``CIPHERLAB_TRANSCRIPTIONS`` and ``CIPHERLAB_CYPHERSOLVER``.

Without an argument or a variable, the transcription repository is the first folder of
``ciphers/transcriptions`` and ``branicki-1757`` in the data root, in its parent or in
the parent of its parent.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from attrs import frozen

__all__ = [
    "ACCIAIUOLI_DOCS",
    "BAGNO_FILE",
    "BORG_FILE",
    "COPIALE_FILE",
    "CYPHERSOLVER_COMMIT",
    "FARNESE_FILE",
    "NUNZIO_DOCS",
    "ZODIAC_FILE",
    "DataRoots",
    "MissingSourceError",
    "read_target",
    "resolve_roots",
]

BAGNO_FILE = "cipher-bagno1652-solver-20261111/R5622.txt"
FARNESE_FILE = "decode-groupb-20261209/extra_papal/farnese_1542/R92-public.txt"
NUNZIO_DOCS = "decode-groupb-20261209/nunzio_1736/docs"
ACCIAIUOLI_DOCS = "decode-groupb-20261209/acciaiuoli_1757/docs"
ZODIAC_FILE = "cipher-z408-gorman-20261102/z408.py"
COPIALE_FILE = "cipher-copiale-su-20261102/copiale-transcription.txt"
BORG_FILE = "cipher-borg-su-20261102/transcription-0001r-0204v.txt"
CYPHERSOLVER_COMMIT = "28b8b3110"
_TRANSCRIPTIONS_REPO = "branicki-1757"


class MissingSourceError(FileNotFoundError):
    """A data root or source file is absent."""


@frozen
class DataRoots:
    """Roots of the cipher sources, the corpora and the two transcription repositories."""

    ciphers: Path
    corpora: Path
    cyphersolver: Path | None
    transcriptions: Path | None

    def cipher_file(self, relative: str) -> Path:
        """Return an existing file or folder below the cipher root."""
        return _existing(self.ciphers / relative)

    def corpus_file(self, relative: str) -> Path:
        """Return an existing file or folder below the corpus root."""
        return _existing(self.corpora / relative)

    def transcription_file(self, relative: str) -> Path:
        """Return an existing file or folder of the transcription repository."""
        if self.transcriptions is None:
            raise MissingSourceError(
                f"no transcription repository: pass --transcriptions-repo, set "
                f"CIPHERLAB_TRANSCRIPTIONS, or put {_TRANSCRIPTIONS_REPO} near the data root"
            )
        return _existing(self.transcriptions / relative)


def _existing(path: Path) -> Path:
    if not path.exists():
        raise MissingSourceError(f"missing source {path}")
    return path


def _optional(
    explicit: Path | None, env_name: str, fallbacks: Sequence[Path], env: Mapping[str, str]
) -> Path | None:
    if explicit is not None:
        return explicit
    if env.get(env_name):
        return Path(env[env_name])
    return next((path for path in fallbacks if path.is_dir()), None)


def resolve_roots(
    data_root: Path | None,
    *,
    cyphersolver: Path | None = None,
    transcriptions: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> DataRoots:
    """Resolve the roots from arguments first, then ``CIPHERLAB_*`` variables.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     for name in ("ciphers", "corpora"):
        ...         (Path(tmp) / name).mkdir()
        ...     roots = resolve_roots(None, env={"CIPHERLAB_DATA": tmp})
        ...     roots.ciphers.name, roots.corpora.name, roots.cyphersolver
        ('ciphers', 'corpora', None)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     (Path(tmp) / "branicki-1757").mkdir()
        ...     (Path(tmp) / "kober" / "sources").mkdir(parents=True)
        ...     found = resolve_roots(Path(tmp) / "kober" / "sources", env={}).transcriptions
        ...     found == Path(tmp) / "branicki-1757"
        True
    """
    environ = os.environ if env is None else env
    if data_root is None and not environ.get("CIPHERLAB_DATA"):
        raise MissingSourceError("pass --data-root or set CIPHERLAB_DATA")
    root = data_root if data_root is not None else Path(environ["CIPHERLAB_DATA"])
    if not root.is_dir():
        raise MissingSourceError(f"data root {root} is not a folder")
    normalized = (root / "ciphers").is_dir() and (root / "corpora").is_dir()
    ciphers = root / "ciphers" if normalized else root
    corpora = root / "corpora" if normalized else root
    here = root.absolute()
    nearby = [base / _TRANSCRIPTIONS_REPO for base in (here, here.parent, here.parent.parent)]
    return DataRoots(
        ciphers=ciphers,
        corpora=corpora,
        cyphersolver=_optional(
            cyphersolver, "CIPHERLAB_CYPHERSOLVER", [ciphers / "cyphersolver"], environ
        ),
        transcriptions=_optional(
            transcriptions,
            "CIPHERLAB_TRANSCRIPTIONS",
            [ciphers / "transcriptions", *nearby],
            environ,
        ),
    )


def read_target(roots: DataRoots, name: str) -> str:
    """Read ``targets/<name>`` of the CypherSolver repository at the frozen commit.

    A git checkout is read with ``git show``; a plain folder is read from disk.
    """
    repo = roots.cyphersolver
    if repo is None:
        raise MissingSourceError("no CypherSolver repository (--cyphersolver-repo)")
    if not (repo / ".git").exists():
        return _existing(repo / "targets" / name).read_text(encoding="utf-8-sig")
    command = ["git", "-C", str(repo), "show", f"{CYPHERSOLVER_COMMIT}:targets/{name}"]
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}
    done = subprocess.run(command, env=env, timeout=10, capture_output=True, check=False)
    if done.returncode != 0:
        raise MissingSourceError(
            f"git show failed for targets/{name}: {done.stderr.decode()[:200]}"
        )
    return done.stdout.decode("utf-8-sig")
