"""Modal CPU runner for containerized external classical decipherment baselines.

Builds Linux amd64 images directly from the local Dockerfiles via
``modal.Image.from_dockerfile(..., add_python="3.12")`` and runs a single
external solver job remotely when local CPU compute is insufficient. Defaults
to ``--dry-run`` so accidental invocations incur zero cloud cost.

Usage:
    # Dry-run plan check (local only, $0.00):
    python3 benchmarks/paper/external_solvers/run_modal.py \
        --solver cryptool2 --cipher path/to/cipher.txt --corpus path/to/ref.txt --dry-run

    # Execute on Modal CPU (requires owner approval and configured Modal account):
    modal run benchmarks/paper/external_solvers/run_modal.py \
        --solver cryptool2 --cipher path/to/cipher.txt --corpus path/to/ref.txt \
        --out-dir ./external-solver-out --no-dry-run

File map:
- Solver enum & request records: typed configuration for CrypTool 2, CTTS, and UNRAVEL.
- Pure command builders: deterministic CLI argument construction with doctests.
- Modal image & remote CPU workers: Dockerfile-backed containers (no spend on dry run).
- Entrypoints: Modal local entrypoint and plain Python dry-run CLI.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Final, TypeGuard

from attrs import define

if TYPE_CHECKING:
    from ._modal_stub import (  # pyright: ignore[reportMissingModuleSource]
        ModalApp,
        ModalFunction,
        modal,
    )
else:
    try:
        import modal
    except ModuleNotFoundError:
        modal = None

# ---------------------------------------------------------------------------
# Constants, enums, and immutable records
# ---------------------------------------------------------------------------

_THIS_DIR: Final[Path] = Path(__file__).resolve().parent
_DEFAULT_CPU_CORES: Final[float] = 4.0
_DEFAULT_MEMORY_MIB: Final[int] = 4096
_DEFAULT_TIMEOUT_S: Final[int] = 1800
_DEFAULT_ALPHABET: Final[str] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class ExternalSolver(Enum):
    """Supported containerized external decipherment baselines."""

    CRYPTOOL2 = "cryptool2"
    CTTS = "ctts"
    UNRAVEL = "unravel"


@define(frozen=True, slots=True)
class SolverJobConfig:
    """Immutable configuration for one external solver run."""

    solver: ExternalSolver
    lang: str
    alphabet: str
    ngram_order: int
    steps: int
    restarts: int
    start_temp: float
    seconds: int
    max_homophones: int
    threads: int
    use_spaces: bool
    use_nulls: bool = False
    null_max: int = 2
    key_dist: str = "language"
    homophonicity: int = 2


# ---------------------------------------------------------------------------
# Pure command builders and parsers
# ---------------------------------------------------------------------------


def parse_solver(name: str) -> ExternalSolver:
    """Parse a solver CLI identifier into ``ExternalSolver``.

    Args:
        name: Solver string (``cryptool2``, ``ctts``, or ``unravel``).

    Returns:
        Matching ``ExternalSolver`` enum member.

    Examples:
        >>> parse_solver("cryptool2")
        <ExternalSolver.CRYPTOOL2: 'cryptool2'>
        >>> parse_solver("CTTS")
        <ExternalSolver.CTTS: 'ctts'>
    """
    normalized = name.strip().lower()
    for member in ExternalSolver:
        if member.value == normalized:
            return member
    valid = ", ".join(m.value for m in ExternalSolver)
    raise ValueError(f"Unknown solver {name!r}; expected one of: {valid}")


def build_cryptool2_commands(
    config: SolverJobConfig,
    *,
    cipher_path: Path,
    corpus_path: Path,
    stats_dir: Path,
    out_json: Path,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Build the two ``ct2-hsa`` CLI commands (build-ngrams and solve).

    Args:
        config: Solver parameters.
        cipher_path: Container path to ciphertext token file.
        corpus_path: Container path to reference plaintext corpus.
        stats_dir: Container directory for generated CTLS n-gram files.
        out_json: Container path for JSON output.

    Returns:
        Tuple of ``(build_ngrams_cmd, solve_cmd)``.

    Examples:
        >>> cfg = SolverJobConfig(
        ...     solver=ExternalSolver.CRYPTOOL2, lang="de", alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        ...     ngram_order=4, steps=100000, restarts=4, start_temp=15000.0,
        ...     seconds=30, max_homophones=4, threads=2, use_spaces=False,
        ... )
        >>> b_cmd, s_cmd = build_cryptool2_commands(
        ...     cfg,
        ...     cipher_path=Path("/tmp/c.txt"),
        ...     corpus_path=Path("/tmp/ref.txt"),
        ...     stats_dir=Path("/tmp/stats"),
        ...     out_json=Path("/tmp/out.json"),
        ... )
        >>> b_cmd[:2], s_cmd[:2]
        (('ct2-hsa', 'build-ngrams'), ('ct2-hsa', 'solve'))
    """
    suffix = "-sp" if config.use_spaces else ""
    build_cmd: list[str] = [
        "ct2-hsa",
        "build-ngrams",
        "--corpus",
        str(corpus_path),
        "--out-dir",
        str(stats_dir),
        "--lang",
        config.lang,
        "--alphabet",
        config.alphabet,
        "--max-order",
        str(config.ngram_order),
    ]
    solve_cmd: list[str] = [
        "ct2-hsa",
        "solve",
        "--cipher",
        str(cipher_path),
        "--stats-dir",
        str(stats_dir),
        "--lang",
        config.lang,
        "--ngram-order",
        str(config.ngram_order),
        "--unigrams-json",
        str(stats_dir / f"{config.lang}-unigrams{suffix}.json"),
        "--steps",
        str(config.steps),
        "--restarts",
        str(config.restarts),
        "--start-temp",
        f"{config.start_temp:g}",
        "--key-dist",
        config.key_dist,
        "--homophonicity",
        str(config.homophonicity),
        "--null-max",
        str(config.null_max),
        "--threads",
        str(config.threads),
        "--out-json",
        str(out_json),
    ]
    if config.use_spaces:
        build_cmd.append("--use-spaces")
        solve_cmd.append("--use-spaces")
    if config.use_nulls:
        solve_cmd.append("--use-nulls")
    return tuple(build_cmd), tuple(solve_cmd)


def build_ctts_command(
    config: SolverJobConfig,
    *,
    cipher_path: Path,
    corpus_path: Path,
    out_key: Path,
) -> tuple[str, ...]:
    """Build the ``ctts-solve`` command line.

    Args:
        config: Solver parameters.
        cipher_path: Container path to whitespace-tokenized ciphertext.
        corpus_path: Container path to reference plaintext corpus.
        out_key: Container path for best-key output text.

    Returns:
        Command tuple for ``subprocess.run``.

    Examples:
        >>> cfg = SolverJobConfig(
        ...     solver=ExternalSolver.CTTS, lang="it", alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        ...     ngram_order=5, steps=100000, restarts=4, start_temp=15000.0,
        ...     seconds=60, max_homophones=4, threads=4, use_spaces=False,
        ... )
        >>> build_ctts_command(
        ...     cfg,
        ...     cipher_path=Path("/tmp/c.txt"),
        ...     corpus_path=Path("/tmp/ref.txt"),
        ...     out_key=Path("/tmp/key.txt"),
        ... )[:3]
        ('ctts-solve', '--cipher', '/tmp/c.txt')
    """
    cmd: list[str] = [
        "ctts-solve",
        "--cipher",
        str(cipher_path),
        "--corpus",
        str(corpus_path),
        "--ngram-order",
        str(config.ngram_order),
        "--max-homophones",
        str(config.max_homophones),
        "--seconds",
        str(config.seconds),
        "--threads",
        str(config.threads),
        "--out-key",
        str(out_key),
    ]
    if config.use_spaces:
        cmd.append("--keep-spaces")
    return tuple(cmd)


def dockerfile_for_solver(solver: ExternalSolver) -> Path:
    """Return the Dockerfile path for a given external solver.

    Examples:
        >>> dockerfile_for_solver(ExternalSolver.CRYPTOOL2).name
        'Dockerfile.cryptool2'
        >>> dockerfile_for_solver(ExternalSolver.UNRAVEL).name
        'Dockerfile.unravel'
    """
    match solver:
        case ExternalSolver.CRYPTOOL2:
            return _THIS_DIR / "Dockerfile.cryptool2"
        case ExternalSolver.CTTS:
            return _THIS_DIR / "Dockerfile.ctts"
        case ExternalSolver.UNRAVEL:
            return _THIS_DIR / "Dockerfile.unravel"


# ---------------------------------------------------------------------------
# Container execution helpers (called inside Modal workers)
# ---------------------------------------------------------------------------


def _is_str_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _run_cryptool2_in_container(
    cipher_text: str,
    corpus_text: str,
    config: SolverJobConfig,
) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cipher_path = root / "cipher.txt"
        corpus_path = root / "corpus.txt"
        stats_dir = root / "stats"
        out_json = root / "result.json"
        cipher_path.write_text(cipher_text, encoding="utf-8")
        corpus_path.write_text(corpus_text, encoding="utf-8")

        build_cmd, solve_cmd = build_cryptool2_commands(
            config,
            cipher_path=cipher_path,
            corpus_path=corpus_path,
            stats_dir=stats_dir,
            out_json=out_json,
        )
        t0 = perf_counter()
        subprocess.run(list(build_cmd), check=True)
        subprocess.run(list(solve_cmd), check=True)
        raw: object = json.loads(out_json.read_text(encoding="utf-8"))
        assert _is_str_obj_dict(raw)
        result: dict[str, object] = dict(raw)
        result["container_wall_seconds"] = round(perf_counter() - t0, 3)
        return result


def _run_ctts_in_container(
    cipher_text: str,
    corpus_text: str,
    config: SolverJobConfig,
) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cipher_path = root / "cipher.txt"
        corpus_path = root / "corpus.txt"
        out_key = root / "key.txt"
        cipher_path.write_text(cipher_text, encoding="utf-8")
        corpus_path.write_text(corpus_text, encoding="utf-8")

        cmd = build_ctts_command(
            config,
            cipher_path=cipher_path,
            corpus_path=corpus_path,
            out_key=out_key,
        )
        t0 = perf_counter()
        proc = subprocess.run(list(cmd), check=True, capture_output=True, text=True)
        wall_s = round(perf_counter() - t0, 3)
        key_text = out_key.read_text(encoding="utf-8") if out_key.exists() else ""
        return {
            "solver": "CrypTool-CTTS",
            "container_wall_seconds": wall_s,
            "stdout": proc.stdout,
            "best_key_report": key_text,
        }


# ---------------------------------------------------------------------------
# Modal app and Dockerfile-backed CPU worker definitions
# ---------------------------------------------------------------------------

app: ModalApp | None = None
run_cryptool2_remote: (
    ModalFunction[
        [str, str, str, str, int, int, int, float, int, bool, bool, int, str, int],
        dict[str, object],
    ]
    | None
) = None
run_ctts_remote: (
    ModalFunction[
        [str, str, int, int, int, int, bool],
        dict[str, object],
    ]
    | None
) = None

if modal is not None:
    app = modal.App("cipher-lab-external-solvers")

    _ct2_image = modal.Image.from_dockerfile(
        path=dockerfile_for_solver(ExternalSolver.CRYPTOOL2),
        context_dir=_THIS_DIR,
        add_python="3.12",
    ).pip_install("attrs==26.1.0")
    _ctts_image = modal.Image.from_dockerfile(
        path=dockerfile_for_solver(ExternalSolver.CTTS),
        context_dir=_THIS_DIR,
        add_python="3.12",
    ).pip_install("attrs==26.1.0")

    @app.function(
        image=_ct2_image,
        cpu=_DEFAULT_CPU_CORES,
        memory=_DEFAULT_MEMORY_MIB,
        timeout=_DEFAULT_TIMEOUT_S,
        max_containers=9,
        retries=0,
        scaledown_window=5,
    )
    def _run_cryptool2_fn(
        cipher_text: str,
        corpus_text: str,
        lang: str,
        alphabet: str,
        ngram_order: int,
        steps: int,
        restarts: int,
        start_temp: float,
        threads: int,
        use_spaces: bool,
        use_nulls: bool = False,
        null_max: int = 2,
        key_dist: str = "language",
        homophonicity: int = 2,
    ) -> dict[str, object]:
        """Run CrypTool 2 HomophonicSubstitutionAnalyzer inside a Modal CPU container."""
        cfg = SolverJobConfig(
            solver=ExternalSolver.CRYPTOOL2,
            lang=lang,
            alphabet=alphabet,
            ngram_order=ngram_order,
            steps=steps,
            restarts=restarts,
            start_temp=start_temp,
            seconds=0,
            max_homophones=0,
            threads=threads,
            use_spaces=use_spaces,
            use_nulls=use_nulls,
            null_max=null_max,
            key_dist=key_dist,
            homophonicity=homophonicity,
        )
        return _run_cryptool2_in_container(cipher_text, corpus_text, cfg)

    @app.function(
        image=_ctts_image,
        cpu=_DEFAULT_CPU_CORES,
        memory=_DEFAULT_MEMORY_MIB,
        timeout=_DEFAULT_TIMEOUT_S,
        max_containers=9,
        retries=0,
        scaledown_window=5,
    )
    def _run_ctts_fn(
        cipher_text: str,
        corpus_text: str,
        ngram_order: int,
        max_homophones: int,
        seconds: int,
        threads: int,
        use_spaces: bool,
    ) -> dict[str, object]:
        """Run George Lasry's CTTS solver inside a Modal CPU container."""
        cfg = SolverJobConfig(
            solver=ExternalSolver.CTTS,
            lang="custom",
            alphabet=_DEFAULT_ALPHABET,
            ngram_order=ngram_order,
            steps=0,
            restarts=0,
            start_temp=0.0,
            seconds=seconds,
            max_homophones=max_homophones,
            threads=threads,
            use_spaces=use_spaces,
        )
        return _run_ctts_in_container(cipher_text, corpus_text, cfg)

    run_cryptool2_remote = _run_cryptool2_fn
    run_ctts_remote = _run_ctts_fn


# ---------------------------------------------------------------------------
# Entrypoints (dry-run local check and Modal dispatch)
# ---------------------------------------------------------------------------


def _describe_dry_run(
    config: SolverJobConfig,
    cipher_path: Path,
    corpus_path: Path,
) -> dict[str, object]:
    dockerfile = dockerfile_for_solver(config.solver)
    plan: dict[str, object] = {
        "dry_run": True,
        "solver": config.solver.value,
        "dockerfile": str(dockerfile),
        "dockerfile_exists": dockerfile.is_file(),
        "cipher_path": str(cipher_path),
        "corpus_path": str(corpus_path),
        "threads": config.threads,
        "ngram_order": config.ngram_order,
    }
    match config.solver:
        case ExternalSolver.CRYPTOOL2:
            b_cmd, s_cmd = build_cryptool2_commands(
                config,
                cipher_path=Path("/work/cipher.txt"),
                corpus_path=Path("/work/corpus.txt"),
                stats_dir=Path("/work/stats"),
                out_json=Path("/work/result.json"),
            )
            plan["commands"] = [list(b_cmd), list(s_cmd)]
        case ExternalSolver.CTTS:
            cmd = build_ctts_command(
                config,
                cipher_path=Path("/work/cipher.txt"),
                corpus_path=Path("/work/corpus.txt"),
                out_key=Path("/work/key.txt"),
            )
            plan["commands"] = [list(cmd)]
        case ExternalSolver.UNRAVEL:
            plan["note"] = (
                "UNRAVEL requires manual RWTH license acceptance and local tarball placement in "
                "unravel_helpers/tarballs/ before building Dockerfile.unravel."
            )
    return plan


def _execute_solver(
    config: SolverJobConfig,
    cipher_path: Path,
    corpus_path: Path,
    out_dir: Path,
    *,
    dry_run: bool,
) -> None:
    if dry_run:
        plan = _describe_dry_run(config, cipher_path, corpus_path)
        print(json.dumps(plan, indent=2))
        return

    if modal is None:
        raise RuntimeError("Modal SDK is not installed; run with `modal run` or pass --dry-run.")

    cipher_text = cipher_path.read_text(encoding="utf-8")
    corpus_text = corpus_path.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)

    match config.solver:
        case ExternalSolver.CRYPTOOL2:
            assert run_cryptool2_remote is not None
            result = run_cryptool2_remote.remote(
                cipher_text,
                corpus_text,
                config.lang,
                config.alphabet,
                config.ngram_order,
                config.steps,
                config.restarts,
                config.start_temp,
                config.threads,
                config.use_spaces,
                config.use_nulls,
                config.null_max,
                config.key_dist,
                config.homophonicity,
            )
        case ExternalSolver.CTTS:
            assert run_ctts_remote is not None
            result = run_ctts_remote.remote(
                cipher_text,
                corpus_text,
                config.ngram_order,
                config.max_homophones,
                config.seconds,
                config.threads,
                config.use_spaces,
            )
        case ExternalSolver.UNRAVEL:
            raise ValueError(
                "Run UNRAVEL locally via Docker after placing the manually downloaded RWTH "
                "tarball in unravel_helpers/tarballs/ (see README.md)."
            )

    out_path = out_dir / f"{config.solver.value}_result.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved external solver result to {out_path}")


if app is not None:

    @app.local_entrypoint()
    def modal_main(
        solver: str = "cryptool2",
        cipher: str = "",
        corpus: str = "",
        out_dir: str = str(Path.cwd() / "external-solver-out"),
        lang: str = "hist",
        alphabet: str = _DEFAULT_ALPHABET,
        ngram_order: int = 5,
        steps: int = 500000,
        restarts: int = 20,
        start_temp: float = 15000.0,
        seconds: int = 60,
        max_homophones: int = 4,
        threads: int = 4,
        use_spaces: bool = False,
        use_nulls: bool = False,
        null_max: int = 2,
        key_dist: str = "language",
        homophonicity: int = 2,
        dry_run: bool = True,
    ) -> None:
        """Modal entrypoint (defaults to ``dry_run=True`` to prevent accidental spend)."""
        cfg = SolverJobConfig(
            solver=parse_solver(solver),
            lang=lang,
            alphabet=alphabet,
            ngram_order=ngram_order,
            steps=steps,
            restarts=restarts,
            start_temp=start_temp,
            seconds=seconds,
            max_homophones=max_homophones,
            threads=threads,
            use_spaces=use_spaces,
            use_nulls=use_nulls,
            null_max=null_max,
            key_dist=key_dist,
            homophonicity=homophonicity,
        )
        _execute_solver(cfg, Path(cipher), Path(corpus), Path(out_dir), dry_run=dry_run)


def _cli_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Dry-run planner for external baseline solvers.")
    parser.add_argument("--solver", default="cryptool2", help="cryptool2 | ctts | unravel")
    parser.add_argument("--cipher", type=Path, required=True, help="Path to ciphertext file")
    parser.add_argument("--corpus", type=Path, required=True, help="Path to reference corpus file")
    parser.add_argument("--out-dir", type=Path, default=Path("./external-solver-out"))
    parser.add_argument("--lang", default="hist")
    parser.add_argument("--alphabet", default=_DEFAULT_ALPHABET)
    parser.add_argument("--ngram-order", type=int, default=5)
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--restarts", type=int, default=20)
    parser.add_argument("--start-temp", type=float, default=15000.0)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--max-homophones", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--use-spaces", action="store_true")
    parser.add_argument("--use-nulls", action="store_true")
    parser.add_argument("--null-max", type=int, default=2)
    parser.add_argument("--key-dist", default="language")
    parser.add_argument("--homophonicity", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", default=True)
    ns = parser.parse_args(argv)
    assert isinstance(ns.solver, str)
    assert isinstance(ns.cipher, Path)
    assert isinstance(ns.corpus, Path)
    assert isinstance(ns.out_dir, Path)
    assert isinstance(ns.lang, str)
    assert isinstance(ns.alphabet, str)
    assert isinstance(ns.ngram_order, int)
    assert isinstance(ns.steps, int)
    assert isinstance(ns.restarts, int)
    assert isinstance(ns.start_temp, float)
    assert isinstance(ns.seconds, int)
    assert isinstance(ns.max_homophones, int)
    assert isinstance(ns.threads, int)
    assert isinstance(ns.use_spaces, bool)
    assert isinstance(ns.use_nulls, bool)
    assert isinstance(ns.null_max, int)
    assert isinstance(ns.key_dist, str)
    assert isinstance(ns.homophonicity, int)
    assert isinstance(ns.dry_run, bool)
    cfg = SolverJobConfig(
        solver=parse_solver(ns.solver),
        lang=ns.lang,
        alphabet=ns.alphabet,
        ngram_order=ns.ngram_order,
        steps=ns.steps,
        restarts=ns.restarts,
        start_temp=ns.start_temp,
        seconds=ns.seconds,
        max_homophones=ns.max_homophones,
        threads=ns.threads,
        use_spaces=ns.use_spaces,
        use_nulls=ns.use_nulls,
        null_max=ns.null_max,
        key_dist=ns.key_dist,
        homophonicity=ns.homophonicity,
    )
    _execute_solver(cfg, ns.cipher, ns.corpus, ns.out_dir, dry_run=ns.dry_run)


if __name__ == "__main__":
    _cli_main()
