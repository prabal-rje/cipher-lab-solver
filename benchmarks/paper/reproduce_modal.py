"""Parallel, resumable Modal H100 runner for paper benchmark replication profiles.

Fans out unfinished jobs across bounded parallel H100 workers using longest-processing-time
(LPT) scheduling, persists every finished job atomically on arrival (skip-if-done on resume),
and renders Markdown/shell and LaTeX tables locally.

Usage:
    modal run benchmarks/paper/reproduce_modal.py --profile mini --out-dir ./paper-repro-mini
    modal run benchmarks/paper/reproduce_modal.py --profile candidate-c --section sec5_grade_a \
        --max-workers 8 --out-dir ./paper-candidate-c

File map:
- Modal image & single-job remote executor: runs one ``RunJobSpec`` on CUDA H100.
- Local helpers: venv bundle packing, atomic persistence, local table rendering.
- Local entrypoint: skip-if-done filtering, bounded ``starmap`` fan-out, summary reporting.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Final, TypeGuard

if TYPE_CHECKING:
    from .external_solvers._modal_stub import modal  # pyright: ignore[reportMissingModuleSource]
else:
    import modal

assert modal is not None

_H100_USD_PER_HOUR: Final[float] = 3.95
_MAX_ALLOWED_WORKERS: Final[int] = 9
_SCALEDOWN_WINDOW_S: Final[int] = 5
_THIS_FILE: Final[Path] = Path(__file__).resolve()
_REPO_ROOT: Final[Path] = (
    _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else _THIS_FILE.parent
)

_gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .apt_install("g++")
    .pip_install("attrs==26.1.0", "numpy==2.5.1", "torch==2.14.1", "sentencepiece==0.2.3")
    .add_local_python_source(
        "cipher_methods",
        "benchmarks",
        ignore=~modal.FilePatternMatcher("**/*.py", "**/*.cu"),
    )
)

app = modal.App("cipher-lab-reproduce-20261206")


def _is_str_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _is_obj_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _is_obj_tuple(val: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(val, tuple)


def _write_atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@app.function(
    image=_gpu_image,
    gpu="H100",
    timeout=3600,
    max_containers=_MAX_ALLOWED_WORKERS,
    retries=0,
    scaledown_window=_SCALEDOWN_WINDOW_S,
)
def run_job_remote(profile: str, run_id: str, job_bundle_gz: bytes) -> dict[str, object]:
    """Execute one benchmark replication job on Modal H100 and return its JSON payload + timing."""
    from benchmarks.paper.reproduce import (
        ReproProfile,
        build_repro_plan,
        run_single_repro_job,
    )

    t0 = perf_counter()
    prof: ReproProfile
    if profile == "smoke":
        prof = "smoke"
    elif profile == "mini":
        prof = "mini"
    elif profile == "candidate-c":
        prof = "candidate-c"
    else:
        raise ValueError(f"Unsupported profile: {profile!r}")

    preloaded: object = pickle.loads(gzip.decompress(job_bundle_gz))
    assert _is_str_obj_dict(preloaded)
    plan = build_repro_plan(prof)
    payload = run_single_repro_job(plan, run_id, device="cuda", preloaded_bundle=preloaded)
    wall_s = perf_counter() - t0
    est_usd = (wall_s / 3600.0) * _H100_USD_PER_HOUR
    return {
        "run_id": run_id,
        "payload": payload,
        "worker_wall_seconds": round(wall_s, 2),
        "worker_h100_usd": round(est_usd, 4),
    }


def _venv_python_and_env() -> tuple[str, dict[str, str]]:
    env_py = os.environ.get("CIPHER_LAB_PYTHON")
    local_venv_py = _REPO_ROOT / ".venv" / "bin" / "python"
    if env_py and Path(env_py).is_file():
        py_bin = env_py
    elif local_venv_py.is_file():
        py_bin = str(local_venv_py)
    else:
        py_bin = sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    return py_bin, env


def _prepare_pending_jobs_via_venv(
    profile: str,
    section: str,
    out_dir: Path,
    *,
    skip_missing: bool = False,
    run_ids: str = "",
) -> tuple[int, int, int, list[tuple[str, bytes]]]:
    """Resolve plan, validate saved JSONs, and pack minimal bundles in LPT slowest-first order."""
    py_bin, env = _venv_python_and_env()
    script = (
        "import pickle, sys; from pathlib import Path; "
        "from benchmarks.paper.reproduce import prepare_modal_pending_jobs; "
        "rids = [r.strip() for r in sys.argv[6].split(',') if r.strip()] or None; "
        "res = prepare_modal_pending_jobs("
        "sys.argv[1], sys.argv[2], Path(sys.argv[3]), "
        "skip_missing=sys.argv[5] == '1', run_ids=rids); "
        "Path(sys.argv[4]).write_bytes(pickle.dumps(res, protocol=5))"
    )
    with tempfile.TemporaryDirectory() as td:
        pack_path = Path(td) / "pending_pack.pkl"
        subprocess.run(
            [
                py_bin,
                "-c",
                script,
                profile,
                section,
                str(out_dir),
                str(pack_path),
                "1" if skip_missing else "0",
                run_ids,
            ],
            check=True,
            env=env,
        )
        raw: object = pickle.loads(pack_path.read_bytes())
    assert _is_str_obj_dict(raw)
    total_raw = raw["total"]
    done_raw = raw["skipped_done"]
    miss_raw = raw["skipped_missing"]
    items_raw = raw["items"]
    assert isinstance(total_raw, int)
    assert isinstance(done_raw, int)
    assert isinstance(miss_raw, int)
    assert _is_obj_list(items_raw)
    pending: list[tuple[str, bytes]] = []
    for entry in items_raw:
        assert _is_obj_tuple(entry) and len(entry) == 2
        rid, blob = entry
        assert isinstance(rid, str) and isinstance(blob, bytes)
        pending.append((rid, blob))
    return total_raw, done_raw, miss_raw, pending


def _render_tables_via_venv(out_dir: Path) -> str:
    py_bin, env = _venv_python_and_env()
    script = (
        "import sys; from pathlib import Path; "
        "from benchmarks.paper.reproduce import render_tables_from_dir; "
        "t = render_tables_from_dir(Path(sys.argv[1])); "
        "print(t.markdown, end='')"
    )
    proc = subprocess.run(
        [py_bin, "-c", script, str(out_dir)],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def _write_run_metadata(
    dest: Path,
    *,
    profile: str,
    section: str,
    total_jobs: int,
    dispatched_jobs: int,
    max_workers: int,
    wall_clock_s: float,
    total_gpu_s: float,
    total_usd: float,
    write_manifest: bool,
) -> None:
    _write_atomic_json(
        dest / "summary.json",
        {
            "profile": profile,
            "section": section,
            "created_utc": datetime.now(UTC).isoformat(),
            "total_jobs": total_jobs,
            "dispatched_jobs": dispatched_jobs,
            "max_workers": max_workers,
            "wall_clock_seconds": round(wall_clock_s, 2),
            "total_gpu_wall_seconds": round(total_gpu_s, 2),
            "estimated_h100_usd": round(total_usd, 4),
        },
    )
    if write_manifest:
        manifest: dict[str, object] = {
            "project": "cipher_lab_paper",
            "created": datetime.now(UTC).strftime("%Y-%m-%d"),
            "tier": 2,
            "regenerable": True,
            "regen_cmd": (
                f"modal run benchmarks/paper/reproduce_modal.py --profile {profile} "
                f"--section {section} --max-workers {max_workers}"
            ),
            "ttl_days": 30,
            "cited_by": [],
            "holds_models": False,
        }
        _write_atomic_json(dest / "MANIFEST.json", manifest)


@app.local_entrypoint()
def main(
    profile: str = "mini",
    out_dir: str = str(Path.cwd() / "paper-repro-modal"),
    section: str = "all",
    run_ids: str = "",
    max_workers: int = 4,
    job_timeout: int = 3600,
    skip_missing: bool = False,
    write_manifest: bool = False,
) -> None:
    """Fan out unfinished ``profile`` jobs across parallel H100 workers with atomic resume."""
    if not (1 <= max_workers <= _MAX_ALLOWED_WORKERS):
        raise ValueError(f"max_workers must be in 1..{_MAX_ALLOWED_WORKERS}, got {max_workers}")
    if not (60 <= job_timeout <= 7200):
        raise ValueError(f"job_timeout must be in 60..7200, got {job_timeout}")

    t_start = perf_counter()
    dest = Path(out_dir)
    jobs_dir = dest / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Preparing profile={profile!r} section={section!r} in {dest}...")
    total_jobs, skipped_done, skipped_missing, pending = _prepare_pending_jobs_via_venv(
        profile, section, dest, skip_missing=skip_missing, run_ids=run_ids
    )
    total_gpu_s = 0.0
    total_usd = 0.0

    if not pending:
        print(
            f"No jobs to dispatch ({skipped_done} already done, {skipped_missing} skipped for "
            f"missing inputs out of {total_jobs}); skipping Modal dispatch ($0.00)."
        )
    else:
        total_kib = sum(len(blob) for _, blob in pending) / 1024.0
        print(
            f"Dispatching {len(pending)} pending job(s) "
            f"({skipped_done} already done, {skipped_missing} missing inputs) to Modal H100 "
            f"(max_workers={max_workers}, per-job bundles={total_kib:.1f} KiB)..."
        )
        worker_fn = run_job_remote.with_options(
            max_containers=max_workers,
            timeout=job_timeout,
            retries=0,
            scaledown_window=_SCALEDOWN_WINDOW_S,
        )
        work_items = [(profile, rid, blob) for rid, blob in pending]
        for done, res in enumerate(
            worker_fn.starmap(work_items, order_outputs=False), start=1
        ):
            assert _is_str_obj_dict(res)
            rid = str(res["run_id"])
            _write_atomic_json(jobs_dir / f"{rid}.json", res["payload"])
            w_s = res["worker_wall_seconds"]
            w_usd = res["worker_h100_usd"]
            assert isinstance(w_s, (int, float)) and isinstance(w_usd, (int, float))
            total_gpu_s += float(w_s)
            total_usd += float(w_usd)
            print(
                f"[modal {done}/{len(pending)}] DONE {rid} | "
                f"worker={w_s:.2f}s | cum_gpu={total_gpu_s:.1f}s (${total_usd:.4f})",
                flush=True,
            )

    wall_clock_s = perf_counter() - t_start
    md = _render_tables_via_venv(dest)
    _write_run_metadata(
        dest,
        profile=profile,
        section=section,
        total_jobs=total_jobs,
        dispatched_jobs=len(pending),
        max_workers=max_workers,
        wall_clock_s=wall_clock_s,
        total_gpu_s=total_gpu_s,
        total_usd=total_usd,
        write_manifest=write_manifest,
    )
    print(md)
    print(
        f"Saved tables and job JSONs to {dest} | Wall clock: {wall_clock_s:.2f}s | "
        f"GPU sum: {total_gpu_s:.2f}s | Est. H100 USD: ${total_usd:.4f}"
    )
