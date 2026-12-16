"""Global cross-wave persistent spend ledger for Stage 2 Option A H100 execution.

This module uses one exclusive file lock to enforce four budget rules.
1. Exact per-job timeout reservation using host-RAM-aware rates ($0.00128/s for 16 GiB,
   $0.001316/s for 32 GiB Pallotto) plus 65s container overhead.
2. Dual cap enforcement under one global lock:
   - Per-wave cap (initial wave cap for core waves, absolute wave cap when unlocked/optional).
   - Global Stage 2 + prior ($22.70) committed + pending cap ($220.00 planning ceiling by default;
     $250.00 hard emergency ceiling only when explicitly unlocked).
3. Verify-and-persist BEFORE booking success: callers call ``reconcile_stage2_budget(...,
   succeeded=True)`` ONLY after strict receipt verification and atomic disk persistence succeed.
4. Separate recording of raw ``worker_wall_seconds``, ``overhead_adjusted_ledger_seconds``,
   ``usd_per_sec``, ``host_ram_gib``, and ``booked_usd`` on every ledger entry.

File map:
- Ledger operations: ``read_stage2_ledger``, ``reserve_stage2_budget``,
  ``reconcile_stage2_budget``.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, TypeGuard
from uuid import uuid4

if TYPE_CHECKING or __package__:
    from ._v2_stage2_catalog import (
        OVERHEAD_RESERVE_S,
        PRIOR_V2_SPEND_USD,
        STAGE2_ABSOLUTE_CEILING_USD,
        STAGE2_PARENT_WAVE,
        STAGE2_PLANNING_CEILING_USD,
        STAGE2_WAVE_ABSOLUTE_CAPS_USD,
        STAGE2_WAVE_INITIAL_CAPS_USD,
        Stage2JobSpec,
        usd_per_sec_for_spec,
    )
else:
    _dir = str(Path(__file__).resolve().parent)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    from _v2_stage2_catalog import (  # pyright: ignore[reportMissingImports]
        OVERHEAD_RESERVE_S,
        PRIOR_V2_SPEND_USD,
        STAGE2_ABSOLUTE_CEILING_USD,
        STAGE2_PARENT_WAVE,
        STAGE2_PLANNING_CEILING_USD,
        STAGE2_WAVE_ABSOLUTE_CAPS_USD,
        STAGE2_WAVE_INITIAL_CAPS_USD,
        Stage2JobSpec,
        usd_per_sec_for_spec,
    )


def _is_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _is_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _as_float(val: object, default: float = 0.0) -> float:
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else default


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


@contextmanager
def _global_ledger_lock(stage2_dir: Path) -> Generator[None]:
    stage2_dir.mkdir(parents=True, exist_ok=True)
    lock_p = stage2_dir / ".spend_ledger.lock"
    with lock_p.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# === Persistent cross-wave ledger operations ===


def read_stage2_ledger(stage2_dir: Path) -> dict[str, object]:
    """Read or initialize the persistent global Stage 2 spend ledger.

    Examples:
        >>> callable(read_stage2_ledger)
        True
    """
    ledger_p = stage2_dir / "spend_ledger.json"
    if not ledger_p.is_file():
        return {
            "prior_v2_spend_usd": PRIOR_V2_SPEND_USD,
            "actual_usd": 0.0,
            "unresolved_reserved_usd": 0.0,
            "wave_actual_usd": {"2a": 0.0, "2b": 0.0, "2c": 0.0, "2d": 0.0},
            "wave_unresolved_usd": {"2a": 0.0, "2b": 0.0, "2c": 0.0, "2d": 0.0},
            "runs": [],
        }
    raw: object = json.loads(ledger_p.read_text(encoding="utf-8"))
    if not _is_dict(raw):
        raise RuntimeError(f"Corrupted Stage 2 spend ledger: {ledger_p}")
    return raw


def _wave_cap_for_spec(spec: Stage2JobSpec, *, allow_absolute_cap: bool) -> float:
    parent = STAGE2_PARENT_WAVE[spec.wave]
    if allow_absolute_cap or spec.is_optional:
        return STAGE2_WAVE_ABSOLUTE_CAPS_USD[parent]
    return STAGE2_WAVE_INITIAL_CAPS_USD[parent]


def _check_single_attempt_guards(data: dict[str, object], job_id: str, unres: float) -> None:
    if unres > 1e-9:
        raise RuntimeError(
            f"Refusing Stage 2 dispatch for {job_id}: unresolved_reserved_usd={unres:.4f}"
        )
    runs = data.get("runs")
    if _is_list(runs):
        prior = [r for r in runs if _is_dict(r) and r.get("job_id") == job_id]
        if prior:
            raise RuntimeError(
                f"Refusing unauthorized retry for {job_id}: {len(prior)} prior attempt(s)"
            )


def reserve_stage2_budget(
    stage2_dir: Path,
    spec: Stage2JobSpec,
    *,
    allow_absolute_cap: bool = False,
) -> float:
    """Atomically reserve worst-case gross USD under per-wave and global ceilings.

    Examples:
        >>> callable(reserve_stage2_budget)
        True
    """
    rate = usd_per_sec_for_spec(spec)
    reserve_usd = float(spec.timeout_s + OVERHEAD_RESERVE_S) * rate
    parent = STAGE2_PARENT_WAVE[spec.wave]
    wave_cap = _wave_cap_for_spec(spec, allow_absolute_cap=allow_absolute_cap)
    global_ceiling = (
        STAGE2_ABSOLUTE_CEILING_USD if allow_absolute_cap else STAGE2_PLANNING_CEILING_USD
    )
    ledger_p = stage2_dir / "spend_ledger.json"
    with _global_ledger_lock(stage2_dir):
        data = read_stage2_ledger(stage2_dir)
        act = _as_float(data.get("actual_usd"))
        unres = _as_float(data.get("unresolved_reserved_usd"))
        _check_single_attempt_guards(data, spec.job_id, unres)
        w_act_map = data.get("wave_actual_usd")
        w_unres_map = data.get("wave_unresolved_usd")
        assert _is_dict(w_act_map) and _is_dict(w_unres_map)
        w_committed = _as_float(w_act_map.get(parent)) + _as_float(w_unres_map.get(parent))
        if w_committed + reserve_usd > wave_cap + 1e-9:
            raise RuntimeError(
                f"Stage 2 wave {parent} cap refusal for {spec.job_id}: "
                f"wave_committed=${w_committed:.4f} + reserve=${reserve_usd:.4f} > ${wave_cap:.2f}"
            )
        global_committed = PRIOR_V2_SPEND_USD + act + unres
        if global_committed + reserve_usd > global_ceiling + 1e-9:
            raise RuntimeError(
                f"Stage 2 global ceiling refusal for {spec.job_id}: "
                f"grand_committed=${global_committed:.4f} + reserve=${reserve_usd:.4f} "
                f"> ${global_ceiling:.2f}"
            )
        data["unresolved_reserved_usd"] = round(unres + reserve_usd, 6)
        w_unres_map[parent] = round(_as_float(w_unres_map.get(parent)) + reserve_usd, 6)
        data["last_reserved_job"] = spec.job_id
        data["updated_utc"] = datetime.now(UTC).isoformat()
        _write_atomic(ledger_p, data)
    return reserve_usd


def reconcile_stage2_budget(
    stage2_dir: Path,
    spec: Stage2JobSpec,
    *,
    reserved_usd: float,
    raw_worker_wall_s: float,
    succeeded: bool,
    failure_reason: str | None = None,
) -> float:
    """Release reservation and book conservative gross actual USD after receipt verification.

    Call with ``succeeded=True`` ONLY after the returned receipt passes strict verification
    and is persisted atomically to disk. Failed, timed-out, preempted, or invalid-receipt
    attempts book the full ``reserved_usd`` to protect the ceiling.

    Examples:
        >>> callable(reconcile_stage2_budget)
        True
    """
    rate = usd_per_sec_for_spec(spec)
    parent = STAGE2_PARENT_WAVE[spec.wave]
    ledger_s = float(raw_worker_wall_s) + float(OVERHEAD_RESERVE_S)
    booked_usd = ledger_s * rate if succeeded else reserved_usd
    ledger_p = stage2_dir / "spend_ledger.json"
    with _global_ledger_lock(stage2_dir):
        data = read_stage2_ledger(stage2_dir)
        act = _as_float(data.get("actual_usd"))
        unres = _as_float(data.get("unresolved_reserved_usd"))
        w_act_map = data.get("wave_actual_usd")
        w_unres_map = data.get("wave_unresolved_usd")
        runs = data.get("runs")
        assert _is_dict(w_act_map) and _is_dict(w_unres_map) and _is_list(runs)
        new_act = act + booked_usd
        data["actual_usd"] = round(new_act, 6)
        data["unresolved_reserved_usd"] = round(max(0.0, unres - reserved_usd), 6)
        w_act_map[parent] = round(_as_float(w_act_map.get(parent)) + booked_usd, 6)
        w_unres_map[parent] = round(max(0.0, _as_float(w_unres_map.get(parent)) - reserved_usd), 6)
        runs.append(
            {
                "job_id": spec.job_id,
                "wave": spec.wave,
                "parent_wave": parent,
                "succeeded": succeeded,
                "failure_reason": failure_reason,
                "host_ram_gib": spec.host_ram_gib,
                "usd_per_sec": rate,
                "raw_worker_wall_seconds": round(float(raw_worker_wall_s), 3),
                "overhead_adjusted_ledger_seconds": round(
                    ledger_s if succeeded else float(spec.timeout_s + OVERHEAD_RESERVE_S), 3
                ),
                "reserved_usd": round(reserved_usd, 5),
                "booked_usd": round(booked_usd, 5),
                "finished_utc": datetime.now(UTC).isoformat(),
            }
        )
        data["runs"] = runs
        data["updated_utc"] = datetime.now(UTC).isoformat()
        _write_atomic(ledger_p, data)
    return new_act
