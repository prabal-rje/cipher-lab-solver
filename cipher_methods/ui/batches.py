"""Stream complete, ranked UI checkpoints without changing the SDK's fit defaults."""

from __future__ import annotations

from collections.abc import Callable
from time import monotonic
from typing import TYPE_CHECKING

from attrs import evolve

from .protocol import Progress, pending

if TYPE_CHECKING:
    from cipher_methods.fast_gpu import CipherConfig, CipherSolution


def _combine(
    previous: CipherSolution | None, batch: CipherSolution, *, penalized: bool
) -> CipherSolution:
    """Join results with the same training split and rank them by the SDK fitting score."""
    if previous is None:
        return batch
    import torch

    from cipher_methods.fast_gpu.hills import cluster_hills, train_start_rank_key

    offset = len(previous.summaries)
    summaries = previous.summaries + tuple(
        evolve(item, index=item.index + offset) for item in batch.summaries
    )
    glyphs = batch.train_glyphs
    winners = (previous.best_start, offset + batch.best_start)
    best = min(
        winners,
        key=lambda i: train_start_rank_key(summaries[i], glyphs=glyphs, use_lower_bound=penalized),
    )
    winner = previous if best < offset else batch
    theta = torch.cat((previous.all_theta, batch.all_theta))
    hills, _ = cluster_hills(theta, summaries, glyphs, use_lower_bound=penalized)
    # Consensus polls the top starts across all batches using the winning training paths.
    return evolve(
        winner,
        summaries=summaries,
        best_start=best,
        all_theta=theta,
        hills=hills,
        training_order_resolved=not penalized,
        squarem_accepts=previous.squarem_accepts + batch.squarem_accepts,
        squarem_proposals=previous.squarem_proposals + batch.squarem_proposals,
    )


def stream_fit(
    config: CipherConfig,
    fit: Callable[[CipherConfig], CipherSolution],
    snapshot: Callable[[CipherSolution], Progress],
    report: Callable[[Progress], None],
) -> Progress:
    """Report actual EM updates and retain the best complete reading across batches.

    Args:
        config: The full UI budget.
        fit: Fit one independent group of random starts.
        snapshot: Build the aligned result with its training and held-out scores.
        report: Send a checkpoint to the UI worker.

    Examples:
        >>> callable(stream_fit)
        True
    """
    from cipher_methods.fast_gpu.wall2_cohort import InteractiveSchedule, interactive_schedule

    total = config.starts
    limit = config.max_updates
    assert limit is not None
    started = monotonic()
    last = -1.0
    done = 0
    progress = pending(total, limit)
    best = None

    def tick(offset: int, lanes: int, step: int) -> None:
        nonlocal last
        now = monotonic()
        if now - last < 0.45:
            return
        last = now
        active = done + offset
        report(
            {
                **progress,
                "activeStart": active + 1,
                "activeStep": step,
                "elapsedMs": (now - started) * 1000,
                "progress": (active + lanes * min(0.999, step / limit)) / total,
            }
        )

    schedule = InteractiveSchedule(total, tick)
    token = interactive_schedule.set(schedule)
    try:
        while done < total:
            # Return one key early. Continue at full wave size on the same split.
            count = 1 if not done else min(8, total - done)
            schedule.offset = done
            cfg = evolve(config, starts=count, wave_size=count)
            best = _combine(best, fit(cfg), penalized=config.regularization == "pr1")
            done += count
            progress = snapshot(best)
            progress["progress"] = done / total
            if done < total:
                report(progress)
        return progress
    finally:
        interactive_schedule.reset(token)
