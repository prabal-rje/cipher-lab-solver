"""Canonical pickle-safe job envelope for Stage 2 Option A GPU and preflight execution.

Lives in its own module so ``python -m benchmarks.paper.v2_stage2_optiona pack`` always
serializes ``V2Stage2OptionAJob`` under this canonical import path rather than ``__main__``,
guaranteeing fresh-interpreter and remote Modal deserialization parity.

File map:
- Envelope record: ``V2Stage2OptionAJob``.
"""

from __future__ import annotations

from attrs import define

from cipher_methods.fast_gpu.sdk import CipherConfig

from ._v2_stage2_catalog import Stage2JobSpec
from .controls import ControlDataset
from .historical import HistoricalDataset
from .noise import NoisyControlBundle

# === Canonical pickle-safe job envelope ===


@define(frozen=True, slots=True)
class V2Stage2OptionAJob:
    """Self-contained gzip-pickled execution envelope for one Stage 2 Option A job.

    Examples:
        >>> V2Stage2OptionAJob.__module__.endswith("_v2_stage2_records")
        True
    """

    spec: Stage2JobSpec
    control_dataset: ControlDataset | None
    noisy_bundle: NoisyControlBundle | None
    historical_dataset: HistoricalDataset | None
    reference_words: tuple[str, ...]
    reference_works: tuple[tuple[str, ...], ...] | None
    fixed_reading_inventory: tuple[str, ...] | None
    fixed_alphabet: tuple[str, ...] | None
    reference_hash: str
    work_boundaries_hash: str
    shared_code_weights: dict[str, int]
    secondary_shared_weights: dict[str, dict[str, int]]
    test_token_offsets: tuple[tuple[tuple[int, int], ...], ...] | None
    raw_test_passages: tuple[str, ...] | None
    config: CipherConfig
    policy_hash: str
    source_tree_sha256: str
    git_head: str
    segmenter_vocab_size: int | None = None
    segmenter_train_seconds: float | None = None
    shuffle_seed: int | None = None
