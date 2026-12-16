"""Benchmark, artificial control, matched baseline, and exact grading harness.

File map:
- Exact metrics: ``metrics.py`` (exact occurrence, boundary F1, sentinel CER, frozen key map).
- Grade-A controls: ``controls.py`` (disjoint Lampeter 1-4<->1-4, GerManC homophonic, Naibbe Pliny).
- Baselines & diagnostics: ``baselines.py`` (Unigram/BPE segment-then-solve, known-cuts, known-key).
- Offline replay: ``replay.py`` (exact zero-refit restart curves and selection rules).
- Operating boundary & suite: ``operating_boundary.py``, ``suite.py`` (manifests & endpoint store).
- One-command replication: ``reproduce.py`` (``smoke``, ``mini``, ``candidate-c`` + tables).
"""

from __future__ import annotations

from .baselines import (
    BaselineRunResult,
    BaselineStartGrade,
    CipherSegmenter,
    KnownKeyDiagnostic,
    KnownKeyPoint,
    grade_baseline_start,
    run_joint_solver,
    run_known_boundaries_control,
    run_known_key_control,
    run_known_key_em_diagnostic,
    run_segment_then_solve,
    segment_passages,
    train_bpe_segmenter,
    train_sentencepiece_segmenter,
    train_unigram_segmenter,
)
from .controls import (
    ControlDataset,
    SplitManifest,
    WorkRecord,
    build_germanc_homophonic_control,
    build_planted_lampeter_control,
    load_naibbe_pliny_control,
)
from .data_paths import (
    InputStatus,
    check_local_inputs,
    format_input_check_report,
    missing_inputs_for_job,
    required_input_keys_for_job,
)
from .metrics import (
    BoundaryMetrics,
    CerMetrics,
    ConsensusCalibration,
    GradeReport,
    KeyMetrics,
    OccurrenceMetrics,
    OccurrenceSpan,
    freeze_training_code_map,
    grade_boundaries,
    grade_cer,
    grade_consensus_pins,
    grade_key_map,
    grade_occurrences,
    grade_solution_paths,
    spans_from_paths,
)
from .operating_boundary import (
    BoundaryCell,
    OperatingBoundarySpec,
    build_operating_boundary_cell,
    enumerate_operating_boundary_manifest,
)
from .replay import (
    ReplayBudgetPoint,
    ReplayCurve,
    SelectorKind,
    StartRecord,
    build_replay_curve,
    exact_budget_expectation,
    rank_starts,
)
from .suite import (
    RunJobSpec,
    SuiteManifest,
    build_full_paper_manifest,
    build_section6_ablation_manifest,
    load_cohort_endpoints,
    save_cohort_endpoints,
    write_manifest,
)

__all__ = [
    "BaselineRunResult",
    "BaselineStartGrade",
    "BoundaryCell",
    "BoundaryMetrics",
    "CerMetrics",
    "CipherSegmenter",
    "ConsensusCalibration",
    "ControlDataset",
    "GradeReport",
    "InputStatus",
    "KeyMetrics",
    "KnownKeyDiagnostic",
    "KnownKeyPoint",
    "OccurrenceMetrics",
    "OccurrenceSpan",
    "OperatingBoundarySpec",
    "ReplayBudgetPoint",
    "ReplayCurve",
    "RunJobSpec",
    "SelectorKind",
    "SplitManifest",
    "StartRecord",
    "SuiteManifest",
    "WorkRecord",
    "build_full_paper_manifest",
    "build_germanc_homophonic_control",
    "build_operating_boundary_cell",
    "build_planted_lampeter_control",
    "build_replay_curve",
    "build_section6_ablation_manifest",
    "check_local_inputs",
    "enumerate_operating_boundary_manifest",
    "exact_budget_expectation",
    "format_input_check_report",
    "freeze_training_code_map",
    "grade_baseline_start",
    "grade_boundaries",
    "grade_cer",
    "grade_consensus_pins",
    "grade_key_map",
    "grade_occurrences",
    "grade_solution_paths",
    "load_cohort_endpoints",
    "load_naibbe_pliny_control",
    "missing_inputs_for_job",
    "rank_starts",
    "required_input_keys_for_job",
    "run_joint_solver",
    "run_known_boundaries_control",
    "run_known_key_control",
    "run_known_key_em_diagnostic",
    "run_segment_then_solve",
    "save_cohort_endpoints",
    "segment_passages",
    "spans_from_paths",
    "train_bpe_segmenter",
    "train_sentencepiece_segmenter",
    "train_unigram_segmenter",
    "write_manifest",
]
