"""Closed vocabularies and frozen job records for the paper suite.

File map:

- Vocabularies: ``Mode``, ``Solver``, ``Cut``, ``Ablation``, ``Corpus``, ``Block``,
  ``Archive``, ``Resource``, ``ArrivalMode``.
- Archive facts: ``UNSEGMENTED``, ``SEGMENTED``, ``HOME_CORPUS``.
- Cut facts: ``CTTS_EXCLUSIONS``, ``SMALL_CUT``.
- Value records: ``Inventory``, ``Winners``, ``Filters``.
- Jobs: ``EmJob``, ``SaJob``, ``DecodeJob``, ``WarmupJob`` and the ``Job`` union.
- Plan: ``Plan``.
"""

from __future__ import annotations

from enum import StrEnum

from attrs import frozen

__all__ = [
    "CTTS_EXCLUSIONS",
    "GPU_RESOURCES",
    "HOME_CORPUS",
    "INVENTORY_A",
    "INVENTORY_B",
    "SEGMENTED",
    "SMALL_CUT",
    "UNSEGMENTED",
    "Ablation",
    "Archive",
    "ArrivalMode",
    "Block",
    "Corpus",
    "Cut",
    "DecodeJob",
    "EmJob",
    "Filters",
    "Inventory",
    "Job",
    "Mode",
    "Plan",
    "Resource",
    "SaJob",
    "Solver",
    "WarmupJob",
    "Winners",
    "is_gpu",
]


class Mode(StrEnum):
    """Run modes. ``part`` is ``full-b2w`` filtered by blocks, archives, solvers, seeds or IDs."""

    SMOKE = "smoke"
    PART = "part"
    FULL_B2W = "full-b2w"
    FULL_B2 = "full-b2"
    FULL_A2W = "full-a2w"


class Solver(StrEnum):
    """Three EM arms and two simulated-annealing baselines."""

    JOINT = "joint"
    SEG = "seg"
    PLAIN = "plain"
    CTTS = "ctts"
    CT2 = "ct2"


class Cut(StrEnum):
    """Element boundaries of a job.

    ``hidden`` lets Joint EM find the boundaries. ``given`` uses the boundaries of
    a segmented archive. ``unig``, ``w2`` and ``pairs`` are fixed cuts.
    ``unig_small`` and ``w2_small`` follow the rules of ``unig`` and ``w2`` with small
    sizes added to the list of vocabulary sizes. ``unig_ctts`` is the Unigram refit below
    the CTTS capacity; it appears only in prepared requests. ``win`` is a placeholder that
    ``graded/winners.json`` resolves.
    """

    HIDDEN = "hidden"
    GIVEN = "given"
    UNIG = "unig"
    W2 = "w2"
    PAIRS = "pairs"
    UNIG_SMALL = "unig_small"
    W2_SMALL = "w2_small"
    UNIG_CTTS = "unig_ctts"
    WIN = "win"


class Ablation(StrEnum):
    """Model switches of the Figure 4 rows that are not LM, corpus or noise changes."""

    FULL = "full"
    NO_CONSISTENCY = "no_consistency"
    NO_LENGTH_PENALTY = "no_length_penalty"
    NO_NULLS = "no_nulls"
    NO_WORD_BREAKS = "no_word_breaks"
    NO_NULLS_OR_WORD_BREAKS = "no_nulls_or_word_breaks"


class Corpus(StrEnum):
    """Reference corpora for the language models."""

    IT = "it"
    IT_VENETIAN = "it_venetian"
    FR = "fr"
    EN = "en"
    LA = "la"
    DE = "de"


class Block(StrEnum):
    """Groups of jobs in the plan.

    ``tooldata`` repeats the CTTS and CrypTool 2 jobs of ``main`` with the language data
    that each tool ships. Only part mode plans it, and only when a filter names it.
    """

    MAIN = "main"
    KP1 = "kp1"
    ABL = "abl"
    NOISE = "noise"
    TRUEKEY = "truekey"
    COSIMO = "cosimo"
    COSIMO_CTL = "cosimoctl"
    DECODE = "decode"
    PARITY = "parity"
    PROBE = "probe"
    WARMUP = "warmup"
    TOOLDATA = "tooldata"


class Archive(StrEnum):
    """The eleven ciphers of Table B2."""

    CEVA = "ceva"
    NUNZIO = "nunzio"
    FARNESE = "farnese"
    ACCIAIUOLI = "acciaiuoli"
    BAGNO = "bagno"
    LABBE = "labbe"
    KAUDERBACH = "kauderbach"
    ZODIAC = "zodiac"
    BORG = "borg"
    COPIALE = "copiale"
    COSIMO = "cosimo"


class Resource(StrEnum):
    """Modal functions. Each job runs on exactly one of them."""

    EM_STD = "em_std"
    EM_LONG = "em_long"
    CTTS = "ctts"
    CT2_STD = "ct2_std"
    CT2_LONG = "ct2_long"
    DECODE = "decode"


class ArrivalMode(StrEnum):
    """Arrival bookkeeping of the cohort EM (``auto`` lets the library choose)."""

    AUTO = "auto"
    RING = "ring"
    SAVED = "saved"


UNSEGMENTED: tuple[Archive, ...] = (
    Archive.CEVA,
    Archive.NUNZIO,
    Archive.FARNESE,
    Archive.ACCIAIUOLI,
    Archive.BAGNO,
    Archive.LABBE,
    Archive.KAUDERBACH,
)
SEGMENTED: tuple[Archive, ...] = (Archive.ZODIAC, Archive.BORG, Archive.COPIALE)
HOME_CORPUS: dict[Archive, Corpus] = {
    Archive.CEVA: Corpus.IT,
    Archive.NUNZIO: Corpus.IT,
    Archive.FARNESE: Corpus.IT,
    Archive.ACCIAIUOLI: Corpus.IT,
    Archive.BAGNO: Corpus.IT,
    Archive.LABBE: Corpus.FR,
    Archive.KAUDERBACH: Corpus.FR,
    Archive.ZODIAC: Corpus.EN,
    Archive.BORG: Corpus.LA,
    Archive.COPIALE: Corpus.DE,
    Archive.COSIMO: Corpus.IT,
}
GPU_RESOURCES: frozenset[Resource] = frozenset({Resource.EM_STD, Resource.EM_LONG})
# A CTTS cell above the capacity leaves the matrix only through an entry here.
# Farnese disjoint pairs yield 169 symbol types, above CTTS's 128-symbol Italian capacity.
CTTS_EXCLUSIONS: frozenset[tuple[Archive, Cut]] = frozenset({(Archive.FARNESE, Cut.PAIRS)})
# The same rule with small sizes added to its list of vocabulary sizes.
SMALL_CUT: dict[Cut, Cut] = {Cut.UNIG: Cut.UNIG_SMALL, Cut.W2: Cut.W2_SMALL}


def is_gpu(resource: Resource) -> bool:
    """Return whether a Modal function runs on an H100.

    Example:
        >>> is_gpu(Resource.EM_LONG), is_gpu(Resource.CTTS)
        (True, False)
    """
    return resource in GPU_RESOURCES


@frozen
class Inventory:
    """How many width-2, width-3 and width-4 reading units the inventory keeps."""

    top2: int
    top3: int
    top4: int

    @classmethod
    def parse(cls, text: str) -> Inventory:
        """Parse ``"150-150-150"``.

        Example:
            >>> Inventory.parse("120-120-2")
            Inventory(top2=120, top3=120, top4=2)
        """
        parts = text.split("-")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            raise ValueError(f"inventory must look like 150-150-150, got {text!r}")
        return cls(int(parts[0]), int(parts[1]), int(parts[2]))

    def label(self) -> str:
        """Return the ``top2-top3-top4`` label.

        Example:
            >>> INVENTORY_B.label()
            '150-150-150'
        """
        return f"{self.top2}-{self.top3}-{self.top4}"


INVENTORY_B = Inventory(150, 150, 150)
INVENTORY_A = Inventory(120, 120, 2)


@frozen
class Winners:
    """Winning Ceva cut and LM order of each solver, read before stage 2."""

    seg_cut: Cut
    ctts_cut: Cut
    ctts_order: int
    ct2_cut: Cut
    ct2_order: int


@frozen
class Filters:
    """Selection for ``part`` mode. An empty set keeps every value.

    ``only`` holds globs: a job stays when its ID matches one of them.
    """

    blocks: frozenset[Block] = frozenset()
    archives: frozenset[Archive] = frozenset()
    solvers: frozenset[Solver] = frozenset()
    seeds: frozenset[int] = frozenset()
    only: frozenset[str] = frozenset()

    def is_empty(self) -> bool:
        """Return whether no filter is set.

        Example:
            >>> Filters().is_empty(), Filters(seeds=frozenset({1601})).is_empty()
            (True, False)
        """
        return not (self.blocks or self.archives or self.solvers or self.seeds or self.only)


@frozen
class EmJob:
    """One EM fit on one H100."""

    job_id: str
    block: Block
    archive: Archive
    solver: Solver
    cut: Cut
    ablation: Ablation
    kp: int
    lm_order: int
    corpus: Corpus
    noise_pct: int
    seed: int
    starts: int
    updates: int
    inventory: Inventory
    arrival_mode: ArrivalMode
    export_starts: bool
    shuffle: bool
    resource: Resource
    est_fit_s: float
    stage: int


@frozen
class SaJob:
    """One simulated-annealing baseline run. ``ngram_order`` 0 means the winning order."""

    job_id: str
    block: Block
    archive: Archive
    solver: Solver
    cut: Cut
    ngram_order: int
    corpus: Corpus
    noise_pct: int
    seed: int
    resource: Resource
    est_run_s: float
    stage: int


@frozen
class DecodeJob:
    """CPU decode of every exported start of one EM job."""

    job_id: str
    source_job_id: str
    archive: Archive
    resource: Resource
    est_run_s: float
    stage: int


@frozen
class WarmupJob:
    """One trivial call that starts a container of a Modal function."""

    job_id: str
    resource: Resource
    est_run_s: float
    stage: int


type Job = EmJob | SaJob | DecodeJob | WarmupJob


@frozen
class Plan:
    """Every job of one run, in plan order."""

    mode: Mode
    inventory: Inventory
    seeds: tuple[int, ...]
    max_usd: float
    gpu_cap: int
    cpu_cap: int
    jobs: tuple[Job, ...]
