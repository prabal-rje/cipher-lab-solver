"""Build the run folder inputs and one request file per job, before any spend.

File map:

- Input keys and files: ``inputs/corpora/<corpus>.json`` and ``inputs/ciphers/<key>.json``.
  A ``tooldata`` job reads ``inputs/corpora/ctts.<corpus>.json`` or a table of CrypTool 2
  in ``inputs/ngrams/``.
- Cipher text of one job: ``source_text`` (the Cosimo I shuffle and noise), pieces, cuts.
- Request records: ``job_config`` (the worker echoes it), ``fitting_request`` (one job
  from in-memory sources), ``table_request``, ``decode_request``, ``true_key_path`` and
  ``write_requests``.
- ``data_check``: Table B2 counts and corpus sizes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import pairwise
from pathlib import Path

import numpy as np
from attrs import evolve, frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.archives import TABLE_B2_GLYPHS, CipherText, load_archive
from benchmarks.paper_suite.data.corpora import corpus_stats, load_corpus
from benchmarks.paper_suite.data.cuts import ctts_capacity, ctts_cut, fit_cutter
from benchmarks.paper_suite.data.noise import (
    DEV_SUBSTREAM,
    HELDOUT_SUBSTREAM,
    corrupt,
    symbols_of,
)
from benchmarks.paper_suite.data.paths import DataRoots, MissingSourceError
from benchmarks.paper_suite.data.text import Lines, Works, pieces
from benchmarks.paper_suite.data.tool_data import ct2_table, ctts_text
from benchmarks.paper_suite.spec import (
    Archive,
    Block,
    Corpus,
    Cut,
    DecodeJob,
    EmJob,
    Job,
    Plan,
    SaJob,
    Solver,
    WarmupJob,
)

__all__ = [
    "SHUFFLE_STREAM",
    "CipherInput",
    "cipher_key",
    "data_check",
    "decode_request",
    "fitting_request",
    "job_config",
    "shuffle_glyphs",
    "source_text",
    "table_request",
    "true_key_path",
    "wave_size",
    "write_requests",
]

SHUFFLE_STREAM = 3
_WIDE_WAVE_GLYPHS = 12_000


@frozen
class CipherInput:
    """Cut ciphertext of one job: fitting, validation and evaluation passages."""

    effective_cut: Cut
    fixed: bool
    fit: Lines
    val: Lines
    eval: Lines


def shuffle_glyphs(passages: Lines, seed: int) -> Lines:
    """Permute all glyphs with ``SeedSequence((seed, 3))``; keep the run lengths.

    Example:
        >>> shuffled = shuffle_glyphs(("0123", "45"), 1601)
        >>> sorted("".join(shuffled)) == sorted("012345"), [len(p) for p in shuffled]
        (True, [4, 2])
    """
    glyphs = np.array(list("".join(passages)))
    order = np.random.default_rng(np.random.SeedSequence((seed, SHUFFLE_STREAM))).permutation(
        len(glyphs)
    )
    flat = "".join(glyphs[order].tolist())
    starts = np.cumsum([0, *map(len, passages)])
    return tuple(flat[a:b] for a, b in pairwise(starts))


def wave_size(fit_glyphs: int) -> int:
    """Return the cohort wave size: 50 starts, or 25 above 12,000 glyphs.

    Example:
        >>> wave_size(10_483), wave_size(18_881)
        (50, 25)
    """
    return 50 if fit_glyphs <= _WIDE_WAVE_GLYPHS else 25


def cipher_key(archive: Archive, cut: Cut, noise_pct: int, seed: int, shuffle: bool) -> str:
    """Return the file stem of a cut ciphertext input.

    Example:
        >>> cipher_key(Archive.CEVA, Cut.W2, 5, 1601, False)
        'ceva.w2.n05.s1601'
        >>> cipher_key(Archive.BAGNO, Cut.HIDDEN, 0, 1601, False)
        'bagno.hidden.n00'
    """
    stem = f"{archive}.{cut}.n{noise_pct:02d}"
    if noise_pct or shuffle:
        stem += f".s{seed}"
    return stem + (".shuf" if shuffle else "")


def source_text(text: CipherText, noise_pct: int, seed: int, shuffle: bool) -> CipherText:
    """Return the archive text that one job sees: the Cosimo I shuffle, then noise.

    The shuffle permutes the fitting text only. Noise corrupts the fitting, held-out and
    dev text with separate streams over the clean fitting symbols.

    Example:
        >>> clean = CipherText(Archive.BAGNO, ("0123456789" * 9,), (), ("9876543210" * 9,))
        >>> source_text(clean, 0, 1601, False) == clean
        True
        >>> noisy = source_text(clean, 10, 1601, False)
        >>> noisy.fit != clean.fit and noisy.heldout != clean.heldout, noisy.dev
        (True, ())
    """
    fit = shuffle_glyphs(text.fit, seed) if shuffle else text.fit
    if not noise_pct:
        return evolve(text, fit=fit)
    alphabet = symbols_of(text.fit, segmented=text.segmented)

    def noisy(runs: Lines, substream: int | None) -> Lines:
        return corrupt(
            runs, alphabet, noise_pct, seed, segmented=text.segmented, substream=substream
        )

    return evolve(
        text,
        fit=noisy(fit, None),
        dev=noisy(text.dev, DEV_SUBSTREAM),
        heldout=noisy(text.heldout, HELDOUT_SUBSTREAM),
    )


def _cipher_input(text: CipherText, cut: Cut, ctts_cap: int, solver: Solver) -> CipherInput:
    held = text.heldout
    val_runs = text.dev or held
    if text.segmented:
        if solver == Solver.CTTS:
            ctts_cut(text.archive, Cut.GIVEN, text.fit, ctts_cap)
        return CipherInput(Cut.GIVEN, True, text.fit, val_runs, held)
    fit, val, held_pieces = pieces(text.fit), pieces(val_runs), pieces(held)
    if cut == Cut.HIDDEN:
        return CipherInput(Cut.HIDDEN, False, fit, val, held_pieces)
    cutter = (
        ctts_cut(text.archive, cut, fit, ctts_cap)
        if solver == Solver.CTTS
        else fit_cutter(cut, fit)
    )
    if cutter is None:
        raise ValueError(f"{text.archive} {cut} has no fixed cut")
    return CipherInput(
        cutter.cut, True, cutter.apply(fit), cutter.apply(val), cutter.apply(held_pieces)
    )


def job_config(job: EmJob | SaJob, effective_cut: Cut, fit_glyphs: int) -> dict[str, object]:
    """Return the request config of a fitting job; the worker echoes it unchanged."""
    common: dict[str, object] = {
        "job_id": job.job_id,
        "block": str(job.block),
        "archive": str(job.archive),
        "solver": str(job.solver),
        "cut": str(job.cut),
        "effective_cut": str(effective_cut),
        "corpus": str(job.corpus),
        "noise_pct": job.noise_pct,
        "seed": job.seed,
    }
    if isinstance(job, SaJob):
        return {**common, "ngram_order": job.ngram_order}
    return {
        **common,
        "ablation": str(job.ablation),
        "kp": job.kp,
        "lm_order": job.lm_order,
        "starts": job.starts,
        "updates": job.updates,
        "inventory": [job.inventory.top2, job.inventory.top3, job.inventory.top4],
        "arrival_mode": str(job.arrival_mode),
        "export_starts": job.export_starts,
        "shuffle": job.shuffle,
        "true_key": job.block == Block.TRUEKEY,
        "wave_size": wave_size(fit_glyphs),
    }


@frozen
class _Sources:
    roots: DataRoots
    texts: dict[Archive, CipherText]
    works: dict[Corpus, Works]
    ctts_works: dict[Corpus, Works]

    def text(self, archive: Archive) -> CipherText:
        if archive not in self.texts:
            self.texts[archive] = load_archive(archive, self.roots)
        return self.texts[archive]

    def corpus(self, corpus: Corpus) -> Works:
        if corpus not in self.works:
            self.works[corpus] = load_corpus(corpus, self.roots)
        return self.works[corpus]

    def ctts_corpus(self, corpus: Corpus) -> Works:
        if corpus not in self.ctts_works:
            self.ctts_works[corpus] = ctts_text(corpus, self.roots)
        return self.ctts_works[corpus]


def _write_corpus(run_dir: Path, name: str, works: Works) -> str:
    relative = f"inputs/corpora/{name}.json"
    if not (run_dir / relative).exists():
        store.write_json(run_dir / relative, {"corpus": name, "works": [list(w) for w in works]})
    return relative


def _write_table(run_dir: Path, table: Path) -> str:
    relative = f"inputs/ngrams/{table.name}"
    if not (run_dir / relative).exists():
        store.write_bytes_atomic(run_dir / relative, table.read_bytes())
    return relative


def true_key_path(job_id: str) -> str:
    """Return the run-folder path of a true-key job's fixed parameters.

    Example:
        >>> true_key_path("truekey.ceva.x")
        'inputs/truekey/truekey.ceva.x.npz'
    """
    return f"inputs/truekey/{job_id}.npz"


def _request_with(
    language: Mapping[str, str], job: EmJob | SaJob, text: CipherText, ctts_cap: int, run_dir: Path
) -> dict[str, object]:
    """Write the cipher input of one fitting job; add the inputs in ``language``."""
    shuffle = isinstance(job, EmJob) and job.shuffle
    seen = source_text(text, job.noise_pct, job.seed, shuffle)
    cipher = _cipher_input(seen, job.cut, ctts_cap, job.solver)
    key = cipher_key(job.archive, cipher.effective_cut, job.noise_pct, job.seed, shuffle)
    cipher_path = f"inputs/ciphers/{key}.json"
    if not (run_dir / cipher_path).exists():
        payload = {
            "archive": str(job.archive),
            "effective_cut": str(cipher.effective_cut),
            "fixed": cipher.fixed,
            "fit": list(cipher.fit),
            "val": list(cipher.val),
            "eval": list(cipher.eval),
        }
        store.write_json(run_dir / cipher_path, payload)
    inputs = {"cipher": cipher_path, **language}
    if isinstance(job, EmJob) and job.block == Block.TRUEKEY:
        inputs["true_key"] = true_key_path(job.job_id)
    config = job_config(job, cipher.effective_cut, seen.glyphs(seen.fit))
    kind = "em" if isinstance(job, EmJob) else "sa"
    return {"job_id": job.job_id, "kind": kind, "config": config, "inputs": inputs}


def fitting_request(
    job: EmJob | SaJob, text: CipherText, works: Works, run_dir: Path
) -> dict[str, object]:
    """Write the cipher and corpus inputs of one fitting job; return its request record.

    ``works`` is the reference corpus, or the text of CTTS for a ``tooldata`` job.
    """
    cap = ctts_capacity(works) if job.solver == Solver.CTTS else 0
    name = f"ctts.{job.corpus}" if job.block == Block.TOOLDATA else str(job.corpus)
    corpus = _write_corpus(run_dir, name, works)
    return _request_with({"corpus": corpus}, job, text, cap, run_dir)


def table_request(job: SaJob, text: CipherText, table: Path, run_dir: Path) -> dict[str, object]:
    """Write the inputs of a CrypTool 2 job that reads a table of the tool; return its record."""
    return _request_with({"ngrams": _write_table(run_dir, table)}, job, text, 0, run_dir)


def decode_request(job: DecodeJob) -> dict[str, object]:
    """Return the request record of a decode job (its inputs come from the source job).

    Example:
        >>> from benchmarks.paper_suite.spec import Resource
        >>> job = DecodeJob("decode.a", "a", Archive.BAGNO, Resource.DECODE, 60.0, 2)
        >>> decode_request(job)["config"]
        {'job_id': 'decode.a', 'source_job_id': 'a'}
    """
    config: dict[str, object] = {"job_id": job.job_id, "source_job_id": job.source_job_id}
    return {"job_id": job.job_id, "kind": "decode", "config": config, "inputs": {}}


def _request(job: Job, sources: _Sources, run_dir: Path) -> dict[str, object]:
    match job:
        case SaJob(block=Block.TOOLDATA, solver=Solver.CT2):
            table = ct2_table(job.corpus, job.ngram_order, sources.roots)
            return table_request(job, sources.text(job.archive), table, run_dir)
        case SaJob(block=Block.TOOLDATA):
            text, works = sources.text(job.archive), sources.ctts_corpus(job.corpus)
            return fitting_request(job, text, works, run_dir)
        case EmJob() | SaJob():
            text, works = sources.text(job.archive), sources.corpus(job.corpus)
            return fitting_request(job, text, works, run_dir)
        case DecodeJob():
            return decode_request(job)
        case WarmupJob():
            config = {"job_id": job.job_id, "resource": str(job.resource)}
            return {"job_id": job.job_id, "kind": "warmup", "config": config, "inputs": {}}


def write_requests(plan: Plan, roots: DataRoots, run_dir: Path, stage: int) -> int:
    """Write the inputs and requests of every job up to ``stage``; return the count.

    A job whose cut is still the ``win`` placeholder needs ``graded/winners.json``.
    """
    sources = _Sources(roots, {}, {}, {})
    count = 0
    for job in plan.jobs:
        if job.stage > stage:
            continue
        if isinstance(job, EmJob | SaJob) and job.cut == Cut.WIN:
            raise ValueError(f"{job.job_id} needs --winners before stage 2")
        store.write_json(store.request_path(run_dir, job.job_id), _request(job, sources, run_dir))
        count += 1
    return count


def _archive_line(archive: Archive, roots: DataRoots) -> tuple[str, bool]:
    expected = TABLE_B2_GLYPHS[archive]
    try:
        text = load_archive(archive, roots)
    except MissingSourceError as error:
        return f"{archive:<11}{expected:>8}  missing source: {error}", False
    got = text.table_b2_glyphs()
    fit, dev, held = (text.glyphs(part) for part in (text.fit, text.dev, text.heldout))
    parts = f"fit {fit}, dev {dev}, held-out {held}"
    status = "ok" if got == expected else f"MISMATCH (got {got})"
    return f"{archive:<11}{expected:>8}  {status}; {parts}", got == expected


def _corpus_line(corpus: Corpus, roots: DataRoots) -> tuple[str, bool]:
    try:
        works = load_corpus(corpus, roots)
    except MissingSourceError as error:
        return f"{corpus:<12} missing source: {error}", False
    stats = corpus_stats(works)
    sizes = (
        f"{stats.works} works, {stats.words} words, {stats.letters} letters, {stats.types} types"
    )
    return f"{corpus:<12} {sizes}; CTTS capacity {ctts_capacity(works)}", True


def data_check(
    roots: DataRoots, archives: Iterable[Archive] = Archive
) -> tuple[tuple[str, ...], bool]:
    """Return report lines (Table B2 counts, corpus sizes) and whether all checks passed."""
    lines = [f"{'archive':<11}{'Table B2':>8}  result"]
    passed = True
    for archive in archives:
        line, ok = _archive_line(archive, roots)
        lines.append(line)
        passed = passed and ok
    lines.append("reference corpora (100,000 words each)")
    for corpus in Corpus:
        line, ok = _corpus_line(corpus, roots)
        lines.append(line)
        passed = passed and ok
    return tuple(lines), passed
