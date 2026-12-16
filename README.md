> [!WARNING]
> ⚠️ **Frozen paper snapshot.** Use this branch only to reproduce the paper. For everyday use, the interactive web interface and full documentation, go to [`main`](https://github.com/prabal-rje/cipher-lab-solver) or [Cipher Lab](https://prabal.ca/cipher-lab).

<a id="top"></a>

# Unsupervised Decipherment of Unsegmented Substitution Ciphers

This snapshot contains the December 2026 solver, experiment drivers and saved measurements. The offline replay rebuilds the paper's numerical results without fitting another key.

[Install](#install) · [Replay](#replay) · [Test the solver](#test-the-solver) · [New runs](#new-runs) · [Credit & Citation](#credit--citation) · [Acknowledgments](#acknowledgments)

## Install

Use Python 3.12. Run these commands in a terminal with [uv](https://docs.astral.sh/uv/) and Git.

```sh
git clone --branch paper https://github.com/prabal-rje/cipher-lab-solver.git
cd cipher-lab-solver
uv venv --python 3.12
. .venv/bin/activate
uv pip install -e '.[replay]'
```

The replay runs offline after installation. It needs neither a GPU nor the original manuscripts.

[Back to top](#top)

## Replay

From the repository root, run the input audit and rebuild the tables.

```sh
python replication/scripts/export_unified_v2_paper.py --check-only
python replication/scripts/replay_saved.py --tables-only --out-dir reproduced
```

The first command checks all eight input groups. The second recalculates 97 claims from 524 inputs. It checks Tables 2, 3 and E1 through E4, the plotted values and two figure captions. Look for `PASS` on the last line.

| File under `reproduced/` | Contents |
| --- | --- |
| `tables_summary.md` | Readable summary of results |
| `tables/` | Six LaTeX tables and their component rows |
| `paper_numbers_unified_v2.json` | Numerical results, including plot data |
| `claim_to_receipt_crosswalk.json` | Input IDs, values and rounding rules for each claim |

To render four statistical figures and two diagrams, install LuaLaTeX with TikZ and the Poppler tools `pdffonts` and `pdftoppm`. Run the command below. Choose a new output directory for each run.

```sh
python replication/scripts/replay_saved.py --out-dir reproduced/with-figures
```

The replay checks each value and source ID against the saved export. It excludes two digest fields when comparing records because the published inputs omit the underlying texts. The 19 reused records have separate byte-level checks. See [the input guide](benchmarks/paper/REPRODUCE.md) for the eight groups and their origins.

[Back to top](#top)

## Test the solver

Install a C++17 compiler and keep the environment from [Install](#install) active. These checks run on a CPU.

```sh
uv pip install -e '.[fast-gpu,benchmarks,replay,test]'
python -m pytest -ra
cipher-lab qualify --device cpu --starts 2
python -m benchmarks.paper.v2_stage2_optiona audit-reuse
```

Qualification checks the FP64 implementation against an independent calculation, including Viterbi decoding. The reuse audit checks 19 SHA-256 digests and lists the experiment schedule. It starts no remote jobs.

Tests that require original corpora or full run records skip when those inputs are absent. The saved replay covers the reported measurements. It cannot independently grade a manuscript transcription.

[Back to top](#top)

## New runs

Use [the experiment catalogue](benchmarks/paper/_v2_stage2_catalog.py) for the paper's settings. The solver fits cipher elements and readings with ordinary expectation maximization. The default paper character language model uses order 6 and a budget of 512 contexts.

The fitting score selects a result across random starts. The held-out score measures performance on separate text. For the shuffled ciphertext comparison, each shuffle gets a fresh fit. The Segment then EM baseline estimates a segmentation first and treats it as supplied boundaries.

See the [data and experiment guide](benchmarks/paper/REPRODUCE.md) and [public archival transcriptions](https://github.com/prabal-rje/branicki-1757). The code uses the [Apache License 2.0](LICENSE).

[Back to top](#top)

## Credit & Citation

If Cipher Lab helps you solve a cipher or publish a result, please credit **Prabal Gupta and Cipher Lab**. Cite the paper and include the software version or Git commit. This applies to a published key, a transcription, a dataset or a research article.

[Get the citation file](CITATION.cff) or copy this BibTeX entry.

```bibtex
@techreport{gupta2026decipherment,
  author      = {Gupta, Prabal},
  title       = {Unsupervised Decipherment of Unsegmented Substitution Ciphers},
  institution = {Ram Ji Enterprises Inc.},
  year        = {2026},
  note        = {Cipher Lab Solver},
  url         = {https://github.com/prabal-rje/cipher-lab-solver}
}
```

[Back to top](#top)

## Acknowledgments

Thank you to Prof. Beáta Megyesi and the DECODE, DECRYPT and DESCRYPT teams at Stockholm University and Uppsala University. Their work connects historical ciphers with the records, keys and transcriptions needed to study them.

The holding archives preserve the manuscripts and make this research possible. Please cite the archive, shelfmark and [DECODE](https://de-crypt.org/) record for each source you use. See [NOTICE](NOTICE) for the collections and corpus credits.

[Back to top](#top)
