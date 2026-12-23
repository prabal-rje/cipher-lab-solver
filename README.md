<a id="top"></a>

# Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers

This repository holds the code that fits, grades and reports every experiment of the paper. One command prices the full run, and one command builds every table and figure from the graded outputs.

[Install](#install) · [Repository map](#repository-map) · [Firewall](#firewall) · [Reproduce](#reproduce) · [Make targets](#make-targets) · [Documents](#documents) · [License and credit](#license-and-credit)

## Install

Use Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
make setup
make check
```

- `make setup` installs the locked environment into `.venv`.

- `make check` runs the lint, format and strict type checks, and then the test suite.

- Neither target spends money or needs the data.

[Back to top](#top)

## Repository map

- `cipher_methods/`: the solver. It holds the three EM arms, the character language model and the Viterbi decode.

- `benchmarks/paper_suite/`: the fitting side. It holds the plan, the price, the data loaders, the requests, the workers and the launchers.

- `replication/`: the evaluator. It holds the gold, the grading, the statistics, the tables, the figures and the checks.

- `tests/`: the convention, unit, differential, simulation and smoke tests.

- `scripts/`: the anonymity scan and the anonymous export.

[Back to top](#top)

## Firewall

The fitting side never sees the gold. The tests in `tests/conventions/` enforce five rules.

1. `benchmarks/paper_suite/` imports only the standard library, the pinned packages, `cipher_methods` and itself. A test also checks the modules that a full import loads.

2. No string in `benchmarks/paper_suite/` names a gold file, such as a key, a reading or an alignment.

3. `cipher_methods/` imports nothing from `benchmarks`, `replication`, `scripts` or `tests`.

4. The Modal images carry only fitting-side code. They carry no `replication`, `tests`, `scripts` or data folder.

5. `replication/` can import the fitting side. It imports no test and no script.

The grader also checks each output against its plan and its request. It checks that each CPU decode reproduces its EM job.

[Back to top](#top)

## Reproduce

[REPRODUCE.md](REPRODUCE.md) gives the commands. There are three levels.

- Level 1: `make smoke-local` takes a synthetic cipher through every step on the local CPU, in less than 60 s. The cost is $0.

- Level 2: one benchmark on Modal, for example the Bagno main cells. The cost is about $11.

- Level 3: the full paper on Modal, with 956 jobs. It takes about 7.0 h at 10 GPUs. The cost is about $345 (P90 $432).

Levels 2 and 3 need the data. [DATA_SOURCES.md](DATA_SOURCES.md) tells you where to get it.

A [separate command](REPRODUCE.md#plain-em-with-the-zodiac-letters) runs Plain EM on Zodiac-408 with the letters of the killer.

[Extra runs](REPRODUCE.md#the-tools-with-their-own-language-data) give CTTS and CrypTool 2 their own language data. They cost about $28.

[More extra runs](REPRODUCE.md#artificial-ciphers) test every solver on artificial ciphers. They cost about $94.

[Back to top](#top)

## Make targets

These targets spend no money:

- `setup` installs the locked environment.

- `check` runs the lint, the format check, the strict types and the tests.

- `smoke-local` runs the offline smoke run (level 1).

- `plan` prices the full run and writes `RUN_DIR/plan.json`.

- `artifacts` grades `RUN_DIR`, then builds the tables, the figures and the checks.

- `anon-export` writes the anonymous artifact to `dist/anon.tar.gz`.

These targets spend money. Each one needs `APPROVE=1`:

- `smoke-modal` runs the Modal smoke run: 63 jobs, with a cap of $15.

- `paper` runs the full run on Modal (level 3).

[Back to top](#top)

## Documents

- [REPRODUCE.md](REPRODUCE.md): the three levels, the costs, the seeds and the exit codes.

- [DATA_SOURCES.md](DATA_SOURCES.md): each cipher and corpus, its terms and where the code looks for it.

- [NOTICE](NOTICE): the credits for the archives and the corpora.

[Back to top](#top)

## License and credit

The code uses the [Apache License 2.0](LICENSE). The data stays with its providers. This repository ships none of it.

The experiments use the DECODE database of historical ciphers and keys at [de-crypt.org](https://de-crypt.org/). Thank you to Prof. Beáta Megyesi and the DECODE, DECRYPT and DESCRYPT teams at Stockholm University and Uppsala University. Cite the DECODE record, the archive and the shelfmark of each source that you use.

<!-- anonymous-export: remove start -->

If this software helps you solve a cipher or publish a result, please credit **Prabal Gupta and Cipher Lab**. Cite the paper, and give the software version or the Git commit. [CITATION.cff](CITATION.cff) has the citation.

```bibtex
@misc{gupta2026unsupervisedjointsegmentationdecipherment,
  title         = {Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers},
  author        = {Prabal Gupta},
  year          = {2026},
  eprint        = {2612.38874},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.38874},
}
```

<!-- anonymous-export: remove end -->

[Back to top](#top)
