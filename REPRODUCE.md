<a id="top"></a>

# Reproduce the paper

This page gives three levels of reproduction. Each level needs more data, compute and money than the level before it.

[Overview](#overview) · [Before you start](#before-you-start) · [Level 1: offline smoke run](#level-1-offline-smoke-run) · [Level 2: one benchmark](#level-2-one-benchmark) · [Level 3: the full paper](#level-3-the-full-paper) · [Plain EM with the Zodiac letters](#plain-em-with-the-zodiac-letters) · [The tools with their own language data](#the-tools-with-their-own-language-data) · [Artificial ciphers](#artificial-ciphers) · [Seeds and repeat runs](#seeds-and-repeat-runs) · [Run folder](#run-folder) · [Exit codes](#exit-codes)

## Overview

- Level 1 needs no data, because the test makes a synthetic cipher. It runs on the local CPU in less than 60 s. The cost is $0.

- Level 2 needs one cipher and its corpus. It runs on Modal in about 0.4 h. For Bagno, the expected cost is $11.13 and the P90 cost is $13.74.

- Level 3 needs all sources. It runs on Modal with 10 H100 GPUs and 40 CPU containers, in about 7.0 h. The expected cost is $344.58 and the P90 cost is $432.42.

The costs and times are estimates of the planner. The `plan` command prints the current values. They change when the time table in `benchmarks/paper_suite/cost.py` changes.

[Back to top](#top)

## Before you start

- Install Python 3.12 and [uv](https://docs.astral.sh/uv/).

- Run `make setup`. It installs the locked environment into `.venv`.

- Levels 2 and 3 need the data. [DATA_SOURCES.md](DATA_SOURCES.md) tells you where to get it.

- Levels 2 and 3 need a Modal account. They spend money.

Four rules protect the budget:

1. The `run` command makes no Modal call unless you add `--execute`.

2. Each make target that spends money stops unless you add `APPROVE=1`.

3. The launcher refuses to start when the ledger spend plus the P90 cost of the jobs exceeds `--max-usd`.

4. The launcher cancels every call when the spend reaches 97% of `--max-usd`.

Give the data with `DATA_ROOT=...`, `CYPHERSOLVER=...` and `TRANSCRIPTIONS=...` on the make line, or set `CIPHERLAB_DATA`.

[Back to top](#top)

## Level 1: offline smoke run

```sh
make smoke-local
```

This runs `tests/smoke/test_offline_pipeline.py`. It needs no archival file and no network. The test does these steps:

1. It plans the Bagno main cells at seed 1601.

2. It makes a seeded synthetic cipher of 1,200 glyphs and a synthetic corpus.

3. It fits the three EM arms (Joint, Segment before Joint and Plain) on the local CPU, with 4 starts and 12 updates.

4. It runs a fake CTTS and a fake CrypTool 2 solver. These give a fixed score.

5. It decodes on the CPU, grades the outputs against the synthetic key, builds all tables and figures, and runs every check.

The test fails if a check fails or if the run takes 60 s or more.

`make check` runs the lint, format and strict type checks, and then the full test suite. It also spends nothing.

[Back to top](#top)

## Level 2: one benchmark

This example runs the main cells of Bagno: three EM arms, CTTS and CrypTool 2, at seeds 1601, 1602 and 1603. It has 126 jobs.

```sh
DATA="--data-root DIR --cyphersolver-repo CYPHERSOLVER"
.venv/bin/cipher-lab-paper plan --mode part --inventory 150-150-150 --archives bagno --blocks main --max-usd 15 --run-dir runs/bagno
.venv/bin/cipher-lab-paper prepare --run-dir runs/bagno --stage 2 $DATA
.venv/bin/cipher-lab-paper run --run-dir runs/bagno --stage 2 --dry-run
.venv/bin/cipher-lab-paper run --run-dir runs/bagno --stage 2 --execute
.venv/bin/python -m replication.grade --run-dir runs/bagno $DATA
.venv/bin/python -m replication.build_paper_artifacts --run-dir runs/bagno $DATA
```

- `prepare` reads the data and writes one request per job. It spends nothing.

- `--stage 2` includes the CPU decode jobs. A decode job waits for its EM job. This plan has no cell that waits for the stage 1 winners, so one call runs every job.

- The other archives show `n/a` in the tables, because the plan has no cells for them.

To choose another benchmark, change `--archives`. The archive names are `ceva`, `nunzio`, `farnese`, `acciaiuoli`, `bagno`, `labbe`, `kauderbach`, `zodiac`, `borg`, `copiale` and `cosimo`. You can also filter with `--blocks`, `--solvers` and `--seeds`. To keep only some jobs, add `--only GLOB` one or more times: a job stays when its ID matches a glob. A decode job needs its EM job in the same plan. Always read the price that `plan` prints before you add `--execute`.

[Back to top](#top)

## Level 3: the full paper

```sh
make plan
make paper APPROVE=1 DATA_ROOT=DIR CYPHERSOLVER=CYPHERSOLVER TRANSCRIPTIONS=TRANSCRIPTIONS
```

`make plan` prints the price and writes `runs/paper/plan.json`. It spends nothing. Today it prints these values for each block:

- `main`: 219 GPU jobs and 585 CPU jobs. The expected cost is $173.40.

- `cosimo`: 3 GPU jobs and 0 CPU jobs. The expected cost is $4.36.

- `abl`: 90 GPU jobs and 0 CPU jobs. The expected cost is $136.53.

- `noise`: 18 GPU jobs and 18 CPU jobs. The expected cost is $28.07.

- `kp1`: 9 GPU jobs and 0 CPU jobs. The expected cost is $1.13.

- `truekey`: 2 GPU jobs and 0 CPU jobs. The expected cost is $0.18.

- `decode`: 0 GPU jobs and 12 CPU jobs. The expected cost is $0.91.

- **Total**: 341 GPU jobs and 615 CPU jobs. The expected cost is $344.58.

- The plan has 956 jobs. The P90 cost is $432.42. The cap is `MAX_USD=475`.

- The time to finish is about 7.0 h at 10 GPU and 40 CPU containers.

`make paper` does these steps:

1. It plans the run again and prepares the requests of stage 1.

2. It computes the true-key diagnostic inputs.

3. It runs stage 1 on Modal and grades the outputs.

4. It writes the stage 2 requests. These cells use the cut and the order that won stage 1 (`graded/winners.json`).

5. It runs stage 2, grades again, and builds the tables, figures and checks.

A target that stops can start again. The launcher skips each job that has a valid output.

Table C6 has its own command. It reads the graded run and spends nothing. It writes `table-by-length.tex` into the `paper/` folder of the run.

```sh
DATA="--data-root DIR --cyphersolver-repo CYPHERSOLVER --transcriptions-repo TRANSCRIPTIONS"
.venv/bin/python -m replication.diagnostics.reading_length_table --run-dir runs/paper $DATA
```

### Modal smoke run

Run the Modal smoke run before the full run. It has 63 jobs. The expected cost is $9.28, the P90 cost is $11.65 and the cap is $15.

```sh
make smoke-modal APPROVE=1 DATA_ROOT=DIR CYPHERSOLVER=CYPHERSOLVER TRANSCRIPTIONS=TRANSCRIPTIONS
```

- The smoke run writes into the run folder of the full run. By default, `SMOKE_DIR` is `RUN_DIR`.

- The full run also has 45 of the 63 smoke jobs. It skips them.

- Give `SMOKE_DIR=...` to keep the smoke run apart.

[Back to top](#top)

## Plain EM with the Zodiac letters

Berg-Kirkpatrick and Klein (2013) report 90% on Zodiac-408 for Plain EM with one letter per sign. Their language model puts most of its weight on the other letters of the Zodiac killer. The paper gives every solver the same general text, so this setup has its own command.

```sh
.venv/bin/python -m replication.diagnostics.zodiac_plain_em --data-root DIR
```

- The command fits 1,000 random starts with the general text only, and then 1,000 with a weight of 0.9 on the letters.

- For each model, it prints two accuracies. The first is the average over every draw of 100 starts, as in their paper. The second belongs to the likeliest start of all.

- It runs on the local CPU in about 9 minutes. Add `--device cuda` or `--device mps` to use a GPU. The cost is $0.

- The general text is the English text of the paper. Berg-Kirkpatrick and Klein used the Google n-grams.

- The command stands alone. The levels above do not run it. Table C5 shows the results.

[Back to top](#top)

## The tools with their own language data

CTTS and CrypTool 2 ship their own language data. The main runs give every solver the same text, so that the differences come from the method. These extra runs repeat each main job of both tools with the data that the tool ships. Table C4 shows the results.

```sh
OWN=runs/own-language-data
DATA="--data-root DIR --cyphersolver-repo CYPHERSOLVER --transcriptions-repo TRANSCRIPTIONS"
.venv/bin/cipher-lab-paper plan --mode part --inventory 150-150-150 --blocks tooldata --max-usd 35 --run-dir $OWN
.venv/bin/cipher-lab-paper prepare --run-dir $OWN --stage 1 $DATA
.venv/bin/cipher-lab-paper run --run-dir $OWN --stage 1 --dry-run
.venv/bin/cipher-lab-paper run --run-dir $OWN --stage 1 --execute
.venv/bin/python -m replication.grade --run-dir $OWN $DATA
.venv/bin/python -m replication.diagnostics.tool_data_table --run-dir $OWN --main-dir runs/paper
```

- The plan has 585 CPU jobs. The expected cost is $28.16 and the P90 cost is $32.39. The time to finish is about 3.2 h at 40 CPU containers.

- CTTS gets its own text. The code changes its letters in the same way as those of our text. CrypTool 2 gets its own n-gram tables and its own letter frequencies.

- The cipher texts, the cuts, the orders and the search limits are those of the main runs.

- The last command needs the graded run of level 3 in `runs/paper`. It writes `table-own-data.tex` into the `paper/` folder of the extra run.

- The levels above do not start these runs. No other table or figure reads them.

[Back to top](#top)

## Artificial ciphers

These extra runs test every solver on ciphers made from period texts and random keys. Table C7 shows the results on two copies of each of the seven unsegmented ciphers. Figure C2 shows one cipher as homophony increases.

- Every solver gets the reference text, the cuts, the orders and the settings of the main runs.

- The generators read neither the reference text nor a language model.

- The texts are passages of Sanudo's diaries, of reports of Venetian ambassadors and of Voltaire's letters. [DATA_SOURCES.md](DATA_SOURCES.md#texts-of-the-artificial-ciphers) tells you where to get them.

- A `run` line without `--execute` prints only the price. With `--execute`, it starts Modal. The option `--only` picks ciphers, for example `--only kauderbach-1`.

- The levels above do not start these runs. No other table or figure reads them.

### Copies of the unsegmented ciphers

```sh
ART=runs/artificial
DATA="--data-root DIR --cyphersolver-repo CYPHERSOLVER --transcriptions-repo TRANSCRIPTIONS"
.venv/bin/python -m replication.diagnostics.artificial_ciphers make --run-dir $ART $DATA
.venv/bin/python -m replication.diagnostics.artificial_ciphers run --run-dir $ART --data-root DIR --max-usd 85
.venv/bin/python -m replication.diagnostics.artificial_ciphers run --run-dir $ART --data-root DIR --max-usd 85 --execute
.venv/bin/python -m replication.diagnostics.artificial_ciphers table --run-dir $ART
```

- `make` measures the seven ciphers and writes two copies of each to `ciphers.json`, with their keys. It prints the sizes of the originals and of their copies side by side. It stops if the file exists, because the ciphers must not change after the first run.

- A copy has the number system of its original, with the same homophones, longer readings, nulls, word breaks and whole-word codes. It uses them as often as the original. Random numbers choose the rest.

- A copy ends where its typical key entry occurs as often as in the original.

- 2% of the glyphs of a copy are errors. The originals have about as many.

- The 14 copies have 496 jobs, with one run per cell. The expected cost is $66.70 and the P90 cost is $82.43. Our runs cost $67.45.

- `table` grades the outputs and writes `table-artificial.tex` into the run folder.

### Increasing homophony

```sh
SWEEP=runs/homophones
.venv/bin/python -m replication.diagnostics.more_homophones make --run-dir $SWEEP --data-root DIR --cyphersolver-repo CYPHERSOLVER
.venv/bin/python -m replication.diagnostics.artificial_ciphers run --run-dir $SWEEP --data-root DIR --max-usd 35
.venv/bin/python -m replication.diagnostics.artificial_ciphers run --run-dir $SWEEP --data-root DIR --max-usd 35 --execute
.venv/bin/python -m replication.diagnostics.more_homophones figure --run-dir $SWEEP
```

- `make` enciphers a passage of Voltaire's letters as in the L'Abbé cipher, at first without homophones. In each of three steps, about two thirds of the two-digit cipher elements get a homophone, which takes half of their uses.

- The plaintext, the length, the size of each cipher element in the text and the places of the errors are the same at every step.

- Each step has three ciphers, one for each seed of the main runs. The seed chooses the homophones.

- The 12 ciphers have 492 jobs. The expected cost is $27.30 and the P90 cost is $33.74. Our runs cost $26.63.

- `figure` takes the median of the three runs and the best setting of each solver, as in Table 2. It prints the values and writes `figure-homophones.pdf` into the run folder.

[Back to top](#top)

## Seeds and repeat runs

- The plan has three seeds: 1601, 1602 and 1603. Each EM job draws its random starts from its seed. A repeat EM run uses the same starts.

- **CTTS and CrypTool 2 take no RNG seed.** Their three runs per cell are independent searches. A repeat run can give a different key and a different score.

- The noise jobs corrupt the text with a seeded stream. The 5% errors are a subset of the 10% errors.

[Back to top](#top)

## Run folder

A run folder holds these paths:

- `plan.json`: the parameters, the price and one record per job.

- `inputs/`: the ciphers, the corpora and the true-key parameters that the requests use.

- `requests/`: one request per job, written by `prepare`.

- `outputs/`: one output per job. `outputs/stale/` keeps the invalid outputs.

- `starts/`: the exported random starts of the jobs that export them.

- `ledger.jsonl`: the spend events of the launcher.

- `graded/`: `rows.jsonl`, `starts.jsonl`, `winners.json`, `one_letter.json` and `status.json`.

- `paper/`: the five tables, `facts.tex`, both figures, `figure-data.json` and `checks.json`.

`cipher-lab-paper status --run-dir R` prints the outputs, the ledger and the bill of a run folder.

[Back to top](#top)

## Exit codes

- `0`: success.

- `1`: a `replication` command found a missing source or a failed check.

- `2`: a `cipher-lab-paper` command found a missing source or request, a failed job or an output that is not valid.

- `3`: the launcher stopped at 97% of the cap.

- `4`: the price exceeds `--max-usd`, or the mode and the inventory do not agree.

[Back to top](#top)
