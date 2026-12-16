# Inputs and experiment drivers

Use the [offline replay](../../replication/scripts/replay_saved.py) to rebuild reported values. You need the original text only to fit new keys or grade predictions again.

[Saved measurements](#saved-measurements) · [Data root](#data-root) · [Reference text](#reference-text) · [Archival records](#archival-records) · [New experiments](#new-experiments)

## Saved measurements

The [input directory](../../replication/inputs) groups measurements by experiment. Each claim in the [crosswalk](../../replication/output/unified-v2-export/claim_to_receipt_crosswalk.json) identifies its source results.

| Group | Inputs | What the replay reads |
| --- | ---: | --- |
| Primary experiments | 267 | Main comparisons and controls |
| Additional experiments | 15 | Extended runs |
| Reused measurements | 19 | Nine pilot results and ten archival results |
| Prose baseline | 17 | Simulated annealing on the prose reference |
| Earlier baseline | 190 | Fixed comparison runs |
| Long cipher elements | 6 | Results for the longer width limits |
| Complete searches | 9 | Results for individual random starts |
| Control summary | 1 | Graded counts and paired comparisons |
| **Total** | **524** | **97 claims** |

The December source revision `5a4a039` produced the 282 primary and additional jobs. Revisions `a13399e` and `ae5312d` produced the 19 reused results. The six long-element records do not identify a unique source revision. These identifiers describe the original experiments.

The published inputs retain measurements and omit source texts. The export uses `features` for the five flags that describe a cipher. The comparison records omit an unused optimizer flag on external tools. Neither change affects the scores.

[Back to top](#inputs-and-experiment-drivers)

## Data root

Set the data root outside the repository. Run these commands from the repository root with the solver environment active.

```sh
export CIPHER_LAB_DATA_DIR="$HOME/cipher-data"
python -m benchmarks.paper check-inputs --profile paper
```

The command prints expected paths and source URLs. It exits with a nonzero status if required inputs are missing. Fetch each source separately. [The resolver](data_paths.py) lists filenames and environment overrides.

This inventory covers the earlier `paper` profile. Use [the December catalogue](_v2_stage2_catalog.py) to identify the jobs behind the published comparisons.

[Back to top](#inputs-and-experiment-drivers)

## Reference text

Keep the original filenames. The author splits and Italian work selection depend on them.

| Source | Location under the data root |
| --- | --- |
| [HistCorp](https://zenodo.org/records/10013189) | `histcorp/english/lampeter/txt/`, `histcorp/german/GerManC/txt/` and `histcorp/french/paris/txt/` |
| [Italian Gutenberg](https://zenodo.org/records/10017218) | `histcorp/italian/gutenberg/txt/` |
| [Leipzig English](https://wortschatz.uni-leipzig.de/en/download/English) | `leipzig/eng_wikipedia_2016_1M-sentences.txt` |
| [Z408](https://gist.github.com/kylebgorman/5d1ca713b7e288f89db8ef174347b7be) | `zodiac/z408.py` |
| [CLTK Latin Library](https://github.com/cltk/lat_text_latin_library) | Master ZIP in `latin/` with the Caesar directory intact |
| [Sanudo, volume 1](https://archive.org/details/idiariidimarinos01sanu) | Text in `sanudo/` |

The Zodiac reference uses every 200th sentence of the Leipzig file. Stockholm University provides the [Borg](https://www.su.se/english/research/research-catalogue/research-projects/d/decipherment-of-historical-manuscripts/the-borg-cipher) and [Copiale](https://www.su.se/english/research/research-catalogue/research-projects/d/decipherment-of-historical-manuscripts/the-copiale-cipher) materials. See [historical.py](historical.py) and [extra_inputs.py](extra_inputs.py) for parsing and normalization.

[Back to top](#inputs-and-experiment-drivers)

## Archival records

Request access through [DECODE](https://de-crypt.org/) and the holding archives. Follow each collection's terms. Cite the record number, shelfmark and archive. See [NOTICE](../../NOTICE) for credits.

- For the Vatican collections, use R31, R75, R5635, R5612 to R5617 and R5621.
- For Nunzio, use R26 and R179 to R188. For Acciaiuoli, use R25 and R195 to R201. For Pallotto, use R215 to R228 except R219.
- For Milan, use R5488 and R5579 with R5347, and R5521 page 2. For Cosimo, use R4039, R4041 to R4050 and R4052 to R4054. For Stockholm, use R4350.

[The transcription loader](decode_groupb.py) defines how to preserve gaps, doubtful symbols and record order. Some experiments require a separate transcription and a key for grading.

Set `CIPHER_LAB_BRANICKI_DIR` to your checkout of the [public transcriptions](https://github.com/prabal-rje/branicki-1757). Check these counts before fitting a key.

| Source | Directories | Fitting / held-out / evaluation glyphs |
| --- | --- | ---: |
| Ceva, R75 and Francia 346 | `francia-346-full/transcription` and `francia-346-leaves/transcription` | 18,881 / 3,418 / 1,450 |
| Francia 32 | `francia-32/transcription` and `francia-32/records` | 11,066 / 1,724 / 957 |
| Cosimo I | `cosimo-1537/transcription` | 8,280 / 955 / 9,235 |

Francia 32 omits short runs and held-out passages with unseen symbols. The result has 62 distinct glyphs. Cosimo I has no reference plaintext. Its evaluation field contains the full ciphertext. Use only its held-out passages to compute the held-out score.

[Back to top](#inputs-and-experiment-drivers)

## New experiments

[controls.py](controls.py) builds synthetic inputs. [v2_stage2_optiona.py](v2_stage2_optiona.py) constructs and grades jobs. [v2_gamma_pilot.py](v2_gamma_pilot.py) and [v2_groupb_stage1.py](v2_groupb_stage1.py) define the earlier runs. [v2_suite.py](v2_suite.py) covers long cipher elements. The [comparison adapters](external_solvers/) run external tools.

| Comparison | Random starts | Updates per start |
| --- | ---: | ---: |
| Main synthetic comparison, per key | 64 | 120 |
| Main historical comparison | 128 | 250 |
| Verification | 48 | 120 |

To prepare one synthetic batch after obtaining the inputs, run the following command.

```sh
python -m benchmarks.paper.v2_stage2_optiona pack --wave 2b --out-dir runs/prepared
```

Other batches are `2a`, `2a-opt`, `2b-opt`, `2c` and `2d`. A pack contains the original texts. Keep it outside version control. Open only packs you created or verified. Use `run_one_stage2_optiona_job` for a single job. The CPU preflight runs a shorter schedule. Remote workers incur charges.

[Back to top](#inputs-and-experiment-drivers)
