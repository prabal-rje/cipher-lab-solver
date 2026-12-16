<a id="top"></a>

# Cipher Lab

Cipher Lab is an open-source solver for historical substitution ciphers. It learns the key and finds the boundaries between cipher elements, even in an unbroken line of digits.

[![Try Cipher Lab](docs/assets/web.svg)](https://prabal.ca/cipher-lab) [![Browser, CPU & GPU](docs/assets/compute.svg)](#quickstart) [![Python 3.12 or later](docs/assets/python.svg)](#python-sdk) [![Apache 2.0 license](docs/assets/license.svg)](LICENSE)

> [!IMPORTANT]
> **Reproduce the paper** with the frozen [`paper` branch](https://github.com/prabal-rje/cipher-lab-solver/tree/paper) or [`paper-2026` tag](https://github.com/prabal-rje/cipher-lab-solver/tree/paper-2026).

![An Old Assyrian lawsuit on clay, Maya glyphs in the Dresden Codex and Bronzino's portrait of Cosimo I de' Medici in armour.](docs/assets/artifacts-and-ciphers.webp)

*Where else does this sign appear?* [Alice Kober, Michael Ventris and Yuri Knorozov](#pioneers-of-statistical-decipherment) compared signs by hand. Today, [statistical decipherment](https://aclanthology.org/2024.cl-2.7/) helps us read historical substitution ciphers and test ideas about **undeciphered ancient languages**.

[Quickstart](#quickstart) · [Method](#how-it-works) · [Web](#web-interface) · [CLI](#cli) · [Python](#python-sdk) · [Evidence](#how-to-check-a-reading) · [Pioneers](#pioneers-of-statistical-decipherment) · [Guide](#project-guide) · [Cite](#credit--citation) · [Thanks](#acknowledgments) · [Image credits](#open-access--image-credits)

## Quickstart

**Can you spot the double letter in `17040459`?** Those are the first eight digits of a [shipboard note](examples/note.txt).

1. Open [Cipher Lab in your browser](https://prabal.ca/cipher-lab). Choose **Shipboard note**, then **Decipher**.
2. In **Reading**, select the second letter. Follow the highlights through the rest of the note.
3. Open **Key** to see how often that cipher element occurs.

<details>
<summary>Check the first word</summary>

`17 | 04 | 04 | 59` reads `m | e | e | t`. All 11 occurrences of `04` read as *e*.

Choose **Edit inputs**, then **Homophones** and **Decipher**. Which other cipher element reads as *e*?

</details>

<details>
<summary>Install the CLI and Python SDK</summary>

Use Python 3.12, a C++17 compiler and [uv](https://docs.astral.sh/uv/). The `fast-gpu` extra installs PyTorch for both CPU and CUDA.

```sh
git clone https://github.com/prabal-rje/cipher-lab-solver.git
cd cipher-lab-solver
uv venv --python 3.12
. .venv/bin/activate
uv pip install -e '.[fast-gpu]'
```

Run the [CLI](#cli) or [Python example](#python-sdk) from this directory.

</details>

Next, try an unsolved Canadian cipher on [Undeciphered.ca](https://undeciphered.ca/unsolved/), explore a [letter from 1757 between Branicki and Potocki](https://github.com/prabal-rje/branicki-1757), or pick a cipher on [CypherSolver](https://cyphersolver.com).

[Release notes](https://prabal.ca/cipher-lab-release) · [Back to top](#top)

## How it works

### Unsupervised decipherment of unsegmented ciphertext

Does the `9` in `17594` belong with the `5` or the `4`? Move one boundary and *dawn* becomes *dmt*.

![Under one example key, 17, 5, 94 gives d, aw, n. The split 17, 59, 4 gives d, m, t.](docs/assets/boundaries.svg)

A **glyph** is one written symbol. A **cipher element** can contain several glyphs. Cipher Lab weighs both splits as it learns the key. The **Segment then EM** baseline chooses the boundaries first and keeps them fixed.

### Homophonic cipher solver and nomenclators

In a homophonic cipher, several elements can stand for one letter. A nomenclator can also give a syllable, word or name its own element. A null adds no plaintext.

### Expectation maximization and character language models

1. Learn which characters tend to follow one another in the reference text.
2. Try several random starts. At each update, weigh the possible readings and use those weights to refine the key.
3. Select the eligible start with the highest fitting score.
4. Use Viterbi decoding to align the proposed plaintext with the cipher elements.

[Worked example and model settings](docs/method.md) · [Back to top](#top)

## Web interface

Choose **Paste your own**. Keep any leading zeroes. Select one of [twelve languages](web/src/data/references/) or choose **Custom reference text...** for your own prose. Try a letter from the same place and period.

For a transcription like `Z00 104 Z05`, choose **Spaces mark cipher elements**. Each label counts as one element. For an unbroken string, choose **Hidden boundaries**.

You can solve offline after the page loads. For a long search, try **Use faster browser preset** or keep your settings. Watch the reading take shape. **Stop & keep best** saves the best result so far in the workspace.

Open **Compute & GPU** to switch modes. For larger ciphers, try the [Python library](#python-sdk) or your own GPU.

| Mode | Random starts | Max updates per start |
| --- | ---: | ---: |
| In-Browser | 12 | 100 |
| [Local server](docs/web.md#local-server) | 100 | 1,000 |
| [Modal GPU](docs/web.md#modal-gpu) | 100 | 1,000 |

<details>
<summary>Languages, CPU and GPU options, fit settings and downloads</summary>

Choose English, Italian, French, Latin, Spanish, German, Portuguese, Dutch, Polish, Greek, Arabic or Turkish. For another language, paste independent prose or load a UTF-8 file.

Run `cipher-lab ui` or Docker and open [127.0.0.1:8765](http://127.0.0.1:8765) to use your CPU or CUDA GPU. For Modal, connect your HTTPS endpoint or local profile. Your Modal account pays for GPU time.

Local and Modal runs report a held-out score when the solver can split the input.

| Control | Web default | What it does |
| --- | --- | --- |
| Widths | 2 x 2 | Allow up to two glyphs per cipher element and two letters per reading. |
| Speed vs. Quality | High Quality | Fast keeps up to 256 contexts, Balanced 512, High Quality 1,024 and Max Quality 2,048. |
| Character n-gram order | 5 | Use up to four preceding characters. Choose an order from 2 to 6. |
| SQUAREM acceleration | On | Try longer updates. The CLI, Python SDK and paper benchmarks default to ordinary EM. |

The solver can stop early when it passes the stationarity checks. Changing modes keeps values you edit. **Reset starts and updates** restores the defaults for that mode.

**Reading** exports text or JSON with the alignment. **Key** exports CSV or JSON. **Scores** shows the fitting score, start agreement and actual context count.

</details>

<details>
<summary>Build and serve the static site</summary>

Use Node.js 22.13 or later. Run these commands from the repository root.

```sh
npm --prefix web ci
npm --prefix web run build
npm --prefix web run preview
```

Open [127.0.0.1:4173](http://127.0.0.1:4173). Choose **Shipboard note** and check the first word.

</details>

[Web deployment and API](docs/web.md) · [Back to top](#top)

## CLI

[Install the CLI](#quickstart) and run the note on your CPU. The [reference text](examples/reference.txt) uses the same words in different sentences.

```sh
cipher-lab solve \
  --ciphertext examples/note.txt --reference examples/reference.txt \
  --evaluate examples/note.txt --lm-topology char_trie \
  --mean-length-policy mdl --max-code-length 2 --max-unit-length 1 \
  --starts 4 --updates 32 --seed 17 --device cpu \
  --out reading.txt --out-json fit.json
```

In `reading.txt`, each underscore marks a space.

```text
meet_me_at_the_east_mast_at_ten_meet_me_at_the_mast_at_ten
```

The solver saves the last 15% of the note for scoring. This short run can recover the words before it certifies convergence. Check `best_start_diagnostics` in `fit.json`.

<details>
<summary>Boundaries, clues, validation and CUDA</summary>

| If you have | Use |
| --- | --- |
| A continuous stream of glyphs | `--boundaries hidden`, the default. The solver ignores spaces. |
| Supplied boundaries between cipher elements | `--boundaries codes --escape-mode off` with one element per token. |
| Known plaintext clues | `--pinned-codes '{"04":"e","23":"_"}'`. Preserve leading zeroes. |
| A separate held-out passage | `--validation held-out.txt`. The default split reserves the end of the input. |
| A CUDA installation | `--device cuda`. Check numerical agreement with `cipher-lab qualify --device cuda --starts 2`. |

The example selects a character language model. The CLI defaults to the unit model. Run `cipher-lab solve --help` for width limits, nulls and shuffled ciphertext controls.

</details>

[Back to top](#top)

## Python SDK

In Python, `decoded_code_map(fit)["04"]` gives `('e', 11, 1.0)`. All 11 instances of `04` read as *e* in this fit. [Start agreement](#how-to-check-a-reading) compares readings across fits.

<details>
<summary>Run the complete Python example</summary>

Use the [same checkout](#quickstart).

```python
from pathlib import Path

from cipher_methods.fast_gpu import CipherConfig, decoded_code_map, solve_cipher

text = Path("examples/note.txt").read_text(encoding="utf-8")
reference = Path("examples/reference.txt").read_text(encoding="utf-8")
config = CipherConfig(
    lm_topology="char_trie",
    mean_length_policy="mdl",
    max_code_length=2,
    max_unit_length=1,
    starts=4,
    max_updates=32,
    seed=17,
    device="cpu",
)
fit = solve_cipher(text, reference, eval_ciphertext=text, decode_train=True, config=config)
print(fit.decoded_text.replace("_", " "))
print(fit.val_bits_per_glyph)
print(decoded_code_map(fit)["04"])
```

The SDK decodes the held-out text by default. Set `eval_ciphertext=text` for a full reading. Inspect `fit.train_paths` and `fit.val_paths` for the two parts.

</details>

[Back to top](#top)

## How to check a reading

Suppose you expect a letter from Florence to mention Rome. Leave *Roma* out of your known plaintext clues. Can the key recover it?

![A world map locates Yucatán. A detail marks Paris, Florence in 1539, Rome, Pylos, Crete, Kanesh in Anatolia, Susa and the Indus Valley.](docs/assets/decipherment-map.svg)

The browser fits the full text. For an independent test, use the CLI or SDK to measure the **held-out score** on a separate passage. Fewer bits per glyph mean better predictions. Repeat the fit on shuffled ciphertext with the same budget. Check **start agreement** to see which readings recur across random starts.

| Paper example | Gain over the best shuffle | Elements with agreed readings |
| --- | ---: | ---: |
| Cosimo I | 0.94 bits per glyph | 46 |
| Lampeter small | 2.36 bits per glyph | 0 |

The solver beat every shuffle on Lampeter, yet its accuracy was only 11%. The study sources contain no surviving key for Cosimo's letters. Each of those 46 readings still needs an independent check.

[Table 3](replication/manuscript/results.tex) · [How to compare fits](docs/method.md#evidence) · [Back to top](#top)

## Pioneers of statistical decipherment

![Alice Kober and her Linear B triplets, Michael Ventris and his 1952 reading of Linear B as Greek, and Yuri Knorozov with his cat Asya.](docs/assets/decipherment-pioneers.webp)

**A place name.** On tablets from Crete, Alice Kober found groups of three words that began alike and ended differently. Michael Ventris used these triplets to test [Cretan place names](https://mnamon.sns.it/index.php?id=20&lang=en&page=Scrittura). Say *ko-no-so* aloud. Can you hear *Knossos*?

**A three-legged pot.** Carl Blegen tested the Linear B readings on a new tablet from Pylos. Beside a drawing of a tripod, he read *ti-ri-po-de*.

**A turkey and a dog.** Yuri Knorozov tested the same Maya sign in two [animal names](https://www.wayeb.org/wp-content/uploads/2019/04/wh2019english.pdf#page=13). Read it as *tzu*. It ends *ku-tzu* (turkey) and begins *tzu-lu* (dog).

Try the same test on an inscription. Keep one name out of the clues. Does the proposed key also read that name? A familiar pattern can suggest a reading. Independent evidence must confirm it.

[Back to top](#top)

## Project guide

| Task | Start here |
| --- | --- |
| Choose widths, add clues or interpret a score | [Method and worked example](docs/method.md) |
| Serve the application or call the JSON API | [Web deployment](docs/web.md) |
| Reproduce the paper | [Frozen snapshot](https://github.com/prabal-rje/cipher-lab-solver/tree/paper) · [Inputs and experiments](benchmarks/paper/REPRODUCE.md) |
| Inspect the implementation | [Python SDK](cipher_methods/fast_gpu/sdk.py) · [GPU kernels](cipher_methods/fast_gpu/kernels.cu) · [Web client](web/src) |
| Test or change the code | [Development checks](docs/development.md) · [Agent skill](SKILL.md) · [AI disclosure](AI_DISCLOSURE.md) |

Cipher Lab uses the [Apache License 2.0](LICENSE). [NOTICE](NOTICE) lists the archives, corpora and other sources.

[Back to top](#top)

## Credit & Citation

If Cipher Lab helps you solve a cipher or publish results, please credit **Prabal Gupta and Cipher Lab**. We ask this of researchers, historians and enthusiasts alike. Cite the paper and include the software version or Git commit. This applies to a published key, a transcription, a dataset or a research article.

[Get the citation file](CITATION.cff) or copy this BibTeX entry.

```bibtex
@techreport{gupta2026decipherment,
  author      = {Gupta, Prabal},
  title       = {Unsupervised Decipherment of Unsegmented Substitution Ciphers},
  institution = {Ram Ji Enterprises Inc.},
  year        = {2026},
  url         = {https://github.com/prabal-rje/cipher-lab-solver}
}
```

[Back to top](#top)

## Acknowledgments

Thank you to Prof. Beáta Megyesi and the DECODE, DECRYPT and DESCRYPT teams at Stockholm University and Uppsala University. Their work connects historical ciphers with the records, keys and transcriptions needed to study them.

The holding archives preserve the manuscripts and make this research possible. Please cite the archive, shelfmark and [DECODE](https://de-crypt.org/) record for each source you use. See [NOTICE](NOTICE) for the collections and corpus credits.

[Back to top](#top)

## Open Access & Image Credits

Every historical artwork and illustration here is in the public domain, available under CC0 or original to Cipher Lab. We distribute no restricted DECODE archival scans.

- **Kanesh.** [Old Assyrian cuneiform tablet](https://www.metmuseum.org/art/collection/search/325846), probably from Kanesh, Anatolia. Metropolitan Museum of Art, 66.245.5a. [Open Access, CC0](https://www.metmuseum.org/hubs/open-access). Two merchants each claimed the same archive. We can read their testimony. We still don't know who won.
- **Maya manuscript.** [Dresden Codex](https://www.slub-dresden.de/en/explore/manuscripts/the-dresden-maya-codex), SLUB Dresden. [Public domain detail](https://commons.wikimedia.org/wiki/File:Dresden_codex,_page_2.jpg).
- **Florence.** Agnolo Bronzino, [*Portrait of Cosimo I de' Medici in Armour*](https://commons.wikimedia.org/wiki/File:Agnolo_Bronzino_-_Cosimo_I_de%27_Medici_in_armour_-_Google_Art_Project.jpg), c. 1545. Art Gallery of New South Wales. Public domain.
- **Illustrations.** The ink portraits, diagram and map are original. The cat in Knorozov's arms is Asya. The coastlines and rivers come from [Natural Earth, public domain](https://www.naturalearthdata.com/about/terms-of-use/).

[Back to top](#top)
