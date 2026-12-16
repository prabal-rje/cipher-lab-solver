---
name: cipher-lab-solver
description: Use Cipher Lab to decipher historical substitution ciphers, inspect candidate keys, change the web interface or reproduce the paper from saved measurements.
license: Apache-2.0
---

# Cipher Lab Solver

## Choose the branch

Use `main` for everyday work. It adds the web interface, its opt-in acceleration, this skill, documentation and package metadata.

Use `paper` or tag `paper-2026` for exact replication of *Unsupervised Decipherment of Unsegmented Substitution Ciphers*. This frozen December snapshot has ordinary EM, no SQUAREM and no web interface. Keep its solver, benchmark defaults and measurements unchanged.

## Fit a key

Use Python 3.12 and a C++17 compiler. From the repository root, run the following commands.

```sh
uv venv --python 3.12
. .venv/bin/activate
uv pip install -e '.[fast-gpu]'
cipher-lab solve --ciphertext examples/note.txt --reference examples/reference.txt \
  --lm-topology char_trie --mean-length-policy mdl --max-code-length 2 \
  --max-unit-length 1 --starts 4 --updates 32 --seed 17 --device cpu \
  --out reading.txt --out-json fit.json
```

Supply a UTF-8 transcription and independent reference prose in the expected plaintext language. Preserve leading zeroes. The two width limits count glyphs per cipher element and letters per reading, respectively.

- With `--boundaries hidden` (default), ignore whitespace and infer cipher elements jointly with readings. For supplied boundaries, use one token per element and `--boundaries codes --escape-mode off` with the character model.
- Pass known plaintext clues as `--pinned-codes '{"04":"e","23":"_"}'` or SDK `pinned_codes={"04":"e","23":"_"}`. Use `"_"` for a space and `""` for a null. Pinning a reading leaves hidden boundaries open.
- The CLI writes the full decoded input to `reading.txt`. The report in `fit.json` adds aligned `spans`, scores, diagnostics and `consensus_codes`.
- Import `CipherConfig` and `solve_cipher` from `cipher_methods.fast_gpu`. Set `lm_topology="char_trie"` and `mean_length_policy="mdl"`. Pass `eval_ciphertext=text` for a full reading and `decode_train=True` for `train_paths`. Without evaluation text, the SDK decodes the held-out portion.

## Interpret results

The CLI and SDK default to the unit model. The paper's character model uses order 6 and a budget of 512 contexts. CPU and CUDA share the FP64 kernels in `cipher_methods/fast_gpu/kernels.cu`.

Expectation maximization weighs competing segmentations and readings across random starts. **Segment then EM** fixes a segmentation first. Select by the highest eligible fitting score. Use Viterbi decoding to align the selected key with the ciphertext.

Reserve the final 15% by default. Lower held-out score in bits per position means better prediction. Shuffle the fitting and held-out portions separately. Refit shuffled ciphertext with the same budget. The CLI reports the median shuffle comparison. The paper compares with the best of 19 shuffles.

Start agreement counts recurring cipher elements with matching readings across leading starts. Check independent evidence such as a name or date absent from the clues.

## Run the web interface on main

Build with Node.js 22.13 or later. Run `npm --prefix web ci` and `npm --prefix web run build`. The build writes `web/dist/` and copies it to `cipher_methods/ui/dist/`.

In the [web interface](docs/web.md), try **Shipboard note** and **Decipher**. The examples use a short English reference. **Paste your own** selects the full English text. Choose one of twelve languages or **Custom reference text...** to paste or load UTF-8 prose. Under **Cipher elements**, select hidden boundaries, spaces between cipher elements or spaces between words.

Open **Compute & GPU** for mode and fit settings.

- **In-Browser** is the static default. Run `npm --prefix web run preview`. FP64 Web Workers fit the full text without API calls. They default to 12 random starts and 100 updates per start. Limits are 24 starts, 100 updates and widths up to 4.
- **Local server** uses your CPU or CUDA GPU. Start `cipher-lab ui` or Docker and open `http://127.0.0.1:8765`. The server marks its own page for automatic selection. A separate HTTPS site needs `--allow-origin` and explicit selection.
- **Modal GPU** uses the visitor's account. Deploy `modal deploy -m cipher_methods.ui.modal_app` and enter the HTTPS endpoint and optional bearer token. Or run `cipher-lab ui --modal` and select the local profile. Keep account credentials out of the browser.

Local and Modal default to 100 random starts and 1,000 updates per start. Both report a held-out score when a split is possible. Each budget follows mode changes until you edit it. Use **Reset starts and updates** to restore both defaults.

The browser solver lives in `web/src/solver/`. The Python connectors share `cipher_methods/ui/protocol.py`. The web controls start at **2 x 2** (glyphs per cipher element and letters per reading).

**Spaces mark cipher elements** treats each label as one element, regardless of its length. For single glyphs that represent one letter each, use **Hidden boundaries** and **1 x 1**. For long homophonic messages, the built-in English search can use four-letter counts to propose keys. A custom reference uses only the supplied prose.

**Use faster browser preset** sets 256 contexts and caps the fit at 8 starts and 60 updates. The suggestion never blocks a run. **Stop & keep best** retains the highest ranked completed start or the provisional reading if none finished. Export the run JSON before editing.

- **SQUAREM** defaults on only in the web interface. The toggle sets `useSquarem`. The `solve_cipher` keyword `squarem` defaults to `False` on `main`. The CLI and paper benchmarks use ordinary EM.
- **Speed vs. Quality** sets `charContexts`. Fast uses 256, Balanced 512, High Quality 1024 (default) and Max Quality 2048. Short references can use fewer contexts.
- **Character n-gram order** sets `lmOrder` from 2 through 6, default 5. Order 5 uses up to four preceding characters.

Check **Scores** for KKT stationarity. Browser starts can stop independently. With SQUAREM on, Python stops a batch early when all starts pass certification. Use **Reading** for the alignment and **Key** for CSV or JSON.

## Replay on paper

In the activated Python environment, choose a fresh output directory.

```sh
uv pip install -e '.[fast-gpu,benchmarks,replay,test]'
python -m pytest -ra
python replication/scripts/export_unified_v2_paper.py --check-only
python replication/scripts/replay_saved.py --tables-only --out-dir reproduced
```

Expect `PASS` for 97 claims from 524 saved inputs. Replay runs offline after installation. New fits require the original corpora. Credit Prabal Gupta and Cipher Lab and cite `CITATION.cff` when the tool helps solve a cipher or publish results.
