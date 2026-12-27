<a id="top"></a>

# From ciphertext to a candidate key

Start with two texts. One records the cipher. The other shows how people wrote in the language you expect.

[Inputs](#inputs) · [Boundaries](#boundaries) · [Clues](#known-plaintext-clues) · [Fitting](#fitting) · [Evidence](#evidence) · [Project home](../README.md)

## Inputs

Preserve leading zeroes, repeated signs and the original order. Keep a copy of the transcription before you normalize it. For each uncertain mark, record what you changed and why.

Choose independent reference prose with similar spelling, date and subject matter. Use the [shipboard note](../examples/note.txt) and its [short reference](../examples/reference.txt) to check your installation. A longer reference gives the model more examples of rare sequences.

The web interface converts the reference to lowercase and treats punctuation as word separators. The CLI and SDK split reference words at whitespace and lowercase them. Normalize the reference first when comparing interfaces.

[Back to top](#top)

## Boundaries

Consider this example. One possible key gives two readings for `17594`.

| Cipher elements | Readings | Candidate |
| --- | --- | --- |
| `17` · `5` · `94` | `d` · `aw` · `n` | dawn |
| `17` · `59` · `4` | `d` · `m` · `t` | dmt |

Only `17` has the same boundaries and reading in both paths. The solver weighs both paths while fitting. Evidence for `5` elsewhere in a letter can change the preferred path here.

| Input | CLI settings for the character model | Interpretation |
| --- | --- | --- |
| `17594` | `--boundaries hidden` | Infer cipher element boundaries. Ignore whitespace. |
| `17 5 94` | `--boundaries codes --escape-mode off` | Treat each token as a complete cipher element. |

Supplied boundaries separate cipher elements. A plaintext word can span many elements. If an element is a multi-character transcription label, preserve the label as one token.

Set `--max-code-length` to the maximum number of glyphs in one element. Set `--max-unit-length` to the maximum letters in one reading. Both accept 1 through 20. The example needs both widths at least 2.

The inventory includes letters, frequent substrings and common whole words within the reading limit. Increasing the limit alone does not add every possible name from a nomenclator.

[Back to top](#top)

## Known plaintext clues

Pin only readings you can justify. In hidden text, a clue fixes how an element reads when selected. It leaves the choice of boundaries open.

| Meaning | Web, one clue per line | JSON for `--pinned-codes` or SDK `pinned_codes` |
| --- | --- | --- |
| A two-letter reading | `5 = aw` | `{"5":"aw"}` |
| A word break | `23 = _` | `{"23":"_"}` |
| A null | `803 = ∅` | `{"803":""}` |

In the SDK, pass a Python dictionary. In a shell, quote the entire JSON object. For `803`, use an element width of at least 3 and enable nulls.

Try **Homophones** in the web interface. In this synthetic note, `9` and `04` can both read as `e`. Then try **With clues**. It hides the boundaries and supplies `17 = m`, `59 = t` and `23 = _`. Can the solver recover both codes for *e*? Select **Edit clues**, remove the space clue and compare the readings.

[Back to top](#top)

## Fitting

The [character language model](../cipher_methods/fast_gpu/char_trie.py) estimates the probability of the next character given its history. Order 6 uses at most five previous characters. A context budget of 512 retains at most 512 histories. A short reference can fill fewer slots.

The [solver](../cipher_methods/fast_gpu/sdk.py) uses expectation maximization (EM). The E-step weights possible segmentations and readings. The M-step updates the key using those weights. PR1 discourages inconsistent readings of repeated cipher elements.

The solver can also ignore a wrong glyph. The learned rate stays at or below 5%, because without a limit the model can "explain" a text by ignoring every glyph.

The paper's runs also use four options of the [EM code](../cipher_methods/fast_gpu/wall2_cohort.py) and the character model. The CLI, SDK and web interface leave them off.

| Option | Effect |
| --- | --- |
| `all_histories` | Keep every character history. The context budget has no effect. |
| `fixed_sweeps` | Run the same number of inner updates each time. |
| `price_constructed_only` | Charge the length cost only for elements of two or more glyphs. |
| `logspace_rescue="refuse"` | Stop with an error if a start underflows. The default continues in log space on the CPU. |

Each random start begins with a different key. The character solver ranks eligible starts by the fitting score. With PR1, it uses a lower bound that accounts for numerical uncertainty in the objective. Viterbi decoding then returns one path for the selected key. Each cipher element takes the reading that it has most often in the fitting text. The solver reads the whole text again with that key.

| Field | How to read it |
| --- | --- |
| `best_start` | Zero-based index. The web interface numbers starts from 1. |
| `best_start_diagnostics.status` | `stationary` passed the convergence checks. `capped` reached the update limit. `uncertified` did not pass the final check. |
| `decoded_text` | `_` marks a space, `#` a skipped glyph and `?` an element that has no reading in the key. A null emits no text. |
| `spans` | One list per passage, with a cipher element and reading for each step. A null retains its element and an empty reading. |

The local and Modal servers use the reserved policy for unseen tokens with supplied boundaries. Set `code_oov_policy="reserved"` in `CipherConfig` for the same policy.

[Back to top](#top)

## Evidence

**Keep the fitting score separate from the held-out score.** The solver usually sets aside 15% of the ciphertext. For several passages, it holds out the final passages. For one passage, it splits the sequence. Check `val_scorable` and `val_reused_train` before reporting a held-out result.

The [CLI example](../README.md#cli) reserves 18 of 116 digits. Its held-out log probability is approximately −6.163. Divide 6.163 by `18 × ln(2)` to get 0.494 bits per glyph. Lower values mean better prediction on the same held-out text. With supplied boundaries, count one position per element, regardless of label length.

**Compare repeated readings.** The SDK polls up to ten leading starts and requires at least two. By default, a cipher element needs three fitting occurrences. At least 80% of valid votes must agree. The agreeing votes need a mean posterior probability of at least 0.45. The server count includes word breaks and excludes nulls.

The browser fits all the input. It counts recurring elements with the same most frequent reading in at least 80% of its leading starts. It uses up to ten starts and excludes nulls. Use the SDK for the posterior check and held-out score.

**Refit controls.** Add `--shuffle-controls 5` to the [CLI command](../README.md#cli). The solver shuffles the fitting and held-out portions separately. It refits a key for each permutation with the same budget.

The CLI's `shuffle_control.gap_bits_per_glyph` compares the intact text with the **median** shuffle. It subtracts the intact score in bits per position from the shuffle score.

**Look for independent evidence.** Check names, dates or passages that played no role in the clues. Record alternative readings where starts disagree. Preserve the transcription, reference, settings, seed, software revision and results.

[Back to top](#top)
