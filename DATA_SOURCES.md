<a id="top"></a>

# Data sources

This repository ships no third-party text, transcription, key or image. This page tells you where to get each source, which terms apply and where the code looks for it.

[Rules](#rules) · [Data root](#data-root) · [Ciphers](#ciphers) · [Gold keys and readings](#gold-keys-and-readings) · [Reference corpora](#reference-corpora) · [Language data of the tools](#language-data-of-the-tools) · [Texts of the artificial ciphers](#texts-of-the-artificial-ciphers) · [Check the data](#check-the-data)

## Rules

- Get each source from its provider. Accept the terms of the provider before you use the source.

- Do not redistribute a source. This applies to texts, transcriptions, keys, scans and files that you derive from them.

- Credit each DECODE cipher as "DECODE" with its record number. Also cite the holding archive and the shelfmark. [NOTICE](NOTICE) lists the collections.

- A "Terms" entry that says "see the provider" makes no claim. Read the terms at the source.

[Back to top](#top)

## Data root

Give the data root with `--data-root DIR` or the variable `CIPHERLAB_DATA`. The code accepts two layouts:

- Normalized layout: the cipher sources are in `DIR/ciphers/`, and the corpora are in `DIR/corpora/`.

- Flat layout: the cipher sources and the corpora are both in `DIR/`.

Two repositories hold more cipher material.

- **CypherSolver.** Give it with `--cyphersolver-repo` or `CIPHERLAB_CYPHERSOLVER`. A git checkout is read at commit `28b8b3110`. In the normalized layout, `ciphers/cyphersolver/` also works.

- **The public transcription repository** (`branicki-1757`). Give it with `--transcriptions-repo` or `CIPHERLAB_TRANSCRIPTIONS`. Without them, the code looks for `ciphers/transcriptions/`, then for a `branicki-1757` folder in the data root, its parent or the parent of its parent.

The paths in the lists below are relative to the cipher root, the corpus root or the named repository.

[Back to top](#top)

## Ciphers

The DECODE database is at [de-crypt.org](https://de-crypt.org/). Each record page is `https://de-crypt.org/decrypt-web/RecordsView/N`, where N is the record number.

- **Ceva (Rome, 1632 to 1633)**

  - Source and records: DECODE R75; the Francia 346 leaves R5626, R5635 to R5637, R5640, R5642, R5643 and R5645 to R5651.

  - Terms: DECODE and the holding archive.

  - How to get it: clone the transcription repository.

  - Path: `francia-346-full/transcription/` and `francia-346-leaves/transcription/` in the transcription repository.

- **Nunzio (1736)**

  - Source and records: DECODE R26 and R179 to R188.

  - Terms: DECODE and the holding archive.

  - How to get it: export the transcription of each record from DECODE.

  - Path: `decode-groupb-20261209/nunzio_1736/docs/`.

- **Farnese (1542)**

  - Source and records: DECODE R92, the public transcription of 2016.

  - Terms: DECODE and the holding archive.

  - How to get it: export the public transcription of R92 from DECODE.

  - Path: `decode-groupb-20261209/extra_papal/farnese_1542/R92-public.txt`.

- **Acciaiuoli (1758 to 1760)**

  - Source and records: DECODE R25, R195 to R201.

  - Terms: DECODE and the holding archive.

  - How to get it: export the transcription of each record from DECODE.

  - Path: `decode-groupb-20261209/acciaiuoli_1757/docs/`.

- **Bagno (1652)**

  - Source and records: DECODE R5622, folios 6r to 7v.

  - Terms: DECODE and the holding archive.

  - How to get it: export the transcription of R5622 from DECODE.

  - Path: `cipher-bagno1652-solver-20261111/R5622.txt`.

- **L'Abbé (1577)**

  - Source and records: CypherSolver target `labbe1582`.

  - Terms: see the provider.

  - How to get it: clone [CypherSolver](https://github.com/dbourdeau/cyphersolver).

  - Path: `targets/labbe1582/cipher_inventory.md` in CypherSolver.

- **Kauderbach (1754 to 1756)**

  - Source and records: DECODE R1043, R1044 and R2078, through CypherSolver.

  - Terms: DECODE and the provider.

  - How to get it: clone CypherSolver.

  - Path: `targets/kauderbach1754/decode/` in CypherSolver.

- **Zodiac-408**

  - Source and records: the [Z408 file](https://gist.github.com/kylebgorman/5d1ca713b7e288f89db8ef174347b7be) of Kyle Gorman.

  - Terms: see the provider.

  - How to get it: download `z408.py`.

  - Path: `cipher-z408-gorman-20261102/z408.py`.

- **Borg**

  - Source and records: Stockholm University, [Borg cipher page](https://www.su.se/english/research/research-catalogue/research-projects/d/decipherment-of-historical-manuscripts/the-borg-cipher).

  - Terms: see the provider.

  - How to get it: download the transcription of folios 1r to 204v.

  - Path: `cipher-borg-su-20261102/transcription-0001r-0204v.txt`.

- **Copiale**

  - Source and records: Stockholm University, [Copiale cipher page](https://www.su.se/english/research/research-catalogue/research-projects/d/decipherment-of-historical-manuscripts/the-copiale-cipher).

  - Terms: see the provider.

  - How to get it: download the transcription.

  - Path: `cipher-copiale-su-20261102/copiale-transcription.txt`.

- **Cosimo I (1538 to 1539)**

  - Source and records: DECODE R4039, R4041 to R4050 and R4052 to R4054.

  - Terms: DECODE and the holding archive.

  - How to get it: clone the transcription repository.

  - Path: `cosimo-1537/transcription/` in the transcription repository.

Held-out records:

- Nunzio: R186, R187 and R188.

- Acciaiuoli: R196, R197, R198 and R199.

- Cosimo I: R4054. Cosimo I has no gold key, so no table grades it.

- Ceva: R5635.

The transcription repository is [public](https://github.com/prabal-rje/branicki-1757).

[Back to top](#top)

## Gold keys and readings

Only the grader in `replication/` reads these files. The fitting code in `benchmarks/paper_suite/` never reads them. A test checks this rule.

- Ceva: CypherSolver `targets/francia346/key-and-key-free-read/key.tsv`, `targets/francia346/r5635.md`, `targets/francia346/transcription/R5635_f205r_digits.txt` and `targets/ceva1632/cipher.py`.

- Nunzio: `decode-groupb-20261209/nunzio_1736/witness_key/`: the DECODE documents D3291 (key) and D3292 (readings of R187), and `key_extra.txt`. The clear copies of 1736 correct seven codes and nine whole words (CypherSolver `targets/nunzio1736/texts/`).

- Farnese: `decode-groupb-20261209/extra_papal/farnese_1542/public_exact_alignment.tsv`.

- Acciaiuoli: `decode-groupb-20261209/acciaiuoli_1757/docs/`: the DECODE documents D3232 (key) and D3235 (readings of R196). The clear decipherments of the Secretariat of State correct ten codes (CypherSolver `targets/acciaiuoli1757/texts/`).

- Bagno: CypherSolver `targets/bagno1652/transcription/all.txt` and `decode-groupb-20261209/bagno_1652/AUDIT.json`.

- L'Abbé: CypherSolver `targets/labbe1582/`: `cipher_inventory.md`, `reading_pr20.txt` and `validation.tsv`.

- Kauderbach: CypherSolver `targets/kauderbach1754/key.json` and `targets/kauderbach1754/cipher/`.

- Zodiac-408: the plaintext in `z408.py`.

- Borg: `cipher-borg-su-20261102/corrected-Latin-translation.txt`.

- Copiale: `cipher-copiale-su-20261102/copiale-deciphered.txt`.

Three gold files come from a local preparation, not directly from a provider: the Farnese alignment table, the Bagno `AUDIT.json` and the Nunzio `key_extra.txt`. The Bayart text file below also comes from a local preparation. This repository does not ship these files.

`replication/grading/contract.toml` gives the key size and the graded glyphs of each cipher, and the corrected values of both keys.

[Back to top](#top)

## Reference corpora

- **Italian**

  - Used for: Ceva, Nunzio, Farnese, Acciaiuoli, Bagno and Cosimo I.

  - Source: HistCorp Italian Gutenberg, [Zenodo record 10017218](https://zenodo.org/records/10017218).

  - Terms: see the provider.

  - How to get it: download `italian-gutenberg-txt.zip` and unpack it.

  - Path: `histcorp-italian-gutenberg-20261102/italian/gutenberg/txt/`.

- **Venetian**

  - Used for: the Venetian ablation on Ceva, Farnese and Bagno.

  - Source: Marino Sanudo, I diarii, [Internet Archive](https://archive.org/details/idiariidimarinos01sanu).

  - Terms: see the provider.

  - How to get it: download the full text (`_djvu.txt`) of volumes 1 to 58 (`idiariidimarinos01sanu` to `idiariidimarinos58sanu`).

  - Path: `corpus-sanudo-diarii-20261110/raw/`.

- **French**

  - Used for: L'Abbé and Kauderbach.

  - Source: HistCorp French Paris, [Zenodo record 10013189](https://zenodo.org/records/10013189).

  - Terms: see the provider.

  - How to get it: download `french-paris-txt.zip` and unpack it.

  - Path: `histcorp-french-paris-20261102/french/paris/txt/`.

- **French (Bayart, 1527)**

  - Used for: L'Abbé and Kauderbach.

  - Source: the `mcvf-plus-ppchf` repository (MCVF and PPCHF corpora).

  - Terms: CC BY-NC-SA 4.0.

  - How to get it: get the repository. Extract the words of the text `1527-bayart-penn-p` into one plain text file.

  - Path: `corpus-mcvf-ppchf-20261110/derived/text/mcvf.1527-bayart-penn-p.txt`.

- **English**

  - Used for: Zodiac-408.

  - Source: Leipzig Corpora Collection, English Wikipedia 2016, 1M sentences, [download page](https://wortschatz.uni-leipzig.de/en/download/English).

  - Terms: see the provider.

  - How to get it: download and unpack `eng_wikipedia_2016_1M.tar.gz`.

  - Path: `leipzig-english-wikipedia/eng_wikipedia_2016_1M/eng_wikipedia_2016_1M-sentences.txt`.

- **English (letters of the Zodiac killer)**

  - Used for: only the separate Plain EM command on Zodiac-408. [REPRODUCE.md](REPRODUCE.md#plain-em-with-the-zodiac-letters) explains it. No solver of the paper uses these letters.

  - Source: the letters that Wikisource lists for the [Zodiac Killer](https://en.wikisource.org/wiki/Author:Zodiac_Killer).

  - Terms: Wikisource lists the letters as public domain in the United States.

  - How to get it: save the text of each letter as one `.txt` file. Leave out the notes of the page. The command uses 16 letters:

    - 1969: 31 July (San Francisco Chronicle), 4 August, 27 September, 13 October, 8 November, 9 November and 20 December.

    - 1970: 20 April, 28 April, 26 June, 24 July, 26 July and 5 October.

    - 1971 and 1974: 13 March 1971, 22 March 1971 and 29 January 1974.

  - Do not use the page "July 31st 1969" without a newspaper name. It holds the solution of the cipher.

  - Path: `letters-zodiac-wikisource-20261222/`.

- **Latin**

  - Used for: Borg.

  - Source: CLTK [Latin Library](https://github.com/cltk/lat_text_latin_library).

  - Terms: see the provider.

  - How to get it: download the master ZIP. Do not unpack it. The code reads the Caesar texts.

  - Path: `corpus-latin-library-cltk-20261110/lat_text_latin_library-master.zip`.

- **German**

  - Used for: Copiale.

  - Source: HistCorp GerManC, [Zenodo record 10013189](https://zenodo.org/records/10013189).

  - Terms: see the provider.

  - How to get it: download `german-GerManC-txt.zip` and unpack it.

  - Path: `histcorp-german-germanc-20261102/german/germanc/txt/`.

The Italian corpus uses six works with fixed word quotas. `benchmarks/paper_suite/data/corpora.py` lists them.

[Back to top](#top)

## Language data of the tools

CTTS and CrypTool 2 ship their own language data. Only the [extra runs](REPRODUCE.md#the-tools-with-their-own-language-data) use these files. In the main runs, every solver gets the reference corpora above.

- **CTTS texts**

  - Used for: the extra runs of CTTS.

  - Source: the [CTTS](https://github.com/CrypToolProject/CTTS) repository at commit `d8b7d77b4e12e7a22d3980f8b5fb4e44c773287b`.

  - Terms: see the provider.

  - How to get it: copy `italian.txt`, `french.txt`, `english.txt`, `latin.txt` and `german.txt` from `src/main/resources/`.

  - Path: `corpus-ctts-texts-20261222/`.

- **CrypTool 2 tables**

  - Used for: the extra runs of CrypTool 2.

  - Source: the [CrypTool 2](https://github.com/CrypToolProject/CrypTool-2) repository at commit `4c8f2bb2794e2263a0fd11bf1425f4badd7fef45`.

  - Terms: see the provider.

  - How to get it: copy 15 files from `LanguageStatistics/`: the 3-gram, 4-gram and 5-gram tables of `it`, `fr`, `en`, `la` and `de`. The first one is `it-3gram-nocs.gz`.

  - Path: `corpus-cryptool2-tables-20261222/`.

[Back to top](#top)

## Texts of the artificial ciphers

Only the [artificial ciphers](REPRODUCE.md#artificial-ciphers) use these texts. No language model reads them.

- **Sanudo's diaries**

  - Used for: the first copy of each Italian cipher.

  - Source: volumes 2 to 58 of the Venetian corpus above. The Venetian ablation uses volume 1, so these ciphers skip it.

- **Reports of Venetian ambassadors**

  - Used for: the second copy of each Italian cipher.

  - Source: [Relazioni degli ambasciatori veneti al Senato, volume 1](https://it.wikisource.org/wiki/Relazioni_degli_ambasciatori_veneti_al_Senato_(Vol._I)), on the Italian Wikisource.

  - Terms: see the provider.

  - How to get it: save the text of these five reports as `.txt` files, without the notes of the page. The names give their order:

    - `1-ferrara.txt`: Emilio Maria Manolesso (1575).

    - `2-mantova.txt`: Vincenzo Tron (1564).

    - `3-mantova.txt`: Francesco Morosini (1608).

    - `4-mantova.txt`: Gioanni da Mulla (1615).

    - `5-mantova.txt`: Alvise Molin (1638).

  - Path: `reports-venetian-wikisource-20261223/`.

- **Voltaire's letters**

  - Used for: the copies of both French ciphers, and the cipher with increasing homophony.

  - Source: the letters 3281 to 3325 of 1757, on the French Wikisource ([first letter](https://fr.wikisource.org/wiki/Correspondance_de_Voltaire/1757/Lettre_3281)). The text is that of the Garnier edition, volume 39.

  - Terms: see the provider.

  - How to get it: save the text of each letter as `NUMBER.txt`, without the notes of the page.

  - Path: `letters-voltaire-1757-wikisource-20261223/`.

[Back to top](#top)

## Check the data

Run this command after you get the data. It counts the glyphs of each cipher and the words of each corpus. It spends no money.

```sh
.venv/bin/cipher-lab-paper data-check --data-root DIR --cyphersolver-repo CYPHERSOLVER --transcriptions-repo TRANSCRIPTIONS
```

A count that differs from the expected value shows as `MISMATCH`. Fix the source before you fit a key.

[Back to top](#top)
