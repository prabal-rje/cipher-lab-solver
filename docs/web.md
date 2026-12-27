<a id="top"></a>

# Run Cipher Lab in a browser

A static site runs the solver on the visitor's device. For larger fits, connect your own CPU, CUDA GPU or Modal account.

[Inputs](#inputs) · [Fit settings](#fit-settings) · [Build](#build) · [Deploy](#deploy) · [Local server](#local-server) · [Modal GPU](#modal-gpu) · [JSON API](#json-api) · [Limits](#limits) · [Project home](../README.md)

## Inputs

Start with **Shipboard note**. Choose **Decipher**. The first four cipher elements, `17 04 04 59`, read *meet*. Select the **Cipher Lab** title to return to your inputs.

**Homophones** uses two codes for *e*. **With clues** hides the boundaries and supplies `17 = m`, `59 = t` and `23 = _`. Select **Edit clues** to add, change or remove a line.

**Newspaper puzzle** is a word puzzle in which each symbol is one letter. Paste your own puzzle over it. The page ignores case and punctuation in it. Puzzles with fewer than about 60 letters can stay partly wrong.

The page also switches to these settings by itself when you paste plain letters in words of normal length. Select **Undo** to go back to the default settings.

The first three examples use the [short English reference](../examples/reference.txt). It contains the same vocabulary in different sentences. **Newspaper puzzle** uses the full English reference. **Paste your own** starts a blank transcription with the full English reference and the default settings.

1. Paste the ciphertext or select **Load file** beside **Ciphertext**. Keep leading zeroes.
2. Choose a **Language**. For your own prose, choose **Custom reference text...** and paste it. You can also load a UTF-8 `.txt` file beside **Language**.
3. Set **Cipher elements** to match the transcription.

| Mode | How the solver treats spaces |
| --- | --- |
| Hidden boundaries | Ignore whitespace. Infer the cipher elements and the key together. |
| Spaces mark cipher elements | Treat each label as one element, regardless of length. The solver sets the width automatically. |
| Spaces mark words | Infer cipher elements within each word. Keep the word breaks and fit one shared key. |

The [twelve references](../web/src/data/references/) contain original prose, including passages from the original Cipher Lab CC0 examples. Each file holds about 8 to 9 KB. The page includes them all so you can switch languages offline.

Choose English, Italian, French, Latin, Spanish, German, Portuguese, Dutch, Polish, Greek, Arabic or Turkish. Both solvers normalize reference text to Unicode NFC. The Turkish preset distinguishes dotted and dotless I. For a custom Turkish reference, use lowercase text. Use a custom reference for Persian.

For a historical document, try independent prose from its period and region. Differences in spelling affect which character sequences the model learns.

**Two ways to enter the same cipher.** If you have labels such as `Z00 104 Z05`, choose **Spaces mark cipher elements**. If each symbol occupies one Unicode code point, choose **Hidden boundaries** and set **Max glyphs per element** to 1. In either case, set **Max letters per reading** to 1 if each element represents one letter.

[Back to top](#top)

## Fit settings

Open **Compute & GPU** to change the defaults. The web solver starts at **2 x 2**. Each cipher element can contain up to two glyphs. Each reading can contain up to two letters.

| Mode | Random starts | Max updates per start |
| --- | ---: | ---: |
| In-Browser | 12 | 100 |
| Local server | 100 | 1,000 |
| Modal GPU | 100 | 1,000 |

Each value follows the mode until you edit it. **Reset starts and updates** restores both defaults. Large fits can take several minutes on a CPU.

- **Speed vs. Quality** limits the number of contexts. Fast keeps 256, Balanced 512, High Quality 1024 (default) and Max Quality 2048. A short reference can use fewer.
- **Character n-gram order** ranges from 2 to 6. Order 5 uses up to four preceding characters.
- **SQUAREM acceleration** starts on. It tests a longer step and keeps it if it improves the fitting score. Switch it off for ordinary EM.
- **Allow nulls** lets cipher elements contribute no letters. Open **Null fraction** to set a starting value and maximum, or specify a fixed fraction.
- **Known plaintext clues** take one mapping per line. For example, `04 = e` assigns *e* whenever the path includes `04`. Use `∅` for a null and `_` for a space.

If the solver must find the cipher elements itself, it can also ignore a wrong glyph and mark it with `#`. Word spaces need no cipher element of their own.

At the end of a start, every cipher element keeps its most frequent reading, and the solver reads the text again with this key. In **Key**, **Share** shows how often the element had that reading before this step.

The update count sets a ceiling. In the browser, a start must pass three consecutive checks after initialization. The checks cover the KKT gap, PR1 dual gap, EM residual and score change. With SQUAREM on, the Python server can stop a batch early when all starts in it pass certification.

### Watch a fit

For a large job, **Use faster browser preset** sets 256 contexts and caps the search at 8 starts and 60 updates. It keeps smaller budgets, your boundaries, widths and clues. You can always select **Decipher** with your current settings.

The progress bar counts completed starts and updates in progress. Several starts can run at once. A start that converges early counts as complete. The current step and the best reading can come from different starts.

Choose **Cancel** to return to the input before a reading appears. **Stop & keep best** ends the search and keeps the best completed start, its alignment, key and scores. If the browser has only a provisional reading, it keeps that reading and marks the unfinished start. The result shows how many starts finished.

In **Reading**, point to a letter or select a cipher element. Use the arrow keys to follow the alignment. Word matches and highlights help locate possible names, dates and unusual readings. Verify those clues independently.

Save the text, alignment JSON, key CSV or full run JSON before choosing **Edit inputs**. Changing an input clears the previous fit.

[Back to top](#top)

## Build

Use Node.js 22.13 or later. Run these commands from the repository root.

```sh
npm --prefix web ci
npm --prefix web test
npm --prefix web run build
npm --prefix web run preview
```

Open [127.0.0.1:4173](http://127.0.0.1:4173). Expand **Compute & GPU** to confirm **In-Browser**.

[Web Workers](../web/src/solver/worker.ts) fit the entire transcription in FP64. The page limits the worker count by processor and memory budget. **Scores** shows the fitting score for each random start and marks the selected one.

The browser and Python implementations use different initial keys and search procedures. Compare scores within one implementation and one input split. Use the [`paper` branch](https://github.com/prabal-rje/cipher-lab-solver/tree/paper) to reproduce the paper.

<details>
<summary>How the browser searches for an English key</summary>

The built-in English model can use [four-letter counts](../web/src/solver/english.ts) to propose keys for an unspaced message. This search needs fixed cipher elements, no clues, order 4 or higher and more than 26 distinct elements. It starts at 150 positions and needs at least two positions per distinct element on average. The same counts help with a word puzzle of at most 26 symbols, one letter each, when spaces mark its words.

Each start tries four keys before fitting the selected character model. It also tests whether two adjacent symbols represent a doubled letter. A second check compares possible nulls and longer readings in context. **Scores** identifies this search. The fitting score still selects the start. Choose **Custom reference text...** to work from your own reference alone.

The [table](../web/src/data/english-fours.json) stores rounded log counts. To rebuild it, download the plain UTF-8 files from Project Gutenberg in this order.

1. [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342) by Jane Austen
2. [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661) by Arthur Conan Doyle
3. [Moby Dick](https://www.gutenberg.org/ebooks/2701) by Herman Melville
4. [Adventures of Huckleberry Finn](https://www.gutenberg.org/ebooks/76) by Mark Twain
5. [Great Expectations](https://www.gutenberg.org/ebooks/1400) by Charles Dickens

Pass the five local paths to `node web/english-grams.mjs`. The script strips the headers and footers, joins lowercase letters a to z and counts overlapping groups of four. The browser needs only the resulting table.

</details>

[Back to top](#top)

## Deploy

Serve the contents of `web/dist/` over HTTP or HTTPS. Keep the folder structure intact. For a subdirectory, use a trailing slash on its URL. The worker ships inside the JavaScript bundle. If your host sets a content security policy, allow `worker-src 'self' blob:`.

On a static site, the app makes no API requests to find a server. You can disconnect after the page loads and still run the examples. For live editing, run `npm --prefix web run dev` and open [127.0.0.1:5173](http://127.0.0.1:5173).

For your own site, update the URLs in [index.html](../web/index.html) and [sitemap.xml](../web/public/sitemap.xml). Add the sitemap address from [robots.txt](../web/public/robots.txt) to the domain's root `/robots.txt`.

[Back to top](#top)

## Local server

Follow the [Python quickstart](../README.md#quickstart) and the [web build](#build). The build copies the static assets to `cipher_methods/ui/dist/`. Run `uv build --wheel` after the web build to package both.

```sh
cipher-lab ui
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). The local page selects **Local server** automatically. The server uses CUDA when available and the CPU otherwise. Each fit runs in a separate process.

To run a local fit with a coding agent, choose **Share with your AI agent**. The prompt links to the repository and [SKILL.md](../SKILL.md). You choose which texts to give the agent.

To use Docker instead, run these commands from the repository root.

```sh
docker build -t cipher-lab-solver .
docker run --rm -p 127.0.0.1:8765:8765 cipher-lab-solver
```

For an NVIDIA GPU, add `--gpus all` before the image name. Keep the host port on loopback.

To connect from a separate HTTPS site, allow its exact origin. Replace `https://example.org` with the site's origin, without a path or trailing slash.

```sh
cipher-lab ui --allow-origin https://example.org
```

On the site, select **Local server** and enter `http://127.0.0.1:8765`. Allow the browser to access your local network if it asks. You can also open the local page directly.

[Back to top](#top)

## Modal GPU

Use your own Modal account. Modal charges that account for the work. Both connection methods use the same [input settings](../cipher_methods/ui/protocol.py) and [CUDA solver](../cipher_methods/ui/modal_app.py).

Install the optional dependency in your Python environment. Run `modal setup` if you have no local profile.

```sh
uv pip install -e '.[fast-gpu,modal]'
modal setup
```

**Local profile.** Run `cipher-lab ui --modal`. Open the local page. Under **Compute & GPU**, choose **Modal GPU** and **My local Modal profile**. Only an explicit Modal run starts a remote job. Account credentials stay with the local process.

**HTTPS endpoint.** Create a Modal Secret named `cipher-lab-access` with a random bearer token under `CIPHER_LAB_ENDPOINT_TOKEN`. Then deploy from your checkout.

```sh
CIPHER_LAB_ENDPOINT_SECRET=cipher-lab-access modal deploy -m cipher_methods.ui.modal_app
```

Choose **Modal GPU** and **My HTTPS endpoint**. Paste the HTTPS URL from Modal and the matching endpoint token. The page keeps the token in memory until you switch modes or close the page.

If you omit `CIPHER_LAB_ENDPOINT_SECRET` at deployment, leave the bearer field empty. Anyone with the URL can then start jobs at your expense. Use an endpoint you control. Keep Modal account credentials out of the browser.

The default GPU is an L4. Set `CIPHER_LAB_GPU` before deployment or before you start the local server to choose another GPU. The image uses Modal's builder version 2025.06. Set `MODAL_IMAGE_BUILDER_VERSION` to choose another version. The endpoint accepts JSON POST requests with `action` set to `start`, `poll` or `cancel`. Use the signed `jobId` from `start` for later requests.

Deploy the current endpoint to receive live updates. Modal sends checkpoints through a separate queue partition for each job in your account. The endpoint clears the partition when it returns the result or cancels the job. Idle partitions expire after 90 seconds.

[Back to top](#top)

## JSON API

These routes belong to the local server. Each job ID belongs to one run.

| Request | Result |
| --- | --- |
| `GET api/health` | CPU and CUDA availability, the GPU name and the Modal option |
| `POST api/solve` | HTTP 202 and a `jobId` |
| `GET api/jobs/{jobId}` | Status and a `progress` object |
| `POST api/jobs/{jobId}/cancel` | Stop the job. Send an empty JSON object. |

With the service running, try this script in a second terminal at the repository root. It uses a short schedule for a quick CPU check.

```python
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8765/api/"
body = {
    "ciphertext": Path("examples/note.txt").read_text(encoding="utf-8"),
    "reference": Path("examples/reference.txt").read_text(encoding="utf-8"),
    "settings": {
        "charContexts": 1024, "lmOrder": 5, "useSquarem": True,
        "maxCodeWidth": 2, "maxPlainWidth": 1, "restarts": 4, "steps": 32,
    },
    "clues": {},
}
request = Request(
    base + "solve",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=30) as response:
    job = json.load(response)

status_url = base + "jobs/" + job["jobId"]
while job["status"] in {"queued", "running"}:
    time.sleep(0.5)
    with urlopen(status_url, timeout=30) as response:
        job = json.load(response)

if job["status"] != "done":
    raise RuntimeError(job.get("error", job["status"]))
result = job["progress"]
print(result["reading"]["decoded"])
print(result["diagnostics"]["activeContexts"])
```

`reading.spans` stores half-open Unicode code point offsets. The cipher offsets omit whitespace. `reading.key` uses only fitting occurrences. The **Run JSON** download adds the settings from the form.

`restart` counts completed starts. `activeStart` and `activeStep` describe the work in progress. The server sends the first key after one start. It then updates the best result in batches of up to eight starts. Save the last complete reading when a step message omits it.

`bitsPerGlyph` holds the predictive score. Check `diagnostics.heldOutUnit` for the denominator. A null score means the input supplied no usable independent comparison.

[Back to top](#top)

## Limits

In-Browser mode supports up to 24 random starts, 100 updates per start and widths from 1 through 4. A supplied label always occupies one position. The limits are 8,192 positions, 64 reference letters and 200,000 UTF-16 units per input.

The worker checks matrix sizes before fitting. It allows up to 4.2 million position and context pairs and 1.1 million emission entries. Reduce the context budget or use your own server if a fit exceeds these limits. Estimated runtime affects the preset suggestion only.

The [request parser](../cipher_methods/ui/protocol.py) accepts up to 24,000 ciphertext characters, 200,000 reference characters and 128 clues. The byte limit is 2 MiB. Limits on alphabet sizes and the model can reduce the accepted input length.

The [server](../cipher_methods/ui/server.py) runs at most two jobs at once. A worker has one hour to finish. Completed results remain available for 15 minutes. Save the key and run JSON before closing the page.

| Response | Next step |
| --- | --- |
| 400 | Check widths, reference letters and known plaintext clues. |
| 403 | Check the allowed HTTPS origin and the local Modal option. |
| 413 | Shorten the input or reduce widths, random starts or contexts. |
| 429 | Wait for a run to finish or an earlier result to expire. |

[Back to top](#top)
