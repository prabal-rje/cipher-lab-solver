<a id="top"></a>

# Development checks

Use `main` for changes. The [`paper` branch](https://github.com/prabal-rje/cipher-lab-solver/tree/paper) preserves the December solver and saved measurements.

[Install](#install) · [Checks](#checks) · [Code map](#code-map) · [Project home](../README.md)

## Install

Install Python 3.12, a C++17 compiler, uv and Node.js 22.13 or later. From the repository root, create a fresh environment.

```sh
uv venv --python 3.12
. .venv/bin/activate
uv pip install -e '.[fast-gpu,benchmarks,replay,test,modal]' --group dev
npm --prefix web ci
```

The optional Modal dependency lets the examples import the remote experiment drivers. The checks below run locally.

[Back to top](#top)

## Checks

```sh
ruff check
pyright --pythonpath .venv/bin/python
python -m pytest -ra
PYTHONPATH="replication/scripts:." python -m pytest --doctest-modules cipher_methods benchmarks replication/scripts
cipher-lab qualify --device cpu --starts 2
npm --prefix web test
npm --prefix web run build
uv build --wheel
```

Qualification compares FP64 results with an independent implementation. Tests that require original corpora or full run records skip when those inputs are absent.

After a solver change, [replay the saved measurements](../benchmarks/paper/REPRODUCE.md) in a new directory.

```sh
python replication/scripts/export_unified_v2_paper.py --check-only
python replication/scripts/replay_saved.py --tables-only --out-dir reproduced
```

After an interface change, run `npm --prefix web run preview` and test in the browser with the network off after loading. Repeat with `cipher-lab ui`. Check the three examples, a custom reference and cancellation. Verify the context budget, realized context count, n-gram order and accepted SQUAREM steps in **Scores**.

[Back to top](#top)

## Code map

| File | Responsibility |
| --- | --- |
| [CLI](../cipher_methods/cli.py) | Dispatch `solve`, `qualify` and `ui` |
| [SDK](../cipher_methods/fast_gpu/sdk.py) | Split passages, build inventories, select starts and decode |
| [Character model](../cipher_methods/fast_gpu/char_trie.py) | Build character contexts and compile the reading operator |
| [EM](../cipher_methods/fast_gpu/wall2_cohort.py) | Fit batches of random starts and score the held-out text |
| [SQUAREM](../cipher_methods/fast_gpu/_wall2_squarem.py) | Check proposed updates and fall back to ordinary EM |
| [Kernels](../cipher_methods/fast_gpu/kernels.cu) | Run the numerical operations on CPU and CUDA |
| [Web Worker](../web/src/solver/worker.ts) | Run the browser fit in a separate thread |
| [Compute options](../web/src/lib/compute.ts) | Start and stop browser, local and Modal runs |
| [API](../cipher_methods/ui/protocol.py) and [client](../web/src/solver/types.ts) | Map the web settings to a fit and return aligned readings |
| [Experiments](../benchmarks/paper/) | Build inputs, run controls and grade each experiment |
| [Replay](../replication/scripts/) | Reconstruct tables, figures and claims from saved measurements |

Keep browser defaults in the web interface and its request parser. The Python SDK requires an explicit `squarem=True` for acceleration. Changes to web controls must preserve ordinary EM for the CLI and benchmarks.

[Back to top](#top)
