# AI disclosure

Prabal Gupta specified the solver release, the replication requirements and the web controls. OpenAI Codex adapted the research code, built the web integration, wrote documentation and ran the release checks.

## During a solve

Cipher Lab trains a character or unit language model on the reference text you supply. Expectation maximization fits the cipher key. Viterbi decoding produces the reading. These operations require no generative language model.

## Examples and measurements

The [shipboard note](examples/note.txt) and its [reference passage](examples/reference.txt) form a synthetic teaching example. Codex wrote the example and checked the recovered text against the intended message.

The [paper replay](benchmarks/paper/REPRODUCE.md) reads saved experiment records. It recomputes the reported values from those measurements.

[Back to top](#ai-disclosure)
