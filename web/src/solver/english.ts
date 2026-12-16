// A compact auxiliary score for long English homophonic keys. No reference passages or solutions.
import rows from "../data/english-fours.json" with { type: "json" };
import type { Model } from "./lattice.ts";
import type { Observations, WindowScore } from "./polish.ts";

function lookup(scores: Float64Array): WindowScore {
  return (letters, end) => {
    if (end < 3) return 0;
    let index = 0;
    for (let i = end - 3; i <= end; i++) index = index * 26 + letters[i];
    return scores[index];
  };
}

/** Score English keys and compare readings of different lengths.
 * @example englishWindows().joint(Int32Array.of(19, 7, 0, 19), 3) > 0
 */
export function englishWindows() {
  const packed = rows.join("").replace(/~(\d+)\./g, (_, n: string) => "0".repeat(Number(n)));
  if (packed.length !== 26 ** 4) throw new Error("The English frequency table is incomplete.");
  const ranks = Float64Array.from(packed.split(""), (c) => parseInt(c, 16));
  // Normalize each three-letter history before comparing insertions or omissions.
  const conditional = new Float64Array(ranks.length);
  for (let first = 0; first < ranks.length; first += 26) {
    let sum = 0;
    for (let i = first; i < first + 26; i++) sum += 2 ** ranks[i];
    const normalizer = Math.log(sum);
    for (let i = first; i < first + 26; i++) conditional[i] = ranks[i] * Math.LN2 - normalizer;
  }
  // Downweight overlapping groups relative to the shared-key entropy term.
  const joint = ranks.map((rank) => 0.34 * rank * Math.LN2);
  return { joint: lookup(joint), conditional: lookup(conditional) };
}

function meanScore(data: Observations, units: readonly string[], key: Int32Array, score: WindowScore): number {
  const letters: number[] = [];
  for (const code of data.sequence) {
    for (const letter of units[key[code]]) letters.push(letter.charCodeAt(0) - 97);
  }
  if (letters.length < 4) return -Infinity;
  const stream = Int32Array.from(letters);
  let total = 0;
  for (let i = 3; i < stream.length; i++) total += score(stream, i);
  return total / (stream.length - 3);
}

/** Test likely nulls and longer readings against the same text score as the single-letter key.
 * @example checkLengths(data, model, key, counts, score).length === key.length
 */
export function checkLengths(
  data: Observations, model: Model, key: Int32Array, counts: Float64Array, score: WindowScore,
): Int32Array {
  const { units, nullProb } = model;
  const selected = key.slice();
  let best = meanScore(data, units, selected, score);
  for (let code = 0; code < key.length; code++) {
    const offset = code * units.length;
    let next = key[code];
    for (let i = 26; i < units.length; i++) {
      if (counts[offset + i] > counts[offset + next]) next = i;
    }
    if (next === key[code] || counts[offset + next] < 0.35 * data.counts[code]) continue;
    selected[code] = next;
    const candidate = meanScore(data, units, selected, score);
    // Charge for each added letter or use the configured prior odds against a null.
    const penalty = next === model.nullUnit ? Math.log((1 - nullProb) / nullProb)
      : (units[next].length - 1) * Math.log(26);
    if (candidate > best + penalty * data.counts[code] / data.sequence.length) best = candidate;
    else selected[code] = key[code];
  }
  return selected;
}
