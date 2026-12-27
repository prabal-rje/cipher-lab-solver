// Train a character backoff model and compile its conditional tables.
// Map: reference normalization, model training, reading units, optional word breaks.

import type { Order } from "./types.ts";

type Counts = Map<string, Map<string, number>>;
type Tally = ReadonlyMap<string, number>;

export interface LanguageModel {
  readonly order: number;
  readonly letters: readonly string[];
  readonly words: Tally;
  readonly histories: number;
  readonly alphabet: readonly string[];
  readonly letterIds: ReadonlyMap<string, number>;
  readonly next: Int32Array;
  readonly probability: Float64Array;
  readonly logProbability: Float64Array;
}

const DISCOUNT = 0.65;

/** Normalize the independent reference into lowercase Unicode letter words.
 * @example referenceWords("Ab, cd!") // ["ab", "cd"]
 */
export function referenceWords(reference: string): string[] {
  return reference.normalize("NFC").replaceAll("İ", "i").toLowerCase().match(/\p{L}[\p{L}\p{M}]*/gu) ?? [];
}

function tally(values: Iterable<string>): Map<string, number> {
  const result = new Map<string, number>();
  for (const value of values) result.set(value, (result.get(value) ?? 0) + 1);
  return result;
}

function countFollowers(stream: string[], order: number, ids: ReadonlyMap<string, number>): Counts {
  const counts: Counts = new Map();
  for (let position = 0; position < stream.length; position++) {
    const letter = stream[position];
    for (let width = 0; width < order && width <= position; width++) {
      const history = stream.slice(position - width, position).join("");
      if (!ids.has(history)) break;
      const followers = counts.get(history) ?? new Map<string, number>();
      followers.set(letter, (followers.get(letter) ?? 0) + 1);
      counts.set(history, followers);
    }
  }
  return counts;
}

function suffix(history: string): string {
  const first = history.codePointAt(0) ?? 0;
  return history.slice(first > 0xffff ? 2 : 1);
}

// A history cannot occur more often than its suffix or prefix. Keep shorter
// histories first on ties so all selected states have backoff and entry paths.
function contexts(stream: string[], order: number, limit: number): Map<string, number> {
  const ranked: [string, number][] = [];
  for (let width = 1; width < order; width++) {
    const totals = new Map<string, number>();
    for (let i = width; i < stream.length; i++) {
      const history = stream.slice(i - width, i).join("");
      totals.set(history, (totals.get(history) ?? 0) + 1);
    }
    ranked.push(...[...totals].sort((a, b) => b[1] - a[1]).slice(0, limit));
  }
  const ids = new Map([["", 0]]);
  for (const [history] of ranked.sort((a, b) => b[1] - a[1])) {
    if (ids.size >= limit) break;
    ids.set(history, ids.size);
  }
  return ids;
}

/** Forbid two word spaces in a row, so that a space without a cipher element cannot repeat.
 * @example singleSpaces(trainLanguage("ab ba ab", true, 3))
 */
export function singleSpaces(lm: LanguageModel): LanguageModel {
  const width = lm.alphabet.length;
  const space = lm.alphabet.indexOf("_");
  if (space < 0) return lm;
  const probability = lm.probability.slice();
  const afterSpace = new Set(Array.from({ length: lm.histories }, (_, state) => lm.next[state * width + space]));
  for (const state of afterSpace) {
    const row = probability.subarray(state * width, (state + 1) * width);
    const letters = 1 - row[space];
    row.forEach((value, letter) => { row[letter] = letter === space ? 0 : value / letters; });
  }
  return { ...lm, probability };
}

function conditionalRows(
  counts: Counts, ids: ReadonlyMap<string, number>, alphabet: readonly string[],
): Float64Array {
  const width = alphabet.length;
  const probabilities = new Float64Array(ids.size * width);
  for (const [history, index] of ids) {
    const row = counts.get(history);
    const total = row ? [...row.values()].reduce((sum, value) => sum + value, 0) : 0;
    const backoff = ids.get(suffix(history)) ?? 0;
    for (let letter = 0; letter < width; letter++) {
      const count = row?.get(alphabet[letter]) ?? 0;
      probabilities[index * width + letter] = history
        ? (Math.max(0, count - DISCOUNT) + DISCOUNT * (row?.size ?? 0) *
          probabilities[backoff * width + letter]) / total
        : (count + 0.25) / (total + 0.25 * width);
    }
  }
  return probabilities;
}

function stepsFor(ids: ReadonlyMap<string, number>, alphabet: readonly string[]): Int32Array {
  const next = new Int32Array(ids.size * alphabet.length);
  for (const [history, index] of ids) {
    alphabet.forEach((letter, column) => {
      let following = history + letter;
      while (!ids.has(following)) following = suffix(following);
      next[index * alphabet.length + column] = ids.get(following) ?? 0;
    });
  }
  return next;
}

/**
 * Train normalized absolute-discount rows from the supplied text.
 * The state budget keeps the most frequent histories with their shorter suffixes.
 * @example trainLanguage("one two", true, 6, 512).histories
 */
export function trainLanguage(
  reference: string, encodeSpaces: boolean, order: Order, stateLimit = 512,
): LanguageModel {
  const words = referenceWords(reference);
  const stream = [...words.join(encodeSpaces ? "_" : "")];
  const letters = [...new Set(stream)].sort();
  if (letters.length === 0) throw new Error("The reference must contain letters.");
  if (letters.length > 64) throw new Error("In-Browser mode supports up to 64 reference letters.");
  const alphabet = letters;
  const ids = contexts(stream, order, Math.min(2048, stateLimit));
  const counts = countFollowers(stream, order, ids);
  const probability = conditionalRows(counts, ids, alphabet);
  return {
    order, letters, words: tally(words), alphabet, histories: ids.size,
    letterIds: new Map(alphabet.map((letter, id) => [letter, id])),
    next: stepsFor(ids, alphabet), probability, logProbability: probability.map(Math.log),
  };
}

/** Retain every observed letter and frequent within-word substrings at each extra width.
 * @example readingUnits(model, 2)
 */
export function readingUnits(lm: LanguageModel, maximum: number): string[] {
  const units = [...lm.letters];
  for (let width = 2; width <= maximum; width++) {
    const counts = new Map<string, number>();
    for (const [word, count] of lm.words) {
      const letters = [...word];
      for (let start = 0; start + width <= letters.length; start++) {
        const unit = letters.slice(start, start + width).join("");
        counts.set(unit, (counts.get(unit) ?? 0) + count);
      }
    }
    const ranked = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    units.push(...ranked.slice(0, 8).map(([unit]) => unit));
  }
  return units;
}

/** Find readable word breaks at reading boundaries using the independent word counts.
 * @example wordBreaks(readings, model.words)
 */
export function wordBreaks(readings: readonly string[], words: Tally): Set<number> {
  const maximum = [...words.keys()].reduce((width, word) => Math.min(28, Math.max(width, word.length)), 0);
  const logTotal = Math.log([...words.values()].reduce((sum, count) => sum + count, 0));
  const score = new Float64Array(readings.length + 1).fill(-Infinity);
  const back = new Int32Array(readings.length + 1);
  const known = new Uint8Array(readings.length + 1);
  score[0] = 0;
  for (let end = 1; end <= readings.length; end++) {
    score[end] = score[end - 1] - 10 * readings[end - 1].length;
    back[end] = end - 1;
    if (!readings[end - 1]) continue;
    let word = "";
    for (let start = end - 1; start >= 0 && word.length < maximum; start--) {
      word = readings[start] + word;
      if (!readings[start]) continue;
      const count = words.get(word);
      const proposal = count ? score[start] + Math.log(count) - logTotal : -Infinity;
      if (proposal <= score[end]) continue;
      score[end] = proposal;
      back[end] = start;
      known[end] = 1;
    }
  }
  return traceWords(readings, back, known);
}

function traceWords(
  readings: readonly string[], back: Int32Array, known: Uint8Array,
): Set<number> {
  const breaks = new Set<number>();
  let covered = 0;
  let previousKnown = false;
  for (let end = readings.length; end > 0; end = back[end]) {
    const matched = known[end] === 1;
    if (matched || previousKnown) breaks.add(end);
    if (matched) covered += end - back[end];
    previousKnown = matched;
  }
  breaks.delete(readings.length);
  return covered >= 0.85 * readings.length ? breaks : new Set();
}
