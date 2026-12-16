// Search shared keys for ciphers with known cuts.
// Map: local language scoring, reversible key edits, deterministic multi-start search.

import type { LanguageModel } from "./language-model.ts";
import type { englishWindows } from "./english.ts";
import type { Lattice } from "./lattice.ts";

export type WindowScore = (letters: Int32Array, end: number) => number;
type Random = () => number;

/** Create a reproducible independent random stream for a restart.
 * @example seededRandom(17)()
 */
export function seededRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value ^= value + Math.imul(value ^ (value >>> 7), 61 | value);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function packedRows(lm: LanguageModel): Float64Array[] {
  const width = lm.alphabet.length;
  const rows: Float64Array[] = [];
  let histories = Int32Array.of(0);
  for (let length = 1; length <= lm.order; length++) {
    const size = histories.length * width;
    const transition = (index: number) => histories[Math.floor(index / width)] * width + index % width;
    const row = new Float64Array(size);
    for (let index = 0; index < size; index++) row[index] = lm.logProbability[transition(index)];
    rows.push(row);
    if (length < lm.order) histories = Int32Array.from(row, (_, index) => lm.next[transition(index)]);
  }
  return rows;
}

/** Prepare an incremental score for each reading window.
 * @example windowScorer(model)(letters, 0)
 */
export function windowScorer(lm: LanguageModel): WindowScore {
  const width = lm.alphabet.length;
  if (width ** lm.order > 1_000_000) return (letters, end) => scoreWindow(lm, letters, end);
  const rows = packedRows(lm);
  return (letters, end) => {
    const length = Math.min(end + 1, lm.order);
    let cell = 0;
    for (let at = end + 1 - length; at <= end; at++) cell = cell * width + letters[at];
    return rows[length - 1][cell];
  };
}

function scoreWindow(lm: LanguageModel, letters: Int32Array, end: number): number {
  const width = lm.alphabet.length;
  let context = 0;
  for (let at = Math.max(0, end + 1 - lm.order); at < end; at++) {
    context = lm.next[context * width + letters[at]];
  }
  return lm.logProbability[context * width + letters[end]];
}

export interface Observations {
  readonly english?: ReturnType<typeof englishWindows>;
  readonly sequence: Int32Array;
  readonly positions: readonly (readonly number[])[];
  readonly windows: readonly (readonly number[])[];
  readonly counts: Float64Array;
}

function affectedWindows(positions: readonly number[], length: number, order: number): number[] {
  const windows: number[] = [];
  for (const position of positions) {
    const start = Math.max(position, (windows.at(-1) ?? -1) + 1);
    for (let end = start; end < Math.min(length, position + order); end++) windows.push(end);
  }
  return windows;
}

/** Index ciphertext occurrences and the reading windows affected by a key edit.
 * @example fixedObservations(lattice, model).counts
 */
export function fixedObservations(
  lattice: Lattice, lm: LanguageModel, english?: Observations["english"],
): Observations {
  const sequence = Int32Array.from(lattice.edges, ([edge]) => edge.code);
  const slots = Math.max(lattice.codes.length, lm.letters.length);
  const positions: number[][] = Array.from({ length: slots }, () => []);
  sequence.forEach((code, index) => {
    if (code >= 0) positions[code].push(index);
  });
  const windows = positions.map((at) => affectedWindows(at, sequence.length, english ? 4 : lm.order));
  return { english, sequence, windows, positions, counts: Float64Array.from(positions, (at) => at.length) };
}

function entropyTerm(count: number): number {
  return count ? count * Math.log(count) : 0;
}

class KeySearch {
  readonly data: Observations;
  readonly scorer: WindowScore;
  readonly key: Int32Array;
  readonly decoded: Int32Array;
  readonly totals: Float64Array;
  readonly scores: Float64Array;
  readonly visited: Uint32Array;
  private stamp = 0;
  score: number;

  constructor(data: Observations, key: Int32Array, scorer: WindowScore, letters: number) {
    this.data = data;
    this.scorer = scorer;
    this.key = key;
    this.decoded = Int32Array.from(data.sequence, (code) => key[code]);
    this.totals = new Float64Array(letters);
    this.scores = Float64Array.from(this.decoded, (_, end) => scorer(this.decoded, end));
    this.visited = new Uint32Array(this.decoded.length);
    key.forEach((unit, code) => { this.totals[unit] += data.counts[code]; });
    this.score = this.scores.reduce((sum, value) => sum + value, 0)
      + data.counts.reduce((sum, value) => sum + entropyTerm(value), 0)
      - this.totals.reduce((sum, value) => sum + entropyTerm(value), 0);
  }

  private paint(code: number, unit: number): void {
    for (const position of this.data.positions[code]) this.decoded[position] = unit;
  }

  private delta(windows: readonly number[]): number {
    let delta = 0;
    for (const end of windows) {
      if (this.visited[end] === this.stamp) continue;
      this.visited[end] = this.stamp;
      delta += this.scorer(this.decoded, end) - this.scores[end];
    }
    return delta;
  }

  private refresh(code: number): void {
    for (const end of this.data.windows[code] ?? []) this.scores[end] = this.scorer(this.decoded, end);
  }

  /** Try a relabeling or swap and restore the old reading when it is rejected. */
  move(code: number, into: number, other: number, threshold: number): boolean {
    const from = this.key[code];
    if (from === into) return false;
    const moved = this.data.counts[code] - (this.data.counts[other] ?? 0);
    const before = entropyTerm(this.totals[from]) + entropyTerm(this.totals[into]);
    const after = entropyTerm(this.totals[from] - moved) + entropyTerm(this.totals[into] + moved);
    const second = this.data.windows[other] ?? [];
    this.paint(code, into);
    if (other >= 0) this.paint(other, from);
    this.stamp++;
    const gain = this.delta(this.data.windows[code]) + this.delta(second) + before - after;
    if (gain <= threshold) {
      this.paint(code, from);
      if (other >= 0) this.paint(other, into);
      return false;
    }
    this.totals[from] -= moved;
    this.totals[into] += moved;
    this.key[code] = into;
    if (other >= 0) this.key[other] = from;
    this.refresh(code);
    this.refresh(other);
    this.score += gain;
    return true;
  }
}

function rankLetters(lm: LanguageModel, random: Random, noise: number): number[] {
  return lm.letters.map((_, id) => ({ id, score: Math.log(lm.probability[id]) + random() * noise }))
    .sort((a, b) => b.score - a.score).map(({ id }) => id);
}

function initialKey(
  data: Observations, lm: LanguageModel, random: Random, restart: number, mono: boolean,
): Int32Array {
  const ranked = rankLetters(lm, random, restart === 0 ? 0 : 1.6);
  const codes = [...data.counts.keys()].sort((a, b) => data.counts[b] - data.counts[a]);
  const key = new Int32Array(codes.length);
  const available = Float64Array.from(lm.letters, (_, unit) =>
    lm.probability[unit] * data.sequence.length * (restart === 0 ? 1 : 0.8 + 0.4 * random()));
  codes.forEach((code, index) => {
    const unit = mono ? ranked[index] : ranked.reduce((best, candidate) =>
      available[candidate] > available[best] ? candidate : best, ranked[0]);
    key[code] = unit;
    available[unit] -= data.counts[code];
  });
  return key;
}

function anneal(
  state: KeySearch, models: { codes: number; letters: number; mono: boolean }, random: Random,
): Int32Array {
  const { codes, letters, mono } = models;
  const length = state.data.sequence.length;
  const moves = state.data.english ? Math.min(100_000, Math.floor(50_000_000 / length))
    : Math.min(23_000, Math.max(1_100, Math.floor(8_000_000 / length)));
  const heat = (state.data.english ? 1.3 : 1) * (0.35 + Math.sqrt(length / Math.max(1, codes)));
  const slots = mono ? state.key.length : codes;
  let best = state.key.slice();
  let top = state.score;
  for (let index = 0; index < moves; index++) {
    const code = Math.floor(random() * codes);
    const relabel = !mono && random() < 0.58;
    const other = relabel ? -1 : Math.floor(random() * slots);
    const unit = relabel ? Math.floor(random() * letters) : state.key[other];
    const temperature = heat * (1 - index / moves) ** 2;
    if (state.move(code, unit, other, Math.log(Math.max(Number.EPSILON, random())) * temperature)
        && state.score > top) {
      best = state.key.slice();
      top = state.score;
    }
  }
  return best;
}

function improveCode(state: KeySearch, code: number, slots: number, labels: number): boolean {
  let improved = false;
  for (let other = code + 1; other < slots; other++) {
    if (state.move(code, state.key[other], other, 1e-8)) improved = true;
  }
  for (let unit = 0; unit < labels; unit++) {
    if (state.move(code, unit, -1, 1e-8)) improved = true;
  }
  return improved;
}

function polish(state: KeySearch, codes: number, letters: number, mono: boolean): void {
  for (let sweep = 0; sweep < 3; sweep++) {
    let improved = false;
    for (let code = 0; code < codes; code++) {
      if (improveCode(state, code, mono ? state.key.length : codes, mono ? 0 : letters)) improved = true;
    }
    if (!improved) break;
  }
}

// Two different symbols may encode the same doubled letter. Neither change
// alone has to improve the key. Accept or undo the pair as a single move.
function tryDouble(state: KeySearch, left: number, right: number, letter: number): boolean {
  const old = state.key[left];
  if (old === letter || state.key[right] === letter) return false;
  const before = state.score;
  state.move(left, letter, -1, -Infinity);
  if (state.move(right, letter, -1, before - state.score + 1e-8)) return true;
  state.move(left, old, -1, -Infinity);
  return false;
}

function polishDoubles(state: KeySearch, codes: number, letters: number): void {
  const seen = new Set<number>();
  const { sequence } = state.data;
  let improved = false;
  for (let i = 1; i < sequence.length; i++) {
    const a = sequence[i - 1];
    const b = sequence[i];
    const pair = Math.min(a, b) * codes + Math.max(a, b);
    if (a === b || seen.has(pair)) continue;
    seen.add(pair);
    for (let letter = 0; letter < letters; letter++) {
      if (tryDouble(state, a, b, letter)) improved = true;
    }
  }
  if (improved) polish(state, codes, letters, false);
}

export interface FixedKey {
  readonly key: Int32Array;
  readonly score: number;
  readonly mono: boolean;
}

/** Fit and polish one hard monoalphabetic or homophonic key, without any known readings.
 * @example searchFixed(data, lm, score, codes, random, 0).key
 */
export function searchFixed(
  data: Observations, lm: LanguageModel, scorer: WindowScore, codes: number, random: Random, restart: number,
): FixedKey {
  const letters = lm.letters.length;
  const mono = codes <= letters && (restart % 3 !== 2 || letters <= 2);
  const proposal = (seed: number) => {
    const initial = new KeySearch(data, initialKey(data, lm, random, seed, mono), scorer, letters);
    const result = new KeySearch(data, anneal(initial, { codes, letters, mono }, random), scorer, letters);
    polish(result, codes, letters, mono);
    return result;
  };
  let refined = proposal(restart);
  // Try several key proposals per EM start when many elements can share a letter.
  if (data.english) {
    for (let i = 1; i < 4; i++) {
      const next = proposal(restart + i);
      if (next.score > refined.score) refined = next;
    }
    polishDoubles(refined, codes, letters);
  }
  return { key: refined.key.subarray(0, codes), score: refined.score, mono };
}

function preferredReadings(posterior: Float64Array, codes: number, units: number): Int32Array {
  return Int32Array.from({ length: codes }, (_, code) => {
    const start = code * (posterior.length / codes);
    let best = 0;
    for (let unit = 1; unit < units; unit++) {
      if (posterior[start + unit] > posterior[start + best]) best = unit;
    }
    return best;
  });
}

/** Project the fitted posteriors back to a shared key and polish the competing assignment.
 * @example refineFixed(data, lm, score, start, counts).score
 */
export function refineFixed(
  data: Observations, lm: LanguageModel, scorer: WindowScore, start: FixedKey, posterior: Float64Array,
): FixedKey {
  const codes = start.key.length;
  const letters = lm.letters.length;
  const preferred = preferredReadings(posterior, codes, letters);
  const used = new Set<number>();
  const ranked = [...preferred.keys()].sort((a, b) => data.counts[b] - data.counts[a]);
  const available = [...lm.letters.keys()];
  const key = new Int32Array(data.positions.length);
  if (!start.mono) key.set(preferred);
  if (start.mono) {
    for (const code of ranked) {
      const unit = [preferred[code], start.key[code], ...available].find((value) => !used.has(value))!;
      key[code] = unit;
      used.add(unit);
    }
    key.set(available.filter((unit) => !used.has(unit)), codes);
  }
  const refined = new KeySearch(data, key, scorer, letters);
  polish(refined, codes, letters, start.mono);
  return refined.score > start.score + 1e-8
    ? { key: refined.key.subarray(0, codes), score: refined.score, mono: start.mono } : start;
}
