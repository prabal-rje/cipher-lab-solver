// Run a reproducible browser search with PR1, safeguarded SQUAREM, KKT checks, nulls, and ignored glyphs.
// Map: workload selection, EM/SQUAREM/PR1 starts, span and key reconstruction, progress.

import { readingUnits, singleSpaces, trainLanguage, wordBreaks } from "./language-model.ts";
import { checkLengths, englishWindows } from "./english.ts";
import type { LanguageModel } from "./language-model.ts";
import {
  buildLattice, compileModel, expectation, IGNORE_START, IGNORED, learnIgnoreRate, maximize, pr1Step, scalarObjective,
  simplexKktGap, viterbi, withMarkRate, withNullProb,
} from "./lattice.ts";
import type { Choice, Emission, ExpectationResult, Lattice, Model } from "./lattice.ts";
import { fixedObservations, refineFixed, searchFixed, seededRandom, windowScorer } from "./polish.ts";
import type { FixedKey, Observations } from "./polish.ts";
import { BROWSER_WIDTH, IGNORED_MARK } from "./types.ts";
import { MAX_CELLS, positionCount } from "./workload.ts";
import { snapshot, type Completed } from "./starts.ts";
import type { KeyRow, Progress, Reading, Settings, SolveInput, Span } from "./types.ts";

// Workload selection

interface Problem {
  readonly lm: LanguageModel;
  readonly model: Model;
  readonly lattice: Lattice;
  readonly fixed: Observations | null;
  readonly warm: readonly { readonly lattice: Lattice; readonly observations: Observations }[];
  readonly pins: ReadonlyMap<string, number>;
  readonly settings: Settings;
}

const SQUAREM_MAX_ALPHA = 8;
const STABLE_REQUIRED = 3;
// Half of the starts expect no cipher element for a word space. The others expect one for every second space.
const MARK_STARTS = [0, 0.5];

function validate(input: SolveInput): void {
  const { ciphertext, reference, settings } = input;
  if (Object.keys(input.clues).length > 128) throw new Error("Supply at most 128 clues.");
  if (!ciphertext.trim()) throw new Error("Enter some ciphertext to decipher.");
  if (ciphertext.length > 200_000 || reference.length > 200_000) {
    throw new Error("In-Browser mode supports up to 200,000 characters per input.");
  }
  if (positionCount(ciphertext, settings.boundaries) > 8192) {
    throw new Error("Use Local server or Modal GPU for more than 8,192 glyphs or supplied elements.");
  }
  const limits = [
    [settings.maxPlainWidth, 1, BROWSER_WIDTH],
    [settings.lmOrder, 2, 6], [settings.restarts, 1, 24], [settings.steps, 1, 100], [settings.seed, 0, 2_147_483_647],
  ];
  if (settings.boundaries !== "codes") limits.push([settings.maxCodeWidth, 1, BROWSER_WIDTH]);
  if (limits.some(([value, min, max]) => !Number.isInteger(value) || value < min || value > max)) {
    throw new Error("One or more settings are outside the In-Browser limits.");
  }
  if (![256, 512, 1024, 2048].includes(settings.charContexts)) throw new Error("Choose a context budget.");
  validateNulls(settings);
}

function validFraction(value: number): boolean {
  return Number.isFinite(value) && value > 0 && value <= 0.5;
}

function validateNulls(settings: Settings): void {
  if (!validFraction(settings.nullPrior)) {
    throw new Error("Null prior must lie in (0, 0.5].");
  }
  if (!validFraction(settings.maxNullFraction)) {
    throw new Error("Max null fraction must lie in (0, 0.5].");
  }
  if (settings.allowNulls && settings.learnNullFraction && settings.nullPrior > settings.maxNullFraction) {
    throw new Error("Null prior must not exceed max null fraction.");
  }
}

function checkReading(unit: string, settings: Settings, lm: LanguageModel): void {
  if (!unit && !settings.allowNulls) throw new Error("Enable nulls to use a null clue.");
  const letters = [...unit];
  if (letters.length > settings.maxPlainWidth || letters.some((letter) => !lm.letterIds.has(letter))) {
    throw new Error("Check each clue against the reference alphabet and maximum reading width.");
  }
}

function buildModel(input: SolveInput, lm: LanguageModel, lattice: Lattice): Model {
  const settings = input.settings;
  const units = readingUnits(lm, settings.maxPlainWidth);
  for (const [code, unit] of Object.entries(input.clues)) {
    if (!lattice.codes.includes(code)) throw new Error("A clue does not match any possible cipher element.");
    checkReading(unit, settings, lm);
    if (unit && !units.includes(unit)) units.push(unit);
  }
  if (units.length > 128) throw new Error("Reduce the reading width or use your own server.");
  return compileModel(lm, units, settings.allowNulls, settings.nullPrior);
}

function checkMemory(lattice: Lattice, model: Model): void {
  const cells = (lattice.edges.length + 1) * model.states;
  const emissions = lattice.occurrences * model.units.length;
  if (cells > MAX_CELLS || emissions > 1_100_000) {
    throw new Error("This matrix needs more memory. Try fewer contexts, shorter widths or a local server.");
  }
}

// Four-letter counts help with long homophonic messages and with word puzzles of one symbol per letter.
function englishKeySearch(input: SolveInput, lattice: Lattice): boolean {
  const { boundaries, lmOrder, maxPlainWidth } = input.settings;
  const types = lattice.codes.length;
  if (!input.builtinEnglish || Object.keys(input.clues).length || lmOrder < 4) return false;
  return boundaries === "words" ? maxPlainWidth === 1 && types <= 26
    : types > 26 && lattice.edges.length >= Math.max(150, 2 * types);
}

function prepare(input: SolveInput): Problem {
  validate(input);
  const { settings } = input;
  const lattice = buildLattice(input.ciphertext, settings);
  const fixedCuts = settings.maxCodeWidth === 1 || settings.boundaries === "codes";
  const english = fixedCuts && englishKeySearch(input, lattice);
  const spaces = !english && settings.boundaries !== "words";
  const trained = trainLanguage(input.reference, spaces, settings.lmOrder, settings.charContexts);
  const lm = fixedCuts ? trained : singleSpaces(trained);
  if (english && lm.letters.join("") !== "abcdefghijklmnopqrstuvwxyz") {
    throw new Error("The built-in English reference must cover the full alphabet.");
  }
  const model = { ...buildModel(input, lm, lattice), ignoreRate: fixedCuts ? 0 : IGNORE_START };
  checkMemory(lattice, model);
  const pins = new Map(Object.entries(input.clues).map(([code, unit]) => [code, model.units.indexOf(unit)]));
  const single = fixedCuts && settings.maxPlainWidth === 1 && !pins.size;
  const fixed = single || english ? fixedObservations(lattice, lm, english ? englishWindows() : undefined) : null;
  const cuts = fixedCuts ? [] : candidateCuts(lattice, settings.maxCodeWidth);
  const warm = cuts.map((cut) => ({ lattice: cut, observations: fixedObservations(cut, lm) }));
  return { lm, model, lattice, fixed, warm, settings, pins };
}

function adjacentCounts(atoms: readonly Choice[]): {
  singles: Map<number, number>;
  pairs: Map<string, number>;
} {
  const singles = new Map<number, number>();
  const pairs = new Map<string, number>();
  atoms.forEach(({ edge }, index) => {
    singles.set(edge.code, (singles.get(edge.code) ?? 0) + 1);
    const next = atoms[index + 1]?.edge;
    if (!next || next.wordStart || next.code === edge.code) return;
    const key = `${edge.code},${next.code}`;
    pairs.set(key, (pairs.get(key) ?? 0) + 1);
  });
  return { singles, pairs };
}

function associated(a: number, b: number, table: ReturnType<typeof adjacentCounts>): boolean {
  const count = table.pairs.get(`${a},${b}`) ?? 0;
  const size = Math.max(table.singles.get(a) ?? 0, table.singles.get(b) ?? 0);
  return count >= 2 && count / size >= 0.92;
}

function mergeAtoms(atoms: readonly Choice[], lattice: Lattice): Choice[] {
  const table = adjacentCounts(atoms);
  const output: Choice[] = [];
  let start = 0;
  for (let index = 0; index < atoms.length; index++) {
    const atom = atoms[index];
    const a = atom.edge;
    const b = atoms[index + 1]?.edge;
    const merge = b && associated(a.code, b.code, table)
      ? lattice.edges[start].find((edge) => edge.end === b.end) : undefined;
    const selected = merge ?? a;
    output.push({ edge: selected, unit: 0 });
    if (merge) index++;
    start = selected.end;
  }
  return output;
}

// Test recurring uniform cuts as well as repeated pairs. Only the initial
// counts use these cuts. EM and Viterbi always see every permitted edge.
function candidateCuts(lattice: Lattice, maximum: number): Lattice[] {
  const candidates: Lattice[] = [];
  for (let width = maximum; width >= 2; width--) {
    if (lattice.edges.length % width !== 0) continue;
    const regular = lattice.edges.filter((_, i) => i % width === 0).map((row) => ({ edge: row[width - 1], unit: 0 }));
    if (regular.some(({ edge }) => !edge)) continue;
    const cut = restricted(lattice, regular);
    if (cut.codes.length * 2 <= cut.edges.length) candidates.push(cut);
  }
  let path = lattice.edges.map(([edge]) => ({ edge, unit: 0 }));
  for (let width = 1; width < maximum; width++) path = mergeAtoms(path, lattice);
  if (path.length < lattice.edges.length) candidates.push(restricted(lattice, path));
  return candidates;
}

function restricted(lattice: Lattice, path: readonly Choice[]): Lattice {
  const ids = new Map([...new Set(path.map(({ edge }) => edge.code))].map((code, id) => [code, id]));
  const byCode: number[][] = Array.from({ length: ids.size }, () => []);
  const edges = path.map(({ edge }, index) => {
    const code = ids.get(edge.code)!;
    byCode[code].push(index);
    return [{ ...edge, end: index + 1, occ: index, code }];
  });
  return {
    codes: [...ids.keys()].map((code) => lattice.codes[code]),
    glyphs: lattice.glyphs,
    glyphProb: lattice.glyphProb,
    edges,
    occurrences: path.length,
    codeOccurrences: byCode.map((list) => Int32Array.from(list)),
    lengthCosts: Float64Array.from(ids.keys(), (code) => lattice.lengthCosts[code]),
  };
}

// EM, PR1, safeguarded SQUAREM, and KKT starts

interface FitStart {
  readonly initial: Emission;
  readonly prior: Float64Array;
  readonly hard: FixedKey | null;
}

function fixedStart(problem: Problem, hard: FixedKey, random: () => number): FitStart {
  const { model, lattice, fixed } = problem;
  if (!fixed) throw new Error("Expected fixed code boundaries.");
  const units = model.units.length;
  const nullUid = model.nullUnit;
  const observed = [...new Set(hard.key)];
  const support = lattice.codes.map((_, code) => {
    const alternatives = [hard.key[code]];
    const offset = Math.floor(random() * observed.length);
    for (let index = 0; index < Math.min(3, observed.length); index++) {
      const next = observed[(index + offset) % observed.length];
      if (!alternatives.includes(next)) alternatives.push(next);
    }
    const base = alternatives.slice(0, 3);
    // Keep the chosen reading width available when a single-letter proposal seeds a longer key.
    for (let unit = problem.lm.letters.length; unit < units; unit++) {
      if (unit !== nullUid) base.push(unit);
    }
    if (nullUid !== null && !base.includes(nullUid)) base.push(nullUid);
    return Int32Array.from(base);
  });
  const counts = new Float64Array(lattice.codes.length * units);
  const prior = new Float64Array(counts.length).fill(0.01);
  if (nullUid !== null) {
    for (let code = 0; code < lattice.codes.length; code++) {
      prior[code * units + nullUid] = 0;
    }
  }
  hard.key.forEach((unit, code) => {
    counts[code * units + unit] = fixed.counts[code];
    prior[code * units + unit] = 0.15 * fixed.counts[code] + 0.05;
    if (nullUid !== null) {
      counts[code * units + nullUid] = 1e-4;
    }
  });
  return { initial: maximize(counts, prior, units, support), prior, hard };
}

function seedCuts(
  problem: Problem, start: { counts: Float64Array; prior: Float64Array }, random: () => number,
  scorer: ReturnType<typeof windowScorer>, restart: number,
): void {
  const { lm, lattice, model } = problem;
  const warm = problem.warm[restart % problem.warm.length];
  const ids = new Map(lattice.codes.map((code, id) => [code, id]));
  const { key } = searchFixed(warm.observations, lm, scorer, warm.lattice.codes.length, random, restart);
  key.forEach((unit, code) => {
    const cell = ids.get(warm.lattice.codes[code])! * model.units.length + unit;
    start.counts[cell] += 10 * warm.observations.counts[code];
    start.prior[cell] += 0.22 * warm.observations.counts[code];
  });
}

function variableStart(
  problem: Problem, random: () => number, restart: number, scorer: ReturnType<typeof windowScorer> | null,
): FitStart {
  const { model, lattice } = problem;
  const warm = scorer !== null && problem.warm.length > 0 && restart % 4 !== 3;
  const units = model.units.length;
  const all = Int32Array.from(model.units, (_, unit) => unit);
  const support = lattice.codes.map((code) => {
    const pin = problem.pins.get(code);
    return pin === undefined ? all : Int32Array.of(pin);
  });
  const counts = new Float64Array(lattice.codes.length * units);
  const prior = new Float64Array(counts.length);
  const lengths = lattice.codes.map((code) => problem.settings.boundaries === "codes" ? 1 : [...code].length);
  const readingLengths = model.units.map((unit) => Math.max(1, [...unit].length));
  lengths.forEach((width, code) => {
    for (let unit = 0; unit < units; unit++) {
      const offset = code * units + unit;
      const similarity = Math.abs(width - readingLengths[unit]);
      const base = (0.65 + (restart % 3) * 0.15) ** (width - 1) * 0.85 ** similarity;
      prior[offset] = (warm ? 0.002 : 0.015) * base;
      counts[offset] = (warm ? 0.008 : 1) * base * (-Math.log(Math.max(random(), Number.EPSILON))) ** 2;
    }
  });
  if (warm) seedCuts(problem, { counts, prior }, random, scorer, restart);
  return { initial: maximize(counts, prior, units, support), prior, hard: null };
}

function decode(
  problem: Problem,
  model: Model,
  emission: Emission,
  hard: FixedKey | null,
  counts: Float64Array,
): Choice[] {
  if (hard && problem.fixed) {
    const units = model.units.length;
    const nullUid = model.nullUnit;
    const sharp = new Float64Array(hard.key.length * units);
    const checked = problem.fixed.english
      ? checkLengths(problem.fixed, problem.model, hard.key, counts, problem.fixed.english.conditional) : null;
    const support = Array.from(checked ?? hard.key, (unit, code) => {
      if (nullUid !== null && !checked) {
        const nullMass = counts[code * units + nullUid];
        const unitMass = counts[code * units + unit];
        if (nullMass > unitMass && nullMass > 0.35 * problem.fixed!.counts[code]) {
          sharp[code * units + nullUid] = problem.fixed!.counts[code];
          return Int32Array.of(nullUid);
        }
      }
      sharp[code * units + unit] = problem.fixed!.counts[code];
      return Int32Array.of(unit);
    });
    emission = maximize(sharp, new Float64Array(sharp.length), units, support);
  }
  return viterbi(problem.lattice, model, emission);
}

function trySquarem(
  problem: Problem,
  model: Model,
  base: Emission,
  one: Emission,
  two: Emission,
  damp: Float64Array | null,
): { readonly emission: Emission; readonly accepted: boolean; readonly proposals: number } {
  const n = base.weights.length;
  let rNorm = 0;
  let vNorm = 0;
  const r = new Float64Array(n);
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    r[i] = one.weights[i] - base.weights[i];
    v[i] = (two.weights[i] - one.weights[i]) - r[i];
    rNorm += r[i] * r[i];
    vNorm += v[i] * v[i];
  }
  if (rNorm <= 1e-30 || vNorm <= 1e-30) return { emission: two, accepted: false, proposals: 0 };
  const alpha0 = Math.min(SQUAREM_MAX_ALPHA, Math.max(1, Math.sqrt(rNorm / vNorm)));
  if (alpha0 <= 1 + 1e-12) return { emission: two, accepted: false, proposals: 0 };
  const refObj = scalarObjective(problem.lattice, model, two, damp);
  if (!Number.isFinite(refObj)) return { emission: two, accepted: false, proposals: 0 };
  return extrapolate(problem, model, base, two, damp, { alpha0, r, v, refObj });
}

function extrapolate(
  problem: Problem, model: Model, base: Emission, two: Emission, damp: Float64Array | null,
  trial: { alpha0: number; r: Float64Array; v: Float64Array; refObj: number },
) {
  const { alpha0, r, v, refObj } = trial;
  const n = base.weights.length;
  let alpha = alpha0;
  const raw = new Float64Array(n);
  for (let attempt = 0; attempt < 2; attempt++) {
    for (let i = 0; i < n; i++) raw[i] = base.weights[i] + 2 * alpha * r[i] + alpha * alpha * v[i];
    const cand = maximize(raw, new Float64Array(n), model.units.length, two.support, two.weights);
    const trialObj = scalarObjective(problem.lattice, model, cand, damp);
    if (Number.isFinite(trialObj) && trialObj > refObj + 1e-12 * Math.max(1, Math.abs(refObj))) {
      return { emission: cand, accepted: true, proposals: attempt + 1 };
    }
    alpha = 1 + 0.5 * (alpha - 1);
  }
  return { emission: two, accepted: false, proposals: 2 };
}

// A reading that hardly occurs cannot change the result, so its moves count only in proportion to its use.
function emissionMoves(next: Float64Array, now: Float64Array, counts: Float64Array, units: number): number {
  const used = new Float64Array(units);
  counts.forEach((count, i) => { used[i % units] += count; });
  let worst = 0;
  for (let i = 0; i < next.length; i++) {
    const move = Math.abs(next[i] - now[i]) * Math.min(1, used[i % units]);
    if (move > worst) worst = move;
  }
  return worst;
}

// Span and key reconstruction

interface KeyEntry {
  readonly unit: number;
  /** Share of the votes for this reading. */
  readonly share: number;
  readonly count: number;
}

function mostFrequent(units: readonly string[], votes: ReadonlyMap<number, number>): number {
  const text = (unit: number) => units[unit] === "_" ? "" : units[unit];
  const total = (unit: number) => [...votes].reduce((sum, [other, n]) => text(other) === text(unit) ? sum + n : sum, 0);
  const order = (a: string, b: string) => a < b ? -1 : Number(a > b);
  return [...votes.keys()].sort((a, b) => total(b) - total(a) || order(text(a), text(b))
    || votes.get(b)! - votes.get(a)! || order(units[a], units[b]))[0];
}

/** Give each cipher element the reading that it has most often on the path. An ignored glyph does not vote.
 * Nulls and word breaks vote together as blanks. Blanks win a tie with letters, and a null wins a tie with a break.
 * @example finalKey(units, path).get(code)?.unit
 */
export function finalKey(units: readonly string[], path: readonly Choice[]): Map<number, KeyEntry> {
  const votes = new Map<number, Map<number, number>>();
  for (const { edge, unit } of path) {
    if (unit === IGNORED) continue;
    const row = votes.get(edge.code) ?? new Map<number, number>();
    row.set(unit, (row.get(unit) ?? 0) + 1);
    votes.set(edge.code, row);
  }
  return new Map([...votes].map(([code, row]) => {
    const unit = mostFrequent(units, row);
    const count = [...row.values()].reduce((sum, n) => sum + n, 0);
    return [code, { unit, count, share: row.get(unit)! / count }];
  }));
}

function spanBreaks(problem: Problem, choices: readonly Choice[]): Set<number> {
  if (problem.settings.boundaries === "words") {
    return new Set(choices.flatMap(({ edge }, i) => edge.wordStart ? [i] : []));
  }
  const units = choices.map(({ unit }) => unit === IGNORED ? "" : problem.model.units[unit]);
  const { ignoreRate, spaceUnit } = problem.model;
  if (!ignoreRate || spaceUnit === null) return units.includes("_") ? new Set() : wordBreaks(units, problem.lm.words);
  // The path holds the word spaces. Skip each one beside a cipher element that already reads as a space.
  return new Set(choices.flatMap(({ spaceBefore }, i) => (
    spaceBefore && i > 0 && units[i] !== "_" && units[i - 1] !== "_" ? [i] : [])));
}

function collectSpans(problem: Problem, choices: readonly Choice[], breaks: Set<number>): Span[] {
  let cipherEnd = 0;
  let plainEnd = 0;
  return choices.map(({ edge, unit }, at) => {
    const code = problem.lattice.codes[edge.code];
    const reading = unit === IGNORED ? IGNORED_MARK : problem.model.units[unit];
    const cipherStart = cipherEnd;
    const plainStart = plainEnd;
    cipherEnd += [...code].length;
    plainEnd += [...reading].length;
    const plainGap = breaks.has(at) ? " " : "";
    const cipherBreak = problem.settings.boundaries === "codes" || edge.wordStart;
    return {
      code, reading, cipherStart, cipherEnd, plainStart, plainEnd, plainGap,
      cipherGap: at > 0 && cipherBreak ? " " : "",
    };
  });
}

function keyRows({ model, lattice }: Problem, key: ReadonlyMap<number, KeyEntry>): KeyRow[] {
  return [...key].map(([code, { unit, share, count }]) => ({
    code: lattice.codes[code], reading: model.units[unit], count, probability: share,
  })).sort((a, b) => a.code.localeCompare(b.code));
}

function reconstruct(problem: Problem, path: readonly Choice[]): Reading {
  const key = finalKey(problem.model.units, path);
  const choices = path.map((choice) => (
    { ...choice, unit: choice.unit === IGNORED ? IGNORED : key.get(choice.edge.code)!.unit }));
  const breaks = spanBreaks(problem, choices);
  const spans = collectSpans(problem, choices, breaks);
  return {
    decoded: spans.map(({ plainGap, reading }) => plainGap + reading).join("").replaceAll("_", " "),
    spans, key: keyRows(problem, key), probabilityKind: "agreement",
    wordBreaks: problem.settings.boundaries === "words" ? "supplied"
      : breaks.size || spans.some((span) => span.reading === "_") ? "estimated" : "none",
  };
}

// Progress

interface Iteration {
  model: Model;
  emission: Emission;
  previous: Emission | null;
  objective: number | null;
  stable: number;
  accepted: number;
  proposals: number;
  readonly damping: { tilt: Float64Array; damp: Float64Array } | null;
}

function newIteration(problem: Problem, start: FitStart, index: number): Iteration {
  const size = problem.lattice.occurrences * problem.model.units.length;
  const damping = problem.settings.regularization === "pr1"
    ? { tilt: new Float64Array(size), damp: new Float64Array(size).fill(1) } : null;
  return {
    model: startModel(problem, index), emission: start.initial, previous: null, objective: null,
    stable: 0, accepted: 0, proposals: 0, damping,
  };
}

function startModel({ model, pins }: Problem, index: number): Model {
  if (!model.ignoreRate) return model;
  const markedByClue = [...pins.values()].some((unit) => unit === model.spaceUnit);
  return withMarkRate(model, markedByClue ? 0.5 : MARK_STARTS[index % 2]);
}

function nullProbability(problem: Problem, counts: Float64Array): number {
  const { model, settings } = problem;
  if (model.nullUnit === null || !settings.learnNullFraction) return model.nullProb;
  let nulls = 0;
  for (let i = model.nullUnit; i < counts.length; i += model.units.length) nulls += counts[i];
  const total = counts.reduce((sum, value) => sum + value, 0);
  return total > 0 ? Math.min(settings.maxNullFraction, nulls / total) : model.nullProb;
}

/** Learn which share of the word spaces has a cipher element of its own. */
function markRate({ model }: Iteration, { counts, silent }: ExpectationResult): number {
  if (!model.silent || model.spaceUnit === null) return model.markRate;
  let marked = 0;
  for (let i = model.spaceUnit; i < counts.length; i += model.units.length) marked += counts[i];
  return marked + silent > 0 ? marked / (marked + silent) : model.markRate;
}

function update(
  problem: Problem, state: Iteration, ordinary: Emission, step: number,
): void {
  const { model, emission, previous } = state;
  let next = ordinary;
  if (problem.settings.useSquarem && previous && step % 2 === 0) {
    const trial = trySquarem(problem, model, previous, emission, next, state.damping?.damp ?? null);
    state.accepted += Number(trial.accepted);
    state.proposals += trial.proposals;
    next = trial.emission;
  }
  state.previous = emission;
  state.emission = next;
}

function recordStability(state: Iteration, step: number, worst: number, tolerance: number): void {
  state.stable = step > 4 && worst <= tolerance ? state.stable + 1 : 0;
}

function iterate(
  problem: Problem, start: FitStart, state: Iteration, step: number, floor: Float64Array,
): Completed["metrics"] {
  const { lattice, settings } = problem;
  const { emission, model, damping } = state;
  const units = model.units.length;
  const fit = expectation(lattice, model, emission, damping?.damp ?? null, damping !== null);
  // Seed counts guide the first two SQUAREM pairs. A permanent prior would
  // shift the EM fixed point away from the likelihood used for the KKT test.
  const prior = step <= 4 ? start.prior : floor;
  const ordinary = maximize(fit.counts, prior, units, emission.support, emission.weights);
  const nullFraction = nullProbability(problem, fit.counts);
  const ignoreRate = model.ignoreRate && learnIgnoreRate(fit.ignored, fit.counts);
  const marks = markRate(state, fit);
  const mapResidual = Math.max(
    emissionMoves(ordinary.weights, emission.weights, fit.counts, units), Math.abs(nullFraction - model.nullProb),
    Math.abs(ignoreRate - model.ignoreRate), Math.abs(marks - model.markRate),
  );
  const kktGap = simplexKktGap(emission, fit.gradient, units, lattice.glyphs);
  const dualGap = damping && fit.posterior
    ? pr1Step(lattice, units, damping.tilt, damping.damp, fit.posterior).dualGap : 0;
  const objectiveChange = state.objective === null ? null : Math.abs(fit.objective - state.objective) / lattice.glyphs;
  const worst = Math.max(kktGap, dualGap, mapResidual, objectiveChange ?? Infinity);
  recordStability(state, step, worst, settings.tolerance);
  state.objective = fit.objective;
  const next = { ...withNullProb(problem.model, nullFraction), ignoreRate };
  state.model = model.silent ? withMarkRate(next, marks) : next;
  update(problem, state, ordinary, step);
  return {
    status: state.stable >= STABLE_REQUIRED ? "stationary" : "capped",
    kktGap, dualGap, mapResidual, objectiveChange, nullFraction,
    squaremAccepts: state.accepted, squaremProposals: state.proposals,
  };
}

type Scorer = ReturnType<typeof windowScorer>;

function startFit(problem: Problem, scorer: Scorer | null, index: number): FitStart {
  const random = seededRandom(problem.settings.seed ^ Math.imul(index + 1, 0x9e3779b1));
  if (!problem.fixed || !scorer) return variableStart(problem, random, index, scorer);
  const key = searchFixed(problem.fixed, problem.lm, scorer, problem.lattice.codes.length, random, index);
  return fixedStart(problem, key, random);
}

interface Checkpoint {
  readonly problem: Problem;
  readonly scorer: Scorer | null;
  readonly start: FitStart;
  readonly state: Iteration;
  readonly restart: number;
}

function readingAt(checkpoint: Checkpoint, step: number, metrics: Completed["metrics"]): Completed {
  const { problem, scorer, start, state, restart } = checkpoint;
  const fit = expectation(problem.lattice, state.model, state.emission, state.damping?.damp ?? null);
  const hard = start.hard && scorer && problem.fixed
    ? refineFixed(problem.fixed, problem.lm, scorer, start.hard, fit.counts) : null;
  const path = decode(problem, state.model, state.emission, hard, fit.counts);
  return {
    restart, step, objective: fit.objective, reading: reconstruct(problem, path), activeContexts: problem.model.states,
    metrics: problem.fixed?.english ? { ...metrics, englishKeySearch: true } : metrics,
  };
}

type Preview = (result: Completed) => void;
type Search = (restart: number, report: (step: number) => void, preview?: Preview) => Completed;

function fitRestart(
  problem: Problem, scorer: Scorer | null, restart: number, report: (step: number) => void, preview?: Preview,
): Completed {
  const start = startFit(problem, scorer, restart - 1);
  const state = newIteration(problem, start, restart - 1);
  const checkpoint = { problem, scorer, start, state, restart };
  let nextPreview = performance.now() + 900;
  // A tiny floor keeps unused columns reachable after extrapolation.
  const floor = new Float64Array(start.prior.length).fill(1e-13);
  let step = 0;
  let metrics: Completed["metrics"];
  do {
    metrics = iterate(problem, start, state, ++step, floor);
    report(step);
    if (step >= problem.settings.steps || metrics.status === "stationary") break;
    if (preview && step >= 4 && performance.now() >= nextPreview) {
      preview(readingAt(checkpoint, step, metrics));
      nextPreview = performance.now() + 2_500;
    }
  } while (true);
  return readingAt(checkpoint, step, metrics);
}

/** Compile the language model and lattice once for all starts assigned to a worker.
 * @example const runStart = createSearch(input)
 */
export function createSearch(input: SolveInput): Search {
  const problem = prepare(input);
  const scorer = problem.fixed?.english?.joint
    ?? (problem.fixed || problem.warm.length ? windowScorer(problem.lm) : null);
  return (restart, report, preview) => fitRestart(problem, scorer, restart, report, preview);
}

/** Run a reproducible serial search with the same seeds as the worker pool.
 * @example solve(input).reading?.decoded
 */
export function solve(input: SolveInput, onProgress?: (progress: Progress) => void): Progress {
  const started = performance.now();
  const search = createSearch(input);
  const { restarts, steps } = input.settings;
  const results: Completed[] = [];
  for (let restart = 1; restart <= restarts; restart++) {
    results.push(search(restart, (step) => {
      const fraction = (restart - 1 + step / steps) / restarts;
      onProgress?.(snapshot(input.settings, results, fraction, performance.now() - started));
    }));
  }
  return snapshot(input.settings, results, 1, performance.now() - started);
}
