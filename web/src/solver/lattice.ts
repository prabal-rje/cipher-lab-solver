// Infer variable-width substitutions with scaled Float64 forward-backward, PR1, KKT, nulls, and Viterbi.
// Map: cipher lattice, reading transitions, expectation/objective/Viterbi passes, PR1/KKT, emissions.

import type { LanguageModel } from "./language-model.ts";
import type { Settings } from "./types.ts";

// Cipher lattice

export interface Edge {
  readonly end: number;
  readonly code: number;
  readonly occ: number;
  readonly cutWeight?: number;
  readonly wordStart?: boolean;
}

export interface Lattice {
  readonly codes: readonly string[];
  readonly edges: readonly (readonly Edge[])[];
  readonly glyphs: number;
  readonly occurrences: number;
  readonly codeOccurrences: readonly Int32Array[];
}

interface Token {
  readonly glyphs: string[];
}

function tokenList(ciphertext: string, settings: Settings): Token[] {
  const parts = ciphertext.match(/\S+/gu) ?? [];
  if (settings.boundaries === "hidden") return [{ glyphs: [...parts.join("")] }];
  return parts.map((part) => ({ glyphs: [...part] }));
}

function indexOccurrences(edges: readonly (readonly Edge[])[], codeCount: number): {
  readonly edges: Edge[][];
  readonly occurrences: number;
  readonly codeOccurrences: Int32Array[];
} {
  const byCode: number[][] = Array.from({ length: codeCount }, () => []);
  let occ = 0;
  const indexed = edges.map((row) => row.map((edge) => {
    const id = occ++;
    byCode[edge.code].push(id);
    return { ...edge, occ: id };
  }));
  return {
    edges: indexed,
    occurrences: occ,
    codeOccurrences: byCode.map((list) => Int32Array.from(list)),
  };
}

/** Build every allowed code edge, respecting the supplied boundaries.
 * @example buildLattice("01", settings).edges
 */
export function buildLattice(ciphertext: string, settings: Settings): Lattice {
  const codes = new Map<string, number>();
  const rawEdges: Edge[][] = [];
  const tokens = tokenList(ciphertext, settings);
  for (const { glyphs } of tokens) {
    if (settings.boundaries === "codes") {
      rawEdges.push([{ code: codeId(codes, glyphs.join("")), end: rawEdges.length + 1, occ: 0 }]);
      continue;
    }
    addEdges(rawEdges, codes, glyphs, settings.maxCodeWidth);
  }
  const { edges, occurrences, codeOccurrences } = indexOccurrences(rawEdges, codes.size);
  return {
    codes: [...codes.keys()],
    edges,
    glyphs: edges.length,
    occurrences,
    codeOccurrences,
  };
}

function codeId(codes: Map<string, number>, code: string): number {
  const existing = codes.get(code);
  if (existing !== undefined) return existing;
  const id = codes.size;
  codes.set(code, id);
  return id;
}

function addEdges(
  edges: Edge[][], codes: Map<string, number>, glyphs: string[], maximum: number,
): void {
  const base = edges.length;
  for (let start = 0; start < glyphs.length; start++) {
    const outgoing: Edge[] = [];
    let code = "";
    for (let end = start + 1; end <= Math.min(start + maximum, glyphs.length); end++) {
      code += glyphs[end - 1];
      outgoing.push({
        end: base + end,
        wordStart: base > 0 && start === 0,
        code: codeId(codes, code),
        occ: 0,
      });
    }
    edges.push(outgoing);
  }
}

// Reading transitions

interface TransitionTable {
  readonly next: Int32Array;
  readonly probability: Float64Array;
}

interface Transitions extends TransitionTable {
  readonly logProbability: Float64Array;
}

export interface Model {
  readonly states: number;
  readonly units: readonly string[];
  readonly nullUnit: number | null;
  readonly nullProb: number;
  readonly within: Transitions;
}

function compile(
  lm: LanguageModel,
  units: readonly string[],
  allowNulls: boolean,
  nullPrior: number,
): TransitionTable {
  const totalUnits = units.length + (allowNulls ? 1 : 0);
  const next = new Int32Array(lm.histories * totalUnits);
  const probability = new Float64Array(next.length);
  const sequences = units.map((unit) => [...unit].map((letter) => lm.letterIds.get(letter)!));
  const keep = allowNulls ? 1 - nullPrior : 1;
  for (let state = 0; state < lm.histories; state++) {
    sequences.forEach((chars, unit) => {
      let following = state;
      let weight = 1;
      for (const letter of chars) {
        const cell = following * lm.alphabet.length + letter;
        weight *= lm.probability[cell];
        following = lm.next[cell];
      }
      const cell = state * totalUnits + unit;
      probability[cell] = weight * keep;
      next[cell] = following;
    });
    if (allowNulls) {
      const nullCell = state * totalUnits + units.length;
      probability[nullCell] = nullPrior;
      next[nullCell] = state;
    }
  }
  return { next, probability };
}

function normalizeUnits(
  within: TransitionTable,
  realUnits: number,
  totalUnits: number,
  allowNulls: boolean,
  nullPrior: number,
): void {
  const keep = allowNulls ? 1 - nullPrior : 1;
  for (let base = 0; base < within.probability.length; base += totalUnits) {
    let total = 0;
    for (let offset = 0; offset < realUnits; offset++) total += within.probability[base + offset];
    if (total <= 0) continue;
    const scale = keep / total;
    for (let offset = 0; offset < realUnits; offset++) {
      within.probability[base + offset] *= scale;
    }
  }
}

function withLog(table: TransitionTable): Transitions {
  return { ...table, logProbability: table.probability.map(Math.log) };
}

/** Compile the LM contribution of each reading, including optional context-preserving nulls.
 * @example compileModel(model, ["a", "b"], true).nullUnit // 2
 */
export function compileModel(
  lm: LanguageModel,
  units: readonly string[],
  allowNulls = false,
  nullPrior = 0.05,
): Model {
  const within = compile(lm, units, allowNulls, nullPrior);
  const totalUnits = units.length + (allowNulls ? 1 : 0);
  if (units.some((unit) => [...unit].length > 1)) {
    normalizeUnits(within, units.length, totalUnits, allowNulls, nullPrior);
  }
  const allUnits = allowNulls ? [...units, ""] : units;
  return {
    states: lm.histories,
    units: allUnits,
    nullUnit: allowNulls ? units.length : null,
    nullProb: allowNulls ? nullPrior : 0,
    within: withLog(within),
  };
}

function rescaleTable(
  table: Transitions,
  units: number,
  nullUnit: number,
  baseNull: number,
  nextNull: number,
): Transitions {
  const sReal = (1 - nextNull) / (1 - baseNull);
  const probability = new Float64Array(table.probability.length);
  for (let base = 0; base < probability.length; base += units) {
    for (let u = 0; u < units; u++) {
      probability[base + u] = u === nullUnit ? nextNull : table.probability[base + u] * sReal;
    }
  }
  return { next: table.next, probability, logProbability: probability.map(Math.log) };
}

/** Return a copy of a null-enabled model reweighted to a learned null probability in [0, 1).
 * @example withNullProb(model, 0.1).nullProb
 */
export function withNullProb(baseModel: Model, nextNullProb: number): Model {
  if (baseModel.nullUnit === null || nextNullProb === baseModel.nullProb) return baseModel;
  const units = baseModel.units.length;
  return {
    ...baseModel,
    nullProb: nextNullProb,
    within: rescaleTable(baseModel.within, units, baseModel.nullUnit, baseModel.nullProb, nextNullProb),
  };
}

export interface Emission {
  readonly weights: Float64Array;
  readonly support: readonly Int32Array[];
}

interface Pass {
  readonly alpha: Float64Array;
  readonly scale: Float64Array;
}

function advance(
  row: Float64Array, target: Float64Array, weight: number,
  model: Model, edge: Edge, emission: Emission, damp: Float64Array | null,
): void {
  const { probability, next } = model.within;
  const units = model.units.length;
  const start = edge.code * units;
  const occBase = edge.occ * units;
  const candidates = emission.support[edge.code];
  for (let state = 0; state < row.length; state++) {
    const mass = row[state] * weight;
    if (mass === 0) continue;
    const base = state * units;
    for (let i = 0; i < candidates.length; i++) {
      const unit = candidates[i];
      const cell = base + unit;
      const factor = damp ? damp[occBase + unit] : 1;
      target[next[cell]] += mass * probability[cell] * emission.weights[start + unit] * factor;
    }
  }
}

function normalize(row: Float64Array): number {
  let total = 0;
  for (let i = 0; i < row.length; i++) total += row[i];
  if (total <= 0 || !Number.isFinite(total)) throw new Error("No finite path through the cipher.");
  for (let index = 0; index < row.length; index++) row[index] /= total;
  return Math.log(total);
}

function forward(
  lattice: Lattice, model: Model, emission: Emission, damp: Float64Array | null,
): Pass {
  const scale = new Float64Array(lattice.edges.length + 1).fill(-Infinity);
  const alpha = new Float64Array(scale.length * model.states);
  const rowAt = (position: number) => alpha.subarray(position * model.states, (position + 1) * model.states);
  scale[0] = 0;
  alpha[0] = 1;
  for (let position = 0; position < scale.length; position++) {
    const row = rowAt(position);
    scale[position] += normalize(row);
    for (const edge of lattice.edges[position] ?? []) {
      const target = rowAt(edge.end);
      const sharedScale = Math.max(scale[edge.end], scale[position]);
      if (scale[edge.end] !== sharedScale) {
        // On the first visit this row already contains zeroes.
        if (scale[edge.end] !== -Infinity) {
          const factor = Math.exp(scale[edge.end] - sharedScale);
          for (let i = 0; i < target.length; i++) target[i] *= factor;
        }
        scale[edge.end] = sharedScale;
      }
      const edgeWeight = edge.cutWeight ?? 1;
      advance(row, target, edgeWeight * Math.exp(scale[position] - sharedScale), model, edge, emission, damp);
    }
  }
  return { alpha, scale };
}

function accumulate(
  pass: Pass, beta: Float64Array, counts: Float64Array, gradient: Float64Array,
  posterior: Float64Array | null, model: Model, emission: Emission,
  damp: Float64Array | null, position: number, edge: Edge,
): void {
  const ratios = (edge.cutWeight ?? 1) * Math.exp(pass.scale[position] - pass.scale[edge.end]);
  const { probability, next } = model.within;
  const units = model.units.length;
  const start = edge.code * units;
  const occBase = edge.occ * units;
  const here = position * model.states;
  const there = edge.end * model.states;
  const candidates = emission.support[edge.code];
  for (let state = 0; state < model.states; state++) {
    const a = pass.alpha[here + state];
    if (a === 0) continue;
    const base = state * units;
    for (let i = 0; i < candidates.length; i++) {
      const unit = candidates[i];
      const cell = base + unit;
      const factor = damp ? damp[occBase + unit] : 1;
      const pre = probability[cell] * factor * beta[there + next[cell]] * ratios;
      const mass = pre * emission.weights[start + unit];
      beta[here + state] += mass;
      const postInc = a * mass;
      counts[start + unit] += postInc;
      gradient[start + unit] += a * pre;
      if (posterior) posterior[occBase + unit] += postInc;
    }
  }
}

export interface ExpectationResult {
  readonly counts: Float64Array;
  readonly gradient: Float64Array;
  readonly posterior: Float64Array | null;
  readonly objective: number;
}

/** Exact expected counts, pre-emission gradient, optional occurrence posteriors, and log-likelihood.
 * @example expectation(lattice, model, emission).counts
 */
export function expectation(
  lattice: Lattice, model: Model, emission: Emission,
  damp: Float64Array | null = null, wantPosterior = false,
): ExpectationResult {
  const pass = forward(lattice, model, emission, damp);
  const beta = new Float64Array(pass.alpha.length);
  beta.fill(1, lattice.edges.length * model.states);
  const counts = new Float64Array(emission.weights.length);
  const gradient = new Float64Array(emission.weights.length);
  const posterior = wantPosterior ? new Float64Array(lattice.occurrences * model.units.length) : null;
  for (let position = lattice.edges.length - 1; position >= 0; position--) {
    for (const edge of lattice.edges[position]) {
      accumulate(pass, beta, counts, gradient, posterior, model, emission, damp, position, edge);
    }
  }
  return { counts, gradient, posterior, objective: pass.scale[lattice.edges.length] };
}

/** Fast forward-only log-likelihood probe used by safeguarded SQUAREM trials.
 * @example scalarObjective(lattice, model, emission)
 */
export function scalarObjective(
  lattice: Lattice, model: Model, emission: Emission, damp: Float64Array | null = null,
): number {
  try {
    return forward(lattice, model, emission, damp).scale[lattice.edges.length];
  } catch {
    return -Infinity;
  }
}

// PR1 damped simplex projection and KKT directional gap

function projectSimplexCap(values: number[], sigma: number): number[] {
  const k = values.length;
  if (k === 0) return [];
  const sorted = [...values].sort((a, b) => b - a);
  let sum = 0;
  let tau = sorted[0] - sigma;
  for (let i = 0; i < k; i++) {
    sum += sorted[i];
    const candidate = (sum - sigma) / (i + 1);
    if (i + 1 === k || candidate >= sorted[i + 1]) {
      tau = candidate;
      break;
    }
  }
  return values.map((v) => Math.max(0, v - tau));
}

interface Projection {
  readonly tilt: Float64Array;
  readonly damp: Float64Array;
  readonly posterior: Float64Array;
  readonly sigma: number;
  readonly units: number;
}

function projectColumn(occurrences: Int32Array, unit: number, state: Projection): number {
  const { units, sigma, tilt, damp, posterior } = state;
  const logits: number[] = [];
  let maximum = 0;
  let dot = 0;
  for (const occ of occurrences) {
    const index = occ * units + unit;
    const q = posterior[index];
    maximum = Math.max(q, maximum);
    dot += tilt[index] * q;
    if (q <= 1e-15) continue;
    const bounded = Math.min(1 - 1e-15, q);
    logits.push(Math.log(bounded / (1 - bounded)) + tilt[index]);
  }
  const targets = projectSimplexCap(logits, sigma);
  let next = 0;
  for (const occ of occurrences) {
    const index = occ * units + unit;
    const target = posterior[index] > 1e-15 ? targets[next++] : 0;
    tilt[index] = 0.5 * (tilt[index] + target);
    damp[index] = Math.exp(-tilt[index]);
  }
  return Math.max(0, sigma * maximum - dot);
}

/** Apply a damped PR1 projection and return the per-glyph dual gap.
 * @example pr1Step(lattice, units, tilt, damp, posterior).dualGap
 */
export function pr1Step(
  lattice: Lattice, units: number, tilt: Float64Array, damp: Float64Array, posterior: Float64Array,
): { readonly dualGap: number } {
  const state = { units, tilt, damp, posterior, sigma: Math.log(Math.max(2, units)) };
  let dualSum = 0;
  for (const occurrences of lattice.codeOccurrences) {
    for (let u = 0; u < units; u++) dualSum += projectColumn(occurrences, u, state);
  }
  return { dualGap: dualSum / Math.max(1, lattice.glyphs) };
}

/** Exact per-glyph simplex KKT directional gap across all reading units.
 * @example simplexKktGap(emission, gradient, units, glyphs)
 */
export function simplexKktGap(
  emission: Emission, gradient: Float64Array, units: number, glyphs: number,
): number {
  const maxG = new Float64Array(units).fill(-Infinity);
  const expG = new Float64Array(units);
  emission.support.forEach((candidates, code) => {
    const base = code * units;
    for (const unit of candidates) {
      const g = gradient[base + unit];
      if (g > maxG[unit]) maxG[unit] = g;
      expG[unit] += emission.weights[base + unit] * g;
    }
  });
  let worst = 0;
  for (let u = 0; u < units; u++) {
    if (!Number.isFinite(maxG[u])) continue;
    const gap = Math.max(0, maxG[u] - expG[u]) / Math.max(1, glyphs);
    if (gap > worst) worst = gap;
  }
  return worst;
}

export interface Choice {
  readonly edge: Edge;
  readonly unit: number;
}

interface BestPaths {
  readonly score: Float64Array;
  readonly previous: Int32Array;
  readonly edge: Int32Array;
  readonly unit: Int32Array;
}

function bestEdges(
  paths: BestPaths, model: Model, logWeights: Float64Array, support: Emission["support"],
  position: number, edge: Edge,
): void {
  const { next, logProbability } = model.within;
  const units = model.units.length;
  const edgeScore = Math.log(edge.cutWeight ?? 1);
  for (let state = 0; state < model.states; state++) {
    const parent = position * model.states + state;
    if (paths.score[parent] === -Infinity) continue;
    for (const unit of support[edge.code]) {
      const cell = state * units + unit;
      const child = edge.end * model.states + next[cell];
      const score = paths.score[parent] + logProbability[cell] + logWeights[edge.code * units + unit] + edgeScore;
      if (score <= paths.score[child]) continue;
      paths.score[child] = score;
      paths.previous[child] = parent;
      paths.edge[child] = edge.occ;
      paths.unit[child] = unit;
    }
  }
}

/** Decode the highest-probability complete path, including code widths and readings.
 * @example viterbi(lattice, model, emission).length
 */
export function viterbi(lattice: Lattice, model: Model, emission: Emission): Choice[] {
  const end = lattice.edges.length * model.states;
  const size = end + model.states;
  const paths: BestPaths = {
    score: new Float64Array(size).fill(-Infinity),
    previous: new Int32Array(size),
    edge: new Int32Array(size).fill(-1),
    unit: new Int32Array(size),
  };
  const logWeights = emission.weights.map(Math.log);
  paths.score[0] = 0;
  lattice.edges.forEach((edges, position) => {
    for (const edge of edges) bestEdges(paths, model, logWeights, emission.support, position, edge);
  });
  let best = end;
  for (let index = end + 1; index < size; index++) {
    if (paths.score[index] > paths.score[best]) best = index;
  }
  const reading: Choice[] = [];
  const edges = lattice.edges.flat();
  for (let current = best; current > 0; current = paths.previous[current]) {
    const edge = edges[paths.edge[current]];
    if (!edge) throw new Error("No complete decoding path.");
    reading.push({ edge, unit: paths.unit[current] });
  }
  return reading.reverse();
}

// Emissions

/** Normalize expected counts by reading so each column is a distribution over codes.
 * @example maximize(counts, prior, units, support).weights
 */
export function maximize(
  counts: Float64Array, prior: Float64Array, units: number, support: Emission["support"],
  fallback?: Float64Array,
): Emission {
  const weights = new Float64Array(counts.length);
  const totals = new Float64Array(units);
  support.forEach((candidates, code) => {
    for (const unit of candidates) {
      const index = code * units + unit;
      weights[index] = Math.max(0, counts[index] + prior[index]);
      totals[unit] += weights[index];
    }
  });
  support.forEach((candidates, code) => {
    for (const unit of candidates) {
      const index = code * units + unit;
      weights[index] = totals[unit] > 0 ? weights[index] / totals[unit] : (fallback ? fallback[index] : 0);
    }
  });
  return { weights, support };
}
