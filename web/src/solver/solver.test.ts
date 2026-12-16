// Verify cold-start recovery and compare exact inference with an enumerated tiny lattice.

import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { shipboardExamples } from "../data/presets.ts";
import { ORDERS, prepare, TIERS } from "../lib/input.ts";
import { trainLanguage } from "./language-model.ts";
import { buildLattice, compileModel, expectation, viterbi, withNullProb } from "./lattice.ts";
import { createSearch, solve } from "./solver.ts";
import { browserPlan } from "./workload.ts";
import { DEFAULT_SETTINGS } from "./types.ts";

const example = (name: string) => readFileSync(new URL(`../../../examples/${name}.txt`, import.meta.url), "utf8").trim();
const reference = example("reference");
const ciphertext = example("note");
const note = { ciphertext, reference, settings: DEFAULT_SETTINGS, clues: {} };
const truth = "meet me at the east mast at ten meet me at the mast at ten";

test("a cold fit finds the note, its alignment, its key and a score per start", () => {
  const events: number[] = [];
  const fit = solve(note, (progress) => events.push(progress.progress ?? -1));
  assert.ok(!reference.includes(truth));
  assert.equal(fit.device, "browser");
  assert.equal(fit.progress, 1);
  assert.ok(events.length > 0 && events.every((n, i) => !i || n > events[i - 1]));
  const { reading, diagnostics, trace } = fit;
  assert.ok(reading && diagnostics);
  assert.equal(reading.decoded, truth);
  assert.equal(reading.spans.map((span) => span.code).join(""), ciphertext);
  assert.equal(reading.spans.at(-1)?.cipherEnd, ciphertext.length);
  assert.equal(reading.key.reduce((count, row) => count + row.count, 0), reading.spans.length);
  assert.equal(reading.key.find((row) => row.code === "23")?.reading, "_");
  assert.equal(trace.length, DEFAULT_SETTINGS.restarts);
  assert.ok(trace.every((row) => Number.isFinite(row.objective)));
  assert.equal(fit.objective, Math.max(...trace.map((row) => row.objective)));
  assert.equal(fit.objective, trace[diagnostics.selectedStart - 1].objective);
  assert.equal(fit.bitsPerGlyph, null);
  assert.equal(diagnostics.useSquarem, true);
  assert.equal(diagnostics.status, "stationary");
  assert.ok(diagnostics.stationaryStarts > 0 && fit.step < DEFAULT_SETTINGS.steps);
  assert.ok(diagnostics.kktGap !== null && diagnostics.kktGap <= DEFAULT_SETTINGS.tolerance);
  assert.ok(diagnostics.squaremAccepts > 0 && diagnostics.squaremAccepts <= diagnostics.squaremProposals);
});

test("With clues decodes the homophones without supplied boundaries", () => {
  const { clues, codes } = shipboardExamples(ciphertext);
  assert.equal(clues.ciphertext, codes.ciphertext.replaceAll(" ", ""));
  const settings = { ...DEFAULT_SETTINGS, boundaries: clues.boundaries };
  const input = prepare({ ...clues, reference, settings });
  assert.deepEqual(input.clues, { "17": "m", "59": "t", "23": "_" });
  assert.equal(solve(input).reading?.decoded, truth);
});

test("the model honors every history budget and order, with no acceleration when disabled", () => {
  const corpus = Array.from({ length: 5200 }, (_, i) => String.fromCharCode(97 + (i ** 3 % 997) % 26)).join("");
  for (const { value } of TIERS) {
    for (const lmOrder of ORDERS) {
      const settings = { ...DEFAULT_SETTINGS, charContexts: value, lmOrder, useSquarem: false, steps: 2, restarts: 1 };
      const fit = solve({ ...note, ciphertext: "0123456", reference: corpus, settings });
      const diag = fit.diagnostics;
      assert.ok(diag && diag.activeContexts <= value);
      assert.equal(diag.lmOrder, lmOrder);
      assert.equal(diag.charContexts, value);
      if (lmOrder === 6) assert.equal(diag.activeContexts, value);
      if (lmOrder === 2) assert.equal(diag.activeContexts, 27);
      assert.equal(diag.squaremProposals, 0);
      assert.equal(diag.squaremAccepts, 0);
    }
  }
});

test("supplied boundaries keep homophones, nulls and multi-letter clues distinct", () => {
  const settings = { ...DEFAULT_SETTINGS, boundaries: "codes" as const, maxPlainWidth: 2, steps: 3, restarts: 1 };
  const clues = { "1": "m", "2": "e", "3": "e", "4": "", "5": "_", "6": "at" };
  const input = { ciphertext: "1 2 3 4 5 6", reference, clues, settings };
  const result = solve(input);
  assert.equal(result.reading?.decoded, "mee at");
  assert.deepEqual(result.reading?.spans.map((span) => span.reading), Object.values(clues));
  assert.throws(() => solve({ ...input, settings: { ...settings, allowNulls: false } }), /null/);
  assert.throws(() => solve({ ...input, clues: { x: "t" } }), /clue/);
});

test("large searches fail before allocating the forward and backward matrices", () => {
  assert.throws(() => solve({ ...note, ciphertext: "01".repeat(11000) }), /8,192/);
});

test("supplied names and single Unicode symbols give the same 408-position fit", () => {
  const ids = Array.from({ length: 408 }, (_, i) => i % 54);
  const tokens = ids.map((id) => `Z${String(id).padStart(2, "0")}`);
  const symbols = ids.map((id) => String.fromCodePoint(0x1f300 + id));
  const full = readFileSync(new URL("../data/references/en.txt", import.meta.url), "utf8");
  for (const maxPlainWidth of [1, 2]) {
    const settings = { ...DEFAULT_SETTINGS, maxCodeWidth: 1, maxPlainWidth };
    const named = { ...settings, boundaries: "codes" as const };
    const plan = browserPlan(tokens.join(" "), full.length, named);
    assert.equal(plan.positions, 408);
    assert.deepEqual(plan, browserPlan(symbols.join(""), full.length, settings));
    assert.deepEqual(plan.preset, { charContexts: 256, restarts: 8, steps: 60 });
    assert.equal(browserPlan(tokens.join(" "), full.length, { ...named, ...plan.preset }).preset, null);
    const run = (text: string, options: typeof settings) => solve({
      reference, ciphertext: text, clues: {}, settings: { ...options, restarts: 1, steps: 2 },
    });
    const result = run(tokens.join(" "), named);
    const raw = run(symbols.join(""), settings);
    assert.equal(result.reading?.decoded, raw.reading?.decoded);
    assert.deepEqual(result.trace, raw.trace);
    assert.equal(result.reading?.key.length, 54);
    assert.deepEqual(result.reading?.spans.map((s) => s.code), tokens);
    assert.deepEqual(raw.reading?.spans.map((s) => s.code), symbols);
    assert.doesNotThrow(() => createSearch({
      ciphertext: tokens.join(" "), reference: full, settings: named, clues: {},
    }));
  }
});

test("an unseen English note with several symbols per letter needs no known readings", () => {
  const text = "The coach from the city arrived at noon with two passengers and a letter for my brother. "
    + "Neither of the gentlemen had ever seen the sea. They stood still at the top of the hill and "
    + "looked down at the white sails that came and went across the bay. The younger one asked "
    + "whether there was time to visit the ships before dinner. We told him the boats would be "
    + "waiting on the sand until the tide turned. He promised to return with a little news from the captain.";
  const expected = text.toLowerCase().replace(/[^a-z]/g, "");
  const tally = new Map<string, number>();
  const tokens = [...expected].map((letter) => {
    const count = tally.get(letter) ?? 0;
    tally.set(letter, count + 1);
    const variety = "et".includes(letter) ? 4 : "aoisnrh".includes(letter) ? 3 : "ldcumf".includes(letter) ? 2 : 1;
    return "code" + letter.charCodeAt(0) + "x" + count % variety;
  });
  const reference = readFileSync(new URL("../data/references/en.txt", import.meta.url), "utf8");
  const settings = { ...DEFAULT_SETTINGS, boundaries: "codes", charContexts: 256, steps: 8, restarts: 1 } as const;
  const request = { ciphertext: tokens.join(" "), reference, settings, clues: {} };
  const fit = solve({ ...request, builtinEnglish: true });
  assert.equal(fit.diagnostics?.englishKeySearch, true);
  assert.equal(fit.reading?.spans.length, expected.length);
  const matches = fit.reading?.spans.filter((span, i) => span.reading === expected[i]).length ?? 0;
  assert.ok(matches >= 0.9 * expected.length);
  assert.equal(solve(request).diagnostics?.englishKeySearch, undefined);
});

test("two thousand positions fit at the largest context tier regardless of total iterations", () => {
  const settings = { ...DEFAULT_SETTINGS, charContexts: 2048, maxCodeWidth: 4, restarts: 24 } as const;
  const reference = readFileSync(new URL("../data/references/en.txt", import.meta.url), "utf8");
  const ciphertext = Array.from({ length: 2_000 }, (_, i) => String.fromCodePoint(0x4e00 + i)).join("");
  assert.doesNotThrow(() => createSearch({ ciphertext, reference, settings, clues: {} }));
  const plan = browserPlan(ciphertext, reference.length, { ...settings, steps: 12, restarts: 7 });
  assert.deepEqual(plan.preset, { charContexts: 256, steps: 12, restarts: 7 });
});

test("exact inference includes both cuts and multi-letter readings", () => {
  const lattice = buildLattice("01", { ...DEFAULT_SETTINGS, maxCodeWidth: 2 });
  const lm = trainLanguage("a baba a a ba ba", false, 3);
  const model = compileModel(lm, ["a", "ba"]);
  const emission = {
    support: lattice.codes.map(() => Int32Array.of(0, 1)),
    weights: Float64Array.of(0.2, 0.3, 0.4, 0.5, 0.4, 0.2),
  };
  const paths: { mass: number; cells: number[] }[] = [];
  const { probability, next } = model.within;
  assert.ok(Math.abs(probability[0] + probability[1] - 1) < 1e-12);
  for (let first = 0; first < 2; first++) {
    paths.push({ mass: probability[first] * emission.weights[2 + first], cells: [2 + first] });
    for (let last = 0; last < 2; last++) {
      const mass = probability[first] * emission.weights[first]
        * probability[next[first] * 2 + last] * emission.weights[4 + last];
      paths.push({ mass, cells: [first, 4 + last] });
    }
  }
  const total = paths.reduce((sum, path) => sum + path.mass, 0);
  const fit = expectation(lattice, model, emission);
  assert.ok(Math.abs(Math.exp(fit.objective) - total) < 1e-12);
  fit.counts.forEach((count, index) => {
    const expected = paths.reduce((sum, path) => sum + (path.cells.includes(index) ? path.mass : 0), 0);
    assert.ok(Math.abs(count - expected / total) < 1e-12);
  });
  const best = paths.sort((a, b) => b.mass - a.mass)[0];
  assert.deepEqual(viterbi(lattice, model, emission).map(({ edge, unit }) => edge.code * 2 + unit), best.cells);
});

test("nulls preserve context and stochastic rows across the full range", () => {
  const lm = trainLanguage("ab ba ab ba ab ab ba ba ab ba", false, 3);
  const model = compileModel(lm, ["a", "b"], true, 0.1);
  assert.deepEqual(model.units, ["a", "b", ""]);
  assert.equal(model.nullUnit, 2);
  for (const p of [0, 0.1, 0.5]) {
    const rw = withNullProb(model, p);
    assert.equal(rw.nullProb, p);
    for (let s = 0; s < rw.states; s++) {
      const base = s * 3;
      const rowSum = rw.within.probability[base] + rw.within.probability[base + 1] + rw.within.probability[base + 2];
      assert.ok(Math.abs(rowSum - 1) < 1e-12);
      assert.ok(Math.abs(rw.within.probability[base + 2] - p) < 1e-12);
      assert.equal(rw.within.next[base + 2], s);
    }
  }
});

test("supplied word breaks constrain the lattice, including uneven words", () => {
  const settings = { ...DEFAULT_SETTINGS, boundaries: "words" as const, restarts: 1, steps: 2 };
  const ciphertext = "1 023 10";
  const lattice = buildLattice(ciphertext, settings);
  assert.equal(lattice.edges[0].length, 1);
  assert.equal(lattice.edges[3].length, 1);
  const clues = { "1": "α", "0": "β", "2": "β", "3": "α" };
  const reading = solve({ reference: "αβ βα αβ βα", settings: { ...settings, maxCodeWidth: 1 }, clues, ciphertext }).reading;
  assert.equal(reading?.decoded, "α ββα αβ");
  assert.equal(reading.wordBreaks, "supplied");
  assert.equal(reading.spans.map((s) => s.cipherGap + s.code).join(""), ciphertext);
  assert.equal(solve({ reference, settings, clues: {}, ciphertext }).reading?.wordBreaks, "supplied");
});
