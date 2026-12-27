// Verify cold-start recovery and compare exact inference with an enumerated tiny lattice.

import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { normalizeReference } from "../data/languages.ts";
import { NEWSPAPER_PUZZLE, shipboardExamples } from "../data/presets.ts";
import { ORDERS, prepare, TIERS } from "../lib/input.ts";
import { singleSpaces, trainLanguage } from "./language-model.ts";
import {
  buildLattice, compileModel, expectation, IGNORED, learnIgnoreRate, viterbi, withMarkRate, withNullProb,
} from "./lattice.ts";
import { createSearch, finalKey, solve } from "./solver.ts";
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

test("a wrong glyph in the note is ignored and stays out of the key", () => {
  const noisy = ciphertext.slice(0, 40) + "x" + ciphertext.slice(40);
  // One start that finds the note is enough here.
  const { reading } = createSearch({ ...note, ciphertext: noisy })(4, () => {});
  assert.equal(reading.decoded.replaceAll("#", ""), truth);
  assert.deepEqual(reading.spans.filter((span) => span.reading === "#").map((span) => span.code), ["x"]);
  assert.equal(reading.spans.map((span) => span.code).join(""), noisy);
  assert.ok(reading.key.every((row) => row.code !== "x" && row.reading !== "#"));
});

test("every occurrence of an element shows its most frequent reading", () => {
  const elements = ciphertext.match(/../g)!.join(" ");
  for (const [text, boundaries] of [[ciphertext, "hidden"], [elements, "codes"]] as const) {
    // After five updates, this start still reads some elements in more than one way.
    const settings = { ...DEFAULT_SETTINGS, boundaries, steps: 5 };
    const { reading } = createSearch({ ...note, ciphertext: text, settings })(2, () => {});
    assert.ok(reading.key.some((row) => row.probability < 1));
    for (const row of reading.key) {
      const shown = reading.spans.filter((span) => span.code === row.code && span.reading !== "#");
      assert.deepEqual(shown.map((span) => span.reading), Array(row.count).fill(row.reading));
    }
  }
});

test("blanks vote together and win a tie with letters", () => {
  const units = ["b", "a", "_", ""];
  // "0" stands for a null and "#" for an ignored glyph.
  const key = (votes: string) => finalKey(units, [...votes].map((vote, at) => ({
    edge: { code: 7, end: at + 1, occ: at }, unit: vote === "#" ? IGNORED : units.indexOf(vote === "0" ? "" : vote),
  }))).get(7);
  for (const [votes, reading, share] of [
    ["babaa", "a", 3 / 5], ["ba", "a", 1 / 2], ["bb_0", "", 1 / 4], ["bbb_0", "b", 3 / 5], ["aa__0", "_", 2 / 5],
    ["#b#", "b", 1],
  ] as const) {
    assert.deepEqual(key(votes), { unit: units.indexOf(reading), share, count: votes.replaceAll("#", "").length }, votes);
  }
  assert.equal(key("##"), undefined);
});

test("supplied elements and single-glyph elements are never ignored", () => {
  const text = "themenmeetmexatseathemastatten";
  const settings = { ...DEFAULT_SETTINGS, restarts: 1, steps: 8 };
  for (const input of [
    { ciphertext: [...text].join(" "), settings: { ...settings, boundaries: "codes" as const } },
    { ciphertext: text, settings: { ...settings, maxCodeWidth: 1 } },
  ]) {
    const { reading } = solve({ reference, clues: {}, ...input });
    assert.ok(reading);
    assert.ok(reading.spans.every((span) => span.reading !== "#"));
    assert.ok(reading.key.some((row) => row.code === "x"));
  }
});

test("the newspaper puzzle and an unseen one read in full with the built-in English", () => {
  const { ciphertext, boundaries, settings } = NEWSPAPER_PUZZLE;
  const english = readFileSync(new URL("../data/references/en.txt", import.meta.url), "utf8");
  const unseen = "every family has one person who remembers all the birthdays and another who forgets all the names";
  const letters = "QAZWSXEDCRFVTGBYHNUJMIKOLP";
  const puzzles = [
    [ciphertext, "she planted three apple trees behind the school and twenty years later "
      + "the whole village still makes cider from them"],
    [unseen.replace(/[a-z]/g, (letter) => letters[letter.charCodeAt(0) - 97]), unseen],
  ];
  for (const [text, truth] of puzzles) {
    const fit = solve({
      ciphertext: text, reference: normalizeReference("en", english), clues: {}, builtinEnglish: true,
      settings: { ...DEFAULT_SETTINGS, boundaries, ...settings },
    });
    assert.equal(fit.reading?.decoded, truth);
  }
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

// Neither the examples nor the English reference contain this letter.
const unseen = "The coach from the city arrived at noon with two passengers and a letter for my brother. "
  + "Neither of the gentlemen had ever seen the sea. They stood still at the top of the hill and "
  + "looked down at the white sails that came and went across the bay. The younger one asked "
  + "whether there was time to visit the ships before dinner. We told him the boats would be "
  + "waiting on the sand until the tide turned. He promised to return with a little news from the captain.";
const english = readFileSync(new URL("../data/references/en.txt", import.meta.url), "utf8");

test("an unseen English letter needs no spaces between its two-digit codes", () => {
  const expected = unseen.toLowerCase().replace(/[^a-z]/g, "");
  const names: string[] = [];
  const codes = [...expected].map((letter, at) => {
    const name = "et".includes(letter) ? letter + at % 2 : letter;
    if (!names.includes(name)) names.push(name);
    return String(10 + names.indexOf(name) * 37 % 89);
  });
  const settings = { ...DEFAULT_SETTINGS, maxPlainWidth: 1, lmOrder: 3, charContexts: 512, steps: 20 } as const;
  const search = createSearch({ ciphertext: codes.join(""), reference: english, settings, clues: {} });
  const { reading } = search(1, () => {});
  assert.deepEqual(reading.spans.map(({ code }) => code), codes);
  assert.equal(reading.spans.map((span) => span.reading).join(""), expected);
  // No code marks the word spaces. The reading still shows them.
  assert.ok(reading.decoded.startsWith("the coach from the "));
});

test("an unseen English note with several symbols per letter needs no known readings", () => {
  const expected = unseen.toLowerCase().replace(/[^a-z]/g, "");
  const tally = new Map<string, number>();
  const tokens = [...expected].map((letter) => {
    const count = tally.get(letter) ?? 0;
    tally.set(letter, count + 1);
    const variety = "et".includes(letter) ? 4 : "aoisnrh".includes(letter) ? 3 : "ldcumf".includes(letter) ? 2 : 1;
    return "code" + letter.charCodeAt(0) + "x" + count % variety;
  });
  const settings = { ...DEFAULT_SETTINGS, boundaries: "codes", charContexts: 256, steps: 8, restarts: 1 } as const;
  const request = { ciphertext: tokens.join(" "), reference: english, settings, clues: {} };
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

test("exact inference includes both cuts, multi-letter readings, ignored glyphs and silent spaces", () => {
  const lattice = buildLattice("010", { ...DEFAULT_SETTINGS, maxCodeWidth: 2 });
  const readings = ["a", "ba", "_"];
  const cells = readings.length;
  const base = compileModel(singleSpaces(trainLanguage("a baba a a ba ba", true, 3)), readings);
  const emission = {
    support: lattice.codes.map(() => Int32Array.of(0, 1, 2)),
    weights: Float64Array.from({ length: lattice.codes.length * cells }, (_, i) => 0.05 + 0.03 * (i * 7 % 5)),
  };
  for (const ignoreRate of [0, 0.05, 0.9]) for (const markRate of [0, 0.4, 1]) {
    const model = withMarkRate({ ...base, ignoreRate }, markRate);
    const { probability, next } = model.within;
    type Path = { mass: number; cells: number[]; silent: number };
    const walk = (at: number, state: number, path: Path): Path[] => {
      if (at === lattice.edges.length) return [path];
      const space = state * cells + 2;
      const skipped = { ...path, mass: path.mass * model.silent![state], silent: path.silent + 1 };
      return [...step(at, state, path), ...(skipped.mass ? step(at, next[space], skipped) : [])];
    };
    const step = (at: number, state: number, path: Path): Path[] => {
      const grow = (mass: number, cell: number) => ({ ...path, mass: path.mass * mass, cells: [...path.cells, cell] });
      const read = lattice.edges[at].flatMap(({ code, end }) => readings.flatMap((_, unit) => {
        const mass = (1 - ignoreRate) * probability[state * cells + unit] * emission.weights[code * cells + unit];
        return mass ? walk(end, next[state * cells + unit], grow(mass, code * cells + unit)) : [];
      }));
      return ignoreRate ? [...read, ...walk(at + 1, state, grow(ignoreRate / 3, IGNORED))] : read;
    };
    const paths = walk(0, 0, { mass: 1, cells: [], silent: 0 });
    const total = paths.reduce((sum, { mass }) => sum + mass, 0);
    const expected = (count: (path: Path) => number) => (
      paths.reduce((sum, path) => sum + path.mass / total * count(path), 0));
    const fit = expectation(lattice, model, emission);
    assert.ok(Math.abs(Math.exp(fit.objective) - total) < 1e-12);
    fit.counts.forEach((count, cell) => (
      assert.ok(Math.abs(count - expected(({ cells: used }) => used.filter((c) => c === cell).length)) < 1e-10)));
    assert.ok(Math.abs(fit.silent - expected(({ silent }) => silent)) < 1e-10);
    assert.ok(Math.abs(fit.ignored - expected(({ cells: used }) => used.filter((c) => c === IGNORED).length)) < 1e-10);
    const best = paths.sort((a, b) => b.mass - a.mass)[0];
    const choices = viterbi(lattice, model, emission);
    assert.deepEqual(choices.map(({ edge, unit }) => unit === IGNORED ? IGNORED : edge.code * cells + unit), best.cells);
    assert.equal(choices.filter(({ spaceBefore }) => spaceBefore).length, best.silent);
  }
});

test("without supplied boundaries, no word space follows another one", () => {
  const model = compileModel(singleSpaces(trainLanguage("ab ba ab ba ab ab ba ba ab ba", true, 3)), ["a", "b", "_"]);
  const { probability, next } = model.within;
  for (let state = 0; state < model.states; state++) {
    const row = probability.subarray(state * 3, state * 3 + 3);
    assert.ok(Math.abs(row[0] + row[1] + row[2] - 1) < 1e-12);
    if (row[2]) assert.equal(probability[next[state * 3 + 2] * 3 + 2], 0);
  }
});

test("only cipher elements of several glyphs pay for their length", () => {
  const hidden = buildLattice("0011", { ...DEFAULT_SETTINGS, maxCodeWidth: 2 });
  const costs = Object.fromEntries(hidden.codes.map((code, id) => [code, hidden.lengthCosts[id]]));
  assert.equal(costs["0"], 0);
  assert.ok(Math.abs(costs["01"] - 2 * Math.log(2)) < 1e-12);
  assert.deepEqual([...buildLattice("00 11", { ...DEFAULT_SETTINGS, boundaries: "codes" }).lengthCosts], [0, 0]);
});

test("a clue for the word space reaches the starts that expect silent spaces", () => {
  const search = createSearch({ ...note, clues: { 23: "_" } });
  assert.equal(search(3, () => {}).reading.decoded, truth);
});

test("the learned rate of ignored glyphs stays between zero and 5%", () => {
  assert.equal(learnIgnoreRate(1, Float64Array.of(60, 39)), 0.01);
  assert.equal(learnIgnoreRate(50, Float64Array.of(25, 25)), 0.05);
  assert.ok(learnIgnoreRate(0, Float64Array.of(25)) > 0);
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
