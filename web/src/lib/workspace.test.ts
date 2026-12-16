import assert from "node:assert/strict";
import { test } from "node:test";
import { DEFAULT_SETTINGS } from "../solver/types.ts";
import type { Settings, Span } from "../solver/types.ts";
import { fitBudget, glyphCount, ORDERS, parseClues, prepare, TIERS } from "./input.ts";
import { pageStarts, spanTarget } from "./reading.ts";
import { analyzeReading, profiles } from "./reading-insights.ts";

test("each control reaches the solve request independently", () => {
  assert.equal(DEFAULT_SETTINGS.charContexts, 1024);
  assert.equal(DEFAULT_SETTINGS.lmOrder, 5);
  assert.equal(DEFAULT_SETTINGS.useSquarem, true);
  assert.deepEqual(TIERS.map(({ value }) => value), [256, 512, 1024, 2048]);
  assert.deepEqual(ORDERS, [2, 3, 4, 5, 6]);
  for (const { value } of TIERS) {
    for (const lmOrder of ORDERS) {
      for (const useSquarem of [true, false]) {
        const settings: Settings = { ...DEFAULT_SETTINGS, charContexts: value, lmOrder, useSquarem };
        const input = prepare({ settings, reference: "ad", ciphertext: "17 5", clues: "17 = d" });
        assert.deepEqual(input.settings, settings);
        assert.deepEqual(input.clues, { "17": "d" });
      }
    }
  }
});

test("clues distinguish spaces, nulls and elements with leading zeroes", () => {
  assert.deepEqual(parseClues("01 = e\n1 = _\n50 = ∅"), { "01": "e", "1": "_", "50": "" });
  for (const invalid of ["01=e\n01=a", "12 a", "11 =", "12 3 = e"]) {
    assert.throws(() => parseClues(invalid));
  }
});

test("glyphs use Unicode code points and supplied labels have no inferred width limit", () => {
  const ciphertext = "🔶4 🔶4 9";
  assert.equal(glyphCount(ciphertext), 5);
  const settings = { ...DEFAULT_SETTINGS, boundaries: "codes" } as const;
  const draft = { ciphertext, reference: "ab", clues: "", settings };
  assert.equal(prepare(draft).ciphertext, ciphertext);
  assert.equal(prepare({ ...draft, ciphertext: "🔶49" }).ciphertext, "🔶49");
});

test("each page preserves the alignment and keeps keyboard selection in range", () => {
  const spans: Span[] = Array.from({ length: 641 }, (_, i) => ({
    code: "0", reading: i % 11 === 0 ? "_" : "x", cipherGap: "", plainGap: "",
    cipherStart: i, cipherEnd: i + 1, plainStart: i, plainEnd: i + 1,
  }));
  const starts = pageStarts(spans);
  assert.equal(starts[0], 0);
  starts.forEach((first, index) => {
    const end = starts[index + 1] ?? spans.length;
    assert.ok(first < end && end - first <= 160);
    if (first) assert.equal(spans[first - 1].reading, "_");
    assert.equal(spanTarget("ArrowLeft", first, first, end - 1), first);
    assert.equal(spanTarget("ArrowRight", end - 1, first, end - 1), end - 1);
    assert.equal(spanTarget("Home", end - 1, first, end - 1), first);
    assert.equal(spanTarget("End", first, first, end - 1), end - 1);
  });
});

test("the compute mode changes each untouched budget independently", () => {
  assert.deepEqual([DEFAULT_SETTINGS.maxCodeWidth, DEFAULT_SETTINGS.maxPlainWidth], [2, 2]);
  assert.deepEqual(fitBudget(true, {}), { restarts: 12, steps: 100 });
  assert.deepEqual(fitBudget(false, {}), { restarts: 100, steps: 1000 });
  assert.deepEqual(fitBudget(false, { restarts: 8 }), { restarts: 8, steps: 1000 });
  assert.deepEqual(fitBudget(true, { steps: 75 }), { restarts: 12, steps: 75 });
});

test("reading cues count words without filling unknown spellings or changing offsets", () => {
  const text = "meet me at the east mast at ten";
  const languages = profiles([{ code: "en", label: "English", text }]);
  const decoded = text + " xqv";
  const { words, language, known } = analyzeReading(decoded, text, languages);
  assert.equal(language, "English");
  assert.equal(known, 8);
  assert.equal(words.at(-2)?.hint, "Possible number");
  assert.equal(words.at(-1)?.hint, "Unmatched word");
  assert.deepEqual(words.map((w) => decoded.slice(w.start, w.end)), decoded.split(" "));
  assert.equal(analyzeReading("رسالة", "رسالة", languages).language, undefined);
});
