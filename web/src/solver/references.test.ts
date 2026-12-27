import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { once } from "node:events";
import { Worker } from "node:worker_threads";
import { LANGUAGES, normalizeReference, type Language } from "../data/languages.ts";
import { referenceWords, trainLanguage } from "./language-model.ts";
import type { SearchEvent } from "./starts.ts";
import { DEFAULT_SETTINGS } from "./types.ts";

// Exercise the production worker entry point through Node's message channel.
function createWorker(): Worker {
  const url = JSON.stringify(new URL("./worker.ts", import.meta.url).href);
  const source = `
    import { parentPort } from "node:worker_threads";
    globalThis.self = { postMessage(m) { if (m.kind !== "step") parentPort.postMessage(m) } };
    await import(${url});
    parentPort.on("message", data => self.onmessage({ data }));
  `;
  return new Worker(new URL("data:text/javascript," + encodeURIComponent(source)));
}

function checkModel(text: string): void {
  const lm = trainLanguage(text, true, 5, 1024);
  assert.equal(lm.histories, 1024);
  const n = lm.alphabet.length;
  assert.ok(n <= 64);
  for (let i = 0; i < lm.histories; i++) {
    const row = lm.probability.subarray(i * n, i * n + n);
    assert.ok(row.every((p) => p > 0 && p <= 1));
    assert.ok(Math.abs(row.reduce((a, b) => a + b, 0) - 1) < 1e-10);
  }
}

async function checkReading(worker: Worker, reference: string, word: string, withhold = false): Promise<void> {
  const alphabet = [...new Set(word)];
  const clues = Object.fromEntries(alphabet.map((letter, index) => [String(index), letter]));
  const wordCode = [...word].map((letter) => alphabet.indexOf(letter)).join("");
  if (withhold) delete clues["1"];
  const ciphertext = wordCode + " " + wordCode;
  const settings = {
    ...DEFAULT_SETTINGS, boundaries: "words", maxCodeWidth: 1, maxPlainWidth: 1, allowNulls: false, steps: 16, restarts: 1,
  };
  worker.postMessage({ input: { ciphertext, reference, settings, clues }, restart: 1 });
  const [message] = await once(worker, "message") as [SearchEvent];
  assert.equal(message.kind, "finish", message.kind === "error" ? message.message : undefined);
  assert.ok(Number.isFinite(message.result.objective));
  assert.equal(message.result.reading.decoded, word + " " + word);
  assert.equal(message.result.reading.key.find(({ code }) => code === "1")?.reading, alphabet[1]);
  assert.equal(message.result.reading.spans.map((s) => s.cipherGap + s.code).join(""), ciphertext);
}

const words: Record<Language, string> = {
  en: "quay", it: "città", fr: "rivière", la: "terra", es: "niña", de: "brücke",
  pt: "manhã", nl: "brieven", pl: "łódź", el: "χώρα", ar: "رسالة", tr: "ışık",
};

test("the worker learns one withheld mapping and aligns both words in all twelve languages", async () => {
  const worker = createWorker();
  try {
    for (const code of Object.keys(LANGUAGES) as Language[]) {
      const path = new URL(`../data/references/${code}.txt`, import.meta.url);
      const text = readFileSync(path, "utf8");
      assert.ok(Buffer.byteLength(text) >= 8000 && Buffer.byteLength(text) <= 20000, code);
      const reference = normalizeReference(code, text);
      const vocabulary = new Set(referenceWords(reference));
      assert.ok(vocabulary.size > 280, code);
      assert.ok(vocabulary.has(words[code]), code);
      checkModel(reference);
      await checkReading(worker, reference, words[code], true);
    }
    await checkReading(worker, "łódź łódź".normalize("NFD"), "łódź");
    await checkReading(worker, "نامه در بازار و کوچه بود", "نامه");
  } finally {
    await worker.terminate();
  }
});

test("NFC preserves Polish letters and Turkish case pairs", () => {
  assert.deepEqual(referenceWords("ło\u0301dz\u0301 İyi"), ["łódź", "iyi"]);
  assert.equal(normalizeReference("tr", "İzmir Işık"), "izmir ışık");
});
