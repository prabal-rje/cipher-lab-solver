// Rebuild the browser's English key-search scores from local files. See docs/web.md.
import { readFileSync, writeFileSync } from "node:fs";

function letters(path) {
  const text = readFileSync(path, "utf8");
  const body = text.split(/\*\*\* START OF [^\n]*\n/i)[1]?.split(/\*\*\* END OF [^\n]*\n/i)[0];
  if (!body) throw new Error("Expected a text with Project Gutenberg start and end markers.");
  return body.toLowerCase().replace(/[^a-z]+/g, "");
}

const sources = process.argv.slice(2);
if (!sources.length) throw new Error("Pass the five plain text files listed in docs/web.md.");
const stream = sources.map(letters).join("");
const counts = new Uint32Array(26 ** 4);
let index = 0;
for (let i = 0; i < stream.length; i++) {
  index = (index * 26 + stream.charCodeAt(i) - 97) % counts.length;
  if (i >= 3) counts[index]++;
}

// One hex digit per log count, with long runs of unseen groups written as ~length.
const ranks = Array.from(counts, (n) => Math.min(15, Math.round(Math.log2(1 + 4 * n))).toString(16));
const rows = [];
for (let start = 0; start < counts.length; start += 26 ** 2) {
  const row = ranks.slice(start, start + 26 ** 2).join("");
  rows.push(row.replace(/0{4,}/g, (run) => "~" + run.length + "."));
}
writeFileSync(new URL("src/data/english-fours.json", import.meta.url), JSON.stringify(rows, null, 2) + "\n");
