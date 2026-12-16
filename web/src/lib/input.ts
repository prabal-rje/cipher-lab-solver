import { BROWSER_FIT, SERVER_FIT } from "../solver/types.ts";
import type { Draft } from "../data/examples.ts";
import type { Budget, Order, SolveInput } from "../solver/types.ts";

export const TIERS = [
  { value: 256, label: "Fast" },
  { value: 512, label: "Balanced" },
  { value: 1024, label: "High Quality" },
  { value: 2048, label: "Max Quality" },
] as const satisfies readonly { value: Budget; label: string }[];
export const ORDERS = [2, 3, 4, 5, 6] as const satisfies readonly Order[];

function pair(line: string): [string, string] {
  const separator = line.lastIndexOf("=");
  if (separator < 1) throw new Error("Write each clue on its own line, for example 17 = d.");
  const code = line.slice(0, separator).trim();
  const reading = line.slice(separator + 1).trim().normalize("NFC").replaceAll("İ", "i").toLowerCase();
  if (/\s/u.test(code) || !reading) {
    throw new Error("Each clue needs one cipher element and a reading. Use ∅ for a null.");
  }
  return [code, reading === "∅" ? "" : reading];
}

/** Convert one clue per line to a mapping. Preserve leading zeroes.
 *
 * @example parseClues("04 = e\n23 = _") // { "04": "e", "23": "_" }
 */
export function parseClues(text: string): Readonly<Record<string, string>> {
  const result = new Map<string, string>();
  for (const line of text.split(/\r?\n/).map((value) => value.trim()).filter(Boolean)) {
    const [code, reading] = pair(line);
    if (result.has(code)) throw new Error(`Give ${code} only one reading.`);
    result.set(code, reading);
  }
  return Object.fromEntries(result);
}

/** Prepare the validated text fields for the JSON API.
 *
 * @example prepare(draft).settings.charContexts // 1024
 */
export function prepare(draft: Draft): SolveInput {
  const { ciphertext, reference, settings } = draft;
  if (!ciphertext.trim()) throw new Error("Add a ciphertext.");
  if (!reference.trim()) throw new Error("Add reference text in the expected language.");
  const clues = parseClues(draft.clues);
  const effective = settings.boundaries === "codes" ? { ...settings, maxCodeWidth: 1 } : settings;
  return { ciphertext, reference, settings: effective, clues };
}

/** Count non-space Unicode code points, including symbols outside the BMP.
 *
 * @example glyphCount("01 🔸") // 3
 */
export function glyphCount(text: string): number {
  return [...text.replace(/\s/gu, "")].length;
}

export type FitEdits = Partial<Pick<SolveInput["settings"], "steps" | "restarts">>;

/** Keep each manual budget until the user restores the defaults.
 * @example fitBudget(true, { steps: 70 }) // { restarts: 12, steps: 70 }
 */
export function fitBudget(browser: boolean, edits: FitEdits): Required<FitEdits> {
  return { ...(browser ? BROWSER_FIT : SERVER_FIT), ...edits };
}
