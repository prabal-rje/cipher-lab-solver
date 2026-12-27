import type { BoundaryMode, Settings } from "../solver/types.ts";

export interface Preset {
  readonly label: string;
  readonly description: string;
  readonly ciphertext: string;
  readonly boundaries: BoundaryMode;
  readonly clues: string;
  readonly settings?: Partial<Settings>;
}

/** A newspaper word puzzle. One symbol stands for one letter, and the word spaces are kept. */
export const NEWSPAPER_PUZZLE = {
  label: "Newspaper puzzle", description: "Each symbol is one letter. Paste your own puzzle over it.",
  ciphertext: "KNT MEJUCTA CNSTT JMMET CSTTK OTNVUA CNT KYNXXE JUA CGTUCH HTJSK EJCTS CNT "
    + "GNXET PVEEJDT KCVEE ZJLTK YVATS WSXZ CNTZ",
  boundaries: "words", clues: "", settings: { maxCodeWidth: 1, maxPlainWidth: 1, allowNulls: false },
} as const satisfies Preset;

/** Use one message to demonstrate hidden boundaries, homophones and known readings.
 * @example shipboardExamples("17040459").codes.ciphertext // "17 9 04 59"
 */
export function shipboardExamples(digits: string) {
  const homophones = (digits.match(/../g) ?? [])
    .map((code, index) => code === "04" && index % 2 ? "9" : code)
    .join(" ");
  return {
    note: {
      label: "Shipboard note", description: "Find the hidden breaks in a line of digits.",
      ciphertext: digits, boundaries: "hidden", clues: "",
    },
    codes: {
      label: "Homophones", description: "Both 04 and 9 stand for the letter e.",
      ciphertext: homophones, boundaries: "codes", clues: "",
    },
    clues: {
      label: "With clues", description: "Start with two letters and a space.",
      ciphertext: homophones.replaceAll(" ", ""), boundaries: "hidden", clues: "17 = m\n59 = t\n23 = _",
    },
  } as const satisfies Record<string, Preset>;
}
