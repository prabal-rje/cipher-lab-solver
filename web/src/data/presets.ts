import type { BoundaryMode } from "../solver/types.ts";

interface Preset {
  readonly label: string;
  readonly description: string;
  readonly ciphertext: string;
  readonly boundaries: BoundaryMode;
  readonly clues: string;
}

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
