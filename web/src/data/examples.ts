/// <reference types="vite/client" />

import note from "../../../examples/note.txt?raw";
import sample from "../../../examples/reference.txt?raw";
import { LANGUAGES, normalizeReference, type Language } from "./languages.ts";
import { NEWSPAPER_PUZZLE, shipboardExamples } from "./presets.ts";
import type { Settings } from "../solver/types.ts";

export interface Draft {
  readonly ciphertext: string;
  readonly reference: string;
  readonly clues: string;
  readonly settings: Settings;
}

// Load the small collection once. Switching languages also works offline.
const texts = import.meta.glob<string>("./references/*.txt", { eager: true, query: "?raw", import: "default" });

export const REFERENCES = (Object.keys(LANGUAGES) as Language[]).map((code) => ({
  code, label: LANGUAGES[code], text: normalizeReference(code, texts[`./references/${code}.txt`]),
}));

export const EXAMPLES = { ...shipboardExamples(note.trim()), puzzle: NEWSPAPER_PUZZLE };
export type Example = keyof typeof EXAMPLES;
export const SAMPLE_REFERENCE = sample.trim();
