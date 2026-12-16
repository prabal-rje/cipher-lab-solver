// These reference texts accompany the solver. See docs/web.md for their origin.
export const LANGUAGES = {
  en: "English",
  it: "Italian",
  fr: "French",
  la: "Latin",
  es: "Spanish",
  de: "German",
  pt: "Portuguese",
  nl: "Dutch",
  pl: "Polish",
  el: "Greek",
  ar: "Arabic",
  tr: "Turkish",
} as const;

export type Language = keyof typeof LANGUAGES;
export type Choice = Language | "custom";

/** Fold the dotted and dotless I before either solver handles a Turkish reference.
 * @example normalizeReference("tr", "İzmir Işık") // "izmir ışık"
 */
export function normalizeReference(language: Choice, text: string): string {
  const normalized = text.normalize("NFC");
  return language === "tr" ? normalized.toLocaleLowerCase("tr") : normalized;
}
