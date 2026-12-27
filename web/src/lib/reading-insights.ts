// Compare the reading with local vocabularies. These cues never affect the fit.

import type { Language } from "../data/languages.ts";
import { referenceWords } from "../solver/language-model.ts";
import { IGNORED_MARK } from "../solver/types.ts";
import { isLexiconWord, LEXICONS, type CoreLanguage, type Lexicon } from "./lexicons.ts";

interface Profile {
  readonly label: string;
  readonly words: ReadonlySet<string>;
  readonly lexicon?: Lexicon;
  readonly grams: ReadonlySet<string>;
}

export interface Word {
  readonly start: number;
  readonly end: number;
  readonly known: boolean;
  readonly hint: string;
}

function gramsOf(words: readonly string[]): Set<string> {
  const grams = new Set<string>();
  for (const word of words) {
    const letters = [...` ${word} `];
    for (let i = 2; i < letters.length; i++) grams.add(letters.slice(i - 2, i + 1).join(""));
  }
  return grams;
}

/** Index each local reference once, after the first solve.
 * @example profiles(REFERENCES).length // 12
 */
export function profiles(
  references: readonly { code: Language; label: string; text: string }[],
): Profile[] {
  return references.map(({ code, label, text }) => {
    const words = new Set(referenceWords(text));
    const lexicon = Object.hasOwn(LEXICONS, code) ? LEXICONS[code as CoreLanguage] : undefined;
    return { label, words, grams: gramsOf([...words]), lexicon };
  });
}

function knownIn(profile: Profile, word: string): boolean {
  if (profile.words.has(word)) return true;
  return !!profile.lexicon && isLexiconWord(profile.lexicon, word);
}

function identify(tokens: readonly string[], languages: readonly Profile[]): Profile | undefined {
  const types = [...new Set(tokens)];
  if (types.length < 3 || tokens.join("").length < 15) return;
  const grams = [...gramsOf(types)];
  const candidates = languages.map((profile) => {
    const coverage = grams.filter((gram) => profile.grams.has(gram)).length / grams.length;
    const known = types.filter((word) => knownIn(profile, word)).length;
    return { profile, known, score: 0.6 * known / types.length + 0.4 * coverage };
  }).sort((a, b) => b.score - a.score);
  const [best, next] = candidates;
  if (!best || best.known < 3 || best.score < 0.47 || best.score - (next?.score ?? 0) < 0.08) return;
  return best.profile;
}

const CALENDAR = new Set(("january february april june july august september october november december "
  + "monday tuesday wednesday thursday friday saturday sunday noon midnight").split(" "));
const NUMBERS = new Set(("two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty "
  + "sixty seventy eighty ninety hundred thousand").split(" "));

function hint(word: string, english: boolean, before = ""): string {
  if (/^\p{Nd}+$/u.test(word)) return "Number";
  if (!english) return "";
  if (CALENDAR.has(word)) return "Possible date";
  if (NUMBERS.has(word)) return "Possible number";
  if (/^(?:mr|miss|sir|lady|dr|captain)$/u.test(before)) return "Possible person";
  if (/^(?:london|paris|rome|venice|florence|lisbon|amsterdam|vienna)$/u.test(word)) return "Possible place";
  if (/^(?:council|parliament|university|company)$/u.test(word)) return "Possible organization";
  return "";
}

/** Count matching words and attach optional cues at UTF-16 text offsets.
 * @example analyzeReading("mare terra", "terra mare", []).known // 2
 */
export function analyzeReading(decoded: string, reference: string, languages: readonly Profile[]) {
  // An ignored glyph inside a word leaves the word intact.
  const tokens = [...decoded.matchAll(/\p{L}[\p{L}\p{M}#]*|\p{Nd}+/gu)];
  const forms = tokens.map(([text]) => text.replaceAll(IGNORED_MARK, "").normalize("NFC").toLowerCase());
  const profile = identify(forms.filter((word) => /^\p{L}/u.test(word)), languages);
  const supplied = new Set(referenceWords(reference));
  const words: Word[] = tokens.map(({ index, 0: text }, at) => {
    const word = forms[at];
    const known = supplied.has(word) || (!!profile && knownIn(profile, word));
    const note = hint(word, profile?.label === "English", forms[at - 1]);
    return { start: index, end: index + text.length, known, hint: note || (known ? "" : "Unmatched word") };
  });
  return { words, language: profile?.label, known: words.filter(({ known }) => known).length };
}
