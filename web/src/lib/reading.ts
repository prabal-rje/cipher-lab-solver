import type { KeyRow, Span } from "../solver/types.ts";

const PAGE_SIZE = 160;

/** Choose the next aligned element in the visible page.
 *
 * @example spanTarget("ArrowLeft", 8, 0, 12) // 7
 */
export function spanTarget(key: string, index: number, first: number, last: number): number | null {
  switch (key) {
    case "ArrowLeft": return Math.max(first, index - 1);
    case "ArrowRight": return Math.min(last, index + 1);
    case "Home": return first;
    case "End": return last;
    default: return null;
  }
}

/** End a page after a word if the second half contains a space marker.
 *
 * @example pageStarts([]) // [0]
 */
export function pageStarts(spans: readonly Span[]): readonly number[] {
  const starts = [0];
  let start = 0;
  while (spans.length - start > PAGE_SIZE) {
    const limit = start + PAGE_SIZE;
    let cut = limit;
    const isGap = (i: number) => spans[i - 1].reading === "_" || !!spans[i]?.plainGap;
    while (cut > start + PAGE_SIZE / 2 && !isGap(cut)) cut--;
    start = isGap(cut) ? cut : limit;
    starts.push(start);
  }
  return starts;
}

/** Order textual key columns by label and numerical columns by value.
 *
 * @example compareRows(a, b, "count") // a.count - b.count
 */
export function compareRows(a: KeyRow, b: KeyRow, column: keyof KeyRow): number {
  if (column === "code" || column === "reading") return a[column].localeCompare(b[column]);
  return a[column] - b[column];
}
