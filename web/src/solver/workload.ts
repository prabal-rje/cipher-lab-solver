import type { BoundaryMode, Settings } from "./types.ts";

// Fit at least 2,000 positions at 2,048 contexts. Starts reuse the same worker.
export const MAX_CELLS = 4_200_000;

/** Count lattice positions. A supplied label always occupies one position.
 * @example positionCount("Z00 104", "codes") // 2
 */
export function positionCount(text: string, boundaries: BoundaryMode): number {
  if (boundaries === "codes") return text.match(/\S+/gu)?.length ?? 0;
  return [...text.replace(/\s/gu, "")].length;
}

/** Estimate relative work before fitting. This estimate never rejects a run.
 * @example browserPlan("Z00 104", 1000, settings).positions // 2 with supplied boundaries
 */
export function browserPlan(text: string, referenceLength: number, settings: Settings) {
  const { boundaries, charContexts, lmOrder, restarts, steps, maxPlainWidth } = settings;
  const positions = positionCount(text, boundaries);
  const width = boundaries === "codes" ? 1 : settings.maxCodeWidth;
  const states = Math.min(charContexts, 1 + referenceLength * (lmOrder - 1), lmOrder === 2 ? 65 : Infinity);
  const cells = (positions + 1) * states;
  // Wider readings introduce up to eight more units per additional letter.
  const work = cells * width * (1 + (maxPlainWidth - 1) / 3) * restarts * steps;
  const heavy = work > 300_000_000;
  const faster = { charContexts: 256, restarts: Math.min(restarts, 8), steps: Math.min(steps, 60) } as const;
  const offer = heavy && (charContexts > 256 || restarts > 8 || steps > 60);
  return { positions, cells, heavy, preset: offer ? faster : null };
}
