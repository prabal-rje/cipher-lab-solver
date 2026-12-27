// Reduce the same independent starts in seed order, regardless of worker timing.

import type { Diagnostics, Progress, Reading, Settings, SolveInput, TracePoint } from "./types.ts";

interface RestartMetrics {
  readonly englishKeySearch?: true;
  readonly status: "stationary" | "capped";
  readonly kktGap: number;
  readonly dualGap: number;
  readonly mapResidual: number;
  readonly objectiveChange: number | null;
  readonly squaremAccepts: number;
  readonly squaremProposals: number;
  readonly nullFraction: number;
}

export interface Completed extends TracePoint {
  readonly reading: Reading;
  readonly metrics: RestartMetrics;
  readonly activeContexts: number;
}

export interface Assignment {
  readonly input?: SolveInput;
  readonly restart: number;
}

export type SearchEvent =
  | { readonly kind: "step"; readonly step: number }
  | { readonly kind: "preview"; readonly result: Completed }
  | { readonly kind: "finish"; readonly result: Completed }
  | { readonly kind: "error"; readonly message: string };

function agreement(starts: readonly Completed[]): number {
  if (starts.length < 2) return 0;
  const polled = [...starts].sort((a, b) => b.objective - a.objective).slice(0, 10);
  const votes = new Map<string, Map<string, number>>();
  for (const { reading } of polled) {
    for (const row of reading.key) {
      if (row.count < 3 || !row.reading) continue;
      const counts = votes.get(row.code) ?? new Map<string, number>();
      counts.set(row.reading, (counts.get(row.reading) ?? 0) + 1);
      votes.set(row.code, counts);
    }
  }
  return [...votes.values()].filter((row) => Math.max(...row.values()) >= 0.8 * polled.length).length;
}

function diagnostics(settings: Settings, best: Completed, starts: readonly Completed[]): Diagnostics {
  const stationaryStarts = starts.filter(({ metrics }) => metrics.status === "stationary").length;
  return {
    ...best.metrics, stationaryStarts, cappedStarts: starts.length - stationaryStarts,
    failedStarts: 0, uncertifiedStarts: 0, heldResidual: null,
    hills: new Set(starts.map((start) => start.reading.decoded)).size,
    consensusCount: agreement(starts), valScore: null, valScorable: false, inSample: true,
    regularization: settings.regularization, useSquarem: settings.useSquarem, allowNulls: settings.allowNulls,
    learnNullFraction: settings.allowNulls && settings.learnNullFraction, maxNullFraction: settings.maxNullFraction,
    charContexts: settings.charContexts, lmOrder: settings.lmOrder, activeContexts: best.activeContexts,
    selectedStart: best.restart, heldOutUnit: settings.boundaries === "codes" ? "element" : "glyph",
  };
}

/** Report cumulative work, counting early convergence as a completed start.
 * @example snapshot(settings, [], 0, 0).progress // 0
 */
export function snapshot(
  settings: Settings, results: readonly Completed[], fraction: number, elapsedMs: number,
): Progress {
  const { restarts, steps } = settings;
  const starts = [...results].sort((a, b) => a.restart - b.restart);
  const best = starts.length ? starts.reduce((a, b) => a.objective >= b.objective ? a : b) : null;
  return {
    restart: starts.length, restarts, step: best?.step ?? 0, steps, elapsedMs,
    trace: starts.map(({ restart, step, objective }) => ({ restart, step, objective })),
    device: "browser", progress: fraction, objective: best?.objective ?? null, reading: best?.reading ?? null,
    diagnostics: best && diagnostics(settings, best, starts), bitsPerGlyph: null,
  };
}

/** Keep a complete alignment from an unfinished first start without counting it as finished.
 * @example previewSnapshot(settings, candidate).restart // 0
 */
export function previewSnapshot(settings: Settings, candidate: Completed): Progress {
  const result = snapshot(settings, [candidate], 0, 0);
  return {
    ...result, restart: 0, interim: true,
    diagnostics: result.diagnostics && {
      ...result.diagnostics, status: "uncertified", stationaryStarts: 0, cappedStarts: 0,
    },
  };
}
