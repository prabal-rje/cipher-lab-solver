// Match the JSON contract in cipher_methods.ui.protocol.

export type BoundaryMode = "hidden" | "codes" | "words";
export type Budget = 256 | 512 | 1024 | 2048;
export type Order = 2 | 3 | 4 | 5 | 6;
export type Regularization = "pr1" | "none";

export interface Settings {
  readonly boundaries: BoundaryMode;
  readonly maxCodeWidth: number;
  readonly maxPlainWidth: number;
  readonly restarts: number;
  readonly steps: number;
  readonly seed: number;
  readonly allowNulls: boolean;
  readonly nullPrior: number;
  readonly learnNullFraction: boolean;
  readonly maxNullFraction: number;
  readonly regularization: Regularization;
  readonly useSquarem: boolean;
  readonly charContexts: Budget;
  readonly lmOrder: Order;
  readonly tolerance: number;
}

export interface SolveInput {
  /** Browser-only. Never infer a language from a custom reference. */
  readonly builtinEnglish?: true;
  readonly ciphertext: string;
  readonly reference: string;
  readonly clues: Readonly<Record<string, string>>;
  readonly settings: Settings;
}

/** Reading of an ignored glyph, as the Python server returns it. */
export const IGNORED_MARK = "#";

export interface Span {
  readonly code: string;
  readonly reading: string;
  readonly cipherGap: string;
  readonly plainGap: string;
  readonly cipherStart: number;
  readonly cipherEnd: number;
  readonly plainStart: number;
  readonly plainEnd: number;
}

export interface KeyRow {
  readonly code: string;
  readonly reading: string;
  readonly probability: number;
  readonly count: number;
}

export interface TracePoint {
  readonly restart: number;
  readonly step: number;
  readonly objective: number;
}

export interface Reading {
  readonly decoded: string;
  readonly spans: readonly Span[];
  readonly key: readonly KeyRow[];
  readonly probabilityKind: "agreement";
  readonly wordBreaks: "estimated" | "supplied" | "none";
}

export interface Diagnostics {
  readonly englishKeySearch?: true;
  readonly status: "stationary" | "capped" | "uncertified" | "failed";
  readonly stationaryStarts: number;
  readonly cappedStarts: number;
  readonly uncertifiedStarts: number;
  readonly failedStarts: number;
  readonly hills: number;
  readonly kktGap: number | null;
  readonly dualGap: number | null;
  readonly heldResidual: number | null;
  readonly mapResidual: number | null;
  readonly objectiveChange: number | null;
  readonly squaremAccepts: number;
  readonly squaremProposals: number;
  readonly consensusCount: number;
  readonly valScore: number | null;
  readonly valScorable: boolean;
  readonly inSample: boolean;
  readonly regularization: Regularization;
  readonly useSquarem: boolean;
  readonly allowNulls: boolean;
  readonly learnNullFraction: boolean;
  readonly maxNullFraction: number;
  readonly nullFraction: number | null;
  readonly charContexts: number;
  readonly activeContexts: number;
  readonly selectedStart: number;
  readonly heldOutUnit: "glyph" | "element";
  readonly lmOrder: number;
}

export interface Progress {
  /** Completed starts. The current worker and selected result can differ. */
  readonly restart: number;
  readonly restarts: number;
  readonly activeStart?: number | null;
  readonly activeStep?: number | null;
  readonly interim?: boolean;
  readonly stoppedEarly?: boolean;
  readonly step: number;
  readonly steps: number | null;
  readonly elapsedMs: number;
  readonly objective: number | null;
  readonly bitsPerGlyph: number | null;
  readonly progress: number | null;
  readonly reading: Reading | null;
  readonly trace: readonly TracePoint[];
  readonly device: "browser" | "cpu" | "cuda" | null;
  readonly diagnostics: Diagnostics | null;
}

export type JobSnapshot =
  | { readonly status: "queued" | "running" | "done" | "cancelled"; readonly progress: Progress }
  | { readonly status: "error"; readonly error: string; readonly progress: Progress };

export const BROWSER_FIT = { restarts: 12, steps: 100 } as const;
export const SERVER_FIT = { restarts: 100, steps: 1000 } as const;

export const DEFAULT_SETTINGS: Settings = {
  boundaries: "hidden",
  maxCodeWidth: 2,
  maxPlainWidth: 2,
  ...BROWSER_FIT,
  seed: 17,
  allowNulls: true,
  nullPrior: 0.05,
  learnNullFraction: true,
  maxNullFraction: 0.5,
  regularization: "pr1",
  useSquarem: true,
  lmOrder: 5,
  charContexts: 1024,
  tolerance: 1e-6,
};

export type WorkerEvent =
  | { readonly kind: "progress" | "complete"; readonly progress: Progress }
  | { readonly kind: "error"; readonly message: string };

export const BROWSER_WIDTH = 4;
