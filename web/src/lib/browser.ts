// Keep rendering independent of the numeric search. Never send a browser job over HTTP.

import { previewSnapshot, snapshot, type Completed, type SearchEvent } from "../solver/starts.ts";
import type { SolveInput, WorkerEvent } from "../solver/types.ts";
import { browserPlan, MAX_CELLS } from "../solver/workload.ts";

export type SolverWorker = Pick<Worker, "onmessage" | "onerror" | "postMessage" | "terminate">;

interface Lane {
  readonly restart: number;
  step: number;
}

function poolSize({ ciphertext, reference, settings }: SolveInput): number {
  const { positions, cells, heavy } = browserPlan(ciphertext, reference.length, settings);
  // Allow for Float64 passes, backpointers, model tables and a heap per worker.
  const bytes = 16_000_000 + Math.min(MAX_CELLS, cells) * 48 + reference.length * 160;
  const cores = navigator.hardwareConcurrency || 2;
  const lanes = heavy || positions >= 300 ? Math.min(4, cores - 1) : Math.min(12, cores);
  return Math.max(1, Math.min(settings.restarts, lanes, Math.floor(288_000_000 / bytes)));
}

/** Distribute starts across a bounded pool and release every worker on exit.
 * @example const stop = runBrowser(input, onUpdate, makeWorker)
 */
export function runBrowser(
  input: SolveInput, onUpdate: (event: WorkerEvent) => void, makeWorker: () => SolverWorker,
): () => void {
  const { settings } = input;
  const workers: SolverWorker[] = [];
  const completed: Completed[] = [];
  const active = new Map<SolverWorker, Lane>();
  const start = performance.now();
  let best = snapshot(settings, [], 0, 0);
  let next = 1;
  let closed = false;
  const stop = () => {
    closed = true;
    for (const worker of workers.splice(0)) worker.terminate();
  };
  const fail = (message: string) => {
    if (closed) return;
    stop();
    onUpdate({ kind: "error", message });
  };
  const assign = (worker: SolverWorker, initial?: SolveInput) => {
    const restart = next++;
    active.set(worker, { restart, step: 0 });
    worker.postMessage(initial ? { input: initial, restart } : { restart });
  };
  const report = () => {
    const done = completed.length === settings.restarts;
    const [current, ...others] = active.values();
    const partial = others.reduce((sum, lane) => sum + lane.step, current?.step ?? 0) / settings.steps;
    const fraction = (completed.length + partial) / settings.restarts;
    const progress = {
      ...best, elapsedMs: performance.now() - start, progress: done ? 1 : Math.min(0.999, fraction),
      ...(current && { activeStart: current.restart, activeStep: current.step }),
    };
    if (done) stop();
    onUpdate({ kind: done ? "complete" : "progress", progress });
  };
  const receive = (worker: SolverWorker, event: SearchEvent) => {
    if (closed) return;
    switch (event.kind) {
      case "error": return fail(event.message);
      case "step":
        active.get(worker)!.step = event.step;
        break;
      case "preview":
        if (!completed.length && event.result.objective > (best.objective ?? -Infinity)) {
          best = previewSnapshot(settings, event.result);
        }
        break;
      case "finish":
        completed.push(event.result);
        active.delete(worker);
        best = snapshot(settings, completed, 0, 0);
        if (next <= settings.restarts) assign(worker);
    }
    report();
  };
  const size = poolSize(input);
  try {
    for (let i = 0; i < size; i++) {
      const worker = makeWorker();
      workers.push(worker);
      worker.onmessage = ({ data }: MessageEvent<SearchEvent>) => receive(worker, data);
      worker.onerror = () => fail("The browser worker could not run.");
      assign(worker, input);
    }
  } catch (error) {
    stop();
    throw error;
  }
  return stop;
}
