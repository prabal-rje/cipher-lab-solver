// Keep the latest run authoritative and stop work when the workspace closes.

import { useCallback, useEffect, useRef, useState } from "react";
import SolverWorker from "../solver/worker.ts?worker&inline";
import { runCompute, type Compute } from "./compute.ts";
import type { Progress, SolveInput } from "../solver/types.ts";

export interface Run {
  readonly id: number;
  readonly status: "idle" | "running" | "complete" | "stopped" | "error";
  readonly progress: Progress | null;
  readonly message: string | null;
  readonly started: number;
}

const idle: Run = { id: 0, status: "idle", progress: null, message: null, started: 0 };

/**
 * Keep the latest result when the user stops a job and starts another.
 *
 * @example
 * const { run, start, stop, reset } = useSolve()
 */
export function useSolve() {
  const [run, setRun] = useState<Run>(idle);
  const generation = useRef(0);
  const cancel = useRef<(() => void) | null>(null);
  const discard = useCallback(() => {
    generation.current++;
    cancel.current?.();
    cancel.current = null;
  }, []);
  useEffect(() => discard, [discard]);

  const stop = useCallback(() => {
    const now = performance.now();
    discard();
    setRun((current) => {
      if (current.status !== "running") return current;
      const best = current.progress;
      if (!best?.reading || !best.diagnostics) return idle;
      const progress = { ...best, stoppedEarly: true, elapsedMs: now - current.started };
      return { ...current, status: "stopped", progress };
    });
  }, [discard]);

  const reset = useCallback(() => {
    discard();
    setRun(idle);
  }, [discard]);

  const start = useCallback((input: SolveInput, config: Compute) => {
    discard();
    const id = generation.current;
    setRun({ ...idle, id, status: "running", started: performance.now() });
    try {
      cancel.current = runCompute(input, config, (event) => {
        if (generation.current !== id) return;
        if (event.kind !== "progress") cancel.current = null;
        setRun((current) => event.kind === "error"
          ? { ...current, status: "error", message: event.message }
          : { ...current, status: event.kind === "complete" ? "complete" : "running", progress: event.progress });
      }, () => new SolverWorker());
    } catch (error) {
      const message = error instanceof Error ? error.message : "Could not start the solver.";
      setRun((current) => ({ ...current, status: "error", message }));
    }
  }, [discard]);

  return { run, start, stop, reset };
}
