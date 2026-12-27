/// <reference lib="webworker" />
// A worker reuses its compiled model, but each start has its own random seed and EM state.

import { createSearch } from "./solver.ts";
import type { Assignment, SearchEvent } from "./starts.ts";

const scope = self as unknown as DedicatedWorkerGlobalScope;
const emit = (event: SearchEvent) => scope.postMessage(event);
let search: ReturnType<typeof createSearch> | undefined;

scope.onmessage = ({ data }: MessageEvent<Assignment>) => {
  try {
    if (data.input) search = createSearch(data.input);
    if (!search) throw new Error("The browser worker needs a solve request.");
    let notified = -Infinity;
    // Only the first lane decodes interim keys. Other lanes keep fitting.
    const result = search(data.restart, (step) => {
      const now = performance.now();
      if (now - notified < 150) return;
      emit({ kind: "step", step });
      notified = now;
    }, data.restart === 1 ? (candidate) => emit({ kind: "preview", result: candidate }) : undefined);
    emit({ kind: "finish", result });
  } catch (error) {
    emit({ kind: "error", message: error instanceof Error ? error.message : "The browser solver failed." });
  }
};
