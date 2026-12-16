// Only the selected connector receives the solve input.

import { runBrowser, type SolverWorker } from "./browser.ts";
import type { JobSnapshot, Progress, SolveInput, WorkerEvent } from "../solver/types.ts";

export const LOCAL_URL = "http://127.0.0.1:8765";
export const DEPLOY_COMMAND = "modal deploy -m cipher_methods.ui.modal_app";

export type Compute =
  | { readonly mode: "browser" }
  | { readonly mode: "local"; readonly url: string; readonly viaModal: boolean }
  | { readonly mode: "endpoint"; readonly url: string; readonly bearer: string };

type Listener = (event: WorkerEvent) => void;
type Cancel = () => void;
type JsonObject = Record<string, unknown>;

/** Accept only an explicit HTTP origin on the visitor's machine.
 * @example isLocalhostUrl("http://127.0.0.1:8765") // true
 */
export function isLocalhostUrl(value: string): boolean {
  const url = value.trim();
  if (!/^http:\/\/(?:127\.0\.0\.1|localhost)(?::\d{1,5})?\/?$/i.test(url)) return false;
  try {
    return Boolean(new URL(url).hostname);
  } catch {
    return false;
  }
}

/** Use a server only when it identified itself in the local HTML response.
 * @example initialCompute("https://example.org", false).mode // "browser"
 */
export function initialCompute(origin: string, marked: boolean): Compute {
  return marked && isLocalhostUrl(origin)
    ? { mode: "local", url: origin, viaModal: false }
    : { mode: "browser" };
}

function httpsEndpoint(value: string): URL {
  const text = value.trim();
  if (!/^https:\/\/[^/\s\\]/i.test(text)) throw new Error("Enter the full HTTPS URL for your Modal endpoint.");
  const url = new URL(text);
  if (url.username || url.password || url.search || url.hash) {
    throw new Error("Use an endpoint URL without credentials, query parameters or a fragment.");
  }
  return url;
}

function object(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function optionalNumber(value: unknown): value is number | null {
  return value === null || finite(value);
}

function isTracePoint(value: unknown): boolean {
  return object(value) && [value.restart, value.step, value.objective].every(finite);
}

function isSpan(value: unknown): boolean {
  return object(value) && [value.code, value.reading, value.cipherGap, value.plainGap]
    .every((item) => typeof item === "string")
    && [value.cipherStart, value.cipherEnd, value.plainStart, value.plainEnd].every(finite);
}

function isKeyRow(value: unknown): boolean {
  return object(value) && typeof value.code === "string" && typeof value.reading === "string"
    && finite(value.probability) && finite(value.count);
}

function validRows(value: JsonObject): boolean {
  return Array.isArray(value.spans) && value.spans.length > 0 && value.spans.every(isSpan)
    && Array.isArray(value.key) && value.key.every(isKeyRow);
}

function isReading(value: unknown): boolean {
  if (value === null) return true;
  if (!object(value) || typeof value.decoded !== "string") return false;
  return validRows(value)
    && value.probabilityKind === "agreement"
    && ["estimated", "supplied", "none"].includes(String(value.wordBreaks));
}

function validCounters(value: JsonObject): boolean {
  return [value.stationaryStarts, value.cappedStarts, value.uncertifiedStarts, value.failedStarts, value.hills,
      value.activeContexts, value.charContexts, value.selectedStart,
      value.squaremAccepts, value.squaremProposals, value.consensusCount, value.lmOrder].every(finite)
    && [value.kktGap, value.dualGap, value.heldResidual, value.mapResidual,
      value.objectiveChange, value.valScore].every(optionalNumber);
}

function validFlags(value: JsonObject): boolean {
  return [value.valScorable, value.inSample, value.useSquarem, value.allowNulls, value.learnNullFraction]
    .every((item) => typeof item === "boolean")
    && (value.regularization === "pr1" || value.regularization === "none")
    && finite(value.maxNullFraction) && optionalNumber(value.nullFraction);
}

function isDiagnostics(value: unknown): boolean {
  if (value === null) return true;
  if (!object(value)) return false;
  return validCounters(value) && validFlags(value)
    && (value.heldOutUnit === "glyph" || value.heldOutUnit === "element")
    && ["stationary", "capped", "uncertified", "failed"].includes(String(value.status));
}

function isProgress(value: unknown): value is Progress {
  if (!object(value)) return false;
  if (![value.activeStart, value.activeStep].every((field) => field == null || finite(field))) return false;
  return [value.restart, value.restarts, value.step, value.elapsedMs].every(finite)
    && [value.steps, value.objective, value.bitsPerGlyph, value.progress].every(optionalNumber)
    && [null, "cpu", "cuda"].includes(value.device as string | null)
    && Array.isArray(value.trace) && value.trace.every(isTracePoint)
    && isReading(value.reading) && isDiagnostics(value.diagnostics);
}

function parsedProgress(value: unknown): Progress {
  if (!isProgress(value)) throw new Error("The server returned invalid job data.");
  return value;
}

function readSnapshot(value: unknown): JobSnapshot {
  if (!object(value)) throw new Error("The server returned invalid job data.");
  const progress = parsedProgress(value.progress);
  switch (value.status) {
    case "queued":
    case "running":
    case "cancelled":
      return { status: value.status, progress };
    case "done":
      if ([progress.reading, progress.diagnostics].includes(null)) throw new Error("Missing result.");
      return { status: "done", progress };
    case "error":
      return { status: "error", progress,
        error: "The solver could not finish this job. Check your inputs and compute settings." };
    default:
      throw new Error("The server returned an unknown job status.");
  }
}

// HTTP jobs

interface HttpCall {
  readonly url: string;
  readonly body?: object;
  readonly bearer?: string;
  readonly signal?: AbortSignal;
}

function httpError(status: number): string {
  switch (status) {
    case 400: return "The server rejected the inputs or settings.";
    case 401: return "The endpoint refused the bearer token.";
    case 403: return "The server denied access from this page.";
    case 404: return "The solve endpoint or job was not found.";
    case 413: return "The request is too large for this server.";
    case 429: return "The solver is busy. Try again when another job finishes.";
    default: return `The server returned HTTP ${status}.`;
  }
}

async function request(call: HttpCall): Promise<unknown> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (call.body) headers["Content-Type"] = "application/json";
  if (call.bearer) headers.Authorization = `Bearer ${call.bearer}`;
  const response = await fetch(call.url, {
    method: call.body ? "POST" : "GET", headers,
    body: call.body ? JSON.stringify(call.body) : undefined,
    signal: call.signal ?? AbortSignal.timeout(30_000),
    cache: "no-store", credentials: "omit", redirect: "error", referrerPolicy: "no-referrer",
  });
  return readResponse(response, isLocalhostUrl(new URL(call.url).origin));
}

async function readResponse(response: Response, local: boolean): Promise<unknown> {
  let result: unknown;
  try {
    result = await response.json();
  } catch {
    throw new Error(httpError(response.status));
  }
  if (!response.ok) {
    throw new Error(local && object(result) && typeof result.error === "string" ? result.error : httpError(response.status));
  }
  return result;
}

interface RemoteJob {
  readonly id: string;
  readonly snapshot: JobSnapshot;
}

interface RemoteCalls {
  readonly start: (input: SolveInput) => Promise<unknown>;
  readonly poll: (id: string, signal: AbortSignal) => Promise<unknown>;
  readonly cancel: (id: string) => Promise<unknown>;
}

function localBase(value: string): string {
  if (!isLocalhostUrl(value)) throw new Error("Use http://127.0.0.1 or http://localhost with your server port.");
  return new URL(value.trim()).origin;
}

/** Read the device selected by the local server.
 * @example await localDevice(LOCAL_URL, controller.signal)
 */
export async function localDevice(url: string, signal: AbortSignal): Promise<string> {
  const data = await request({ url: localBase(url) + "/api/health", signal });
  if (!object(data) || !data.cpu) throw new Error("Local solver unavailable.");
  return data.cuda ? "CUDA" : "CPU";
}

function localCalls(config: Extract<Compute, { mode: "local" }>): RemoteCalls {
  const base = localBase(config.url);
  return {
    start: (input) => request({
      url: `${base}/api/solve`,
      body: config.viaModal ? { ...input, viaModal: true } : input,
    }),
    poll: (id, signal) => request({ url: `${base}/api/jobs/${id}`, signal }),
    cancel: (id) => request({ url: `${base}/api/jobs/${id}/cancel`, body: {} }),
  };
}

function endpointCalls(config: Extract<Compute, { mode: "endpoint" }>): RemoteCalls {
  const url = httpsEndpoint(config.url).href;
  const bearer = config.bearer.trim();
  if (/^a[ks]-/i.test(bearer)) throw new Error("Enter the endpoint bearer token from your Modal Secret.");
  if (/[^\x21-\x7e]/.test(bearer) || bearer.length > 512) throw new Error("Enter a valid endpoint bearer token.");
  const job = (action: "poll" | "cancel", jobId: string, signal?: AbortSignal) =>
    request({ url, bearer, signal, body: { action, jobId } });
  return {
    start: (input) => request({ url, bearer, body: { action: "start", ...input } }),
    poll: (id, signal) => job("poll", id, signal),
    cancel: (id) => job("cancel", id),
  };
}

function started(value: unknown): RemoteJob {
  if (!object(value) || typeof value.jobId !== "string" || !/^[A-Za-z0-9_.-]{16,512}$/.test(value.jobId)) {
    throw new Error("The server returned an invalid job identifier.");
  }
  return { id: value.jobId, snapshot: readSnapshot(value) };
}

function pause(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 450));
}

// A remote step can omit a previously delivered alignment. Preserve the whole
// scored checkpoint until a more recent one arrives or the job completes.
function currentProgress(previous: Progress, update: Progress): Progress {
  if (update.progress === null) return previous;
  if (update.reading && update.diagnostics) return update;
  if (!previous.reading) return update;
  return {
    ...previous, activeStart: update.activeStart, activeStep: update.activeStep,
    progress: update.progress, elapsedMs: update.elapsedMs,
  };
}

async function poll(
  calls: RemoteCalls, initial: RemoteJob, controller: AbortController, onUpdate: Listener,
): Promise<void> {
  let snapshot = initial.snapshot;
  let progress = snapshot.progress;
  while (!controller.signal.aborted) {
    switch (snapshot.status) {
      case "done":
        onUpdate({ kind: "complete", progress: snapshot.progress });
        return;
      case "error":
        onUpdate({ kind: "error", message: snapshot.error });
        return;
      case "cancelled":
        onUpdate({ kind: "error", message: "The server cancelled this job." });
        return;
      default:
        progress = currentProgress(progress, snapshot.progress);
        onUpdate({ kind: "progress", progress });
    }
    await pause();
    if (controller.signal.aborted) return;
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(20_000)]);
    snapshot = readSnapshot(await calls.poll(initial.id, signal));
  }
}

function runRemote(calls: RemoteCalls, input: SolveInput, onUpdate: Listener): Cancel {
  const controller = new AbortController();
  let id: string | null = null;
  const cancel = () => {
    if (id) void calls.cancel(id).catch(() => { /* The job may already have ended. */ });
  };
  const run = async () => {
    const initial = started(await calls.start(input));
    id = initial.id;
    if (controller.signal.aborted) {
      cancel();
      return;
    }
    await poll(calls, initial, controller, onUpdate);
  };
  void run().catch((error: unknown) => {
    if (controller.signal.aborted) return;
    cancel();
    const message = error instanceof TypeError || error instanceof DOMException
      ? "Could not reach the server. Check its address and allowed origins."
      : error instanceof Error ? error.message : "The server connection failed.";
    onUpdate({ kind: "error", message });
  });
  return () => {
    if (controller.signal.aborted) return;
    controller.abort();
    cancel();
  };
}

/** Start a solve. Call the returned function to cancel it.
 * @example const cancel = runCompute(input, config, onUpdate, () => new SolverWorker())
 */
export function runCompute(
  input: SolveInput, config: Compute, onUpdate: Listener, createWorker: () => SolverWorker,
): Cancel {
  switch (config.mode) {
    case "browser": return runBrowser(input, onUpdate, createWorker);
    case "local": return runRemote(localCalls(config), input, onUpdate);
    case "endpoint": return runRemote(endpointCalls(config), input, onUpdate);
  }
}
