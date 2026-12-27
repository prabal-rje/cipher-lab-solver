// Check the credential boundary, including redirect handling and HTTPS isolation.

import assert from "node:assert/strict";
import test from "node:test";
import { initialCompute, isLocalhostUrl, LOCAL_URL, runCompute } from "./compute.ts";
import type { Compute } from "./compute.ts";
import { DEFAULT_SETTINGS } from "../solver/types.ts";
import { createSearch } from "../solver/solver.ts";
import type { Progress } from "../solver/types.ts";
import type { SolverWorker } from "./browser.ts";
import type { SearchEvent } from "../solver/starts.ts";
import { snapshot } from "../solver/starts.ts";

const unexpected = (): never => { throw new Error("Unexpected local worker"); };
const input = { ciphertext: "01", reference: "ab ab", clues: { "0": "a" }, settings: DEFAULT_SETTINGS };
test("a static site makes no implicit connection, even on the default server port", () => {
  assert.deepEqual(initialCompute(LOCAL_URL, false), { mode: "browser" });
  assert.deepEqual(initialCompute("https://example.org", true), { mode: "browser" });
  assert.deepEqual(initialCompute(LOCAL_URL, true), { mode: "local", url: LOCAL_URL, viaModal: false });
});

test("a browser run posts once to the worker and cancels without an HTTP request", (context) => {
  const http = context.mock.method(globalThis, "fetch", unexpected);
  const postMessage = context.mock.fn((_body: unknown) => {});
  const terminate = context.mock.fn(() => {});
  const config = initialCompute(LOCAL_URL, false);
  const one = { ...input, settings: { ...input.settings, restarts: 1 } };
  const cancel = runCompute(one, config, unexpected, () => ({
    onmessage: null, onerror: null, postMessage, terminate,
  }));
  assert.deepEqual(postMessage.mock.calls.map((call) => call.arguments), [[{ input: one, restart: 1 }]]);
  cancel();
  assert.equal(terminate.mock.callCount(), 1);
  assert.equal(http.mock.callCount(), 0);
});

test("local jobs require explicit loopback and deployed jobs require HTTPS", () => {
  for (const url of [
    "https://localhost", "http://127.1", "http://2130706433", "http://[::1]",
    "http://localhost.example.test", "http://localhost@other.example.test",
    "http://127.0.0.1/path", "http://localhost?x", "http://localhost:65536",
  ]) {
    assert.equal(isLocalhostUrl(url), false, url);
    assert.throws(() => runCompute(input, { mode: "local", url, viaModal: true }, () => {}, unexpected));
  }
  for (const url of ["http://127.0.0.1:8765", "http://localhost/", "http://localhost:9999"]) {
    assert.equal(isLocalhostUrl(url), true, url);
  }
  for (const url of ["http://example.org", "https://a:b@example.org", "https://example.org?q=x"]) {
    assert.throws(() => runCompute(input, { mode: "endpoint", url, bearer: "" }, () => {}, unexpected));
  }
  assert.throws(() => runCompute(input, {
    mode: "endpoint", url: "https://workspace.example.test", bearer: "as-fixture-account-secret",
  }, () => {}, unexpected), /endpoint bearer token/);
});

test("a provisional alignment becomes a ranked result and cannot change after stop", () => {
  const pool: SolverWorker[] = [];
  const updates: Progress[] = [];
  const settings = { ...DEFAULT_SETTINGS, maxCodeWidth: 1, steps: 2, restarts: 5 };
  const request = { ...input, settings, clues: {} };
  const candidate = createSearch(request)(1, () => {});
  let terminated = 0;
  const stop = runCompute(request, { mode: "browser" }, (event) => {
    if (event.kind === "progress") updates.push(event.progress);
  }, () => {
    const worker = { onmessage: null, onerror: null, postMessage() {}, terminate() { terminated++; } };
    pool.push(worker);
    return worker;
  });
  const send = (lane: number, data: SearchEvent) => {
    pool[lane].onmessage!.call({} as Worker, new MessageEvent("message", { data }));
  };
  send(0, { kind: "step", step: 1 });
  assert.equal(updates.at(-1)?.activeStep, 1);
  send(0, { kind: "preview", result: candidate });
  assert.equal(updates.at(-1)?.restart, 0);
  assert.equal(updates.at(-1)?.interim, true);
  assert.deepEqual(updates.at(-1)?.reading, candidate.reading);
  const second = pool.length > 1 ? 1 : 0;
  send(second, { kind: "finish", result: { ...candidate, restart: 2, objective: -3 } });
  send(0, { kind: "finish", result: { ...candidate, objective: -5 } });
  const retained = updates.at(-1);
  assert.equal(retained?.diagnostics?.selectedStart, 2);
  assert.equal(retained?.restart, 2);
  assert.equal(retained?.objective, -3);
  assert.deepEqual(retained?.trace.map((item) => item.restart), [1, 2]);
  stop();
  send(0, { kind: "finish", result: { ...candidate, objective: -1 } });
  assert.equal(updates.at(-1), retained);
  assert.equal(terminated, pool.length);
});

test("a sparse Modal step keeps the scored alignment and Stop cancels its job", async (context) => {
  const jobId = "test-progress-1234";
  const first = createSearch(input)(1, () => {});
  const progress = { ...snapshot(input.settings, [first], 0.1, 300), device: "cuda" };
  const actions: string[] = [];
  context.mock.method(globalThis, "fetch", async (_url: string, request: RequestInit) => {
    const body = JSON.parse(String(request.body));
    actions.push(body.action);
    if (body.action !== "start") assert.equal(body.jobId, jobId);
    const tick = { ...progress, progress: 0.12, reading: null, diagnostics: null, activeStart: 2, activeStep: 8 };
    return Response.json({ jobId, status: "running", progress: body.action === "start" ? progress : tick });
  });
  const config: Compute = { mode: "endpoint", url: "https://compute.example.test", bearer: "" };
  const retained = await new Promise<Progress>((resolve, reject) => {
    const stop = runCompute(input, config, (event) => {
      if (event.kind === "error") return reject(new Error(event.message));
      if (event.progress.activeStart === 2) {
        stop();
        resolve(event.progress);
      }
    }, unexpected);
  });
  assert.equal(retained.activeStep, 8);
  assert.equal(retained.objective, first.objective);
  assert.deepEqual(retained.reading, first.reading);
  assert.deepEqual(actions, ["start", "poll", "cancel"]);
});

test("credentials go only to their selected connector and redirects are rejected", async (context) => {
  const fetchMock = context.mock.method(globalThis, "fetch",
    async (_url: string, _request: RequestInit) => new Response("{}", { status: 400 }));
  const local: Compute = { mode: "local", url: LOCAL_URL, viaModal: true };
  const endpoint: Compute = { mode: "endpoint", url: "https://workspace.example.test", bearer: "example-bearer" };
  for (const config of [local, endpoint]) {
    await new Promise<void>((resolve) => {
      runCompute(input, config, () => resolve(), unexpected);
    });
  }
  const [localRequest, endpointRequest] = fetchMock.mock.calls.map((call) => call.arguments[1]);
  assert.ok(localRequest && endpointRequest);
  assert.equal(localRequest.redirect, "error");
  assert.equal(endpointRequest.redirect, "error");
  assert.deepEqual(JSON.parse(String(localRequest.body)), { ...input, viaModal: true });
  assert.deepEqual(JSON.parse(String(endpointRequest.body)), { ...input, action: "start" });
  assert.equal(new Headers(localRequest.headers).get("authorization"), null);
  assert.equal(new Headers(endpointRequest.headers).get("authorization"), "Bearer example-bearer");
});
