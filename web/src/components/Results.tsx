import { ArrowDown, ArrowDownUp, ArrowUp, Download, Square } from "lucide-react";
import { useState, type KeyboardEvent } from "react";
import { exportCsv, exportJson } from "../lib/export.ts";
import { compareRows } from "../lib/reading.ts";
import { useElapsed } from "../lib/use-display.ts";
import type { Run } from "../lib/use-solve.ts";
import type { Diagnostics, KeyRow, Progress, Reading, Settings, SolveInput, TracePoint } from "../solver/types.ts";
import { Alignment } from "./Alignment";

function glyph(unit: string) {
  return unit === "_" ? "␣" : unit || "∅";
}

const COLUMNS = [
  ["code", "Element"], ["reading", "Reading"], ["probability", "Share"], ["count", "Count"],
] as const;

function KeyTable({ reading }: { reading: Reading }) {
  const [sort, setSort] = useState<{ column: keyof KeyRow; descending: boolean }>({ column: "count", descending: true });
  const [query, setQuery] = useState("");
  const rows = [...reading.key].sort((a, b) => (sort.descending ? -1 : 1) * compareRows(a, b, sort.column));
  const change = (column: keyof KeyRow) => setSort((previous) => ({
    column, descending: previous.column === column ? !previous.descending : column === "count" || column === "probability",
  }));
  const visible = rows.filter((row) => row.code.includes(query) || glyph(row.reading).includes(query));
  return <section className="key">
    <div className="row">
      <h3>Fitted key</h3>
      <div className="actions">
        <button className="inline-action" onClick={() => exportCsv(rows, reading.probabilityKind)}><Download /> CSV</button>
        <button className="inline-action" onClick={() => exportJson("cipher-lab-key.json", {
          probabilityKind: reading.probabilityKind, key: rows,
        })}><Download /> JSON</button>
      </div>
    </div>
    <p>Every element keeps its most frequent reading in the selected start. Share gives the fraction of its
      occurrences that had this reading before that step.</p>
    <input type="search" aria-label="Filter key" placeholder="Find an element or reading"
      value={query} onChange={({ target }) => setQuery(target.value)} />
    <div className="table-frame">
      <table>
        <thead><tr>{COLUMNS.map(([column, label]) => {
          const active = sort.column === column;
          const direction = sort.descending ? "descending" : "ascending";
          const Icon = active ? sort.descending ? ArrowDown : ArrowUp : ArrowDownUp;
          return <th key={column} scope="col" aria-sort={active ? direction : "none"}>
            <button onClick={() => change(column)}>{label} <Icon /></button>
          </th>;
        })}</tr></thead>
        <tbody>{visible.map((row) => <tr key={row.code}>
          <td>{row.code}</td><td>{glyph(row.reading)}</td>
          <td>{(row.probability * 100).toFixed(1)}%</td><td>{row.count}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <p>{visible.length} of {rows.length} cipher elements. Exports include the full key.</p>
  </section>;
}

function fixed(value: number | null, places = 3) {
  return value === null ? "n/a" : value.toFixed(places);
}

function StartScores({ trace, selected }: { trace: readonly TracePoint[]; selected: number }) {
  return <div className="table-frame">
    <table>
      <thead><tr><th>Random start</th><th>Updates</th><th>Fitting score</th></tr></thead>
      <tbody>{trace.map(({ restart, step, objective }) =>
        <tr key={restart} className={restart === selected ? "winner" : ""}>
          <td>{restart}{restart === selected ? " ✓" : ""}</td><td>{step}</td><td>{fixed(objective, 5)}</td>
        </tr>)}</tbody>
    </table>
  </div>;
}

function Scores({ progress, diag, settings }: { progress: Progress; diag: Diagnostics; settings: Settings }) {
  const accepted = diag.useSquarem ? `${diag.squaremAccepts} of ${diag.squaremProposals} accepted` : "Off";
  const holdout = progress.device === "browser"
    ? "The browser fits the whole input. Choose Local or Modal for a held-out score."
    : progress.bitsPerGlyph === null
    ? "No independent score was available for this input."
    : "A lower score indicates better prediction on the held-out ciphertext.";
  return <section className="scores">
    <div className="row">
      <h3>Fit diagnostics</h3>
      <button className="inline-action" onClick={() => exportJson("cipher-lab-fit.json", { ...progress, settings })}>
        <Download /> Run JSON
      </button>
    </div>
    <dl className="score-grid">
      <div><dt>Fitting score</dt><dd>{fixed(progress.objective)}</dd></div>
      <div><dt>Held-out score</dt><dd>{fixed(progress.bitsPerGlyph)} <small>bits/{diag.heldOutUnit}</small></dd></div>
    </dl>
    <p>{progress.interim ? "This is a provisional key from the first start." :
      "The highest eligible fitting score selects the key."} {holdout}</p>
    <dl className="stats">
      <div><dt>Selected start</dt><dd>{diag.selectedStart} · {diag.status}</dd></div>
      <div><dt>Start agreement</dt><dd>{diag.consensusCount} elements</dd></div>
      <div><dt>Character n-gram order</dt><dd>{diag.lmOrder}</dd></div>
      <div><dt>Active contexts</dt><dd>{diag.activeContexts} of {diag.charContexts}</dd></div>
      {diag.englishKeySearch && <div><dt>Key search</dt><dd>English four-letter groups</dd></div>}
      <div><dt>SQUAREM</dt><dd>{accepted}</dd></div>
      <div><dt>KKT gap</dt><dd>{diag.kktGap?.toExponential(3) ?? "n/a"}</dd></div>
      <div><dt>Stationary starts</dt><dd>{diag.stationaryStarts}</dd></div>
      <div><dt>Capped starts</dt><dd>{diag.cappedStarts}</dd></div>
      <div><dt>Uncertified starts</dt><dd>{diag.uncertifiedStarts}</dd></div>
      <div><dt>PR1 dual gap</dt><dd>{diag.dualGap?.toExponential(3) ?? "n/a"}</dd></div>
      <div><dt>Null fraction</dt><dd>{fixed(diag.nullFraction)}</dd></div>
      <div><dt>Failed starts</dt><dd>{diag.failedStarts}</dd></div>
    </dl>
    {diag.status !== "stationary" && <p className="fit-note">
      {diag.status === "capped"
        ? "This start reached the update limit. Increase the limit to continue testing convergence."
        : "The solver did not certify convergence. Compare the reading across seeds and against independent clues."}
    </p>}
    <StartScores trace={progress.trace} selected={diag.selectedStart} />
    <p>Start agreement counts recurring elements for which at least 80% of the polled starts support one reading.
      A short reference can use fewer contexts than the budget allows.</p>
  </section>;
}

const VIEWS = ["Reading", "Key", "Scores"] as const;
type View = typeof VIEWS[number];

function tabs(event: KeyboardEvent<HTMLButtonElement>, index: number, change: (view: View) => void) {
  const positions = { ArrowRight: (index + 1) % 3, ArrowLeft: (index + 2) % 3, Home: 0, End: 2 };
  if (!Object.hasOwn(positions, event.key)) return;
  event.preventDefault();
  const destination = VIEWS[positions[event.key as keyof typeof positions]];
  change(destination);
  document.getElementById("tab-" + destination)?.focus();
}

function Complete({ progress, elapsed, input }: { progress: Progress; elapsed: string; input: SolveInput }) {
  const [view, setView] = useState<View>("Reading");
  const { reading, diagnostics } = progress;
  if (!reading || !diagnostics) return <p role="alert">The run returned no reading.</p>;
  return <div className="complete">
    {progress.stoppedEarly && <p className="stopped" role="status">{progress.interim
      ? `Stopped early during the first start. Kept the reading at step ${progress.step}.`
      : `Stopped early after ${progress.restart} of ${progress.restarts} starts. Kept the best reading.`}</p>}
    <div className="tabs-row">
      <div className="tabs" role="tablist" aria-label="Result views">
        {VIEWS.map((label, index) => <button key={label} role="tab" aria-selected={label === view}
          aria-controls="result-view" id={"tab-" + label} tabIndex={label === view ? 0 : -1}
          onClick={() => setView(label)} onKeyDown={(event) => tabs(event, index, setView)}>
          {label}
        </button>)}
      </div>
      <span role="status">{progress.device === "browser" ? "In-Browser" : progress.device?.toUpperCase()} · {elapsed}</span>
    </div>
    <div role="tabpanel" id="result-view" aria-labelledby={"tab-" + view}>
      {view === "Reading" && <Alignment reading={reading} reference={input.reference} />}
      {view === "Key" && <KeyTable reading={reading} />}
      {view === "Scores" && <Scores progress={progress} diag={diagnostics} settings={input.settings} />}
    </div>
  </div>;
}

interface ResultProps {
  run: Run;
  input: SolveInput;
  onStop: () => void;
}

function Running({ run, input, onStop, elapsed }: ResultProps & { elapsed: string }) {
  const { progress } = run;
  const { restarts, steps } = input.settings;
  const start = progress?.activeStart ?? Math.min(restarts, (progress?.restart ?? 0) + 1);
  const step = progress?.activeStep ?? 0;
  const fraction = progress?.progress ?? undefined;
  const keep = progress?.reading && progress.diagnostics;
  return <div className="pending">
    <div className="row">
      <h3>Fitting the key</h3>
      <span>{fraction !== undefined && `${Math.floor(100 * fraction)}% · `}{elapsed}</span>
    </div>
    <progress aria-label="Fit progress" max={1} value={fraction} />
    <div className="row progress-line">
      <span>Start {start} of {restarts} · Step {step}/{steps}</span>
      <span role="status">{progress?.restart ?? 0} complete</span>
    </div>
    <div className="preview">
      {keep && <>
        <div className="row">
          <h3>{progress.interim ? "First reading" : "Best reading so far"}</h3>
          <span>Fitting score {fixed(progress.objective)}</span>
        </div>
        <p dir="auto">{progress.reading.decoded || "The current key assigns only nulls."}</p>
      </>}
    </div>
    <button type="button" className="back-solver" onClick={onStop}>
      <Square aria-hidden="true" /> {keep ? "Stop & keep best" : "Cancel"}
    </button>
  </div>;
}

/** Show the fit status, then the reading, key and convergence diagnostics.
 * @example <Results run={run} input={input} onStop={stop} />
 */
export function Results({ run, input, onStop }: ResultProps) {
  const elapsed = useElapsed(run);
  const busy = run.status === "running";
  const progress = run.progress;
  // Browser translation would rewrite the reading and break its updates.
  return <section className="results" translate="no" aria-labelledby="result-heading">
    <h2 className="visually-hidden" id="result-heading">Decipherment results</h2>
    {busy && <Running run={run} input={input} onStop={onStop} elapsed={elapsed} />}
    {run.status === "error" && <p role="alert">{run.message}</p>}
    {(run.status === "complete" || run.status === "stopped") && progress &&
      <Complete progress={progress} elapsed={elapsed} input={input} />}
  </section>;
}
