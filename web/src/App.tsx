import { Moon, Sun } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Citation } from "./components/Details";
import { SourceControls } from "./components/SourceControls";
import { Results } from "./components/Results";
import { useTheme } from "./lib/use-display";
import { mountDust } from "./lib/dust";
import { useSolve } from "./lib/use-solve";
import type { Compute } from "./lib/compute";
import type { SolveInput } from "./solver/types";

/** Change the color scheme without fetching external assets.
 * @example <Tools />
 */
export function Tools() {
  const [theme, setTheme] = useTheme();
  useEffect(() => mountDust(document.querySelector<HTMLCanvasElement>("#dust")), []);
  const dark = theme === "dark";
  const next = dark ? "light" : "dark";
  return <button className="icon-button" aria-label={`Switch to ${next} theme`} onClick={() => setTheme(next)}>
    {dark ? <Sun /> : <Moon />}
  </button>;
}

/** Reveal the reading only after the first request.
 * @example <App />
 */
export default function App() {
  const { run, start, stop, reset } = useSolve();
  const [request, setRequest] = useState<SolveInput | null>(null);
  const output = useRef<HTMLDivElement>(null);
  const complete = run.status === "complete" || run.status === "stopped";
  const launch = (input: SolveInput, config: Compute) => {
    setRequest(input);
    start(input, config);
  };
  const returnToInputs = useCallback(() => {
    reset();
    setRequest(null);
    document.querySelectorAll<HTMLDetailsElement>("#editor details[open]").forEach((item) => {
      item.open = false;
    });
    document.getElementById("home")?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }, [reset]);
  useEffect(() => {
    const home = document.getElementById("home");
    home?.addEventListener("click", returnToInputs);
    return () => home?.removeEventListener("click", returnToInputs);
  }, [returnToInputs]);
  useEffect(() => {
    if (!complete && run.status !== "running") return;
    window.scrollTo(0, 0);
    const target = complete ? '[role="tab"]' : ".pending button";
    output.current?.querySelector<HTMLElement>(target)?.focus({ preventScroll: true });
  }, [run.status, complete]);
  return <>
    <div className="workspace">
      <SourceControls running={run.status === "running"} complete={complete}
        onStart={launch} onEdit={reset} onBack={returnToInputs} />
      {request && run.status !== "idle" && <div className="output" ref={output}>
        <Results key={run.id} run={run} input={request} onStop={stop} />
      </div>}
    </div>
    <div className="byline">
      <span>By Prabal Gupta</span>
      <a className="link" href="https://prabal.ca/cipher-lab-release">Release notes</a>
      <Citation />
    </div>
  </>;
}
