import { useEffect, useState } from "react";
import type { Run } from "./use-solve.ts";

type Theme = "light" | "dark";
const DARK_QUERY = "(prefers-color-scheme: dark)";

// The stylesheet follows the system theme before this runs. The root class then mirrors the theme in use.
/** Follow the system theme until the user overrides it.
 * @example const [theme, setTheme] = useTheme()
 */
export function useTheme(): readonly [Theme, (theme: Theme) => void] {
  const [system, setSystem] = useState<Theme>(() => (window.matchMedia(DARK_QUERY).matches ? "dark" : "light"));
  const [chosen, setChosen] = useState<Theme | null>(null);
  useEffect(() => {
    const query = window.matchMedia(DARK_QUERY);
    const follow = () => setSystem(query.matches ? "dark" : "light");
    query.addEventListener("change", follow);
    return () => query.removeEventListener("change", follow);
  }, []);
  const theme = chosen ?? system;
  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    document.documentElement.classList.toggle("light", theme === "light");
  }, [theme]);
  return [theme, setChosen];
}

function elapsedLabel(milliseconds: number): string {
  if (milliseconds < 1_000) return `${Math.round(milliseconds)} ms`;
  if (milliseconds < 60_000) return `${(milliseconds / 1_000).toFixed(1)} s`;
  const seconds = Math.floor(milliseconds / 1_000);
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

/** Format live wall time while fitting and the solver time after completion.
 * @example const elapsed = useElapsed(run)
 */
export function useElapsed(run: Run): string {
  const [now, setNow] = useState(0);
  const running = run.status === "running";
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => setNow(performance.now()), 180);
    return () => window.clearInterval(timer);
  }, [running]);
  if (running) return elapsedLabel(Math.max(now - run.started, run.progress?.elapsedMs ?? 0));
  return run.progress ? elapsedLabel(run.progress.elapsedMs) : "…";
}
