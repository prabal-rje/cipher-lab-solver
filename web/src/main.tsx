// Keep the overview and questions available before the workspace loads.
import { StrictMode } from "react";
import type { ReactNode } from "react";
import { createRoot } from "react-dom/client";
import App, { Tools } from "./App";
import { ShareWithAgent } from "./components/Details";

function mount(id: string, child: ReactNode) {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing page element: ${id}`);
  createRoot(element).render(<StrictMode>{child}</StrictMode>);
}

mount("agent", <ShareWithAgent />);
mount("tools", <Tools />);
mount("root", <App />);
