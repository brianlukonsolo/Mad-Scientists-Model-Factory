import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/instrument-sans";
import "@xyflow/react/dist/style.css";
import "./styles.css";
import App from "./App";
import { useStore } from "./store";
import { Boundary } from "./ui/Boundary";

// Whatever slips past everything else is said out loud instead of leaving a control that seems to do nothing.
const surprise = (e: unknown) => {
  const text = e instanceof Error ? e.message : String(e ?? "");
  if (!text || /ResizeObserver|AbortError/.test(text) || !useStore.getState().online) return;
  useStore.getState().notify(`That did not work: ${text}`, "error");
};
window.addEventListener("error", (e) => surprise(e.error));
window.addEventListener("unhandledrejection", (e) => { surprise(e.reason); });

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Boundary name="MSMF" whole><App /></Boundary>
  </StrictMode>,
);
