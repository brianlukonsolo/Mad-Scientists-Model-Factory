import { ReactFlowProvider } from "@xyflow/react";
import { useEffect, useState } from "react";
import { pct, type Template } from "./api";
import { Canvas } from "./canvas/Canvas";
import { Drawer } from "./drawer/Drawer";
import { Inspector } from "./inspector/Inspector";
import { useStore, type NodeId } from "./store";

interface PaletteItem { label: string; node: NodeId; template?: Template; features?: "tfidf" | "embeddings" }
const PALETTE: { group: string; color: string; items: PaletteItem[] }[] = [
  { group: "Data", color: "var(--src)", items: [{ label: "Data source", node: "data" }, { label: "Field map", node: "fields" }] },
  { group: "Prepare", color: "var(--prep)", items: [
    { label: "Split", node: "split" }, { label: "TF-IDF features", node: "features", features: "tfidf" },
    { label: "Sentence embeddings", node: "features", features: "embeddings" },
  ] },
  { group: "Model", color: "var(--layer)", items: [
    { label: "Hidden layers", node: "layers", template: "mlp" }, { label: "Linear", node: "layers", template: "linear" },
    { label: "Text CNN", node: "layers", template: "textcnn" }, { label: "Transformer fine-tune", node: "layers", template: "transformer" },
    { label: "Image CNN", node: "layers", template: "image" }, { label: "Output", node: "output" },
  ] },
  { group: "Train", color: "var(--train)", items: [{ label: "Trainer", node: "trainer" }] },
  { group: "Evaluate", color: "var(--eval)", items: [{ label: "Evaluator", node: "evaluator" }] },
  { group: "Export", color: "var(--export)", items: [{ label: "ONNX, INT8 and package", node: "export" }] },
];

function Brand() {
  return (
    <div className="brand">
      <svg width="28" height="28" viewBox="0 0 32 32" aria-hidden>
        <rect width="32" height="32" rx="8" fill="#0B6E62" />
        <path d="M13 7h6M14 7v6.5L8.6 23a2.4 2.4 0 0 0 2.1 3.6h10.6a2.4 2.4 0 0 0 2.1-3.6L18 13.5V7" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M11 20.5h10l2 3.4a1.3 1.3 0 0 1-1.1 2H10.1a1.3 1.3 0 0 1-1.1-2z" fill="#9BE3D2" />
      </svg>
      <span className="brand-long">Mad Scientist's Model Factory</span>
      <span className="brand-short">MSMF</span>
    </div>
  );
}

function TopBar() {
  const cfg = useStore((s) => s.config);
  const saveState = useStore((s) => s.saveState);
  const setConfig = useStore((s) => s.setConfig);
  const runs = useStore((s) => s.runs);
  const sys = useStore((s) => s.system);
  const startRun = useStore((s) => s.startRun);
  const checkShapes = useStore((s) => s.checkShapes);
  const busy = useStore((s) => s.dryrunBusy);
  const openRun = useStore((s) => s.openRun);
  const setDrawer = useStore((s) => s.setDrawer);
  const ready = !!cfg?.dataset_id && !!cfg.fields.target && cfg.fields.inputs.length > 0;
  const last = runs.find((r) => r.summary?.sets.test);
  const running = sys?.queue.running != null;
  return (
    <header className="top">
      <Brand />
      <div className="crumb">
        <span>Pipeline</span>
        <input aria-label="Pipeline name" value={cfg?.name ?? ""} onChange={(e) => setConfig((c) => { c.name = e.target.value; })} />
        <span className={`saved ${saveState}`}>{{ saved: "Saved", saving: "Saving…", unsaved: "Unsaved changes", error: "Not saved" }[saveState]}</span>
      </div>
      <div className="right">
        {last && (
          <button className="last" onClick={() => { void openRun(last.id, "evaluation"); setDrawer(true, "evaluation"); }}>
            Last result, run {last.id}: <b>{pct(last.summary!.sets.test.accuracy)}</b> test accuracy
          </button>
        )}
        <button className="btn" disabled={!cfg || busy} onClick={() => void checkShapes()}>{busy ? "Checking…" : "Check shapes"}</button>
        <button className="btn primary" disabled={!ready} title={ready ? undefined : "Choose data and the column to predict first"} onClick={() => void startRun()}>
          <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden><path d="M2 1.2v9.6L10.5 6z" fill="currentColor" /></svg>
          {running ? "Queue run" : "Run pipeline"}
        </button>
      </div>
    </header>
  );
}

function Palette() {
  const [q, setQ] = useState("");
  const select = useStore((s) => s.select);
  const setConfig = useStore((s) => s.setConfig);
  const setTemplate = useStore((s) => s.setTemplate);
  const template = useStore((s) => s.config?.model.template);
  const fkind = useStore((s) => s.config?.features.kind);
  const sys = useStore((s) => s.system);
  const query = q.trim().toLowerCase();
  return (
    <nav className="palette" aria-label="Blocks">
      <input className="search" placeholder="Find a block" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Find a block" />
      <div className="groups">
        {PALETTE.map((g) => {
          const items = g.items.filter((i) => !query || i.label.toLowerCase().includes(query));
          if (!items.length) return null;
          return (
            <div className="group" key={g.group}>
              <h4>{g.group}</h4>
              {items.map((i) => {
                const dense = template === "linear" || template === "mlp";
                const current = i.template ? template === i.template : i.features ? dense && fkind === i.features : false;
                const na = !!i.features && !dense;
                return (
                  <button key={i.label} className={`item ${na ? "later" : ""} ${current ? "current" : ""}`}
                    title={na ? "Feature choices apply to the Linear and Hidden layers models" : undefined}
                    onClick={() => {
                      if (i.template && i.template !== template) setTemplate(i.template);
                      if (i.features && !na) setConfig((c) => { c.features.kind = i.features!; });
                      select(i.node);
                    }}>
                    <i style={{ background: g.color }} />
                    <span>{i.label}</span>
                    {current && <small className="cur">In use</small>}
                  </button>
                );
              })}
            </div>
          );
        })}
      </div>
      <div className="sysbox">
        {sys?.gpu ? (
          <>
            <b>{sys.gpu.name}</b>
            <div className="meter" title={`${sys.gpu.mem_used_gb.toFixed(1)} of ${sys.gpu.mem_total_gb.toFixed(1)} GB in use`}>
              <span style={{ width: `${(sys.gpu.mem_used_gb / sys.gpu.mem_total_gb) * 100}%` }} />
            </div>
            <small>{sys.gpu.mem_used_gb.toFixed(1)} of {sys.gpu.mem_total_gb.toFixed(0)} GB, {sys.gpu.util}% busy{sys.gpu.temp_c ? `, ${sys.gpu.temp_c} °C` : ""}</small>
          </>
        ) : <b>No NVIDIA GPU found, training uses the CPU</b>}
        {sys?.workspace_synced && <small className="warnline">The workspace is inside OneDrive, so checkpoints will sync.</small>}
        <small className="ws" title={sys?.workspace}>Workspace: {sys?.workspace}</small>
      </div>
    </nav>
  );
}

export default function App() {
  const init = useStore((s) => s.init);
  const ready = useStore((s) => s.ready);
  const error = useStore((s) => s.error);
  const toast = useStore((s) => s.toast);
  useEffect(() => { void init(); }, [init]);
  if (error) return <div className="fatal"><h1>MSMF cannot start</h1><p>{error}</p></div>;
  return (
    <ReactFlowProvider>
      <div className="app">
        <TopBar />
        <Palette />
        <main className="center">
          {ready ? <Canvas /> : <div className="canvas loading">Loading the factory floor…</div>}
          <Drawer />
        </main>
        <Inspector />
        {toast && <div className={`toast ${toast.kind}`} role="status">{toast.text}</div>}
      </div>
    </ReactFlowProvider>
  );
}

