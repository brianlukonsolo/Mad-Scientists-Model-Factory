import { ReactFlowProvider } from "@xyflow/react";
import { useEffect, useState } from "react";
import { pct, type Template } from "./api";
import { Canvas } from "./canvas/Canvas";
import { Drawer } from "./drawer/Drawer";
import { Inspector } from "./inspector/Inspector";
import { Guide } from "./learn/Guide";
import { Learn } from "./learn/Learn";
import { useLearn } from "./learn/state";
import { ConflictDialog, FolderRequests, PipelineMenu } from "./PipelineMenu";
import { usesFeatures, useStore, type NodeId } from "./store";
import { Boundary } from "./ui/Boundary";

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
    { label: "Image CNN", node: "layers", template: "image" }, { label: "Custom plugin", node: "layers", template: "plugin" }, { label: "Output", node: "output" },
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

function LearnButton() {
  const page = useLearn((s) => s.page);
  const open = useLearn((s) => s.open);
  return <button className={`btn sm learnbtn ${page !== null ? "on" : ""}`} aria-pressed={page !== null} onClick={() => open(page === null ? "" : null)}>{page === null ? "Learn" : "Back to the canvas"}</button>;
}

function TopBar() {
  const cfg = useStore((s) => s.config);
  const saveState = useStore((s) => s.saveState);
  const setConfig = useStore((s) => s.setConfig);
  const online = useStore((s) => s.online);
  const revert = useStore((s) => s.revert);
  const runs = useStore((s) => s.runs);
  const sys = useStore((s) => s.system);
  const startRun = useStore((s) => s.startRun);
  const checkShapes = useStore((s) => s.checkShapes);
  const busy = useStore((s) => s.dryrunBusy);
  const past = useStore((s) => s.past.length);
  const future = useStore((s) => s.future.length);
  const undo = useStore((s) => s.undo);
  const redo = useStore((s) => s.redo);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement).closest("input, textarea, select");
      if (typing || !(e.ctrlKey || e.metaKey)) return;
      const k = e.key.toLowerCase();
      if (k === "z" || k === "y") { e.preventDefault(); if (k === "y" || e.shiftKey) redo(); else undo(); }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [undo, redo]);
  const openRun = useStore((s) => s.openRun);
  const setDrawer = useStore((s) => s.setDrawer);
  const ready = !!cfg?.dataset_id && !!cfg.fields.target && cfg.fields.inputs.length > 0;
  const pid = useStore((s) => s.pipeline?.id);
  const last = runs.find((r) => r.pipeline_id === pid && r.summary?.sets.test?.accuracy != null);
  const running = sys?.queue.running != null;
  return (
    <header className="top">
      <Brand />
      <LearnButton />
      <div className="crumb">
        <PipelineMenu />
        <input aria-label="Pipeline name" value={cfg?.name ?? ""} onChange={(e) => setConfig((c) => { c.name = e.target.value; })} />
        <span className={`saved ${saveState}`}>{{ saved: "Saved", saving: "Saving…", unsaved: "Unsaved changes", error: "Not saved" }[saveState]}</span>
        {saveState === "error" && online && <button className="btn sm" title="Drop the change that could not be saved" onClick={revert}>Go back to the saved version</button>}
        <button className="btn sm ghost" disabled={!past} title="Undo (Ctrl+Z)" aria-label="Undo" onClick={undo}>↶</button>
        <button className="btn sm ghost" disabled={!future} title="Redo (Ctrl+Y)" aria-label="Redo" onClick={redo}>↷</button>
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
  const plugins = useStore((s) => !!s.system?.plugins.enabled);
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
          const items = g.items.filter((i) => (i.template !== "plugin" || plugins) && (!query || i.label.toLowerCase().includes(query)));
          if (!items.length) return null;
          return (
            <div className="group" key={g.group}>
              <h4>{g.group}</h4>
              {items.map((i) => {
                const dense = usesFeatures(template);
                const current = i.template ? template === i.template : i.features ? dense && fkind === i.features : false;
                const na = !!i.features && !dense;
                return (
                  <button key={i.label} className={`item ${na ? "later" : ""} ${current ? "current" : ""}`}
                    title={na ? "Feature choices apply to the Linear, Hidden layers and plugin models" : undefined}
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
  const page = useLearn((s) => s.page);
  const guide = useLearn((s) => s.guide);
  useEffect(() => { void init(); }, [init]);
  const online = useStore((s) => s.online);
  const unsaved = useStore((s) => s.saveState !== "saved");
  const selected = useStore((s) => s.selected);
  const config = useStore((s) => s.config);
  const tab = useStore((s) => s.drawerTab);
  const run = useStore((s) => s.activeRun);
  if (error && !ready) return (
    <div className="fatal" role="status"><h1>Waiting for MSMF</h1><p>{error}</p><p>This page tries again every few seconds and opens by itself. If MSMF is not running, start it with <code>docker compose up -d</code> in its folder.</p>
      <div><button className="btn primary" onClick={() => void init()}>Try now</button></div></div>
  );
  return (
    <ReactFlowProvider>
      <div className="app">
        {page !== null ? <><header className="top"><Brand /><LearnButton /></header><Boundary name="The course" on={page} also={{ label: "See all lessons", act: () => useLearn.getState().open("") }}><Learn page={page} /></Boundary></> : <><Boundary name="The top bar" on={config}><TopBar /></Boundary>
        <Boundary name="The block list" on={config}><Palette /></Boundary>
        <main className="center">
          <FolderRequests />
          {ready ? <Boundary name="The canvas" on={config}><Canvas /></Boundary> : <div className="canvas loading">Loading the factory floor…</div>}
          <Boundary name="This tab" on={`${tab}${run?.id}${run?.status}`} also={{ label: "Close the tabs", act: () => useStore.getState().setDrawer(false, "runs") }}><Drawer /></Boundary>
        </main>
        <Boundary name="This panel" on={`${selected}${JSON.stringify(config)}`}><Inspector /></Boundary>
        <Boundary name="The guide" on={guide} also={{ label: "Leave the guide", act: () => void useLearn.getState().leave("canvas") }}><Guide /></Boundary></>}
        <ConflictDialog />
        {!online && <div className="offline" role="alert"><i /><span><b>MSMF is not answering.</b> Trying again. {unsaved ? "Your latest changes are kept in this browser and will be saved when it is back." : "Everything you did is saved."}</span></div>}
        {toast && <div className={`toast ${toast.kind}`} role="status">{toast.text}</div>}
      </div>
    </ReactFlowProvider>
  );
}

