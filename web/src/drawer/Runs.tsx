import { useEffect, useState } from "react";
import { api, duration, FINAL, fmt, pct, WHO, when, type Comparison, type Interval, type Job, type RunSummary } from "../api";
import { TEMPLATE_NAME, useStore } from "../store";
import { DeleteButton, NumberInput, Tag } from "../ui/controls";
import { AdoptRun, JobResult } from "../ui/JobResult";
import { STATUS } from "./status";

const ready = (r: RunSummary) => r.status === "done" || r.status === "stopped";

function Compare({ a, b }: { a: RunSummary; b: RunSummary }) {
  const both = Object.keys(a.summary?.sets ?? {}).filter((s) => b.summary?.sets[s]);
  const [set, setSet] = useState("test");
  const cur = both.includes(set) ? set : both[0];
  const [res, setRes] = useState<Comparison | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    setRes(null); setErr(null);
    if (cur) api.compare(a.id, b.id, cur).then(setRes, (e) => setErr((e as Error).message));
  }, [a.id, b.id, cur]);
  const row = (name: string, v: Interval | undefined, f: (n: number) => string) => v && (
    <tr><td>{name}</td><td className="r">{f(v.a)}</td><td className="r">{f(v.b)}</td><td className="r"><b>{v.diff > 0 ? "+" : ""}{f(v.diff)}</b></td>
      <td className="r">{v.ci95 ? `${f(v.ci95[0])} to ${f(v.ci95[1])}` : "–"}</td></tr>
  );
  return (
    <section className="panel" aria-label="Comparison">
      <header><h3>Run {a.id} (A) against run {b.id} (B)</h3>
        {both.length > 0 && <select aria-label="Set to compare on" value={cur} onChange={(e) => setSet(e.target.value)}>{both.map((s) => <option key={s}>{s}</option>)}</select>}</header>
      {err && <p className="errline">{err}</p>}
      {!cur && <p className="muted">Both runs need a finished evaluation on the same set.</p>}
      {res && (
        <>
          <p><b>{res.verdict.charAt(0).toUpperCase() + res.verdict.slice(1)}</b> on {fmt(res.n)} rows.</p>
          <table className="mini">
            <thead><tr><th>Score</th><th className="r">A</th><th className="r">B</th><th className="r">B minus A</th><th className="r">95% interval</th></tr></thead>
            <tbody>
              {row("Accuracy", res.accuracy, (n) => pct(n))}{row("Macro F1", res.macro_f1, (n) => pct(n))}{row("Micro F1", res.micro_f1, (n) => pct(n))}
              {row("MAE, lower is better", res.mae, (n) => fmt(n, 3))}
            </tbody>
          </table>
          {res.mcnemar && <p className="field-hint">Only A right: {fmt(res.mcnemar.only_a_right)} rows. Only B right: {fmt(res.mcnemar.only_b_right)}. McNemar p = {fmt(res.mcnemar.p_value, 3)}.</p>}
        </>
      )}
    </section>
  );
}

function BatchPredict({ id }: { id: number }) {
  const datasets = useStore((s) => s.datasets);
  const track = useStore((s) => s.track);
  const [ds, setDs] = useState("");
  const [split, setSplit] = useState("");
  const [path, setPath] = useState("");
  const [format, setFormat] = useState("csv");
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const d = datasets.find((x) => x.id === ds);
  const go = async () => {
    setBusy(true); setErr(null); setJob(null);
    try { setJob(await track(await api.predictDataset(id, ds === "file" ? { path, format } : { dataset_id: ds, split: split || undefined, format }))); } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  };
  return (
    <div className="field">
      <div className="field-label">Predict a whole dataset</div>
      <div className="inline">
        <select className="text" aria-label="Rows to predict" value={ds} onChange={(e) => { setDs(e.target.value); setSplit(""); }}>
          <option value="">Choose rows</option>{datasets.map((x) => <option key={x.id} value={x.id}>{x.name} v{x.version}</option>)}<option value="file">A file by path…</option>
        </select>
        {d && <select aria-label="Split to predict" value={split} onChange={(e) => setSplit(e.target.value)}><option value="">Main split</option>
          {[...Object.keys(d.splits), ...Object.keys(d.extra_sets)].map((s) => <option key={s}>{s}</option>)}</select>}
        <select aria-label="File format" value={format} onChange={(e) => setFormat(e.target.value)}><option value="csv">CSV</option><option value="jsonl">JSONL</option><option value="parquet">Parquet</option></select>
      </div>
      {ds === "file" && <input className="text" aria-label="File path" placeholder="A data file in an allowed folder" value={path} onChange={(e) => setPath(e.target.value)} />}
      <button className="btn sm" disabled={!ds || (ds === "file" && !path.trim()) || busy} onClick={() => void go()}>{busy ? "Predicting…" : "Predict and save"}</button>
      {err && <p className="errline">{err}</p>}
      {job && <JobResult job={job} runId={id} />}
    </div>
  );
}

function Detail({ run }: { run: RunSummary }) {
  const { notify, openRun, refreshRuns, setDrawer } = useStore.getState();
  const [notes, setNotes] = useState(run.notes ?? "");
  const [view, setView] = useState<"log" | "files" | null>(null);
  const [log, setLog] = useState<string>("");
  const [files, setFiles] = useState<Awaited<ReturnType<typeof api.runFiles>>>([]);
  useEffect(() => { setView(null); }, [run.id]);
  useEffect(() => setNotes(run.notes ?? ""), [run.id, run.notes]);
  const attempt = async (work: () => Promise<unknown>, said?: string) => {
    try { await work(); await refreshRuns(); if (said) notify(said); } catch (e) { notify((e as Error).message, "error"); }
  };
  const open = async (v: "log" | "files") => {
    if (view === v) return setView(null);
    try {
      if (v === "log") { const l = await api.log("run", run.id); setLog([l.error, l.log].filter(Boolean).join("\n\n") || "The log is empty."); } else setFiles(await api.runFiles(run.id));
      setView(v);
    } catch (e) { notify((e as Error).message, "error"); }
  };
  const over = FINAL.includes(run.status);
  const total = useStore((s) => (s.activeRun?.id === run.id ? s.activeRun.config.train.epochs : 0));
  const [epochs, setEpochs] = useState(total);
  useEffect(() => setEpochs(total), [run.id, total]);
  return (
    <section className="panel run-detail">
      <header><h3>Run {run.id}: {run.name}</h3><button className="btn sm ghost" aria-pressed={!!run.starred} onClick={() => void attempt(() => api.annotateRun(run.id, { starred: !run.starred }))}>{run.starred ? "★ Starred" : "☆ Star"}</button></header>
      <p className="muted">Started by {WHO[run.by ?? "person"].toLowerCase()} on {when(run.created)}{run.resumed ? `, resumed ${run.resumed} time${run.resumed > 1 ? "s" : ""}` : ""}</p>
      {run.error && <pre className="errbox">{run.error}</pre>}
      <textarea className="text" rows={2} aria-label="Notes on this run" placeholder="Notes: what you tried and what you learned" value={notes} onChange={(e) => setNotes(e.target.value)}
        onBlur={() => { if (notes !== (run.notes ?? "")) void attempt(() => api.annotateRun(run.id, { notes }), "Saved the note."); }} />
      <div className="tagrow">
        <button className="btn sm" onClick={() => setDrawer(true, ready(run) ? "evaluation" : "training")}>{ready(run) ? "Open report" : "Watch training"}</button>
        <AdoptRun id={run.id} />
        <button className="btn sm" onClick={() => void open("log")}>{view === "log" ? "Hide log" : "Log"}</button>
        <button className="btn sm" onClick={() => void open("files")}>{view === "files" ? "Hide files" : "Files"}</button>
        {over && <DeleteButton title="Deletes the model, its reports and its exports" onConfirm={() => void attempt(() => api.deleteRun(run.id), `Deleted run ${run.id}.`)} />}
      </div>
      {over && run.status !== "done" && total > 0 && (
        <div className="inline mid">
          <span className="muted">Carry on, up to epoch</span><NumberInput ariaLabel="Last epoch" value={epochs} min={1} max={1000} integer onChange={setEpochs} width={64} />
          <button className="btn sm" onClick={() => void attempt(async () => { await api.resumeRun(run.id, epochs === total ? undefined : epochs); await openRun(run.id, "training"); }, `Run ${run.id} carries on from its last epoch.`)}>Resume</button>
        </div>
      )}
      {view === "log" && <pre className="logbox">{log}</pre>}
      {view === "files" && <ul className="filelist">{files.map((f) => <li key={f.name}><a href={api.runFileUrl(run.id, f.name)} download>{f.name}</a><small>{fmt(f.bytes / 1e6, f.bytes < 1e6 ? 3 : 1)} MB</small></li>)}</ul>}
      {ready(run) && <BatchPredict id={run.id} />}
    </section>
  );
}

export function Runs() {
  const runs = useStore((s) => s.runs);
  const active = useStore((s) => s.activeRun?.id);
  const openRun = useStore((s) => s.openRun);
  const pipeline = useStore((s) => s.pipeline);
  const [picked, setPicked] = useState<number[]>([]);
  const [only, setOnly] = useState<"all" | "pipeline" | "starred">("all");
  if (!runs.length) return <p className="drawer-empty">No runs yet. Every run you or an agent starts is listed here, so you can compare them.</p>;
  const shown = runs.filter((r) => (only === "all" ? true : only === "starred" ? r.starred : r.pipeline_id === pipeline?.id));
  const best = Math.max(...runs.map((r) => r.summary?.sets.test?.macro_f1 ?? -1));
  const pick = (id: number) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p.slice(-1), id]));
  const pair = [...picked].sort((x, y) => x - y).map((id) => runs.find((r) => r.id === id));
  const open = runs.find((r) => r.id === active);
  return (
    <div className="runs-grid">
      <div>
        <div className="evalbar wrap">
          <select aria-label="Which runs to list" value={only} onChange={(e) => setOnly(e.target.value as typeof only)}>
            <option value="all">All runs</option><option value="pipeline">This pipeline</option><option value="starred">Starred</option></select>
          <span className="muted">Tick two runs to compare them row by row.</span>
        </div>
        {pair[0] && pair[1] && <Compare a={pair[0]} b={pair[1]} />}
        <div className="wide-table">
          <table className="mini runs">
            <thead><tr><th /><th>Run</th><th>Status</th><th>Model</th><th>Dataset</th><th className="r">Test</th><th className="r">Macro F1</th><th className="r">Epochs</th><th className="r">Time</th><th>By</th><th>Started</th></tr></thead>
            <tbody>
              {shown.map((r) => {
                const t = r.summary?.sets.test;
                const kind = r.tags?.sweep ? "trial" : r.tags?.repeat ? `seed ${String(r.tags.seed)}${r.tags.fold ? `, fold ${String(r.tags.fold)}` : ""}` : "";
                return (
                  
                    <tr key={r.id} className={r.id === active ? "on" : ""} onClick={() => void openRun(r.id)}>
                      <td onClick={(e) => e.stopPropagation()}><input type="checkbox" aria-label={`Compare run ${r.id}`} checked={picked.includes(r.id)} disabled={!ready(r)} onChange={() => pick(r.id)} /></td>
                      <td title={r.notes}>{r.starred && <span className="gold">★ </span>}<b>{r.id}</b> {r.name}{r.notes && <small className="note1">{r.notes}</small>}</td>
                      <td><Tag kind={STATUS[r.status].kind}>{r.queue_position ? `Queued, ${r.queue_position}` : STATUS[r.status].label}</Tag></td>
                      <td>{r.template === "mlp" ? r.hidden.join(", ") : TEMPLATE_NAME[r.template as keyof typeof TEMPLATE_NAME] ?? r.template}{kind && <span className="muted"> {kind}</span>}
                        {r.summary?.gates?.passed === false && <> <Tag kind="bad">Gate failed</Tag></>}</td>
                      <td>{r.dataset_id}</td>
                      <td className="r">{t ? (t.accuracy != null ? pct(t.accuracy) : `MAE ${fmt(t.mae, 3)}`) : "–"}</td>
                      <td className="r">{t?.macro_f1 != null ? <>{pct(t.macro_f1)}{t.macro_f1 === best && runs.length > 1 && <span className="star"> best</span>}</> : "–"}</td>
                      <td className="r">{r.summary ? r.summary.epochs_run : r.progress ? r.progress.epoch : "–"}</td>
                      <td className="r">{duration(r.seconds)}</td>
                      <td>{WHO[r.by ?? "person"]}</td>
                      <td>{when(r.created)}</td>
                    </tr>
                  
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
      {open && <Detail run={open} />}
    </div>
  );
}
