import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { api, compact, duration, fmt, pct, WHO, when, type Baseline, type ClassReport, type GoldenResult, type Job, type MultiReport, type PerClass, type RegReport } from "../api";
import { deriveRun, useStore, type DrawerTab } from "../store";
import { Markdown } from "../ui/Markdown";
import { Bars, Confusion, Histogram, LineChart, Scatter, SERIES } from "../ui/charts";
import { Seg, Tag } from "../ui/controls";
import { JobResult } from "../ui/JobResult";
import { Activity } from "./Activity";
import { DataRows } from "./Data";
import { Errors } from "./Errors";
import { Releases } from "./Releases";
import { Runs } from "./Runs";
import { JOB, STATUS } from "./status";
import { WorkspaceTab } from "./WorkspaceTab";

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(600);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

function Panel({ title, children, className, aside }: { title: string; children: ReactNode; className?: string; aside?: ReactNode }) {
  return (
    <section className={`panel ${className ?? ""}`}>
      <header><h3>{title}</h3>{aside}</header>
      {children}
    </section>
  );
}

function Elapsed({ start, end }: { start: number | null; end?: number }) {
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => { if (end) return; const t = setInterval(() => setNow(Date.now() / 1000), 1000); return () => clearInterval(t); }, [end]);
  return <>{start ? duration(Math.max(0, (end ?? now) - start)) : "–"}</>;
}

function Training() {
  const run = useStore((s) => s.activeRun);
  const events = useStore((s) => s.events);
  const stopRun = useStore((s) => s.stopRun);
  const [lossRef, lossW] = useWidth<HTMLDivElement>();
  const [scoreRef, scoreW] = useWidth<HTMLDivElement>();
  if (!run) return <p className="drawer-empty">Press Run pipeline to train. Live loss, dev scores and GPU use appear here.</p>;
  const d = deriveRun(events);
  const cls = d.model?.task !== "regression";
  const total = d.plan?.epochs ?? run.config.train.epochs;
  const live = run.status === "running" || run.status === "queued";
  const lastStatus = [...events].reverse().find((e) => e.type === "status");
  const step = d.steps.at(-1);
  const best = d.epochs.reduce<typeof d.epochs[number] | null>((b, e) => (e.best ? e : b), null);
  const lossSeries = [
    { name: "Train", color: SERIES[0], points: d.steps.map((s) => [s.epoch, s.loss] as [number, number]) },
    { name: "Dev", color: SERIES[1], points: d.epochs.map((e) => [e.epoch, e.dev_loss] as [number, number]), markers: true },
  ];
  const scorePts = d.epochs.map((e) => [e.epoch, cls ? e.dev_f1 ?? 0 : e.dev_rmse ?? 0] as [number, number]);

  return (
    <div className="training">
      <div className="statline">
        <Tag kind={STATUS[run.status].kind}>{STATUS[run.status].label}</Tag>
        <span className="phase">{live ? d.phase
          : run.status === "done" ? `Best epoch ${run.summary?.best_epoch ?? best?.epoch ?? "–"} of ${d.epochs.length}`
          : run.status === "stopped" ? `Stopped after epoch ${d.epochs.length}${best ? `, best epoch ${best.epoch} evaluated` : ""}`
          : run.status === "failed" || run.status === "interrupted" ? "See the error below"
          : STATUS[run.status].label}</span>
        <dl>
          <div><dt>Epoch</dt><dd>{d.epochs.length} of {total}</dd></div>
          <div><dt>Elapsed</dt><dd><Elapsed start={d.start} end={!live && lastStatus ? lastStatus.t : undefined} /></dd></div>
          <div><dt>Speed</dt><dd>{step ? `${compact(step.rows_per_s)} rows/s` : "–"}</dd></div>
          <div><dt>Model</dt><dd>{d.model ? `${compact(d.model.trainable)} params, ${d.model.precision}` : "–"}</dd></div>
          {d.gpu && <div><dt>{d.gpu.name}</dt><dd>{d.gpu.util}% busy, {d.gpu.mem_used_gb.toFixed(1)} of {d.gpu.mem_total_gb.toFixed(0)} GB{d.gpu.temp_c ? `, ${d.gpu.temp_c} °C` : ""}</dd></div>}
        </dl>
        {live && <button className="btn danger" onClick={() => void stopRun()}>{run.status === "queued" ? "Remove from queue" : "Stop training"}</button>}
      </div>
      {run.status === "failed" && run.error && <pre className="errbox">{run.error}</pre>}
      <div className="train-grid">
        <Panel title="Loss" aside={<span className="muted">lower is better</span>}>
          <div ref={lossRef} className="fill"><LineChart series={lossSeries} width={lossW} height={196} xLabel="epoch" yFormat={(v) => fmt(v, 2)} /></div>
        </Panel>
        <Panel title={cls ? "Dev macro F1" : "Dev RMSE"} aside={<span className="muted">{cls ? "higher is better" : "lower is better"}</span>}>
          <div ref={scoreRef} className="fill">
            <LineChart series={[{ name: cls ? "Macro F1" : "RMSE", color: SERIES[0], points: scorePts, markers: true }]} width={scoreW} height={196} xLabel="epoch"
              yFormat={(v) => (cls ? pct(v, 0) : fmt(v, 2))} xFormat={(v) => fmt(v, 0)} />
          </div>
        </Panel>
        <Panel title="Epochs" className="epochs">
          <table className="mini">
            <thead><tr><th>#</th><th className="r">Train loss</th><th className="r">Dev loss</th><th className="r">{cls ? "Dev F1" : "RMSE"}</th><th className="r">Time</th></tr></thead>
            <tbody>
              {d.epochs.map((e) => (
                <tr key={e.epoch} className={e.best ? "best" : ""}>
                  <td>{e.epoch}{e.best && <span className="star" title="Best so far, saved"> best</span>}</td>
                  <td className="r">{fmt(e.train_loss, 4)}</td><td className="r">{fmt(e.dev_loss, 4)}</td>
                  <td className="r">{cls ? pct(e.dev_f1) : fmt(e.dev_rmse, 3)}</td><td className="r">{duration(e.seconds)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {d.notes.length > 0 && <ul className="notes">{d.notes.map((n, i) => <li key={i}>{n.text}</li>)}</ul>}
        </Panel>
      </div>
    </div>
  );
}

/** What a model that learned nothing would score. */
function Beats({ b, score, metric }: { b?: Baseline; score: number; metric: "accuracy" | "mae" }) {
  const base = b?.[metric];
  if (base == null) return null;
  const f = (v: number) => (metric === "mae" ? fmt(v, 3) : pct(v));
  const better = metric === "mae" ? score < base : score > base;
  return <div className="tile"><span>Baseline</span><b>{f(base)}</b><small>{b?.name ?? "The simplest guess"}. {better ? "The model beats it." : "The model does not beat it."}</small></div>;
}

function PerLabel({ rows }: { rows: PerClass[] }) {
  return (
    <Panel title="Per label" className="perlabel">
      <table className="mini">
        <thead><tr><th>Label</th><th className="r">Precision</th><th className="r">Recall</th><th>F1</th><th className="r">Rows</th></tr></thead>
        <tbody>
          {[...rows].sort((x, y) => x.f1 - y.f1).map((c) => (
            <tr key={c.label}>
              <td>{c.label}</td><td className="r">{pct(c.precision)}</td><td className="r">{pct(c.recall)}</td>
              <td className="barcell"><i><em style={{ width: `${c.f1 * 100}%` }} /></i><b>{pct(c.f1)}</b></td><td className="r">{fmt(c.support)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}

function MultiView({ r }: { r: MultiReport }) {
  const setDrawer = useStore((s) => s.setDrawer);
  return (
    <div className="report-grid">
      <div className="tiles">
        <div className="tile hero"><span>All labels right</span><b>{pct(r.accuracy)}</b><small>{fmt(r.correct)} of {fmt(r.n)} rows, 95% interval {pct(r.accuracy_ci[0])} to {pct(r.accuracy_ci[1])}</small></div>
        <div className="tile"><span>Micro F1</span><b>{pct(r.micro_f1)}</b><small>{pct(r.micro_f1_ci[0])} to {pct(r.micro_f1_ci[1])}</small></div>
        <div className="tile"><span>Macro F1</span><b>{pct(r.macro_f1)}</b><small>{pct(r.macro_f1_ci[0])} to {pct(r.macro_f1_ci[1])}</small></div>
        <div className="tile"><span>Single labels right</span><b>{pct(r.hamming_accuracy)}</b><small>Each label counted on its own</small></div>
        <Beats b={r.baseline} score={r.accuracy} metric="accuracy" />
      </div>
      <PerLabel rows={r.per_class} />
      {r.slices && <Panel title="By slice" className="slices"><Bars rows={r.slices.map((s) => ({ label: s.name, value: s.accuracy, note: `${s.correct} of ${s.n}` }))} format={(v) => pct(v)} /></Panel>}
      <Panel title="Confident mistakes" className="mistakes" aside={<button className="linkbtn" onClick={() => setDrawer(true, "errors")}>See all</button>}>
        <table className="mini"><thead><tr><th>Text</th><th>True</th><th>Predicted</th></tr></thead>
          <tbody>{r.mistakes.slice(0, 15).map((m) => <tr key={m.index}><td className="txt" title={m.text ?? ""}>{m.text ?? `Row ${m.index}`}</td><td>{m.true}</td><td>{m.pred}</td></tr>)}</tbody></table>
      </Panel>
    </div>
  );
}

function GoldenPanel({ cases }: { cases: GoldenResult[] }) {
  const show = (v: unknown) => (v == null ? "–" : typeof v === "object" ? JSON.stringify(v) : typeof v === "number" ? fmt(v, 3) : String(v));
  const bad = cases.filter((c) => !c.passed);
  return (
    <section className="panel golden-res">
      <header><h3>Golden tests: {cases.length - bad.length} of {cases.length} passed</h3></header>
      {bad.length > 0 && <table className="mini"><thead><tr><th>Input</th><th>Expected</th><th>Got</th><th>Note</th></tr></thead>
        <tbody>{bad.map((c, i) => <tr key={i}><td>{show(c.input)}</td><td>{show(c.expected)}</td><td className="wrong">{c.error ?? show(c.got)}</td><td>{c.note}</td></tr>)}</tbody></table>}
    </section>
  );
}

function ClassView({ r }: { r: ClassReport }) {
  const [confRef, confW] = useWidth<HTMLDivElement>();
  const [curveRef, curveW] = useWidth<HTMLDivElement>();
  const [calRef, calW] = useWidth<HTMLDivElement>();
  const lat = useStore((s) => s.evaluation?.latency);
  const sliceName = useStore((s) => s.activeRun?.config.fields.slice);
  const a = r.abstention;
  return (
    <div className="report-grid">
      <div className="tiles">
        <div className="tile hero"><span>Accuracy</span><b>{pct(r.accuracy)}</b><small>{fmt(r.correct)} of {fmt(r.n)} right, 95% interval {pct(r.accuracy_ci[0])} to {pct(r.accuracy_ci[1])}</small></div>
        <div className="tile"><span>Macro F1</span><b>{pct(r.macro_f1)}</b><small>{pct(r.macro_f1_ci[0])} to {pct(r.macro_f1_ci[1])}</small></div>
        <div className="tile"><span>Balanced accuracy</span><b>{pct(r.balanced_accuracy)}</b><small>Every label counts equally</small></div>
        <div className="tile"><span>Answered at {a.threshold} confidence</span><b>{fmt(a.routed)} of {fmt(r.n)}</b><small>{fmt(a.right)} right, {fmt(a.clarified)} asked to clarify</small></div>
        <div className="tile"><span>Calibration error</span><b>{pct(r.calibration.ece)}</b><small>Gap between confidence and accuracy</small></div>
        <Beats b={r.baseline} score={r.accuracy} metric="accuracy" />
        {lat?.cpu && <div className="tile"><span>Latency, one row</span><b>{fmt(lat.cpu.p50, 2)} ms</b><small>CPU p50, p95 {fmt(lat.cpu.p95, 2)} ms{lat.cuda ? `; GPU p50 ${fmt(lat.cuda.p50, 2)} ms` : ""}</small></div>}
      </div>
      <Panel title="Confusion" className="confusion" aside={<span className="muted">rows are the true label</span>}>
        <div ref={confRef} className="fill"><Confusion labels={r.labels} matrix={r.confusion} size={Math.min(confW, 120 + r.labels.length * 40)} /></div>
      </Panel>
      <PerLabel rows={r.per_class} />
      {r.slices && (
        <Panel title={`By ${sliceName ?? "slice"}`} className="slices">
          <Bars rows={r.slices.map((s) => ({ label: s.name, value: s.accuracy, note: `${s.correct} of ${s.n}, macro F1 ${pct(s.macro_f1)}` }))} format={(v) => pct(v)} />
          <p className="field-hint">Accuracy per {sliceName ?? "slice"}. Hover a bar for counts and macro F1.</p>
        </Panel>
      )}
      <Panel title="Answer or ask" className="curve" aside={<span className="muted">accuracy when answering fewer</span>}>
        <div ref={curveRef} className="fill">
          <LineChart width={curveW} height={180} xLabel="share answered" xFormat={(v) => pct(v, 0)} yFormat={(v) => pct(v, 0)}
            series={[{ name: "Accuracy when answering", color: SERIES[0], points: a.curve.filter((p) => p.accuracy != null).map((p) => [p.coverage, p.accuracy!] as [number, number]) }]} />
        </div>
      </Panel>
      <Panel title="Calibration" className="calib" aside={<span className="muted">dashed line is perfect</span>}>
        <div ref={calRef} className="fill">
          <LineChart width={calW} height={180} xLabel="confidence" xFormat={(v) => pct(v, 0)} yFormat={(v) => pct(v, 0)} yDomain={[0, 1]} reference={[[0, 0], [1, 1]]}
            series={[{ name: "Actual accuracy", color: SERIES[0], points: r.calibration.bins.map((b) => [b.confidence, b.accuracy] as [number, number]), markers: true }]} />
        </div>
      </Panel>
      <Panel title="Confident mistakes" className="mistakes" aside={<button className="linkbtn" onClick={() => useStore.getState().setDrawer(true, "errors")}>See all</button>}>
        <table className="mini">
          <colgroup><col /><col style={{ width: 74 }} /><col style={{ width: 74 }} /><col style={{ width: 52 }} /></colgroup>
          <thead><tr><th>Text</th><th>True</th><th>Predicted</th><th className="r">Sure</th></tr></thead>
          <tbody>
            {r.mistakes.slice(0, 15).map((m) => (
              <tr key={m.index}><td className="txt" title={m.text ?? ""}>{m.text ?? `Row ${m.index}`}</td><td>{m.true}</td><td>{m.pred}</td><td className="r">{pct(m.confidence)}</td></tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </div>
  );
}

function RegView({ r }: { r: RegReport }) {
  const [hRef, hW] = useWidth<HTMLDivElement>();
  const [sRef, sW] = useWidth<HTMLDivElement>();
  return (
    <div className="report-grid">
      <div className="tiles">
        <div className="tile hero"><span>Mean absolute error</span><b>{fmt(r.mae, 3)}</b><small>95% interval {fmt(r.mae_ci[0], 3)} to {fmt(r.mae_ci[1], 3)}</small></div>
        <div className="tile"><span>RMSE</span><b>{fmt(r.rmse, 3)}</b></div>
        <div className="tile"><span>R²</span><b>{fmt(r.r2, 3)}</b><small>Share of variance explained</small></div>
        <Beats b={r.baseline} score={r.mae} metric="mae" />
      </div>
      <Panel title="Errors" className="curve"><div ref={hRef} className="fill"><Histogram counts={r.residuals.counts} edges={r.residuals.edges} width={hW} height={200} xLabel="predicted minus true" /></div></Panel>
      <Panel title="Predicted against true" className="calib"><div ref={sRef} className="fill"><Scatter points={r.scatter} width={sW} height={200} /></div></Panel>
      {r.slices && <Panel title="By slice" className="slices"><Bars rows={r.slices.map((s) => ({ label: s.name, value: s.mae }))} max={Math.max(...r.slices.map((s) => s.mae))} format={(v) => fmt(v, 3)} /></Panel>}
      <Panel title="Largest errors" className="mistakes">
        <table className="mini">
          <thead><tr><th>Text</th><th className="r">True</th><th className="r">Predicted</th></tr></thead>
          <tbody>{r.mistakes.slice(0, 15).map((m) => <tr key={m.index}><td className="txt">{m.text ?? `Row ${m.index}`}</td><td className="r">{fmt(m.true, 2)}</td><td className="r">{fmt(m.pred, 2)}</td></tr>)}</tbody>
        </table>
      </Panel>
    </div>
  );
}

function Evaluation() {
  const ev = useStore((s) => s.evaluation);
  const run = useStore((s) => s.activeRun);
  const setName = useStore((s) => s.reportSet);
  const setReportSet = useStore((s) => s.setReportSet);
  if (!run) return <p className="drawer-empty">No runs yet.</p>;
  if (!ev || !Object.keys(ev.sets).length) {
    return <p className="drawer-empty">{run.status === "running" || run.status === "queued" ? `Run ${run.id} is still training. The report appears when it finishes.` : `Run ${run.id} has no evaluation.`}</p>;
  }
  const names = Object.keys(ev.sets).sort((a, b) => (["dev", "test"].indexOf(b) - ["dev", "test"].indexOf(a)) || a.localeCompare(b));
  const r = ev.sets[setName] ?? ev.sets[names[0]];
  return (
    <div className="evaluation">
      <div className="evalbar">
        <Seg label="Evaluation set" value={r.set} onChange={setReportSet} options={names.map((n) => ({ value: n, label: `${n} (${fmt(ev.sets[n].n)})` }))} />
        <span className="muted">Run {run.id}, best epoch {run.summary?.best_epoch}</span>
      </div>
      {ev.golden?.cases && ev.golden.cases.length > 0 && <GoldenPanel cases={ev.golden.cases} />}
      {r.task === "classification" ? <ClassView r={r} /> : r.task === "multilabel" ? <MultiView r={r} /> : <RegView r={r} />}
    </div>
  );
}

function JobRow({ j }: { j: Job }) {
  const refresh = useStore((s) => s.refreshJobs);
  const notify = useStore((s) => s.notify);
  const [open, setOpen] = useState<{ job: Job; log: string } | null>(null);
  const p = j.status === "done" ? null : j.progress; // a finished job keeps its last note, which reads as unfinished
  const live = j.status === "running" || j.status === "queued";
  const toggle = async () => {
    if (open) return setOpen(null);
    try {
      const [job, log] = await Promise.all([api.job(j.id), api.log("job", j.id)]);
      setOpen({ job, log: [log.error, log.log].filter(Boolean).join("\n\n") });
    } catch (e) { notify((e as Error).message, "error"); }
  };
  return (
    <>
      <tr onClick={() => void toggle()}>
        <td><b>{j.title}</b> <span className="muted">{j.kind}</span>{j.error && <div className="errline">{j.error}</div>}</td>
        <td><Tag kind={JOB[j.status]?.kind ?? "muted"}>{JOB[j.status]?.label ?? j.status}</Tag></td>
        <td>{p ? <>{p.total ? <span className="jobbar"><span style={{ width: `${Math.min(100, (p.done / p.total) * 100)}%` }} /></span> : null}{p.text ?? ""}</> : "–"}</td>
        <td>{WHO[j.by ?? "person"]}</td><td>{when(j.created)}</td>
        <td className="r">{live ? <button className="btn sm ghost" onClick={(e) => { e.stopPropagation(); void api.cancelJob(j.id).then(refresh); }}>Cancel</button>
          : <button className="btn sm ghost" aria-expanded={!!open}>{open ? "Hide" : "Details"}</button>}</td>
      </tr>
      {open && <tr className="sub"><td colSpan={6}><JobResult job={open.job} />{open.log && <details><summary>Log</summary><pre className="logbox">{open.log}</pre></details>}</td></tr>}
    </>
  );
}

function Jobs() {
  const jobs = useStore((s) => s.jobs);
  const refresh = useStore((s) => s.refreshJobs);
  useEffect(() => { void refresh(); }, [refresh]);
  if (!jobs.length) return <p className="drawer-empty">Data generation, downloads, exports, sweeps and extra evaluations run as background jobs and show up here, including the ones an agent starts over MCP.</p>;
  return (
    <table className="mini runs">
      <thead><tr><th>Job</th><th>Status</th><th>Progress</th><th>By</th><th>Started</th><th /></tr></thead>
      <tbody>{jobs.map((j) => <JobRow key={j.id} j={j} />)}</tbody>
    </table>
  );
}

function Card() {
  const run = useStore((s) => s.activeRun);
  const ex = useStore((s) => s.exports);
  const [text, setText] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const ok = run && (run.status === "done" || run.status === "stopped");
  useEffect(() => {
    setText(null); setErr(null);
    if (ok) api.card(run.id).then(setText, (e) => setErr((e as Error).message));
  }, [run?.id, ok, ex]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!ok) return <p className="drawer-empty">Finish a run to get its model card: what it does, the data, every score, gates, golden tests, exports and how to use it.</p>;
  if (err) return <pre className="errbox">{err}</pre>;
  if (text == null) return <p className="drawer-empty">Writing the card…</p>;
  return (
    <div className="cardview">
      <div className="cardview-bar">
        <span className="muted">MODEL_CARD.md for run {run.id}, regenerated after every export and edit</span>
        <a className="btn sm" href={`data:text/markdown;charset=utf-8,${encodeURIComponent(text)}`} download={`MODEL_CARD-run-${run.id}.md`}>Download</a>
      </div>
      <Markdown text={text} />
    </div>
  );
}

export function Drawer() {
  const open = useStore((s) => s.drawerOpen);
  const tab = useStore((s) => s.drawerTab);
  const setDrawer = useStore((s) => s.setDrawer);
  const run = useStore((s) => s.activeRun);
  const events = useStore((s) => s.events);
  const d = run && (run.status === "running" || run.status === "queued") ? deriveRun(events) : null;
  const busyJobs = useStore((s) => s.jobs.filter((j) => j.status === "running" || j.status === "queued").length);
  const tabs: { id: DrawerTab; label: string }[] = [{ id: "data", label: "Rows" }, { id: "training", label: "Training" }, { id: "evaluation", label: "Evaluation" },
    { id: "errors", label: "Errors" }, { id: "runs", label: "Runs" }, { id: "releases", label: "Releases" },
    { id: "card", label: "Model card" }, { id: "jobs", label: busyJobs ? `Jobs (${busyJobs})` : "Jobs" }, { id: "activity", label: "Activity" }, { id: "workspace", label: "Workspace" }];
  return (
    <section className={`drawer ${open ? "open" : ""}`} aria-label="Run details">
      <div className="drawer-bar">
        <div className="tabs" role="tablist">
          {tabs.map((t) => (
            <button key={t.id} data-tab={t.id} role="tab" aria-selected={open && tab === t.id} className={open && tab === t.id ? "on" : ""}
              onClick={() => setDrawer(!(open && tab === t.id), t.id)}>{t.label}</button>
          ))}
        </div>
        {run && (
          <span className="drawer-sum">
            Run {run.id}: <Tag kind={STATUS[run.status].kind}>{STATUS[run.status].label}</Tag>
            {d && d.steps.length > 0 && <> epoch {Math.ceil(d.steps.at(-1)!.epoch)}, loss {fmt(d.steps.at(-1)!.loss, 3)}</>}
            {run.summary?.sets.test?.accuracy != null && <> test accuracy {pct(run.summary.sets.test.accuracy)}</>}
          </span>
        )}
        <button className="btn sm ghost" onClick={() => setDrawer(!open)}>{open ? "Hide" : "Show"}</button>
      </div>
      {open && (
        <div className="drawer-body">
          {tab === "data" && <DataRows />}
          {tab === "training" && <Training />}
          {tab === "errors" && <Errors />}
          {tab === "releases" && <Releases />}
          {tab === "activity" && <Activity />}
          {tab === "workspace" && <WorkspaceTab />}
          {tab === "evaluation" && <Evaluation />}
          {tab === "runs" && <Runs />}
          {tab === "card" && <Card />}
          {tab === "jobs" && <Jobs />}
        </div>
      )}
    </section>
  );
}
