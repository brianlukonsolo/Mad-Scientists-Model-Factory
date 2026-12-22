import { api, fmt, pct, type Job } from "../api";
import { useStore } from "../store";

interface Trial { trial: number; run_id: number; state: string; params: Record<string, unknown>; dev_score: number | null; error?: string | null }
interface Spread { mean: number; std: number; min: number; max: number; n: number }
const SHOWN = ["macro_f1", "accuracy", "micro_f1", "mae", "rmse", "r2"];
const short = (k: string) => k.replace(/^(train|model|features)\./, "").replace(/hidden\.(\d+)\./, (_, i) => `layer ${Number(i) + 1} `).replaceAll("_", " ");
const val = (v: unknown) => (typeof v === "number" ? (Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(1) : fmt(v, 3)) : String(v));
const score = (k: string, v: number) => (["mae", "rmse", "r2"].includes(k) ? fmt(v, 3) : pct(v));

function RunLink({ id }: { id: number }) {
  const openRun = useStore((s) => s.openRun);
  const setDrawer = useStore((s) => s.setDrawer);
  const notify = useStore((s) => s.notify);
  return <button className="linkbtn" onClick={() => void openRun(id, "evaluation").then(() => setDrawer(true, "evaluation"), () => notify(`Run ${id} was deleted.`, "error"))}>Run {id}</button>;
}

export function AdoptRun({ id, primary }: { id: number; primary?: boolean }) {
  const pipeline = useStore((s) => s.pipeline);
  const adopt = useStore((s) => s.adopt);
  const flush = useStore((s) => s.flush);
  const notify = useStore((s) => s.notify);
  const go = async () => {
    try {
      await flush();
      await adopt(await api.applyRun(id, pipeline?.id));
      notify(`The pipeline now has run ${id}'s settings. History keeps the ones it had.`);
    } catch (e) { notify((e as Error).message, "error"); }
  };
  return <button className={`btn sm ${primary ? "primary" : ""}`} onClick={() => void go()}>Use run {id}'s settings</button>;
}

function SweepResult({ r }: { r: { metric: string; trials: Trial[]; best: Trial | null; importance?: Record<string, number> } }) {
  const params = [...new Set(r.trials.flatMap((t) => Object.keys(t.params)))];
  return (
    <div className="jobres">
      {r.best && <div className="inline"><span>Best: trial {r.best.trial}, {r.metric} <b>{fmt(r.best.dev_score, 4)}</b></span><AdoptRun id={r.best.run_id} primary /></div>}
      <div className="wide-table"><table className="mini">
        <thead><tr><th>Trial</th><th>Run</th>{params.map((p) => <th key={p} title={p}>{short(p)}</th>)}<th className="r">Dev score</th></tr></thead>
        <tbody>{r.trials.map((t) => (
          <tr key={t.trial} className={t.trial === r.best?.trial ? "best" : ""}>
            <td>{t.trial}</td><td><RunLink id={t.run_id} /></td>{params.map((p) => <td key={p}>{val(t.params[p] ?? "–")}</td>)}
            <td className="r" title={t.error ?? undefined}>{t.dev_score != null ? fmt(t.dev_score, 4) : t.state === "pruned" ? "Stopped early" : "Failed"}</td>
          </tr>))}</tbody>
      </table></div>
      {r.importance && Object.keys(r.importance).length > 0 && (
        <div className="hbars" aria-label="How much each setting mattered">
          <b>How much each setting mattered</b>
          {Object.entries(r.importance).map(([k, v]) => <div key={k} className="hbar"><span title={k}>{short(k)}</span><i><em style={{ width: `${v * 100}%` }} /></i><b>{pct(v, 0)}</b></div>)}
        </div>
      )}
    </div>
  );
}

function RepeatResult({ r }: { r: { runs: { run_id: number; status: string; seed: number; fold?: number }[]; scores: Record<string, Record<string, Spread>> } }) {
  return (
    <div className="jobres">
      <table className="mini">
        <thead><tr><th>Score</th><th className="r">Mean</th><th className="r">Spread (std)</th><th className="r">Lowest</th><th className="r">Highest</th></tr></thead>
        <tbody>{(["dev", "test"] as const).flatMap((set) => SHOWN.filter((k) => r.scores[set]?.[k]).map((k) => {
          const s = r.scores[set][k];
          return <tr key={set + k}><td>{set} {k.replaceAll("_", " ")}</td><td className="r"><b>{score(k, s.mean)}</b></td><td className="r">±{score(k, s.std)}</td><td className="r">{score(k, s.min)}</td><td className="r">{score(k, s.max)}</td></tr>;
        }))}</tbody>
      </table>
      <p className="field-hint">A gain smaller than the spread is noise.</p>
      <div className="tagrow">{r.runs.map((x) => <RunLink key={x.run_id} id={x.run_id} />)}</div>
    </div>
  );
}

/** What a finished background job made. */
export function JobResult({ job, runId }: { job: Job; runId?: number }) {
  const r = job.result;
  if (job.error) return <pre className="errbox">{job.error}</pre>;
  if (!r) return <p className="muted">This job has no result.</p>;
  if (job.kind === "sweep") return <SweepResult r={r} />;
  if (job.kind === "repeat") return <RepeatResult r={r} />;
  if (job.kind === "predict") {
    const id = runId ?? Number(/run (\d+)/.exec(job.title)?.[1]);
    return (
      <div className="jobres">
        <p>{fmt(r.rows)} rows answered.{r.clarify != null && ` ${fmt(r.clarify)} fell below the confidence to answer.`} <a className="linkbtn" href={api.runFileUrl(id, r.file)} download>Download {r.file.split("/").at(-1)}</a></p>
        {r.labels && <div className="tagrow">{Object.entries(r.labels as Record<string, number>).map(([l, n]) => <span key={l} className="tag tag-muted">{l} {fmt(n)}</span>)}</div>}
        {r.mean != null && <p>Mean {fmt(r.mean, 3)}, from {fmt(r.min, 3)} to {fmt(r.max, 3)}.</p>}
      </div>
    );
  }
  if (job.kind === "backup") return <p>{fmt(r.files)} files, {fmt(r.bytes / 1e6, 1)} MB. <a className="linkbtn" href={api.backupUrl(r.backup)} download>Download {r.backup}</a></p>;
  return <pre className="logbox">{JSON.stringify(r, null, 2)}</pre>;
}
