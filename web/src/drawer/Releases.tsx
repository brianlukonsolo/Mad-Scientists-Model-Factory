import { useEffect, useState } from "react";
import { api, pct, WHO, when, type Release } from "../api";
import { useStore } from "../store";
import { Tag } from "../ui/controls";

const STAGE = { candidate: { kind: "muted", label: "Candidate" }, production: { kind: "ok", label: "Production" }, archived: { kind: "later", label: "Archived" } } as const;

export function Releases() {
  const run = useStore((s) => s.activeRun);
  const runs = useStore((s) => s.runs);
  const stamp = useStore((s) => s.changes?.releases);
  const openRun = useStore((s) => s.openRun);
  const notify = useStore((s) => s.notify);
  const [rows, setRows] = useState<Release[]>([]);
  const [model, setModel] = useState("");
  const [stage, setStage] = useState<Release["stage"]>("candidate");
  const [notes, setNotes] = useState("");
  const [blocked, setBlocked] = useState<string | null>(null);
  const load = () => api.releases().then(setRows, (e) => notify((e as Error).message, "error"));
  useEffect(() => { void load(); }, [stamp]); // eslint-disable-line react-hooks/exhaustive-deps
  const names = [...new Set(rows.map((r) => r.model))];
  const ready = run && (run.status === "done" || run.status === "stopped");
  const failed = !!run?.summary?.gates && run.summary.gates.passed === false;
  const release = async (name: string, run_id: number, to: Release["stage"], text: string, force = false) => {
    try {
      const r = await api.release(name, { run_id, stage: to, notes: text, force });
      setBlocked(null); setNotes("");
      notify(`${r.model} version ${r.version} is now ${to}.`);
      await load();
    } catch (e) {
      const msg = (e as Error).message;
      if (msg.includes("fails its gates")) setBlocked(msg); else notify(msg, "error");
    }
  };
  const back = async (name: string) => {
    try { const r = await api.rollback(name); notify(`${name} is back on version ${r.version}, run ${r.run_id}.`); await load(); } catch (e) { notify((e as Error).message, "error"); }
  };
  return (
    <div className="runs-grid">
      <div>
        {!names.length && <p className="drawer-empty">Nothing is released yet. A release gives a run a name and version, so people and agents can ask for a model by name instead of by run number.</p>}
        {names.map((name) => {
          const mine = rows.filter((r) => r.model === name);
          const live = mine.some((r) => r.stage === "production");
          const earlier = mine.some((r) => r.stage !== "production" && r.history.some((h) => h.stage === "production"));
          return (
            <section key={name} className="panel">
              <header><h3>{name}</h3>{live && earlier && <button className="btn sm" onClick={() => void back(name)}>Roll back</button>}</header>
              <table className="mini">
                <thead><tr><th>Version</th><th>Stage</th><th>Run</th><th className="r">Test accuracy</th><th>Notes</th><th>Changed</th><th /></tr></thead>
                <tbody>{mine.map((r) => {
                  const t = runs.find((x) => x.id === r.run_id)?.summary?.sets.test;
                  return (
                    <tr key={r.version}>
                      <td><b>{r.version}</b></td><td><Tag kind={STAGE[r.stage].kind}>{STAGE[r.stage].label}</Tag></td>
                      <td>{r.run_status === "deleted" ? `Run ${r.run_id}, deleted` : <button className="linkbtn" onClick={() => void openRun(r.run_id, "evaluation")}>Run {r.run_id}</button>}</td>
                      <td className="r">{pct(t?.accuracy)}</td><td>{r.notes}</td><td>{when(r.updated)}, {WHO[r.by].toLowerCase()}</td>
                      <td className="r">{r.run_status !== "deleted" && <select aria-label={`Stage of ${name} version ${r.version}`} value={r.stage} onChange={(e) => void release(name, r.run_id, e.target.value as Release["stage"], "")}>
                        {Object.entries(STAGE).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}</select>}</td>
                    </tr>
                  );
                })}</tbody>
              </table>
            </section>
          );
        })}
        {blocked && (
          <div className="fixbar bad"><span>{blocked.replace(/, so it was not.*$/, ".")} It was not put in production.</span>
            <button className="btn sm danger" onClick={() => { const id = Number(/Run (\d+)/.exec(blocked)?.[1]); const at = rows.find((r) => r.run_id === id); void release(model || at?.model || "", id, "production", notes, true); }}>Release anyway</button>
            <button className="btn sm ghost" onClick={() => setBlocked(null)}>Cancel</button></div>
        )}
      </div>
      <section className="panel">
        <header><h3>{ready ? `Release run ${run.id}` : "Release a run"}</h3></header>
        {!ready ? <p className="muted">Open a finished run first.</p> : (
          <div className="field">
            {failed && <p className="warnline">This run fails a gate, so it cannot go to production without a second confirmation.</p>}
            <input className="text" list="msmf-models" aria-label="Model name" placeholder="Model name, e.g. npc-intent" value={model} onChange={(e) => setModel(e.target.value)} />
            <datalist id="msmf-models">{names.map((n) => <option key={n} value={n} />)}</datalist>
            <select aria-label="Stage" value={stage} onChange={(e) => setStage(e.target.value as Release["stage"])}><option value="candidate">Candidate</option><option value="production">Production</option></select>
            <textarea className="text" rows={2} aria-label="Release notes" placeholder="What changed in this version" value={notes} onChange={(e) => setNotes(e.target.value)} />
            <button className="btn primary" disabled={!model.trim()} onClick={() => void release(model.trim(), run.id, stage, notes)}>Release</button>
            <p className="field-hint">One version per model is in production. Putting another one there archives it, and Roll back returns to it.</p>
          </div>
        )}
      </section>
    </div>
  );
}
