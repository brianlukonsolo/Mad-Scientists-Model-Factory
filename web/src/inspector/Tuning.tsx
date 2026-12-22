import { useEffect, useState } from "react";
import { api, type Job, type SpaceItem } from "../api";
import { useStore } from "../store";
import { JobResult } from "../ui/JobResult";
import { NumberInput, Row } from "../ui/controls";

/** Start a job on the saved pipeline, follow it, and keep its result on screen. */
function useJob() {
  const { track, notify, flush } = useStore.getState();
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const start = async (work: (pid: string) => ReturnType<typeof api.sweep>, name: string) => {
    setBusy(true); setJob(null);
    try {
      await flush();
      const pid = useStore.getState().pipeline?.id;
      if (!pid) return;
      const done = await track(await work(pid));
      setJob(done);
      notify(done.status === "done" ? `${name} finished.` : done.error ?? `${name} ${done.status}.`, done.status === "done" ? "info" : "error");
    } catch (e) { notify((e as Error).message, "error"); } finally { setBusy(false); }
  };
  return { busy, job, start };
}

function SpaceEditor({ space, onChange }: { space: Record<string, SpaceItem>; onChange: (s: Record<string, SpaceItem>) => void }) {
  const [name, setName] = useState("");
  const set = (k: string, patch: Partial<SpaceItem>) => onChange({ ...space, [k]: { ...space[k], ...patch } });
  const drop = (k: string) => { const s = { ...space }; delete s[k]; onChange(s); };
  return (
    <div className="space">
      {Object.entries(space).map(([k, v]) => (
        <div key={k}>
          <code title={k}>{k}</code>
          <select aria-label={`Kind of ${k}`} value={v.type} onChange={(e) => {
            const type = e.target.value as SpaceItem["type"];
            onChange({ ...space, [k]: type === "categorical" ? { type, choices: v.choices ?? [v.low ?? 0, v.high ?? 1] } : { type, low: v.low ?? 0, high: v.high ?? 1, log: v.log } });
          }}><option value="float">Range</option><option value="int">Whole numbers</option><option value="categorical">Choices</option></select>
          <button className="btn sm ghost" aria-label={`Leave out ${k}`} onClick={() => drop(k)}>✕</button>
          {v.type === "categorical" ? <Choices value={v.choices ?? []} label={k} onChange={(choices) => set(k, { choices })} /> : (
            <span className="inline"><NumberInput ariaLabel={`Lowest ${k}`} value={v.low ?? 0} onChange={(low) => set(k, { low })} width={80} /><span className="muted">to</span>
              <NumberInput ariaLabel={`Highest ${k}`} value={v.high ?? 1} onChange={(high) => set(k, { high })} width={80} />
              <label className="tick"><input type="checkbox" checked={!!v.log} onChange={(e) => set(k, { log: e.target.checked })} /> Log scale</label></span>
          )}
        </div>
      ))}
      <div className="inline"><input className="text" placeholder="Another setting, e.g. features.max_features" aria-label="Setting to add" value={name} onChange={(e) => setName(e.target.value)} />
        <button className="btn sm" disabled={!name.trim() || name.trim() in space} onClick={() => { onChange({ ...space, [name.trim()]: { type: "float", low: 0, high: 1 } }); setName(""); }}>Add</button></div>
    </div>
  );
}

function Choices({ value, label, onChange }: { value: unknown[]; label: string; onChange: (v: unknown[]) => void }) {
  const joined = value.map(String).join(", ");
  const [text, setText] = useState(joined);
  useEffect(() => setText(joined), [joined]);
  const read = (s: string): unknown => (s === "true" ? true : s === "false" ? false : s !== "" && !Number.isNaN(Number(s)) ? Number(s) : s);
  return <input className="text" aria-label={`Choices for ${label}`} value={text} onChange={(e) => setText(e.target.value)}
    onBlur={() => { const v = text.split(",").map((s) => s.trim()).filter(Boolean).map(read); if (v.length) onChange(v); else setText(joined); }} />;
}

export function Tuning() {
  const ready = useStore((s) => !!s.config?.dataset_id && !!s.config.fields.target);
  const id = useStore((s) => s.pipeline?.id);
  const template = useStore((s) => s.config?.model.template);
  const saved = useStore((s) => s.saveState === "saved");
  const [trials, setTrials] = useState(8);
  const [minutes, setMinutes] = useState(0);
  const [space, setSpace] = useState<Record<string, SpaceItem> | null>(null);
  const { busy, job, start } = useJob();
  useEffect(() => setSpace(null), [id, template]);
  const custom = async () => {
    if (space) return setSpace(null);
    try { if (id) setSpace(await api.sweepSpace(id)); } catch (e) { useStore.getState().notify((e as Error).message, "error"); }
  };
  return (
    <div className="field">
      <div className="field-label">Tune hyperparameters</div>
      <p className="field-hint">Trains several short runs with different settings, guided by Optuna, and stops weak ones early. Each trial is a normal run you can open.</p>
      <Row label="Trials"><NumberInput ariaLabel="Trials" value={trials} min={2} max={200} integer onChange={setTrials} width={80} /></Row>
      <Row label="Minutes per trial" hint="0 uses the pipeline's own limit"><NumberInput ariaLabel="Minutes per trial" value={minutes} min={0} max={10080} onChange={setMinutes} width={80} /></Row>
      <button className="linkbtn" disabled={!saved && !space} onClick={() => void custom()}>{space ? "Use the default search" : "Choose what to search"}</button>
      {space && <SpaceEditor space={space} onChange={setSpace} />}
      <button className="btn" disabled={!ready || busy || (space !== null && !Object.keys(space).length)} onClick={() => void start((pid) => api.sweep(pid, trials, space ?? undefined, minutes || undefined), "Tuning")}>{busy ? "Tuning…" : `Run ${trials} trials`}</button>
      {job && <JobResult job={job} />}
    </div>
  );
}

export function Repeat() {
  const ready = useStore((s) => !!s.config?.dataset_id && !!s.config.fields.target);
  const [seeds, setSeeds] = useState(3);
  const [folds, setFolds] = useState(0);
  const { busy, job, start } = useJob();
  const n = seeds * Math.max(1, folds);
  return (
    <div className="field">
      <div className="field-label">Check the score holds</div>
      <p className="field-hint">Trains the same settings again with other seeds, or with cross-validation, and reports the mean and spread.</p>
      <Row label="Seeds"><NumberInput ariaLabel="Seeds" value={seeds} min={1} max={10} integer onChange={setSeeds} width={80} /></Row>
      <Row label="Folds" hint="0 is off; 5 is common"><NumberInput ariaLabel="Folds to repeat over" value={folds} min={0} max={20} integer onChange={(v) => setFolds(v === 1 ? 0 : v)} width={80} /></Row>
      <button className="btn" disabled={!ready || busy || n < 2 || n > 30} title={n < 2 || n > 30 ? "Seeds times folds must come to between 2 and 30 runs" : undefined}
        onClick={() => void start((pid) => api.repeat(pid, seeds, folds), "Repeat training")}>{busy ? "Training…" : `Train ${n} times`}</button>
      {job && <JobResult job={job} />}
    </div>
  );
}
