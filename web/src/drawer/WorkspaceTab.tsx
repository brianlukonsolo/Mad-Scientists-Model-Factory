import { useEffect, useRef, useState } from "react";
import { api, fmt, when, type Backup } from "../api";
import { useStore } from "../store";
import { DeleteButton, Switch } from "../ui/controls";

const GUIDES: [string, string][] = [["", "Overview"], ["data", "Data"], ["synthetic", "Synthetic data"], ["models", "Models"], ["evaluation", "Evaluation"], ["together", "Working together"], ["files", "Files"], ["releases", "Releases"]];

export function WorkspaceTab() {
  const sys = useStore((s) => s.system);
  const pipeline = useStore((s) => s.pipeline);
  const runs = useStore((s) => s.runs);
  const { track, notify, flush, refreshDatasets, refreshRuns } = useStore.getState();
  const [list, setList] = useState<Backup[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const load = () => api.backups().then(setList, () => undefined);
  useEffect(() => { void load(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const act = async (what: string, work: () => Promise<string>) => {
    setBusy(what);
    try { notify(await work()); await load(); } catch (e) { notify((e as Error).message, "error"); }
    setBusy(null);
  };
  const back = (whole: boolean) => act("Backing up…", async () => {
    await flush();
    const mine = whole || !pipeline ? {} : { pipelines: [pipeline.id], datasets: pipeline.config.dataset_id ? [pipeline.config.dataset_id] : [], runs: runs.filter((r) => r.pipeline_id === pipeline.id).map((r) => r.id) };
    const job = await track(await api.backup(mine));
    if (job.status !== "done") throw new Error(job.error ?? "The backup did not finish.");
    return `Backed up to ${job.result.backup}.`;
  });
  const restore = (name: string) => act("Restoring…", async () => {
    const job = await track(await api.restoreBackup(name));
    if (job.status !== "done") throw new Error(job.error ?? "The restore did not finish.");
    await Promise.all([refreshDatasets(), refreshRuns()]);
    return `Restored ${job.result.datasets.length} datasets, ${job.result.pipelines.length} pipelines and ${Object.keys(job.result.runs).length} runs. Nothing here was overwritten.`;
  });
  return (
    <div className="runs-grid">
      <section className="panel">
        <header><h3>Backups</h3><span className="muted">{busy}</span></header>
        <p className="field-hint">A backup is one zip with datasets, pipelines, runs and releases. Restoring adds them next to what is already here.</p>
        <div className="tagrow">
          <button className="btn sm primary" disabled={!!busy} onClick={() => void back(true)}>Back up everything</button>
          <button className="btn sm" disabled={!!busy || !pipeline} onClick={() => void back(false)}>Back up this pipeline</button>
          <button className="btn sm" disabled={!!busy} onClick={() => file.current?.click()}>Upload a backup</button>
          <input ref={file} type="file" accept=".zip" hidden aria-label="Backup file" onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) void act("Uploading…", async () => `Uploaded ${(await api.uploadBackup(f)).backup}. Press Restore to bring it in.`);
          }} />
        </div>
        {list.length > 0 && (
          <table className="mini">
            <thead><tr><th>Backup</th><th className="r">Size</th><th>Holds</th><th>Made</th><th /></tr></thead>
            <tbody>{list.map((b) => (
              <tr key={b.name}>
                <td><a href={api.backupUrl(b.name)} download>{b.name}</a></td><td className="r">{fmt(b.bytes / 1e6, 1)} MB</td>
                <td>{b.contents ? `${b.contents.datasets.length} datasets, ${b.contents.pipelines.length} pipelines, ${b.contents.runs.length} runs` : "–"}</td><td>{when(b.created)}</td>
                <td className="r"><button className="btn sm" disabled={!!busy} onClick={() => void restore(b.name)}>Restore</button>
                  <DeleteButton onConfirm={() => void act("Deleting…", async () => { await api.deleteBackup(b.name); return `Deleted ${b.name}.`; })} /></td>
              </tr>))}</tbody>
          </table>
        )}
      </section>
      <section className="panel">
        <header><h3>About this workspace</h3></header>
        <div className="field">
          <div className="kv"><span>Folder</span><b title={sys?.workspace}>{sys?.workspace}</b></div>
          <div className="kv"><span>Version</span><b>{sys?.version}</b></div>
          <div className="kv"><span>Custom models</span><b>{sys?.plugins.enabled ? `${sys.plugins.installed.length} installed` : "Off"}</b></div>
          {sys && (
            <Switch label="Restrict agents" checked={sys.agents_restricted} onChange={(on) => void act("", async () => {
              const r = await api.restrictAgents(on);
              useStore.setState({ system: await api.system() });
              return r.agents_restricted ? "Agents now ask before opening a folder, and cannot change custom model code." : "Agents have the same rights as you.";
            })} hint={sys.restricted_by_env ? "Set by MSMF_RESTRICT_AGENTS in .env" : "Off: agents have the same rights as you. On: they ask before opening a folder, and cannot change custom model code."} />
          )}
          <div className="field-label">Guides, the same ones agents read</div>
          <div className="tagrow">{GUIDES.map(([t, l]) => <a key={t} className="linkbtn" href={api.guideUrl(t || undefined)} target="_blank" rel="noreferrer">{l}</a>)}</div>
        </div>
      </section>
    </div>
  );
}
