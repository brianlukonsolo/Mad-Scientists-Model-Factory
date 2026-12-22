import { useEffect, useRef, useState } from "react";
import { api, WHO, when, type FolderRequest, type Revision } from "./api";
import { useStore } from "./store";
import { DeleteButton } from "./ui/controls";

const show = (v: unknown) => { const s = v === undefined ? "nothing" : typeof v === "string" ? v : JSON.stringify(v); return s.length > 60 ? `${s.slice(0, 57)}…` : s; };

function History({ id }: { id: string }) {
  const revision = useStore((s) => s.pipeline?.revision);
  const { adopt, flush, notify } = useStore.getState();
  const [list, setList] = useState<Revision[] | null>(null);
  useEffect(() => { api.history(id).then(setList, (e) => { setList([]); notify((e as Error).message, "error"); }); }, [id, revision]); // eslint-disable-line react-hooks/exhaustive-deps
  const back = async (r: number) => {
    try { await flush(); await adopt(await api.restorePipeline(id, r)); notify(`Brought back revision ${r}. The version before it stays in the history.`); } catch (e) { notify((e as Error).message, "error"); }
  };
  if (!list) return <p className="muted pad">Loading…</p>;
  return (
    <ul className="revs">
      {list.map((r) => (
        <li key={r.revision}>
          <div><b>{r.note || `Revision ${r.revision}`}</b><small>{WHO[r.by]}, {when(r.saved)}</small>
            {r.changes.slice(0, 4).map((c) => <small key={c.path} className="chg"><code>{c.path}</code> {show(c.from)} → {show(c.to)}</small>)}
            {r.changes.length > 4 && <small>and {r.changes.length - 4} more</small>}</div>
          {r.revision === revision ? <span className="tag tag-ok">Now</span> : <button className="btn sm" onClick={() => void back(r.revision)}>Restore</button>}
        </li>
      ))}
    </ul>
  );
}

export function PipelineMenu() {
  const pipelines = useStore((s) => s.pipelines);
  const pipeline = useStore((s) => s.pipeline);
  const { openPipeline, newPipeline, deletePipeline, adopt, notify } = useStore.getState();
  const [open, setOpen] = useState<"list" | "history" | null>(null);
  const [gone, setGone] = useState<Awaited<ReturnType<typeof api.deletedPipelines>>>([]);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const off = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(null); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(null); };
    document.addEventListener("mousedown", off); document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", off); document.removeEventListener("keydown", esc); };
  }, [open]);
  useEffect(() => { if (open === "list") api.deletedPipelines().then(setGone, () => undefined); }, [open, pipelines]);
  const run = (work: () => Promise<unknown>, close = true) => void work().then(() => { if (close) setOpen(null); }, (e) => notify((e as Error).message, "error"));
  if (!pipeline) return null;
  return (
    <div className="pmenu" ref={box}>
      <button className="btn sm" aria-expanded={open === "list"} onClick={() => setOpen(open === "list" ? null : "list")}>Pipelines ({pipelines.length})</button>
      <button className="btn sm ghost" aria-expanded={open === "history"} onClick={() => setOpen(open === "history" ? null : "history")}>History</button>
      {open === "history" && <div className="pop"><h3>History of {pipeline.name}</h3><History id={pipeline.id} /></div>}
      {open === "list" && (
        <div className="pop">
          <div className="inline"><button className="btn sm primary" onClick={() => run(() => newPipeline("New pipeline", false))}>New pipeline</button>
            <button className="btn sm" onClick={() => run(() => newPipeline(`${pipeline.name} copy`, true))}>Duplicate this one</button></div>
          <ul className="revs">
            {pipelines.map((p) => (
              <li key={p.id} className={p.id === pipeline.id ? "on" : ""}>
                <button className="grow left" onClick={() => run(() => openPipeline(p.id))}><b>{p.name}</b><small>{p.config.dataset_id ?? "No data yet"}, {p.updated_by === "agent" ? "changed by an agent" : "changed"} {when(p.updated)}</small></button>
                <DeleteButton onConfirm={() => run(() => deletePipeline(p.id), false)} title="Runs stay, and you can bring the pipeline back" />
              </li>
            ))}
          </ul>
          {gone.length > 0 && <><h3>Deleted</h3><ul className="revs">{gone.map((p) => (
            <li key={p.id}><div className="grow"><b>{p.name}</b><small>{when(p.saved)}</small></div><button className="btn sm" onClick={() => run(async () => adopt(await api.restorePipeline(p.id)))}>Bring back</button></li>))}</ul></>}
        </div>
      )}
    </div>
  );
}

/** Two people, or a person and an agent, set the same thing to different values. */
export function ConflictDialog() {
  const conflict = useStore((s) => s.conflict);
  const mine = useStore((s) => s.config);
  const resolve = useStore((s) => s.resolveConflict);
  const at = (o: unknown, path: string) => path.split(".").reduce<unknown>((v, k) => (v as Record<string, unknown> | undefined)?.[k], o);
  if (!conflict || !mine) return null;
  const who = conflict.theirs.updated_by === "agent" ? "An agent" : "Someone else";
  return (
    <div className="scrim">
      <div className="dialog" role="alertdialog" aria-labelledby="clash-title">
        <h2 id="clash-title">{who} changed the same settings</h2>
        <p>Other changes from both sides are kept. Choose whose values to use here.</p>
        <table className="mini"><thead><tr><th>Setting</th><th>Yours</th><th>{who === "An agent" ? "The agent's" : "Theirs"}</th></tr></thead>
          <tbody>{conflict.paths.map((p) => <tr key={p}><td><code>{p}</code></td><td>{show(at(mine, p))}</td><td>{show(at(conflict.theirs.config, p))}</td></tr>)}</tbody></table>
        <div className="inline end"><button className="btn" onClick={() => resolve("theirs")}>{who === "An agent" ? "Take the agent's version" : "Take their version"}</button><button className="btn primary" onClick={() => resolve("mine")}>Keep my values</button></div>
      </div>
    </div>
  );
}

/** While agents are restricted, they ask before opening a folder. */
export function FolderRequests() {
  const stamp = useStore((s) => s.changes?.folders);
  const notify = useStore((s) => s.notify);
  const [list, setList] = useState<FolderRequest[]>([]);
  const load = () => api.folderRequests().then(setList, () => undefined);
  useEffect(() => { void load(); }, [stamp]); // eslint-disable-line react-hooks/exhaustive-deps
  const r = list[0];
  if (!r) return null;
  const decide = async (yes: boolean) => {
    try { await api.decideFolder(r.id, yes); notify(yes ? `MSMF, and agents using it, may now read ${r.path}.` : "Declined."); } catch (e) { notify((e as Error).message, "error"); }
    void load();
  };
  return (
    <div className="askbar" role="status">
      <span><b>An agent asks to read {r.path}</b>{r.reason && <small>Its reason: {r.reason}</small>}</span>
      <button className="btn sm" onClick={() => void decide(false)}>Decline</button><button className="btn sm primary" onClick={() => void decide(true)}>Allow this folder</button>
    </div>
  );
}
