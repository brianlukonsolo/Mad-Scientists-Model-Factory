import { useEffect, useRef, useState } from "react";
import { api, fmt, type Manifest } from "../api";
import { useStore } from "../store";
import { DeleteButton, Seg, Tag } from "../ui/controls";
import { About, NO_ABOUT } from "./About";
import { DownloadPanel, GeneratePanel } from "./DataSources";
import { WriteRows } from "./WriteRows";

type Listing = Awaited<ReturnType<typeof api.browse>>;

function Browser({ start, onPick, onClose }: { start: string; onPick: (p: string) => void; onClose: () => void }) {
  const [list, setList] = useState<Listing | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const go = (p?: string) => api.browse(p).then((l) => { setList(l); setErr(null); }, (e) => setErr((e as Error).message));
  useEffect(() => { void go(start || undefined); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="browser">
      <div className="browser-hd">
        <button className="btn sm" disabled={!list?.path} onClick={() => void go(list?.parent ?? undefined)}>Up</button>
        <span className="browser-path" title={list?.path ?? "Allowed folders"}>{list?.path ?? "Allowed folders"}</span>
        <button className="btn sm ghost" onClick={onClose}>Close</button>
      </div>
      {err && <p className="errline">{err}</p>}
      <ul>
        {list?.entries.map((e) => (
          <li key={e.path}>
            <button className={`entry ${e.kind}`} onClick={() => (e.kind === "folder" ? void go(e.path) : onPick(e.path))}>
              <span>{e.name}</span>
              {e.kind === "file" && <small>{fmt((e.bytes ?? 0) / 1e6, 1)} MB</small>}
            </button>
          </li>
        ))}
        {list && list.entries.length === 0 && <li className="muted pad">This folder is empty.</li>}
      </ul>
      {list?.path && (
        <div className="browser-ft">
          <span className="muted">{list.data_files ?? 0} data files here</span>
          <button className="btn sm primary" disabled={!list.data_files} onClick={() => onPick(list.path!)}>Use this folder</button>
        </div>
      )}
    </div>
  );
}

function DatasetCard({ m }: { m: Manifest }) {
  const [showSkipped, setShowSkipped] = useState(false);
  const target = useStore((s) => s.config?.fields.target);
  const setDrawer = useStore((s) => s.setDrawer);
  return (
    <div className="card">
      <div className="card-hd"><b>{m.name}</b><span className="tagrow">{m.synthetic && <Tag kind="later">Synthetic</Tag>}<Tag kind="ok">Version {m.version}</Tag></span></div>
      {m.source.path && <p className="path" title={m.source.path}>{m.source.path}</p>}
      {m.source.ref && <p className="path" title={m.source.ref}>{m.source.kind}: {m.source.ref}</p>}
      {m.license && <div className="kv"><span>Licence</span><b>{m.license}</b></div>}
      {m.description && <p className="field-hint">{m.description}</p>}
      <div className="tagrow"><button className="btn sm" onClick={() => setDrawer(true, "data")}>See and correct rows</button>
        <a className="linkbtn" href={api.datasetCardUrl(m.id, target)} target="_blank" rel="noreferrer">Dataset card</a></div>
      <table className="mini">
        <thead><tr><th>File</th><th>Used as</th><th className="r">Rows</th></tr></thead>
        <tbody>
          {m.files.map((f) => (
            <tr key={f.name}><td>{f.name}</td><td>{["train", "dev", "test", "pool"].includes(f.split) ? f.split : "extra evaluation"}</td><td className="r">{fmt(f.rows)}</td></tr>
          ))}
        </tbody>
      </table>
      {m.skipped && m.skipped.length > 0 && (
        <>
          <button className="linkbtn" onClick={() => setShowSkipped(!showSkipped)}>{showSkipped ? "Hide" : "Show"} {m.skipped.length} skipped files</button>
          {showSkipped && <ul className="skipped">{m.skipped.map((s) => <li key={s.name}><b>{s.name}</b> {s.reason}</li>)}</ul>}
        </>
      )}
    </div>
  );
}

export function DataInspector() {
  const manifest = useStore((s) => s.manifest);
  const datasets = useStore((s) => s.datasets);
  const useDataset = useStore((s) => s.useDataset);
  const notify = useStore((s) => s.notify);
  const sys = useStore((s) => s.system);
  const firstRoot = sys?.allowed_roots[0] ?? "";
  const [path, setPath] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [browse, setBrowse] = useState(false);
  const [drag, setDrag] = useState(false);
  const [roots, setRoots] = useState<string[] | null>(null);
  const [rootsText, setRootsText] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);
  const [mode, setMode] = useState<"link" | "write" | "generate" | "download">("link");
  const [about, setAbout] = useState(NO_ABOUT);
  const refreshDatasets = useStore((s) => s.refreshDatasets);
  const remove = async (id: string) => {
    try { await api.deleteDataset(id); await refreshDatasets(); notify(`Deleted ${id}. The original files were not touched.`); } catch (e) { notify((e as Error).message, "error"); }
  };

  const link = async (p: string) => {
    setBusy("Reading and profiling the files…");
    try {
      const m = await api.link(p, about);
      useDataset(m);
      notify(`Linked ${m.name}, version ${m.version}: ${fmt(m.rows)} rows.`);
      setPath("");
    } catch (e) {
      notify((e as Error).message, "error");
    } finally {
      setBusy(null);
    }
  };

  const upload = async (files: File[]) => {
    if (!files.length) return;
    setBusy(`Uploading ${files.length} file${files.length > 1 ? "s" : ""}…`);
    try {
      const m = await api.upload(files, about);
      useDataset(m);
      notify(`Uploaded ${m.name}: ${fmt(m.rows)} rows.`);
    } catch (e) {
      notify((e as Error).message, "error");
    } finally {
      setBusy(null);
    }
  };

  const others = datasets.filter((d) => d.id !== manifest?.id);

  return (
    <>
      {manifest ? <DatasetCard m={manifest} /> : <p className="ins-p">Point at a folder of CSV, TSV, JSONL, JSON or Parquet files, or upload them. Files named train, dev and test become those splits; other files become extra evaluation sets.</p>}

      <div className="field">
        <Seg label="Where the data comes from" value={mode} onChange={setMode}
          options={[{ value: "link", label: "My files" }, { value: "write", label: "Write" }, { value: "generate", label: "Generate" }, { value: "download", label: "Download" }]} />
      </div>
      {mode === "write" && <WriteRows />}
      {mode === "generate" && <GeneratePanel />}
      {mode === "download" && <DownloadPanel />}
      {mode === "link" && <>
      <About value={about} onChange={setAbout} />

      <div className="field">
        <div className="field-label">Link a folder or file</div>
        <div className="inline">
          <input className="text" placeholder={firstRoot ? `${firstRoot.replace(/[\\/]+$/, "")}${firstRoot.includes("\\") ? "\\" : "/"}my-dataset` : "Folder or file"} value={path} onChange={(e) => setPath(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && path.trim()) void link(path); }} aria-label="Folder or file path" />
          <button className="btn" onClick={() => setBrowse(!browse)}>Browse</button>
        </div>
        {browse && <Browser start={path || manifest?.source.path || ""} onPick={(p) => { setBrowse(false); setPath(p); void link(p); }} onClose={() => setBrowse(false)} />}
        <button className="btn primary wide" disabled={!path.trim() || !!busy} onClick={() => void link(path)}>Link data</button>
        <div className="field-hint">Linked data stays where it is. MSMF keeps a cached copy for fast loading.
          {sys?.in_docker && <> MSMF runs in Docker, so paths are inside the container: your data folder is mounted at <b>{firstRoot}</b>.</>}</div>
      </div>

      <div className="field">
        <div className="field-label">Or upload files</div>
        <div className={`drop ${drag ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); void upload([...e.dataTransfer.files]); }}
          onClick={() => fileRef.current?.click()} role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === "Enter") fileRef.current?.click(); }}>
          Drop files here or click to choose
          <input ref={fileRef} type="file" multiple accept=".csv,.tsv,.jsonl,.ndjson,.json,.parquet" hidden onChange={(e) => void upload([...(e.target.files ?? [])])} />
        </div>
      </div>
      {busy && <p className="busy">{busy}</p>}
      </>}

      {others.length > 0 && (
        <div className="field">
          <div className="field-label">Datasets in this workspace</div>
          <ul className="dslist">
            {others.map((d) => (
              <li key={d.id} className="inline">
                <button className="grow" onClick={() => void api.dataset(d.id).then(useDataset)}>
                  <b>{d.name}</b><span>Version {d.version}, {fmt(d.rows)} rows</span>
                </button>
                <DeleteButton onConfirm={() => void remove(d.id)} title="Deletes MSMF's copy, not your files" />
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="field">
        <div className="field-label">Folders MSMF may read</div>
        {sys?.in_docker && <div className="field-hint">To reach another folder, mount it in docker-compose.yml (or set MSMF_DATA_DIR in .env) and add its container path here.</div>}
        {roots === null ? (
          <button className="linkbtn" onClick={() => void api.settings().then((s) => { setRoots(s.allowed_roots); setRootsText(s.allowed_roots.join("\n")); })}>Show and edit</button>
        ) : (
          <>
            <textarea className="text" rows={3} value={rootsText} onChange={(e) => setRootsText(e.target.value)} aria-label="Allowed folders, one per line" />
            <div className="inline">
              <button className="btn sm" onClick={() => void api.saveSettings(rootsText.split("\n").map((s) => s.trim()).filter(Boolean))
                .then((s) => { setRoots(s.allowed_roots); notify("Saved the allowed folders."); }, (e) => notify((e as Error).message, "error"))}>Save folders</button>
              <button className="btn sm ghost" onClick={() => setRoots(null)}>Cancel</button>
            </div>
          </>
        )}
      </div>
    </>
  );
}
