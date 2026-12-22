import { useEffect, useState } from "react";
import { api, fmt, type Draft } from "../api";
import { useStore } from "../store";
import { DeleteButton, Seg, Switch } from "../ui/controls";

const BLANK = 4;
const blank = (cols: number) => Array.from({ length: BLANK }, () => Array<string>(cols).fill(""));

/** Write rows by hand, or carry on with a draft an agent started. */
export function WriteRows() {
  const stamp = useStore((s) => s.changes?.activity);
  const { useDataset, notify } = useStore.getState();
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [name, setName] = useState("my-examples");
  const [split, setSplit] = useState("train");
  const [cols, setCols] = useState("text, label");
  const names = cols.split(",").map((c) => c.trim()).filter(Boolean);
  const [grid, setGrid] = useState<string[][]>(blank(2));
  const [about, setAbout] = useState({ description: "", license: "", synthetic: false });
  const [busy, setBusy] = useState(false);
  const load = () => api.drafts().then(setDrafts, () => undefined);
  useEffect(() => { void load(); }, [stamp]); // eslint-disable-line react-hooks/exhaustive-deps
  const draft = drafts.find((d) => d.draft === name);
  const cell = (r: number, c: number) => grid[r]?.[c] ?? "";
  const set = (r: number, c: number, v: string) => {
    const g = grid.map((x) => [...x]);
    g[r][c] = v;
    if (r === g.length - 1 && v) g.push(Array<string>(names.length).fill(""));
    setGrid(g);
  };
  const paste = (r: number, c: number, text: string) => {
    const g = grid.map((x) => [...x]);
    text.replace(/\r/g, "").replace(/\n$/, "").split("\n").forEach((line, i) => {
      while (g.length <= r + i + 1) g.push(Array<string>(names.length).fill(""));
      line.split("\t").forEach((v, j) => { if (c + j < names.length) g[r + i][c + j] = v; });
    });
    setGrid(g);
  };
  const filled = grid.filter((r) => r.slice(0, names.length).some((v) => v?.trim()));
  const attempt = async (work: () => Promise<void>) => { setBusy(true); try { await work(); } catch (e) { notify((e as Error).message, "error"); } setBusy(false); };
  const add = () => attempt(async () => {
    // A column whose every value is a number is stored as numbers.
    const numeric = names.map((_, c) => filled.every((r) => (r[c] ?? "").trim() !== "" && Number.isFinite(Number(r[c]))));
    const d = await api.writeRows(name.trim(), split, filled.map((r) => Object.fromEntries(names.map((n, c) => [n, numeric[c] ? Number(r[c]) : (r[c] ?? "").trim()]))));
    setGrid(blank(names.length));
    await load();
    notify(`Added ${fmt(filled.length)} rows. ${d.draft ?? name} has ${fmt(Object.values(d.splits ?? {}).reduce((a, b) => a + b, 0) || filled.length)} now.`);
  });
  const finish = () => attempt(async () => {
    const m = await api.finalizeDraft(name, { ...about, license: about.license || undefined });
    useDataset(m);
    await load();
    notify(`Made ${m.name} with ${fmt(m.rows)} rows, and this pipeline now uses it.`);
  });
  return (
    <>
      <p className="ins-p">Type rows, or paste cells from a spreadsheet. They collect in a draft that agents can add to as well, until you turn it into a dataset.</p>
      {drafts.length > 0 && (
        <ul className="dslist">{drafts.map((d) => (
          <li key={d.draft} className={`inline ${d.draft === name ? "on" : ""}`}>
            <button className="grow" onClick={() => { setName(d.draft); setCols(d.columns.join(", ")); setGrid(blank(d.columns.length)); }}><b>{d.draft}</b><span>{Object.entries(d.splits).map(([s, n]) => `${s} ${fmt(n)}`).join(", ")}</span></button>
            <DeleteButton onConfirm={() => void attempt(async () => { await api.deleteDraft(d.draft); await load(); })} />
          </li>))}</ul>
      )}
      <label className="cardf"><span>Draft name</span><input className="text" value={name} onChange={(e) => setName(e.target.value)} /></label>
      <label className="cardf"><span>Columns<small>Separated by commas</small></span><input className="text" value={cols} disabled={!!draft} onChange={(e) => setCols(e.target.value)} /></label>
      <Seg label="Split for these rows" value={split} onChange={setSplit} options={["train", "dev", "test"].map((s) => ({ value: s, label: s }))} />
      <div className="wide-table grid-in"><table>
        <thead><tr>{names.map((n) => <th key={n}>{n}</th>)}</tr></thead>
        <tbody>{grid.map((_, r) => <tr key={r}>{names.map((n, c) => (
          <td key={n}><input aria-label={`${n}, row ${r + 1}`} value={cell(r, c)} onChange={(e) => set(r, c, e.target.value)}
            onPaste={(e) => { const t = e.clipboardData.getData("text/plain"); if (/[\t\n]/.test(t)) { e.preventDefault(); paste(r, c, t); } }} /></td>))}</tr>)}</tbody>
      </table></div>
      <button className="btn" disabled={busy || !filled.length || !names.length || !name.trim()} onClick={() => void add()}>Add {filled.length || ""} rows to {split}</button>
      {draft && (
        <div className="card">
          <div className="card-hd"><b>Finish {draft.draft}</b></div>
          <input className="text" placeholder="What the data is" aria-label="Description" value={about.description} onChange={(e) => setAbout({ ...about, description: e.target.value })} />
          <input className="text" placeholder="Licence, e.g. CC-BY-4.0" aria-label="Licence" value={about.license} onChange={(e) => setAbout({ ...about, license: e.target.value })} />
          <Switch label="Made up, not collected" hint="Marks the dataset as synthetic" checked={about.synthetic} onChange={(synthetic) => setAbout({ ...about, synthetic })} />
          <button className="btn primary wide" disabled={busy} onClick={() => void finish()}>Make the dataset</button>
        </div>
      )}
    </>
  );
}
