import { useEffect, useState } from "react";
import { fmt } from "../api";
import { findChange, useCorrections } from "../corrections";

/** Edit one row's label, or mark the row for removal. Nothing changes until the corrections are saved. */
export function LabelFix({ datasetId, target, split, row, value, listId }: {
  datasetId: string; target: string; split: string; row: number; value: string; listId?: string;
}) {
  const change = useCorrections((s) => (s.datasetId === datasetId && s.target === target ? findChange(s.changes, split, row) : undefined));
  const put = useCorrections((s) => s.put);
  const undo = useCorrections((s) => s.undo);
  const shown = change?.label != null ? String(change.label) : value;
  const [text, setText] = useState(shown);
  useEffect(() => setText(shown), [shown]);
  const commit = () => {
    const v = text.trim();
    if (v === value || v === "") { undo(split, row); setText(value); } else put(datasetId, target, { split, row, label: v });
  };
  if (change?.drop) return <span className="fix"><s>{value}</s><button className="btn sm ghost" onClick={() => undo(split, row)}>Keep row</button></span>;
  return (
    <span className="fix">
      <input className={`text ${change ? "changed" : ""}`} list={listId} value={text} aria-label={`Label of ${split} row ${row}`}
        onChange={(e) => setText(e.target.value)} onBlur={commit} onKeyDown={(e) => { if (e.key === "Enter") commit(); }} />
      <button className="btn sm ghost" title="Remove this row in the next version" onClick={() => put(datasetId, target, { split, row, drop: true })}>Drop</button>
    </span>
  );
}

export function CorrectionBar() {
  const { datasetId, changes, busy, save, clear } = useCorrections();
  const list = Object.values(changes);
  if (!list.length) return null;
  const dropped = list.filter((c) => c.drop).length;
  return (
    <div className="fixbar" role="status">
      <span><b>{fmt(list.length)}</b> change{list.length > 1 ? "s" : ""} to {datasetId}{dropped ? `, ${fmt(dropped)} of them dropped rows` : ""}. Saving makes a new version; this one stays as it is.</span>
      <button className="btn sm primary" disabled={busy} onClick={() => void save()}>{busy ? "Saving…" : "Save as a new version"}</button>
      <button className="btn sm ghost" disabled={busy} onClick={clear}>Discard</button>
    </div>
  );
}
