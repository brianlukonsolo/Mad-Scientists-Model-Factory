import { useEffect, useState } from "react";
import { api, fmt } from "../api";
import { useStore } from "../store";
import { Pager, Seg } from "../ui/controls";
import { CorrectionBar, LabelFix } from "../ui/LabelFix";

const PAGE = 25;
const show = (v: unknown) => (v == null ? "" : typeof v === "object" ? JSON.stringify(v) : String(v));

export function DataRows() {
  const m = useStore((s) => s.manifest);
  const target = useStore((s) => s.config?.fields.target);
  const [split, setSplit] = useState("");
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<Awaited<ReturnType<typeof api.preview>> | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const names = m ? [...Object.keys(m.splits), ...Object.keys(m.extra_sets)] : [];
  const cur = names.includes(split) ? split : names[0];
  useEffect(() => { setOffset(0); }, [m?.id, cur]);
  useEffect(() => {
    if (!m || !cur) return;
    let live = true;
    api.preview(m.id, cur, offset, PAGE).then((p) => { if (live) { setPage(p); setErr(null); } }, (e) => { if (live) setErr((e as Error).message); });
    return () => { live = false; };
  }, [m, cur, offset]);
  if (!m) return <p className="drawer-empty">Choose data first. Its rows appear here, and you can correct wrong labels.</p>;
  const ready = page && page.split === cur;
  const labels = target ? m.columns.find((c) => c.name === target)?.top?.map((t) => t.value) ?? [] : [];
  return (
    <div>
      <div className="evalbar wrap">
        <Seg label="Split" value={cur} onChange={setSplit} options={names.map((n) => ({ value: n, label: `${n} (${fmt(m.splits[n] ?? m.extra_sets[n])})` }))} />
        {ready && <Pager offset={offset} limit={PAGE} total={page.total} onChange={setOffset} />}
        <span className="muted">{m.name} v{m.version}{target ? `. Edit ${target} to correct a label.` : ""}</span>
      </div>
      <CorrectionBar />
      {err && <p className="errline">{err}</p>}
      <datalist id="msmf-data-labels">{labels.map((l) => <option key={l} value={l} />)}</datalist>
      {ready && (
        <div className="wide-table">
          <table className="mini rows">
            <thead><tr><th className="r">Row</th>{page.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>
              {page.rows.map((r, i) => (
                <tr key={page.offset + i}>
                  <td className="r muted">{page.offset + i}</td>
                  {page.columns.map((c) => (
                    <td key={c} className={c === target ? "" : "txt"} title={show(r[c])}>
                      {c === target ? <LabelFix datasetId={m.id} target={c} split={cur} row={page.offset + i} value={show(r[c])} listId="msmf-data-labels" /> : show(r[c])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
