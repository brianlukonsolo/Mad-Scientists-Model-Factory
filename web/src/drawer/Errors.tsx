import { useEffect, useState } from "react";
import { api, fmt, pct, type ErrorPage } from "../api";
import { useStore } from "../store";
import { Pager } from "../ui/controls";
import { CorrectionBar, LabelFix } from "../ui/LabelFix";

const PAGE = 25;
const EMPTY = { true_label: "", pred_label: "", contains: "", slice: "", min_confidence: "", max_confidence: "", only_wrong: true };

export function Errors() {
  const run = useStore((s) => s.activeRun);
  const ev = useStore((s) => s.evaluation);
  const setName = useStore((s) => s.reportSet);
  const setReportSet = useStore((s) => s.setReportSet);
  const [q, setQ] = useState(EMPTY);
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<ErrorPage | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const names = Object.keys(ev?.sets ?? {});
  const set = names.includes(setName) ? setName : names[0];
  const rep = set ? ev?.sets[set] : undefined;
  const cls = rep?.task !== "regression";
  const id = run?.id;
  useEffect(() => { setQ(EMPTY); setOffset(0); setPage(null); }, [id, set]);
  useEffect(() => {
    if (!id || !set) return;
    let live = true;
    const t = window.setTimeout(() => {
      const { min_confidence: lo, max_confidence: hi, ...rest } = q;
      const share = (v: string) => (v === "" || Number.isNaN(Number(v)) ? undefined : Number(v) / 100);
      api.errors(id, { set, ...rest, min_confidence: share(lo), max_confidence: share(hi), offset, limit: PAGE })
        .then((p) => { if (live) { setPage(p); setErr(null); } }, (e) => { if (live) setErr((e as Error).message); });
    }, 200);
    return () => { live = false; window.clearTimeout(t); };
  }, [id, set, q, offset, ev]);
  if (!run || !rep || !set) return <p className="drawer-empty">Finish a run to look through its answers, find what it gets wrong, and fix labels that are wrong in the data.</p>;
  const filter = (patch: Partial<typeof EMPTY>) => { setQ({ ...q, ...patch }); setOffset(0); };
  const labels = rep.task === "regression" ? [] : rep.labels;
  const target = run.config.fields.target;
  const pick = (k: "true_label" | "pred_label", name: string) => (
    <select aria-label={name} value={q[k]} onChange={(e) => filter({ [k]: e.target.value })}>
      <option value="">{name}: any</option>{labels.map((l) => <option key={l} value={l}>{l}</option>)}
    </select>
  );
  return (
    <div>
      <div className="evalbar wrap">
        <select aria-label="Evaluation set" value={set} onChange={(e) => setReportSet(e.target.value)}>{names.map((n) => <option key={n} value={n}>{n}</option>)}</select>
        {cls && pick("true_label", "True")}
        {cls && pick("pred_label", "Predicted")}
        {rep.slices && <select aria-label="Slice" value={q.slice} onChange={(e) => filter({ slice: e.target.value })}>
          <option value="">Slice: any</option>{rep.slices.map((s) => <option key={s.name} value={s.name}>{s.name}</option>)}</select>}
        <input className="text" placeholder="Input contains" aria-label="Input contains" value={q.contains} onChange={(e) => filter({ contains: e.target.value })} />
        {cls && <span className="muted range">Sure from <input className="num" aria-label="Lowest confidence, percent" value={q.min_confidence} onChange={(e) => filter({ min_confidence: e.target.value })} /> to
          <input className="num" aria-label="Highest confidence, percent" value={q.max_confidence} onChange={(e) => filter({ max_confidence: e.target.value })} /> %</span>}
        {cls && <label className="tick"><input type="checkbox" checked={q.only_wrong} onChange={(e) => filter({ only_wrong: e.target.checked })} /> Only mistakes</label>}
        {page && <Pager offset={offset} limit={PAGE} total={page.total} onChange={setOffset} />}
      </div>
      <CorrectionBar />
      {err && <p className="errline">{err}</p>}
      <datalist id="msmf-error-labels">{labels.map((l) => <option key={l} value={l} />)}</datalist>
      {page && (page.rows.length ? (
        <table className="mini rows">
          <thead><tr><th>Input</th><th>True label</th><th>Predicted</th>{cls ? <><th className="r">Sure</th><th>Second choice</th></> : <th className="r">Off by</th>}</tr></thead>
          <tbody>
            {page.rows.map((r) => (
              <tr key={r.row}>
                <td className="txt" title={r.input}>{r.input || `Row ${r.row}`}{r.slice && <small className="muted"> {r.slice}</small>}</td>
                <td>{target && r.src_split != null && r.src_row != null
                  ? <LabelFix datasetId={page.dataset_id} target={target} split={r.src_split} row={r.src_row} value={String(r.true)} listId="msmf-error-labels" />
                  : typeof r.true === "number" ? fmt(r.true, 3) : r.true}</td>
                <td className={String(r.true) !== String(r.pred) && cls ? "wrong" : ""}>{typeof r.pred === "number" ? fmt(r.pred, 3) : r.pred}</td>
                {cls ? <><td className="r">{pct(r.confidence)}</td><td>{r.second ?? ""}</td></> : <td className="r">{fmt(r.error, 3)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      ) : <p className="drawer-empty">No rows match. {q.only_wrong && cls ? "With these filters the model makes no mistakes." : ""}</p>)}
    </div>
  );
}
