import { useEffect, useState } from "react";
import { api, fmt, pct } from "../api";
import { useStore } from "../store";
import { NumberInput, Row } from "../ui/controls";

type Out = Awaited<ReturnType<typeof api.predict>>["predictions"];

export function TryIt({ runId }: { runId: number }) {
  const run = useStore((s) => s.activeRun);
  const cols = run?.config.fields.inputs ?? [];
  const many = cols.length > 1;
  const [text, setText] = useState("");
  const [cells, setCells] = useState<Record<string, string>>({});
  const [topK, setTopK] = useState(3);
  const [threshold, setThreshold] = useState<number>(run?.config.evaluate.threshold ?? 0.5);
  const [out, setOut] = useState<{ asked: string[]; rows: Out } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setOut(null); setErr(null); setThreshold(run?.config.evaluate.threshold ?? 0.5); }, [runId]); // eslint-disable-line react-hooks/exhaustive-deps
  const cls = run?.summary?.task !== "regression", multi = run?.summary?.task === "multilabel";
  const go = async () => {
    const lines = text.split("\n").map((l) => l.trim()).filter(Boolean).slice(0, 50);
    // Numbers arrive as numbers, so number columns are scaled and not read as text.
    const num = new Set(useStore.getState().manifest?.columns.filter((c) => c.kind === "numeric").map((c) => c.name));
    const row = Object.fromEntries(cols.map((c) => [c, num.has(c) && cells[c]?.trim() ? Number(cells[c]) : cells[c] ?? ""]));
    try {
      const r = await api.predict(runId, many ? [row] : lines, topK, cls && !multi ? threshold : undefined);
      setOut({ asked: many ? [Object.values(cells).join(", ")] : lines, rows: r.predictions });
      setErr(null);
    } catch (e) { setErr((e as Error).message); }
  };
  return (
    <div className="field">
      <div className="field-label">Try the model</div>
      {many ? cols.map((c) => (
        <label key={c} className="cardf"><span>{c}</span><input className="text" value={cells[c] ?? ""} onChange={(e) => setCells({ ...cells, [c]: e.target.value })} /></label>
      )) : <textarea className="text" rows={3} placeholder="One input per line" value={text} onChange={(e) => setText(e.target.value)} aria-label="Inputs to predict" />}
      {cls && <Row label="Labels to show"><NumberInput ariaLabel="Labels to show" value={topK} min={1} max={20} integer onChange={setTopK} width={70} /></Row>}
      {cls && !multi && <Row label="Confidence to answer" hint="Below this, the model asks"><NumberInput ariaLabel="Confidence to answer when trying" value={threshold} min={0} max={1} onChange={setThreshold} width={70} /></Row>}
      <button className="btn sm" disabled={many ? !Object.values(cells).some((v) => v.trim()) : !text.trim()} onClick={() => void go()}>Predict</button>
      {err && <p className="errline">{err}</p>}
      {out && (
        <ul className="preds" aria-label="Predictions">
          {out.rows.map((p, i) => (
            <li key={i}>
              <span title={out.asked[i]}>{out.asked[i]}</span>
              <b>{p.labels ? p.labels.join(", ") || "No label" : p.label ?? fmt(p.value, 3)}</b>{p.confidence != null && <small>{pct(p.confidence, 0)}</small>}
              {p.clarify && <span className="tag tag-warn">Would ask</span>}
              {p.top && p.top.length > 1 && <small className="tops">{p.top.map((t) => `${t.label} ${pct(t.p, 0)}`).join(", ")}</small>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
