import { useState } from "react";
import { compact, duration, fmt, type Activation, type Config, type Layer } from "../api";
import { PRESETS, funnel, layerShape, useStore } from "../store";
import { LayerStack, localRows } from "../ui/LayerStack";
import { NumberInput, Seg, Stepper, Switch } from "../ui/controls";

const ACTIVATIONS: Record<Activation, string> = { gelu: "GELU", relu: "ReLU", silu: "SiLU", tanh: "Tanh" };

function withUnits(old: Layer[], units: number[]): Layer[] {
  const tmpl = old.at(-1) ?? { units: 256, activation: "gelu" as Activation, dropout: 0.1 };
  return units.map((u, i) => ({ ...(old[i] ?? tmpl), units: u }));
}

/** Change the number of hidden layers while keeping the current shape. */
export function setHiddenCount(c: Config, n: number) {
  const cur = c.model.template === "linear" ? [] : c.model.hidden;
  if (n === 0) {
    c.model.template = "linear";
    return;
  }
  c.model.template = "mlp";
  if (cur.length === 0) {
    const base = c.model.hidden.length ? c.model.hidden : [];
    c.model.hidden = withUnits(base, funnel(base[0]?.units ?? 256, n));
    return;
  }
  const shape = layerShape(cur);
  const first = cur[0].units;
  if (shape === "constant" && cur.length > 1) c.model.hidden = withUnits(cur, Array(n).fill(first));
  else if (shape === "funnel") c.model.hidden = withUnits(cur, funnel(first, n));
  else if (n > cur.length) c.model.hidden = [...cur, ...Array.from({ length: n - cur.length }, (_, i) => ({ ...cur.at(-1)!, units: Math.max(16, Math.round(cur.at(-1)!.units / 2 ** (i + 1))) }))];
  else c.model.hidden = cur.slice(0, n);
}

export function LayersInspector() {
  const cfg = useStore((s) => s.config)!;
  const est = useStore((s) => s.estimate);
  const sys = useStore((s) => s.system);
  const setConfig = useStore((s) => s.setConfig);
  const dry = useStore((s) => s.dryrun);
  const busy = useStore((s) => s.dryrunBusy);
  const checkShapes = useStore((s) => s.checkShapes);
  const [active, setActive] = useState<number | null>(null);

  const hidden = cfg.model.template === "linear" ? [] : cfg.model.hidden;
  const units = hidden.map((l) => l.units).join(",");
  const preset = Object.entries(PRESETS).find(([, u]) => u.join(",") === units)?.[0] ?? "";
  const shape = layerShape(hidden);
  const rows = est?.layers?.length === hidden.length + 2 && est.layers.every((r, i) => i === 0 || i > hidden.length || r.units === hidden[i - 1].units)
    ? est.layers : localRows(hidden, est?.in_dim ?? cfg.features.max_features, est?.out_dim ?? 2);
  const trainable = rows.reduce((a, r) => a + r.params, 0);
  const gpuTotal = sys?.gpu?.mem_total_gb;

  const setLayer = (i: number, patch: Partial<Layer>) => setConfig((c) => { c.model.hidden[i] = { ...c.model.hidden[i], ...patch }; });

  return (
    <>
      <p className="ins-p">Each bar is drawn to scale: its width is the number of units in that layer. Click a bar to edit it.</p>

      <div className="field">
        <div className="field-label">Hidden layers</div>
        <Stepper label="Hidden layers" value={hidden.length} min={0} max={12} onChange={(n) => setConfig((c) => setHiddenCount(c, n))} />
      </div>
      <div className="ins-split">
        <div className="field grow">
          <div className="field-label">Preset</div>
          <Seg label="Preset" value={preset} onChange={(p) => setConfig((c) => { c.model.template = "mlp"; c.model.hidden = withUnits(c.model.hidden, PRESETS[p]); })}
            options={Object.keys(PRESETS).map((p) => ({ value: p, label: p }))} />
        </div>
      </div>

      {hidden.length > 1 && (
        <div className="field">
          <div className="field-label">Shape</div>
          <Seg label="Shape" value={shape} onChange={(s) => setConfig((c) => {
            const first = c.model.hidden[0].units;
            if (s === "funnel") c.model.hidden = withUnits(c.model.hidden, funnel(first, c.model.hidden.length));
            if (s === "constant") c.model.hidden = withUnits(c.model.hidden, c.model.hidden.map(() => first));
          })} options={[{ value: "funnel", label: "Funnel" }, { value: "constant", label: "Constant" }, { value: "custom", label: "Custom", disabled: shape !== "custom" }]} />
        </div>
      )}

      <div className="stack-card">
        <div className="stack-cols"><span>Layer</span><span>Width, to scale</span><span>Units, params</span></div>
        <LayerStack rows={rows} width={318} variant="full" active={active} onPick={setActive} />
      </div>

      {hidden.length > 0 && (
        <div className="ltable">
          <div className="lhead"><span>#</span><span>Units</span><span>Activation</span><span>Dropout</span></div>
          {hidden.map((l, i) => (
            <div key={i} className={`lrow ${active === i ? "on" : ""}`} onFocus={() => setActive(i)}>
              <span className="n">{i + 1}</span>
              <NumberInput ariaLabel={`Layer ${i + 1} units`} value={l.units} min={1} max={16384} integer onChange={(v) => setLayer(i, { units: v })} />
              <select aria-label={`Layer ${i + 1} activation`} value={l.activation} onChange={(e) => setLayer(i, { activation: e.target.value as Activation })}>
                {Object.entries(ACTIVATIONS).map(([a, name]) => <option key={a} value={a}>{name}</option>)}
              </select>
              <NumberInput ariaLabel={`Layer ${i + 1} dropout`} value={l.dropout} min={0} max={0.9} onChange={(v) => setLayer(i, { dropout: v })} />
            </div>
          ))}
        </div>
      )}

      {hidden.length > 0 && (
        <>
          <div className="field">
            <div className="field-label">Normalization</div>
            <Seg label="Normalization" value={cfg.model.norm} onChange={(v) => setConfig((c) => { c.model.norm = v; })}
              options={[{ value: "none", label: "None" }, { value: "layer", label: "Layer norm" }, { value: "batch", label: "Batch norm" }]} />
          </div>
          <Switch label="Skip connections" hint="Adds each layer's input to its output when the sizes match"
            checked={cfg.model.residual} onChange={(v) => setConfig((c) => { c.model.residual = v; })} />
        </>
      )}

      <div className="sum">
        <div className="kv"><span>Trainable parameters</span><b>{fmt(trainable)}</b></div>
        <div className="kv"><span>Input width</span><b>{est?.ready ? (est.in_exact ? fmt(est.in_dim) : `up to ${fmt(est.in_dim)}`) : "–"}</b></div>
        <div className="kv"><span>GPU memory, estimate</span><b>{est ? `${est.memory.total_gb.toFixed(2)} GB${gpuTotal ? ` of ${gpuTotal.toFixed(0)}` : ""}` : "–"}</b></div>
        {dry?.ok && (
          <>
            <div className="kv"><span>Measured, per batch</span><b>{dry.ms_per_batch!.toFixed(2)} ms on {dry.device === "cuda" ? "GPU" : "CPU"}</b></div>
            {dry.epoch_seconds != null && <div className="kv"><span>One epoch, about</span><b>{duration(dry.epoch_seconds)}</b></div>}
            {dry.peak_mb != null && <div className="kv"><span>Peak memory, measured</span><b>{compact(Math.round(dry.peak_mb))} MB</b></div>}
          </>
        )}
        {est?.warnings.map((w) => <p key={w} className="warnline">{w}</p>)}
        <button className="btn" disabled={busy} onClick={() => void checkShapes()}>{busy ? "Checking shapes…" : dry?.ok ? "Check shapes again" : "Check shapes"}</button>
        {dry?.ok && <p className="okline">Shapes fit: a batch of {fmt(cfg.train.batch_size)} went through every layer.</p>}
      </div>
    </>
  );
}
