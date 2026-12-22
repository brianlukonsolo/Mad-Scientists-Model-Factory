import { useEffect, useState } from "react";
import { api, compact, duration, fmt, type Activation, type Backbone, type Config, type Layer, type Plugin, type Template } from "../api";
import { PRESETS, TEMPLATE_NAME, funnel, isDense, layerShape, useStore, usesFeatures } from "../store";
import { LayerStack, familyRows, localRows } from "../ui/LayerStack";
import { DeleteButton, NumberInput, Row, Seg, Stepper, Switch } from "../ui/controls";

const FAMILIES: { value: Template; inputs: string; note: string }[] = [
  { value: "linear", inputs: "Text, numbers", note: "Fastest. The baseline to beat." },
  { value: "mlp", inputs: "Text, numbers", note: "Dense layers over TF-IDF or embeddings." },
  { value: "textcnn", inputs: "Text", note: "Learns word order from your data." },
  { value: "transformer", inputs: "Text", note: "Fine-tunes a pretrained encoder. Most accurate." },
  { value: "image", inputs: "Images", note: "Fine-tunes a pretrained vision backbone." },
  { value: "plugin", inputs: "Text, numbers", note: "Your own PyTorch network, written here or by an agent." },
];

// Encoders MSMF knows the size of. Any Hugging Face encoder id also works.
export const ENCODERS: [string, string][] = [
  ["sentence-transformers/all-MiniLM-L6-v2", "23M, fast"], ["sentence-transformers/all-MiniLM-L12-v2", "33M"],
  ["BAAI/bge-small-en-v1.5", "33M, strong"], ["intfloat/e5-small-v2", "33M"], ["thenlper/gte-small", "33M"],
  ["jhu-clsp/ettin-encoder-17m", "17M, tiny"], ["jhu-clsp/ettin-encoder-32m", "32M"], ["jhu-clsp/ettin-encoder-68m", "68M"],
  ["jhu-clsp/ettin-encoder-150m", "150M"], ["answerdotai/ModernBERT-base", "149M, long inputs"], ["microsoft/deberta-v3-small", "141M"],
  ["distilbert-base-uncased", "66M"], ["roberta-base", "125M"], ["sentence-transformers/all-mpnet-base-v2", "110M"],
];
const BACKBONES: { value: Backbone; label: string }[] = [
  { value: "mobilenet_v3_small", label: "MobileNet v3 small, 1M" }, { value: "efficientnet_b0", label: "EfficientNet B0, 4M" },
  { value: "resnet18", label: "ResNet-18, 11M" }, { value: "resnet50", label: "ResNet-50, 24M" }, { value: "convnext_tiny", label: "ConvNeXt tiny, 28M" },
];

function FamilyPicker() {
  const t = useStore((s) => s.config!.model.template);
  const setTemplate = useStore((s) => s.setTemplate);
  const plugins = useStore((s) => !!s.system?.plugins.enabled);
  const inputs = useStore((s) => s.config!.fields.inputs);
  const manifest = useStore((s) => s.manifest);
  const kinds = new Set(inputs.map((c) => manifest?.columns.find((x) => x.name === c)?.kind));
  const hasImage = kinds.has("image");
  return (
    <div className="field">
      <div className="field-label">Model family</div>
      <div className="fams" role="radiogroup" aria-label="Model family">
        {FAMILIES.filter((f) => f.value !== "plugin" || plugins || t === "plugin").map((f) => {
          const mismatch = (f.value === "image") !== hasImage && kinds.size > 0;
          return (
            <button key={f.value} type="button" role="radio" aria-checked={t === f.value} className={`fam ${t === f.value ? "on" : ""} ${mismatch ? "dim" : ""}`}
              onClick={() => setTemplate(f.value)} title={mismatch ? `Your input columns are ${hasImage ? "images" : "not images"}` : undefined}>
              <b>{TEMPLATE_NAME[f.value]}</b>
              <small>{f.inputs}. {f.note}</small>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function EstimateBox({ trainable }: { trainable?: number }) {
  const cfg = useStore((s) => s.config)!;
  const est = useStore((s) => s.estimate);
  const sys = useStore((s) => s.system);
  const dry = useStore((s) => s.dryrun);
  const busy = useStore((s) => s.dryrunBusy);
  const checkShapes = useStore((s) => s.checkShapes);
  const gpuTotal = sys?.gpu?.mem_total_gb;
  const dense = usesFeatures(cfg.model.template);
  return (
    <div className="sum">
      <div className="kv"><span>Trainable parameters</span><b>{fmt(trainable ?? est?.trainable ?? (dry?.ok ? dry.trainable : null))}</b></div>
      {dense && <div className="kv"><span>Input width</span><b>{est?.ready ? (est.in_exact ? fmt(est.in_dim) : `up to ${fmt(est.in_dim)}`) : "–"}</b></div>}
      <div className="kv"><span>GPU memory, estimate</span><b>{est?.memory ? `${est.memory.total_gb.toFixed(2)} GB${gpuTotal ? ` of ${gpuTotal.toFixed(0)}` : ""}` : "–"}</b></div>
      {dry?.ok && (
        <>
          <div className="kv"><span>Measured, per batch</span><b>{dry.ms_per_batch!.toFixed(2)} ms on {dry.device === "cuda" ? "GPU" : "CPU"}</b></div>
          {dry.epoch_seconds != null && <div className="kv"><span>One epoch, about</span><b>{duration(dry.epoch_seconds)}</b></div>}
          {dry.peak_mb != null && <div className="kv"><span>Peak memory, measured</span><b>{compact(Math.round(dry.peak_mb))} MB</b></div>}
        </>
      )}
      {est?.warnings.map((w) => <p key={w} className="warnline">{w}</p>)}
      <button className="btn" disabled={busy} onClick={() => void checkShapes()}>{busy ? "Checking shapes…" : dry?.ok ? "Check shapes again" : "Check shapes"}</button>
      {!dense && !dry && <p className="field-hint">The first check downloads the pretrained weights, so it can take a minute.</p>}
      {dry?.ok && <p className="okline">Shapes fit: a batch of {fmt(cfg.train.batch_size)} went through every layer.</p>}
    </div>
  );
}

function FamilyStack() {
  const est = useStore((s) => s.estimate);
  const rows = est?.ready && !est.layers.some((r) => r.name.startsWith("Layer ")) ? familyRows(est.layers) : null;
  if (!rows) return null;
  return (
    <div className="stack-card" role="group" aria-label="Layers of this model">
      <div className="stack-cols"><span>Layer</span><span>Width, to scale</span><span>Units, params</span></div>
      <LayerStack rows={rows} width={318} variant="full" />
    </div>
  );
}

function TransformerPanel() {
  const m = useStore((s) => s.config!.model);
  const setConfig = useStore((s) => s.setConfig);
  const layers = useStore((s) => s.estimate?.layers.filter((r) => r.name.startsWith("Encoder layer")).length ?? 12);
  return (
    <>
      <p className="ins-p">Starts from an encoder that already understands language and fine-tunes every layer on your labels. Use a small learning rate, around 2e-5 to 5e-5.</p>
      <div className="field">
        <div className="field-label">Pretrained encoder</div>
        <input className="text" list="msmf-encoders" value={m.base_model} aria-label="Pretrained encoder"
          onChange={(e) => setConfig((c) => { c.model.base_model = e.target.value.trim(); })} />
        <datalist id="msmf-encoders">{ENCODERS.map(([id, note]) => <option key={id} value={id}>{note}</option>)}</datalist>
        <div className="field-hint">Any encoder id from the Hugging Face Hub. Weights download once and are cached.</div>
      </div>
      <Row label="Longest input" hint="Tokens; longer text is cut">
        <NumberInput ariaLabel="Longest input in tokens" value={m.max_length} min={8} max={2048} integer onChange={(v) => setConfig((c) => { c.model.max_length = v; })} width={90} />
      </Row>
      <div className="field">
        <div className="field-label">Frozen bottom layers</div>
        <Stepper label="Frozen layers" value={m.freeze_layers} min={0} max={Math.max(0, layers)} onChange={(n) => setConfig((c) => { c.model.freeze_layers = n; })} />
        <div className="field-hint">Freezing saves memory and helps with very little data. 0 trains everything.</div>
      </div>
    </>
  );
}

function TextCnnPanel() {
  const m = useStore((s) => s.config!.model);
  const setConfig = useStore((s) => s.setConfig);
  const [k, setK] = useState(m.kernel_sizes.join(", "));
  const commitK = () => {
    const ks = [...new Set(k.split(/[\s,]+/).map(Number).filter((x) => Number.isInteger(x) && x >= 1 && x <= 15))].sort((a, b) => a - b);
    if (ks.length) setConfig((c) => { c.model.kernel_sizes = ks; });
    setK((ks.length ? ks : m.kernel_sizes).join(", "));
  };
  return (
    <>
      <p className="ins-p">Learns its own word embeddings, then slides filters over 3, 4 and 5 word windows to spot phrases. Needs no download.</p>
      <Row label="Embedding size"><NumberInput ariaLabel="Embedding size" value={m.embed_dim} min={8} max={1024} integer onChange={(v) => setConfig((c) => { c.model.embed_dim = v; })} width={90} /></Row>
      <Row label="Filters per width"><NumberInput ariaLabel="Filters per width" value={m.filters} min={8} max={2048} integer onChange={(v) => setConfig((c) => { c.model.filters = v; })} width={90} /></Row>
      <Row label="Filter widths" hint="Words each filter sees">
        <input className="num" style={{ width: 90 }} aria-label="Filter widths" value={k} onChange={(e) => setK(e.target.value)} onBlur={commitK} onKeyDown={(e) => { if (e.key === "Enter") commitK(); }} />
      </Row>
      <Row label="Vocabulary size"><NumberInput ariaLabel="Vocabulary size" value={m.vocab_size} min={100} max={500000} integer onChange={(v) => setConfig((c) => { c.model.vocab_size = v; })} width={90} /></Row>
      <Row label="Longest input" hint="Words; longer text is cut"><NumberInput ariaLabel="Longest input in words" value={m.max_length} min={8} max={2048} integer onChange={(v) => setConfig((c) => { c.model.max_length = v; })} width={90} /></Row>
      <Row label="Dropout"><NumberInput ariaLabel="Dropout" value={m.head_dropout} min={0} max={0.6} onChange={(v) => setConfig((c) => { c.model.head_dropout = v; })} width={90} /></Row>
    </>
  );
}

function ImagePanel() {
  const m = useStore((s) => s.config!.model);
  const setConfig = useStore((s) => s.setConfig);
  return (
    <>
      <p className="ins-p">Fine-tunes a vision network trained on ImageNet. Link a folder with one sub-folder per label, or a table with a column of image paths.</p>
      <div className="field">
        <div className="field-label">Backbone</div>
        <select className="text" aria-label="Backbone" value={m.backbone} onChange={(e) => setConfig((c) => { c.model.backbone = e.target.value as Backbone; })}>
          {BACKBONES.map((b) => <option key={b.value} value={b.value}>{b.label}</option>)}
        </select>
      </div>
      <Row label="Image size" hint="Pixels per side"><NumberInput ariaLabel="Image size" value={m.image_size} min={32} max={1024} integer onChange={(v) => setConfig((c) => { c.model.image_size = v; })} width={90} /></Row>
      <Switch label="Start from pretrained weights" hint="Off trains from random weights, which needs far more images" checked={m.pretrained} onChange={(v) => setConfig((c) => { c.model.pretrained = v; })} />
      <Switch label="Freeze the backbone" hint="Trains only the output layer: fast, good for under 1,000 images" checked={m.freeze_backbone} onChange={(v) => setConfig((c) => { c.model.freeze_backbone = v; })} />
      <Row label="Dropout"><NumberInput ariaLabel="Dropout" value={m.head_dropout} min={0} max={0.9} onChange={(v) => setConfig((c) => { c.model.head_dropout = v; })} width={90} /></Row>
    </>
  );
}

const STARTER = `PLUGIN = {
    "name": "my-network",
    "summary": "One hidden layer.",
    "options": {"width": 256},
}


def build(in_dim, out_dim, options):
    from torch import nn

    return nn.Sequential(nn.Linear(in_dim, options["width"]), nn.GELU(), nn.Linear(options["width"], out_dim))
`;

/** Write a network or change one. Agents do the same with msmf_save_plugin. */
function PluginEditor({ name, start, onDone }: { name: string; start: string; onDone: (saved?: Plugin) => void }) {
  const notify = useStore((s) => s.notify);
  const [as, setAs] = useState(name);
  const [code, setCode] = useState(start);
  const [busy, setBusy] = useState(false);
  const save = async () => {
    setBusy(true);
    try { const p = await api.savePlugin(as, code); notify(`Saved ${p.name}. Check shapes runs it once.`); onDone(p); } catch (e) { notify((e as Error).message, "error"); }
    setBusy(false);
  };
  return (
    <div className="field">
      <div className="field-label">File name</div>
      <input className="text" aria-label="File name" value={as} onChange={(e) => setAs(e.target.value)} />
      <textarea className="text code" aria-label="Python code" spellCheck={false} rows={18} value={code} onChange={(e) => setCode(e.target.value)} />
      <div className="tagrow"><button className="btn sm primary" disabled={busy || !as.trim()} onClick={() => void save()}>{busy ? "Saving…" : "Save network"}</button><button className="btn sm" onClick={() => onDone()}>Cancel</button></div>
    </div>
  );
}

function PluginPanel() {
  const stamp = useStore((s) => JSON.stringify(s.system?.plugins)); // an agent may add one while this is open
  const notify = useStore((s) => s.notify);
  const [edit, setEdit] = useState<{ name: string; code: string } | null>(null);
  const m = useStore((s) => s.config!.model);
  const setConfig = useStore((s) => s.setConfig);
  const [list, setList] = useState<{ enabled: boolean; installed: Plugin[] } | null>(null);
  useEffect(() => { api.modelTypes().then((r) => setList(r.plugins), () => undefined); }, [stamp]);
  const refresh = () => void api.modelTypes().then((r) => setList(r.plugins), () => undefined);
  const usable = list?.installed.filter((p) => !p.error) ?? [];
  const only = !m.plugin && usable.length === 1 ? usable[0].name : "";
  useEffect(() => { if (only) setConfig((c) => { c.model.plugin = only; }); }, [only, setConfig]);
  if (!list) return null;
  const cur = list.installed.find((p) => p.name === m.plugin);
  const options = { ...cur?.options, ...m.plugin_options };
  const set = (k: string, v: unknown) => setConfig((c) => { c.model.plugin_options = { ...c.model.plugin_options, [k]: v }; });
  return (
    <>
      <p className="ins-p">Runs a network you wrote in Python over the same features as the dense models. You and agents can both write one.</p>
      {!list.enabled && <p className="warnline">Plugins are off. Remove MSMF_PLUGINS=off from .env and restart to use them.</p>}
      <div className="field">
        <div className="field-label">Plugin</div>
        <select className="text" aria-label="Plugin" value={m.plugin} onChange={(e) => setConfig((c) => { c.model.plugin = e.target.value; c.model.plugin_options = {}; })}>
          <option value="">Choose one</option>{list.installed.map((p) => <option key={p.file} value={p.name} disabled={!!p.error}>{p.name}</option>)}
        </select>
        {cur && <div className="field-hint">{cur.summary}</div>}
        {list.installed.filter((p) => p.error).map((p) => <p key={p.file} className="errline">{p.file}: {p.error}</p>)}
        {list.enabled && !edit && (
          <div className="tagrow">
            <button className="btn sm" onClick={() => setEdit({ name: "my_network", code: STARTER })}>Write a new one</button>
            {cur && <button className="btn sm" onClick={() => void api.plugin(cur.name).then((p) => setEdit({ name: p.file.replace(/\.py$/, ""), code: p.code }), (e: Error) => notify(e.message, "error"))}>See or edit code</button>}
            {cur?.editable && <DeleteButton onConfirm={() => void api.deletePlugin(cur.name).then(() => { notify(`Deleted ${cur.name}. Runs trained with it keep their copy.`); setConfig((c) => { c.model.plugin = ""; }); refresh(); }, (e: Error) => notify(e.message, "error"))} />}
          </div>
        )}
      </div>
      {edit && <PluginEditor key={edit.name} name={edit.name} start={edit.code} onDone={(p) => { setEdit(null); if (p) { setConfig((c) => { if (c.model.plugin !== p.name) c.model.plugin_options = {}; c.model.plugin = p.name; }); refresh(); } }} />}
      {cur && Object.entries(options).map(([k, v]) => (typeof v === "boolean"
        ? <Switch key={k} label={k} checked={v} onChange={(x) => set(k, x)} />
        : <Row key={k} label={k}>{typeof v === "number" ? <NumberInput ariaLabel={k} value={v} onChange={(x) => set(k, x)} width={90} />
          : <input className="text" aria-label={k} value={String(v)} onChange={(e) => set(k, e.target.value)} />}</Row>))}
    </>
  );
}

export function LayersInspector() {
  const t = useStore((s) => s.config!.model.template);
  return (
    <>
      <FamilyPicker />
      {isDense(t) ? <DenseEditor /> : (
        <>
          {t === "transformer" && <TransformerPanel />}
          {t === "textcnn" && <TextCnnPanel />}
          {t === "image" && <ImagePanel />}
          {t === "plugin" && <PluginPanel />}
          {t !== "plugin" && <FamilyStack />}
          <EstimateBox />
        </>
      )}
    </>
  );
}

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

function DenseEditor() {
  const cfg = useStore((s) => s.config)!;
  const est = useStore((s) => s.estimate);
  const setConfig = useStore((s) => s.setConfig);
  const [active, setActive] = useState<number | null>(null);

  const hidden = cfg.model.template === "linear" ? [] : cfg.model.hidden;
  const units = hidden.map((l) => l.units).join(",");
  const preset = Object.entries(PRESETS).find(([, u]) => u.join(",") === units)?.[0] ?? "";
  const shape = layerShape(hidden);
  const rows = est?.layers?.length === hidden.length + 2 && est.layers.every((r, i) => i === 0 || i > hidden.length || r.units === hidden[i - 1].units)
    ? est.layers : localRows(hidden, est?.in_dim ?? cfg.features.max_features, est?.out_dim ?? 2);
  const trainable = rows.reduce((a, r) => a + r.params, 0);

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

      <EstimateBox trainable={trainable} />
    </>
  );
}
