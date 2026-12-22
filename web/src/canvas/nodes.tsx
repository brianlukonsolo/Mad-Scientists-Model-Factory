import { Handle, Position, type NodeProps, type Node } from "@xyflow/react";
import { memo, type ReactNode } from "react";
import { compact, duration, fmt, pct, type ClassReport } from "../api";
import { deriveRun, isDense, layerShape, TEMPLATE_NAME, useStore, type NodeId } from "../store";
import { familyRows, LayerStack, localRows } from "../ui/LayerStack";
import { KV, Stepper, Tag } from "../ui/controls";
import { setHiddenCount } from "../inspector/LayersInspector";

export const CATEGORY: Record<NodeId, { color: string; title: string; width: number }> = {
  data: { color: "var(--src)", title: "Data source", width: 272 },
  fields: { color: "var(--src)", title: "Field map", width: 272 },
  split: { color: "var(--prep)", title: "Split", width: 272 },
  features: { color: "var(--prep)", title: "Features", width: 226 },
  layers: { color: "var(--layer)", title: "Hidden layers", width: 366 },
  output: { color: "var(--layer)", title: "Output", width: 226 },
  trainer: { color: "var(--train)", title: "Trainer", width: 272 },
  evaluator: { color: "var(--eval)", title: "Evaluator", width: 322 },
  export: { color: "var(--export)", title: "Export", width: 240 },
};

export type BlockNode = Node<{ id: NodeId }, "block">;

// Which sides of each block carry a wire: in from the left or top, out to the right or bottom.
const PORTS: Record<NodeId, { in?: "l" | "t"; out?: "r" | "b" }> = {
  data: { out: "r" }, fields: { in: "l", out: "r" }, split: { in: "l", out: "b" },
  features: { in: "t", out: "r" }, layers: { in: "l", out: "r" }, output: { in: "l", out: "b" },
  trainer: { in: "t", out: "r" }, evaluator: { in: "l", out: "r" }, export: { in: "l" },
};

function Shell({ id, side, children, status, title }: { id: NodeId; side?: ReactNode; children: ReactNode; status?: ReactNode; title?: string }) {
  const selected = useStore((s) => s.selected === id);
  const c = CATEGORY[id];
  const p = PORTS[id];
  return (
    <div className={`block ${selected ? "sel" : ""}`} style={{ width: c.width, ["--cat" as string]: c.color }}>
      {p.in && <Handle type="target" position={p.in === "l" ? Position.Left : Position.Top} id={p.in} isConnectable={false} />}
      {p.out && <Handle type="source" position={p.out === "r" ? Position.Right : Position.Bottom} id={p.out} isConnectable={false} />}
      <div className="block-hd">
        <i />
        <b>{title ?? c.title}</b>
        {side && <span className="block-side">{side}</span>}
      </div>
      <div className="block-bd">
        {children}
        {status && <div className="block-status">{status}</div>}
      </div>
    </div>
  );
}

function DataBody() {
  const m = useStore((s) => s.manifest);
  if (!m) return <Shell id="data" status={<Tag kind="warn">Choose data</Tag>}><p className="muted">Link a folder or upload files.</p></Shell>;
  const extra = Object.keys(m.extra_sets).length;
  return (
    <Shell id="data" side={`v${m.version}`} status={<span className="tagrow"><Tag kind="ok">Ready</Tag>{m.synthetic && <Tag kind="later">Synthetic</Tag>}</span>}>
      <div className="block-title">{m.name}</div>
      <KV k={{ link: "Linked folder", upload: "Uploaded", synthetic: "Generated", download: "Downloaded", draft: "Written by hand or agent", corrected: "Corrected from" }[m.source.kind] ?? "Source"}
        v={m.source.kind === "corrected" ? m.source.ref : `${m.files.length} files`} />
      <KV k="Rows" v={fmt(m.rows)} />
      {extra > 0 && <KV k="Extra evaluation sets" v={extra} />}
    </Shell>
  );
}

function FieldsBody() {
  const f = useStore((s) => s.config?.fields);
  const est = useStore((s) => s.estimate);
  if (!f) return null;
  const ok = f.inputs.length > 0 && !!f.target;
  return (
    <Shell id="fields" status={ok ? <Tag kind="ok">Mapped</Tag> : <Tag kind="warn">Choose columns</Tag>}>
      <KV k="Input" v={f.inputs.length ? (f.inputs.length > 1 ? `${f.inputs[0]} +${f.inputs.length - 1}` : f.inputs[0]) : "–"} />
      <KV k="Predict" v={f.target ? `${f.target}${est?.ready && est.task !== "regression" ? ` (${est.out_dim} ${est.task === "multilabel" ? "labels" : "classes"})` : ""}` : "–"} />
      <KV k="Slice by" v={f.slice ?? "None"} />
    </Shell>
  );
}

function SplitBody() {
  const est = useStore((s) => s.estimate);
  const mode = useStore((s) => s.config?.split.mode);
  const sp = est?.split;
  return (
    <Shell id="split" side={mode === "files" ? "From files" : "Random"}>
      {sp ? (
        <>
          <div className="splitbar" aria-hidden>
            <span style={{ flex: sp.train, background: "var(--prep)" }} />
            <span style={{ flex: Math.max(sp.dev, sp.train * 0.02), background: "#8DB6FA" }} />
            <span style={{ flex: Math.max(sp.test, sp.train * 0.02), background: "#C5DAFD" }} />
          </div>
          <KV k="Train" v={fmt(sp.train)} />
          <KV k="Dev / test" v={`${fmt(sp.dev)} / ${fmt(sp.test)}`} />
          {Object.keys(sp.extra).length > 0 && <KV k="Extra sets" v={Object.keys(sp.extra).length} />}
        </>
      ) : <p className="muted">Waiting for data.</p>}
    </Shell>
  );
}

function FeaturesBody() {
  const cfg = useStore((s) => s.config);
  const est = useStore((s) => s.estimate);
  const m = useStore((s) => s.manifest);
  if (!cfg) return null;
  const kinds = new Map(m?.columns.map((c) => [c.name, c.kind]));
  const text = cfg.fields.inputs.filter((c) => kinds.get(c) === "text" || kinds.get(c) === "complex").length;
  const other = cfg.fields.inputs.length - text;
  const t = cfg.model.template;
  if (t === "transformer") {
    return (
      <Shell id="features" title="Tokenizer" side="Subwords">
        <KV k="From" v={cfg.model.base_model.split("/").at(-1)} />
        <KV k="Longest input" v={`${cfg.model.max_length} tokens`} />
      </Shell>
    );
  }
  if (t === "textcnn") {
    return (
      <Shell id="features" title="Word ids" side="Own vocabulary">
        <KV k="Vocabulary" v={`up to ${compact(cfg.model.vocab_size)}`} />
        <KV k="Longest input" v={`${cfg.model.max_length} words`} />
      </Shell>
    );
  }
  if (t === "image") {
    return (
      <Shell id="features" title="Image prep" side="Pixels">
        <KV k="Resize to" v={`${cfg.model.image_size} px`} />
        <KV k="Training" v="Flips and crops" />
      </Shell>
    );
  }
  const emb = cfg.features.kind === "embeddings";
  const analyzer = { word: `1–${cfg.features.ngram_max} word grams`, char_wb: `2–${cfg.features.char_ngram_max} char grams`, both: "Words and characters" }[cfg.features.analyzer];
  return (
    <Shell id="features" title={emb ? "Sentence embeddings" : undefined} side={text ? (emb ? "Frozen encoder" : "TF-IDF") : "Tabular"}>
      {text > 0 && (emb ? <KV k="Encoder" v={cfg.features.encoder.split("/").at(-1)} /> : <KV k="Text" v={analyzer} />)}
      {other > 0 && <KV k="Other columns" v={other} />}
      <KV k="Width" v={est?.ready ? (est.in_exact ? fmt(est.in_dim) : `up to ${fmt(est.in_dim)}`) : "–"} />
    </Shell>
  );
}

function LayersBody() {
  const cfg = useStore((s) => s.config);
  const est = useStore((s) => s.estimate);
  const setConfig = useStore((s) => s.setConfig);
  const select = useStore((s) => s.select);
  if (!cfg) return null;
  if (!isDense(cfg.model.template)) {
    const t = cfg.model.template;
    const rows = est?.ready && est.layers.length > 2 && !est.layers.some((r) => r.name.startsWith("Layer ")) ? familyRows(est.layers) : null;
    const side = t === "transformer" ? cfg.model.base_model.split("/").at(-1) : t === "image" ? cfg.model.backbone : t === "plugin" ? cfg.model.plugin || "Choose one" : `${cfg.model.kernel_sizes.length} filter widths`;
    return (
      <Shell id="layers" title={TEMPLATE_NAME[t]} side={side}>
        {rows ? <LayerStack rows={rows} width={CATEGORY.layers.width - 26} variant="node" /> : <p className="muted">{t === "plugin" ? "Your own network" : "Working out the layers…"}</p>}
        <div className="block-foot">
          <span>{t === "textcnn" || t === "plugin" ? "Trained from scratch" : cfg.model.pretrained === false && t === "image" ? "Random start" : "Pretrained start"}</span>
          <b>{est?.ready && est.trainable != null ? `${compact(est.trainable)} trainable` : "–"}</b>
        </div>
      </Shell>
    );
  }
  const hidden = cfg.model.template === "linear" ? [] : cfg.model.hidden;
  const rows = est?.layers?.length === hidden.length + 2 && est.layers.every((r, i) => i === 0 || i > hidden.length || r.units === hidden[i - 1].units)
    ? est.layers : localRows(hidden, est?.in_dim ?? cfg.features.max_features, est?.out_dim ?? 2);
  const trainable = rows.reduce((a, r) => a + r.params, 0);
  return (
    <Shell id="layers"
      side={<Stepper size="sm" label="Hidden layers" value={hidden.length} min={0} max={12}
        onChange={(n) => { select("layers"); setConfig((c) => setHiddenCount(c, n)); }} />}>
      <LayerStack rows={rows} width={CATEGORY.layers.width - 26} variant="node" />
      <div className="block-foot">
        <span>{hidden.length === 0 ? "Linear model" : `${hidden.length} hidden, ${layerShape(hidden)}`}</span>
        <b>{compact(trainable)} parameters</b>
      </div>
    </Shell>
  );
}

function OutputBody() {
  const est = useStore((s) => s.estimate);
  const cfg = useStore((s) => s.config);
  if (!cfg) return null;
  const cls = !est?.ready || est.task !== "regression", multi = est?.ready && est.task === "multilabel";
  return (
    <Shell id="output" side={multi ? "Sigmoid" : cls ? "Softmax" : "Linear"}>
      <KV k="Task" v={est?.ready ? (multi ? "Several labels" : cls ? "Classification" : "Regression") : "–"} />
      <KV k="Units" v={est?.ready ? est.out_dim : "–"} />
      <KV k="Loss" v={multi ? "Binary cross-entropy" : cls ? "Cross-entropy" : "Squared error"} />
    </Shell>
  );
}

function TrainerBody() {
  const cfg = useStore((s) => s.config);
  const sys = useStore((s) => s.system);
  const run = useStore((s) => s.activeRun);
  const events = useStore((s) => s.events);
  if (!cfg) return null;
  const live = run && (run.status === "running" || run.status === "queued");
  if (live) {
    const d = deriveRun(events);
    const ep = d.epochs.at(-1)?.epoch ?? 0;
    const stepEp = d.steps.at(-1)?.epoch ?? 0;
    const total = d.plan?.epochs ?? cfg.train.epochs;
    return (
      <Shell id="trainer" side={`Run ${run.id}`} status={<Tag kind="run">{run.status === "queued" ? "Queued" : d.phase}</Tag>}>
        <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={ep}>
          <span style={{ width: `${Math.min(100, (stepEp / total) * 100)}%` }} />
        </div>
        <KV k="Epoch" v={`${Math.min(Math.ceil(stepEp) || 0, total)} of ${total}`} />
        <KV k="Loss" v={fmt(d.steps.at(-1)?.loss, 4)} />
        <KV k="Speed" v={d.steps.length ? `${fmt(d.steps.at(-1)!.rows_per_s)} rows/s` : "–"} />
      </Shell>
    );
  }
  return (
    <Shell id="trainer" side="AdamW">
      <KV k="Learning rate" v={cfg.train.lr} />
      <KV k="Batch, epochs" v={`${cfg.train.batch_size}, up to ${cfg.train.epochs}`} />
      <KV k="Device" v={cfg.train.device === "cpu" ? "CPU" : sys?.gpu ? sys.gpu.name : "CPU"} />
      {cfg.train.max_minutes > 0 && <KV k="Time limit" v={`${cfg.train.max_minutes} min`} />}
    </Shell>
  );
}

function Checks() {
  const run = useStore((s) => s.activeRun);
  const g = run?.summary?.gates;
  const gold = run?.summary?.golden;
  if (!g?.results.length && !gold) return null;
  return (
    <div className="tagrow">
      {g && g.results.length > 0 && <Tag kind={g.passed ? "ok" : "bad"}>{g.results.filter((r) => r.passed).length} of {g.results.length} gates</Tag>}
      {gold && <Tag kind={gold.passed === gold.n ? "ok" : "warn"}>{gold.passed} of {gold.n} golden</Tag>}
    </div>
  );
}

function EvaluatorBody() {
  const run = useStore((s) => s.activeRun);
  const ev = useStore((s) => s.evaluation);
  const setDrawer = useStore((s) => s.setDrawer);
  const cfg = useStore((s) => s.config);
  const threshold = cfg?.evaluate.threshold;
  const set = ev?.sets.test ?? (ev ? Object.values(ev.sets)[0] : undefined);
  if (!run || !set) {
    const n = (cfg?.evaluate.gates.length ?? 0), gold = cfg?.evaluate.golden.length ?? 0;
    return (
      <Shell id="evaluator" side="Test set">
        <p className="muted">Results appear here after a run: accuracy, macro F1, per-class scores, confusion and slices.</p>
        {(n > 0 || gold > 0) && <KV k="Pass marks" v={`${n} gates, ${gold} golden tests`} />}
      </Shell>
    );
  }
  if (set.task === "regression") {
    return (
      <Shell id="evaluator" side={`Run ${run.id}, ${set.set}`}>
        <div className="metric-pair"><div><b>{fmt(set.mae, 3)}</b><span>MAE</span></div><div><b>{fmt(set.r2, 3)}</b><span>R²</span></div></div>
        <Checks />
        <button className="linkbtn" onPointerDown={(e) => e.stopPropagation()} onClick={() => setDrawer(true, "evaluation")}>Open report</button>
      </Shell>
    );
  }
  if (set.task === "multilabel") {
    return (
      <Shell id="evaluator" side={`Run ${run.id}, ${set.set}`}>
        <div className="metric-pair"><div><b>{pct(set.accuracy)}</b><span>All labels right</span></div><div><b>{pct(set.micro_f1)}</b><span>Micro F1</span></div></div>
        <Checks />
        <button className="linkbtn" onPointerDown={(e) => e.stopPropagation()} onClick={() => setDrawer(true, "evaluation")}>Open report</button>
      </Shell>
    );
  }
  const r = set as ClassReport;
  return (
    <Shell id="evaluator" side={`Run ${run.id}, ${r.set}`}>
      <div className="metric-pair">
        <div><b>{pct(r.accuracy)}</b><span>Accuracy</span></div>
        <div><b>{pct(r.macro_f1)}</b><span>Macro F1</span></div>
      </div>
      <KV k={`Answered at ${threshold ?? r.abstention.threshold}`} v={`${fmt(r.abstention.routed)}, ${fmt(r.abstention.right)} right`} />
      <Checks />
      <button className="linkbtn" onPointerDown={(e) => e.stopPropagation()} onClick={() => setDrawer(true, "evaluation")}>Open report</button>
    </Shell>
  );
}

function ExportBody() {
  const run = useStore((s) => s.activeRun);
  const ex = useStore((s) => s.exports);
  const busy = useStore((s) => s.jobs.some((j) => j.kind === "export" && (j.status === "running" || j.status === "queued")));
  const done = run && (run.status === "done" || run.status === "stopped") && run.summary;
  if (!done) return <Shell id="export"><p className="muted">Train a run, then export it to ONNX, INT8 or a ready-to-ship package.</p></Shell>;
  const onnx = ex?.onnx, int8 = ex?.["onnx-int8"], pkg = ex?.package;
  return (
    <Shell id="export" side={`Run ${run.id}`} status={busy ? <Tag kind="run">Exporting</Tag> : pkg ? <Tag kind="ok">Package ready</Tag> : onnx ? <Tag kind="ok">Exported</Tag> : <Tag kind="muted">Not exported</Tag>}>
      {onnx ? <KV k="ONNX" v={`${fmt(onnx.mb, 1)} MB, ${onnx.parity?.label_agreement === 1 ? "matches" : pct(onnx.parity?.label_agreement)}`} />
        : <KV k="Checkpoint" v="best.safetensors" />}
      {int8 && <KV k="INT8" v={`${fmt(int8.mb, 1)} MB, ${pct(int8.parity?.label_agreement)} agree`} />}
      <KV k="Latency, CPU p50" v={`${fmt(onnx?.parity?.ms_single_p50 ?? run.summary!.latency.cpu?.p50, 2)} ms`} />
      {run.seconds != null && !onnx && <KV k="Trained in" v={duration(run.seconds)} />}
    </Shell>
  );
}

const BODIES: Record<NodeId, () => ReactNode> = {
  data: DataBody, fields: FieldsBody, split: SplitBody, features: FeaturesBody, layers: LayersBody,
  output: OutputBody, trainer: TrainerBody, evaluator: EvaluatorBody, export: ExportBody,
};

export const BlockNodeView = memo(function BlockNodeView({ data }: NodeProps<BlockNode>) {
  const Body = BODIES[data.id];
  return <Body />;
});
