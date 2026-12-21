import { Handle, Position, type NodeProps, type Node } from "@xyflow/react";
import { memo, type ReactNode } from "react";
import { compact, duration, fmt, pct, type ClassReport } from "../api";
import { deriveRun, layerShape, useStore, type NodeId } from "../store";
import { LayerStack, localRows } from "../ui/LayerStack";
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

function Shell({ id, side, children, status }: { id: NodeId; side?: ReactNode; children: ReactNode; status?: ReactNode }) {
  const selected = useStore((s) => s.selected === id);
  const c = CATEGORY[id];
  const p = PORTS[id];
  return (
    <div className={`block ${selected ? "sel" : ""}`} style={{ width: c.width, ["--cat" as string]: c.color }}>
      {p.in && <Handle type="target" position={p.in === "l" ? Position.Left : Position.Top} id={p.in} isConnectable={false} />}
      {p.out && <Handle type="source" position={p.out === "r" ? Position.Right : Position.Bottom} id={p.out} isConnectable={false} />}
      <div className="block-hd">
        <i />
        <b>{c.title}</b>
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
    <Shell id="data" side={`v${m.version}`} status={<Tag kind="ok">Ready</Tag>}>
      <div className="block-title">{m.name}</div>
      <KV k={m.source.kind === "link" ? "Linked folder" : "Uploaded"} v={`${m.files.length} files`} />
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
      <KV k="Predict" v={f.target ? `${f.target}${est?.ready && est.task === "classification" ? ` (${est.out_dim} classes)` : ""}` : "–"} />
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
  return (
    <Shell id="features" side={text ? "TF-IDF" : "Tabular"}>
      {text > 0 && <KV k="Text" v={`1–${cfg.features.ngram_max} grams`} />}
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
  const cls = !est?.ready || est.task === "classification";
  return (
    <Shell id="output" side={cls ? "Softmax" : "Linear"}>
      <KV k="Task" v={est?.ready ? (cls ? "Classification" : "Regression") : "–"} />
      <KV k="Units" v={est?.ready ? est.out_dim : "–"} />
      <KV k="Loss" v={cls ? "Cross-entropy" : "Squared error"} />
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
    </Shell>
  );
}

function EvaluatorBody() {
  const run = useStore((s) => s.activeRun);
  const ev = useStore((s) => s.evaluation);
  const setDrawer = useStore((s) => s.setDrawer);
  const threshold = useStore((s) => s.config?.evaluate.threshold);
  const set = ev?.sets.test ?? (ev ? Object.values(ev.sets)[0] : undefined);
  if (!run || !set) {
    return (
      <Shell id="evaluator" side="Test set">
        <p className="muted">Results appear here after a run: accuracy, macro F1, per-class scores, confusion and slices.</p>
      </Shell>
    );
  }
  if (set.task === "regression") {
    return (
      <Shell id="evaluator" side={`Run ${run.id}, ${set.set}`}>
        <div className="metric-pair"><div><b>{fmt(set.mae, 3)}</b><span>MAE</span></div><div><b>{fmt(set.r2, 3)}</b><span>R²</span></div></div>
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
      <button className="linkbtn" onPointerDown={(e) => e.stopPropagation()} onClick={() => setDrawer(true, "evaluation")}>Open report</button>
    </Shell>
  );
}

function ExportBody() {
  const run = useStore((s) => s.activeRun);
  const done = run && (run.status === "done" || run.status === "stopped") && run.summary;
  return (
    <Shell id="export" side={<Tag kind="later">Later</Tag>}>
      {done ? <KV k="Checkpoint" v="best.safetensors" /> : <p className="muted">Train a run to save a checkpoint.</p>}
      <KV k="ONNX and INT8" v="Coming in M4" />
      {done && <KV k="Latency, CPU p50" v={`${fmt(run.summary!.latency.cpu?.p50, 2)} ms`} />}
      {run?.seconds != null && done && <KV k="Trained in" v={duration(run.seconds)} />}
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
