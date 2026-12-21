import { useEffect, useState } from "react";
import { api, duration, fmt, pct, type Check, type Column, type Config, type TargetProfile } from "../api";
import { useStore } from "../store";
import { NumberInput, Row, Seg, Switch, Tag } from "../ui/controls";

type Role = "input" | "target" | "slice" | "group" | "ignore";
const KIND_LABEL: Record<Column["kind"], string> = { text: "Text", numeric: "Number", category: "Category", complex: "List or object", empty: "Empty" };

function roleOf(f: Config["fields"], col: string): Role {
  if (f.target === col) return "target";
  if (f.inputs.includes(col)) return "input";
  if (f.slice === col) return "slice";
  if (f.group === col) return "group";
  return "ignore";
}

function useTarget(): TargetProfile | null {
  const id = useStore((s) => s.config?.dataset_id);
  const target = useStore((s) => s.config?.fields.target);
  const [p, setP] = useState<TargetProfile | null>(null);
  useEffect(() => {
    setP(null);
    if (id && target) api.target(id, target).then(setP, () => setP(null));
  }, [id, target]);
  return p;
}

function ClassBars({ classes }: { classes: { label: string; count: number }[] }) {
  const max = Math.max(...classes.map((c) => c.count));
  const total = classes.reduce((a, c) => a + c.count, 0);
  return (
    <div className="hbars" role="table" aria-label="Rows per label">
      {classes.slice(0, 20).map((c) => (
        <div key={c.label} className="hbar" role="row" title={`${c.label}: ${fmt(c.count)} rows, ${pct(c.count / total)}`}>
          <span role="cell">{c.label}</span>
          <i role="cell"><em style={{ width: `${(c.count / max) * 100}%` }} /></i>
          <b role="cell">{fmt(c.count)}</b>
        </div>
      ))}
      {classes.length > 20 && <p className="muted">and {classes.length - 20} more labels</p>}
    </div>
  );
}

export function FieldsInspector() {
  const m = useStore((s) => s.manifest);
  const cfg = useStore((s) => s.config)!;
  const setConfig = useStore((s) => s.setConfig);
  const target = useTarget();
  if (!m) return <p className="ins-p">Choose data in the Data source block first.</p>;

  const setRole = (col: string, role: Role) => setConfig((c) => {
    const f = c.fields;
    f.inputs = f.inputs.filter((x) => x !== col);
    if (f.target === col) f.target = null;
    if (f.slice === col) f.slice = null;
    if (f.group === col) f.group = null;
    if (role === "input") f.inputs.push(col);
    if (role === "target") f.target = col;
    if (role === "slice") f.slice = col;
    if (role === "group") f.group = col;
  });

  return (
    <>
      <p className="ins-p">Tell MSMF what each column is for. Slices break the evaluation down by group, like domain.</p>
      <div className="cols">
        {m.columns.map((c) => {
          const role = roleOf(cfg.fields, c.name);
          return (
            <div key={c.name} className={`col role-${role}`}>
              <div>
                <b title={c.name}>{c.name}</b>
                <small>{KIND_LABEL[c.kind]}, {fmt(c.unique)} distinct{c.missing ? `, ${fmt(c.missing)} missing` : ""}</small>
              </div>
              <select aria-label={`Role of ${c.name}`} value={role} onChange={(e) => setRole(c.name, e.target.value as Role)}>
                <option value="input">Input</option>
                <option value="target">Predict</option>
                <option value="slice">Slice</option>
                <option value="group">Group</option>
                <option value="ignore">Ignore</option>
              </select>
            </div>
          );
        })}
      </div>
      <div className="field">
        <div className="field-label">Task</div>
        <Seg label="Task" value={cfg.fields.task} onChange={(v) => setConfig((c) => { c.fields.task = v; })}
          options={[{ value: "auto", label: `Auto${target ? ` (${target.task === "classification" ? "classify" : "regress"})` : ""}` }, { value: "classification", label: "Classify" }, { value: "regression", label: "Regress" }]} />
      </div>
      {target?.classes && (
        <div className="field">
          <div className="field-label">{cfg.fields.target}: {target.classes.length} labels in training data</div>
          <ClassBars classes={target.classes} />
        </div>
      )}
      {target?.stats && (
        <div className="sum">
          <div className="kv"><span>Range</span><b>{fmt(target.stats.min, 2)} to {fmt(target.stats.max, 2)}</b></div>
          <div className="kv"><span>Mean, spread</span><b>{fmt(target.stats.mean, 2)}, {fmt(target.stats.std, 2)}</b></div>
        </div>
      )}
    </>
  );
}

const CHECK_TAG: Record<Check["level"], { kind: "ok" | "warn" | "bad" | "muted"; label: string }> = {
  ok: { kind: "ok", label: "Pass" }, info: { kind: "muted", label: "Note" }, warn: { kind: "warn", label: "Check" }, block: { kind: "bad", label: "Blocked" },
};

export function SplitInspector() {
  const m = useStore((s) => s.manifest);
  const cfg = useStore((s) => s.config)!;
  const est = useStore((s) => s.estimate);
  const setConfig = useStore((s) => s.setConfig);
  const [checks, setChecks] = useState<Check[] | null>(null);
  const [busy, setBusy] = useState(false);
  if (!m) return <p className="ins-p">Choose data in the Data source block first.</p>;
  const hasTrain = "train" in m.splits;
  const sp = est?.split;
  const run = async () => {
    setBusy(true);
    try { setChecks(await api.checks(m.id, cfg.fields, cfg.split)); } catch (e) { setChecks([{ level: "block", text: (e as Error).message }]); }
    setBusy(false);
  };
  return (
    <>
      <Seg label="How to split" value={cfg.split.mode} onChange={(v) => setConfig((c) => { c.split.mode = v; })}
        options={[{ value: "files", label: "Use the files", disabled: !hasTrain }, { value: "random", label: "Random split" }]} />
      <p className="ins-p">{cfg.split.mode === "files"
        ? "Rows keep the split their file name gives them. Missing dev or test sets are carved from training rows."
        : `Rows are shuffled with a fixed seed${cfg.fields.target ? ", keeping label balance the same in every split" : ""}${cfg.fields.group ? `, and rows sharing a ${cfg.fields.group} stay together` : ""}.`}</p>
      {(cfg.split.mode === "random" || !("dev" in m.splits) || !("test" in m.splits)) && (
        <>
          <Row label="Dev share"><NumberInput ariaLabel="Dev share" value={cfg.split.dev} min={0.01} max={0.45} onChange={(v) => setConfig((c) => { c.split.dev = v; })} width={80} /></Row>
          <Row label="Test share"><NumberInput ariaLabel="Test share" value={cfg.split.test} min={0.01} max={0.45} onChange={(v) => setConfig((c) => { c.split.test = v; })} width={80} /></Row>
          <Row label="Seed"><NumberInput ariaLabel="Seed" value={cfg.split.seed} integer onChange={(v) => setConfig((c) => { c.split.seed = v; })} width={110} /></Row>
        </>
      )}
      {sp && (
        <table className="mini">
          <tbody>
            <tr><td>Train</td><td className="r">{fmt(sp.train)}</td></tr>
            <tr><td>Dev, picks the best epoch</td><td className="r">{fmt(sp.dev)}</td></tr>
            <tr><td>Test, scored once at the end</td><td className="r">{fmt(sp.test)}</td></tr>
            {Object.entries(sp.extra).map(([k, v]) => <tr key={k}><td>{k}</td><td className="r">{fmt(v)}</td></tr>)}
          </tbody>
        </table>
      )}
      <div className="field">
        <div className="field-label">Data checks</div>
        <p className="field-hint">Looks for test rows that repeat training rows, groups that leak across splits, and rare labels.</p>
        <button className="btn" disabled={busy} onClick={() => void run()}>{busy ? "Checking…" : checks ? "Run checks again" : "Run checks"}</button>
        {checks && (
          <ul className="checks">
            {checks.map((c, i) => (
              <li key={i}><Tag kind={CHECK_TAG[c.level].kind}>{CHECK_TAG[c.level].label}</Tag><span>{c.text}{c.examples && <small>e.g. “{c.examples[0]}”</small>}</span></li>
            ))}
          </ul>
        )}
      </div>
    </>
  );
}

export function FeaturesInspector() {
  const cfg = useStore((s) => s.config)!;
  const m = useStore((s) => s.manifest);
  const est = useStore((s) => s.estimate);
  const setConfig = useStore((s) => s.setConfig);
  const kinds = new Map(m?.columns.map((c) => [c.name, c.kind]));
  const treat = (k?: string) => (k === "text" || k === "complex" ? "TF-IDF words and phrases" : k === "numeric" ? "Scaled number" : k === "category" ? "One-hot category" : "Not used");
  return (
    <>
      <p className="ins-p">Turns each input column into numbers the network can read.</p>
      <table className="mini">
        <thead><tr><th>Column</th><th>Becomes</th></tr></thead>
        <tbody>{cfg.fields.inputs.map((c) => <tr key={c}><td>{c}</td><td>{treat(kinds.get(c))}</td></tr>)}</tbody>
      </table>
      <Row label="Vocabulary size" hint="Most frequent words and phrases kept">
        <NumberInput ariaLabel="Vocabulary size" value={cfg.features.max_features} min={100} max={200000} integer onChange={(v) => setConfig((c) => { c.features.max_features = v; })} width={100} />
      </Row>
      <div className="field">
        <div className="field-label">Phrases up to</div>
        <Seg label="Phrase length" value={String(cfg.features.ngram_max)} onChange={(v) => setConfig((c) => { c.features.ngram_max = Number(v); })}
          options={[{ value: "1", label: "1 word" }, { value: "2", label: "2 words" }, { value: "3", label: "3 words" }]} />
      </div>
      <Row label="Minimum rows per word" hint="Rarer words are dropped">
        <NumberInput ariaLabel="Minimum rows per word" value={cfg.features.min_df} min={1} max={50} integer onChange={(v) => setConfig((c) => { c.features.min_df = v; })} width={80} />
      </Row>
      <Row label="Categories per column" hint="Others share one slot">
        <NumberInput ariaLabel="Categories per column" value={cfg.features.max_categories} min={2} max={1000} integer onChange={(v) => setConfig((c) => { c.features.max_categories = v; })} width={80} />
      </Row>
      <div className="sum">
        <div className="kv"><span>Feature width</span><b>{est?.ready ? (est.in_exact ? fmt(est.in_dim) : `up to ${fmt(est.in_dim)}`) : "–"}</b></div>
        <p className="field-hint">The exact width is known after the first run. Sentence embeddings arrive in milestone M5.</p>
      </div>
    </>
  );
}

export function OutputInspector() {
  const cfg = useStore((s) => s.config)!;
  const est = useStore((s) => s.estimate);
  const setConfig = useStore((s) => s.setConfig);
  const target = useTarget();
  const cls = !est?.ready || est.task === "classification";
  return (
    <>
      <p className="ins-p">{cls ? "One unit per label. Softmax turns them into confidences that add up to 1." : "One unit that predicts the number directly."}</p>
      <div className="sum">
        <div className="kv"><span>Task</span><b>{cls ? "Classification" : "Regression"}</b></div>
        <div className="kv"><span>Output units</span><b>{est?.ready ? est.out_dim : "–"}</b></div>
        <div className="kv"><span>Loss</span><b>{cls ? "Cross-entropy" : "Mean squared error"}</b></div>
      </div>
      {cls && (
        <>
          <Switch label="Balance rare labels" hint="Weights the loss so small classes count as much as large ones"
            checked={cfg.train.class_weights === "balanced"} onChange={(v) => setConfig((c) => { c.train.class_weights = v ? "balanced" : "none"; })} />
          <Row label="Label smoothing" hint="Stops the model from being overconfident">
            <NumberInput ariaLabel="Label smoothing" value={cfg.train.label_smoothing} min={0} max={0.5} onChange={(v) => setConfig((c) => { c.train.label_smoothing = v; })} width={80} />
          </Row>
          {target?.classes && <div className="labels">{target.classes.map((c) => <span key={c.label}>{c.label}</span>)}</div>}
        </>
      )}
    </>
  );
}

export function TrainerInspector() {
  const cfg = useStore((s) => s.config)!;
  const sys = useStore((s) => s.system);
  const dry = useStore((s) => s.dryrun);
  const setConfig = useStore((s) => s.setConfig);
  const t = cfg.train;
  const set = <K extends keyof Config["train"]>(k: K) => (v: Config["train"][K]) => setConfig((c) => { c.train[k] = v; });
  return (
    <>
      <p className="ins-p">AdamW with a short warm-up and a cosine decay. The epoch with the best dev score is kept, and training stops once it stops improving.</p>
      <Row label="Learning rate"><NumberInput ariaLabel="Learning rate" value={t.lr} min={1e-7} max={1} onChange={set("lr")} width={100} /></Row>
      <Row label="Batch size"><NumberInput ariaLabel="Batch size" value={t.batch_size} min={1} max={65536} integer onChange={set("batch_size")} width={100} /></Row>
      <Row label="Most epochs"><NumberInput ariaLabel="Most epochs" value={t.epochs} min={1} max={1000} integer onChange={set("epochs")} width={100} /></Row>
      <Row label="Patience" hint="Epochs without improvement before stopping"><NumberInput ariaLabel="Patience" value={t.patience} min={0} max={100} integer onChange={set("patience")} width={100} /></Row>
      <Row label="Weight decay"><NumberInput ariaLabel="Weight decay" value={t.weight_decay} min={0} max={1} onChange={set("weight_decay")} width={100} /></Row>
      <Row label="Warm-up share"><NumberInput ariaLabel="Warm-up share" value={t.warmup} min={0} max={0.5} onChange={set("warmup")} width={100} /></Row>
      <Row label="Seed"><NumberInput ariaLabel="Seed" value={t.seed} integer onChange={set("seed")} width={100} /></Row>
      <div className="field">
        <div className="field-label">Device</div>
        <Seg label="Device" value={t.device} onChange={set("device")}
          options={[{ value: "auto", label: "Best available" }, { value: "cuda", label: sys?.gpu ? sys.gpu.name : "GPU", disabled: !sys?.gpu }, { value: "cpu", label: "CPU" }]} />
      </div>
      <div className="field">
        <div className="field-label">Precision</div>
        <Seg label="Precision" value={t.precision} onChange={set("precision")}
          options={[{ value: "auto", label: "Mixed bf16 on GPU" }, { value: "fp32", label: "Full fp32" }]} />
      </div>
      {dry?.ok && dry.epoch_seconds != null && (
        <div className="sum"><div className="kv"><span>Longest possible run</span><b>about {duration(dry.epoch_seconds * t.epochs)}</b></div></div>
      )}
    </>
  );
}

export function EvaluatorInspector() {
  const cfg = useStore((s) => s.config)!;
  const est = useStore((s) => s.estimate);
  const ev = useStore((s) => s.evaluation);
  const run = useStore((s) => s.activeRun);
  const setConfig = useStore((s) => s.setConfig);
  const setDrawer = useStore((s) => s.setDrawer);
  const cls = !est?.ready || est.task === "classification";
  return (
    <>
      <p className="ins-p">Scores the best checkpoint on dev, test and every extra evaluation set{cfg.fields.slice ? `, broken down by ${cfg.fields.slice}` : ""}.</p>
      {cls && (
        <Row label="Confidence to answer" hint="Below this, the model asks for clarification instead">
          <NumberInput ariaLabel="Confidence to answer" value={cfg.evaluate.threshold} min={0} max={1} onChange={(v) => setConfig((c) => { c.evaluate.threshold = v; })} width={80} />
        </Row>
      )}
      <div className="field">
        <div className="field-label">Reports</div>
        <p className="field-hint">{cls
          ? "Accuracy and macro F1 with 95% intervals, per-label precision and recall, confusion matrix, calibration, answer-or-ask curve, slices, confident mistakes, latency."
          : "MAE, RMSE and R², residuals, predicted against true, slices, largest errors, latency."}</p>
      </div>
      {ev && run && (
        <>
          <table className="mini">
            <thead><tr><th>Run {run.id}</th><th className="r">{cls ? "Accuracy" : "MAE"}</th><th className="r">{cls ? "Macro F1" : "R²"}</th></tr></thead>
            <tbody>
              {Object.values(ev.sets).map((r) => (
                <tr key={r.set}><td>{r.set}</td>
                  {r.task === "classification" ? <><td className="r">{pct(r.accuracy)}</td><td className="r">{pct(r.macro_f1)}</td></> : <><td className="r">{fmt(r.mae, 3)}</td><td className="r">{fmt(r.r2, 3)}</td></>}
                </tr>
              ))}
            </tbody>
          </table>
          <button className="btn" onClick={() => setDrawer(true, "evaluation")}>Open report</button>
        </>
      )}
    </>
  );
}

export function ExportInspector() {
  const run = useStore((s) => s.activeRun);
  const sys = useStore((s) => s.system);
  const done = run && (run.status === "done" || run.status === "stopped");
  const folder = run && sys ? `${sys.workspace}\\runs\\${String(run.id).padStart(5, "0")}` : null;
  return (
    <>
      <p className="ins-p">ONNX export, INT8 quantization and a model card arrive in milestone M4. Every finished run already saves everything needed to reload the model.</p>
      {done && folder && (
        <div className="card">
          <div className="card-hd"><b>Run {run.id} files</b></div>
          <p className="path" title={folder}>{folder}</p>
          <table className="mini">
            <tbody>
              <tr><td>checkpoints\best.safetensors</td><td>Weights of the best epoch</td></tr>
              <tr><td>featurizer.json</td><td>Vocabulary and scaling</td></tr>
              <tr><td>labels.json</td><td>Label order</td></tr>
              <tr><td>training.json</td><td>Settings and history</td></tr>
              <tr><td>eval\</td><td>Reports and predictions</td></tr>
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
