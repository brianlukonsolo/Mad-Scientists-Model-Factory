import { useEffect, useState } from "react";
import { api, duration, fmt, pct, type CardFields, type Check, type Column, type Config, type Gate, type GoldenCase, type TargetProfile } from "../api";
import { isDense, usesFeatures, useStore } from "../store";
import { NumberInput, Row, Seg, Switch, Tag } from "../ui/controls";
import { ENCODERS } from "./LayersInspector";
import { TryIt } from "./Predict";
import { Repeat, Tuning } from "./Tuning";

type Role = "input" | "target" | "slice" | "group" | "ignore";
const KIND_LABEL: Record<Column["kind"], string> = { text: "Text", numeric: "Number", category: "Category", complex: "List or object", image: "Image path", empty: "Empty" };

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
  const task = useStore((s) => s.config?.fields.task);
  const [p, setP] = useState<TargetProfile | null>(null);
  useEffect(() => {
    setP(null);
    if (id && target) api.target(id, target, task).then(setP, () => setP(null));
  }, [id, target, task]);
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
        <select className="text" aria-label="Task" value={cfg.fields.task} onChange={(e) => setConfig((c) => { c.fields.task = e.target.value as typeof c.fields.task; })}>
          <option value="auto">Work it out from the column{target && cfg.fields.task === "auto" ? `: ${{ classification: "one label", multilabel: "several labels", regression: "a number" }[target.task]}` : ""}</option>
          <option value="classification">One label per row</option><option value="multilabel">Several labels per row</option><option value="regression">A number</option>
        </select>
        {(cfg.fields.task === "multilabel" || target?.task === "multilabel") && <div className="field-hint">Labels in one cell can be a list, or text split by | ; or commas.</div>}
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
      <Row label="Cross-validation folds" hint="0 is off. Train and dev are pooled; test never moves">
        <NumberInput ariaLabel="Cross-validation folds" value={cfg.split.folds} min={0} max={20} integer onChange={(v) => setConfig((c) => { c.split.folds = v === 1 ? 0 : v; c.split.fold = Math.min(c.split.fold, Math.max(0, v - 1)); })} width={80} />
      </Row>
      {cfg.split.folds >= 2 && (
        <Row label="Fold used as dev" hint="Repeat training, on the Trainer block, runs them all">
          <NumberInput ariaLabel="Fold used as dev" value={cfg.split.fold + 1} min={1} max={cfg.split.folds} integer onChange={(v) => setConfig((c) => { c.split.fold = v - 1; })} width={80} />
        </Row>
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
  const f = cfg.features;
  const t = cfg.model.template;
  if (!usesFeatures(t)) {
    return (
      <>
        <p className="ins-p">{t === "transformer" ? `Text is split into subword tokens by the tokenizer of ${cfg.model.base_model}. Several text columns are joined with a separator.`
          : t === "textcnn" ? "Text is lower-cased and split into words. The most frequent words get an id; the rest share one unknown id."
          : "Images are resized and centre-cropped. During training they are also flipped and cropped at random, so the model sees more variety."}</p>
        <table className="mini">
          <thead><tr><th>Column</th><th>Kind</th></tr></thead>
          <tbody>{cfg.fields.inputs.map((c) => <tr key={c}><td>{c}</td><td>{KIND_LABEL[kinds.get(c) ?? "empty"]}</td></tr>)}</tbody>
        </table>
        <p className="field-hint">Change these settings on the {t === "image" ? "Image CNN" : t === "textcnn" ? "Text CNN" : "Transformer"} block.</p>
      </>
    );
  }
  const emb = f.kind === "embeddings";
  const treat = (k?: string) => (k === "text" || k === "complex" ? (emb ? "Sentence embedding" : "TF-IDF words and phrases") : k === "numeric" ? "Scaled number" : k === "category" ? "One-hot category" : "Not used");
  return (
    <>
      <p className="ins-p">Turns each input column into numbers the network can read.</p>
      <div className="field">
        <div className="field-label">Text becomes</div>
        <Seg label="Text features" value={f.kind} onChange={(v) => setConfig((c) => { c.features.kind = v; })}
          options={[{ value: "tfidf", label: "TF-IDF" }, { value: "embeddings", label: "Sentence embeddings" }]} />
        <div className="field-hint">{emb ? "A frozen pretrained encoder turns each text into one vector. Handles paraphrases and unseen words far better; the first run downloads the encoder."
          : "Counts words and phrases, weighted by rarity. Fast and strong when the same words keep coming back."}</div>
      </div>
      <table className="mini">
        <thead><tr><th>Column</th><th>Becomes</th></tr></thead>
        <tbody>{cfg.fields.inputs.map((c) => <tr key={c}><td>{c}</td><td>{treat(kinds.get(c))}</td></tr>)}</tbody>
      </table>
      {emb ? (
        <>
          <div className="field">
            <div className="field-label">Encoder</div>
            <input className="text" list="msmf-encoders-f" value={f.encoder} aria-label="Sentence encoder" onChange={(e) => setConfig((c) => { c.features.encoder = e.target.value.trim(); })} />
            <datalist id="msmf-encoders-f">{ENCODERS.map(([id, note]) => <option key={id} value={id}>{note}</option>)}</datalist>
          </div>
          <Row label="Longest input" hint="Tokens; longer text is cut">
            <NumberInput ariaLabel="Longest input in tokens" value={f.encoder_max_length} min={8} max={1024} integer onChange={(v) => setConfig((c) => { c.features.encoder_max_length = v; })} width={90} />
          </Row>
        </>
      ) : (
        <>
          <div className="field">
            <div className="field-label">Look at</div>
            <Seg label="Look at" value={f.analyzer} onChange={(v) => setConfig((c) => { c.features.analyzer = v; })}
              options={[{ value: "word", label: "Words" }, { value: "char_wb", label: "Characters" }, { value: "both", label: "Both" }]} />
            <div className="field-hint">Character pieces survive typos, slang and made-up names, which helps with chat and game text.</div>
          </div>
          <Row label="Vocabulary size" hint="Most frequent pieces kept">
            <NumberInput ariaLabel="Vocabulary size" value={f.max_features} min={100} max={200000} integer onChange={(v) => setConfig((c) => { c.features.max_features = v; })} width={100} />
          </Row>
          {f.analyzer !== "char_wb" && (
            <div className="field">
              <div className="field-label">Phrases up to</div>
              <Seg label="Phrase length" value={String(f.ngram_max)} onChange={(v) => setConfig((c) => { c.features.ngram_max = Number(v); })}
                options={[{ value: "1", label: "1 word" }, { value: "2", label: "2 words" }, { value: "3", label: "3 words" }]} />
            </div>
          )}
          {f.analyzer !== "word" && (
            <Row label="Character pieces up to" hint="Letters per piece, from 2">
              <NumberInput ariaLabel="Character pieces up to" value={f.char_ngram_max} min={2} max={6} integer onChange={(v) => setConfig((c) => { c.features.char_ngram_max = v; })} width={80} />
            </Row>
          )}
          <Row label="Minimum rows per piece" hint="Rarer pieces are dropped">
            <NumberInput ariaLabel="Minimum rows per piece" value={f.min_df} min={1} max={50} integer onChange={(v) => setConfig((c) => { c.features.min_df = v; })} width={80} />
          </Row>
        </>
      )}
      <Row label="Categories per column" hint="Others share one slot">
        <NumberInput ariaLabel="Categories per column" value={f.max_categories} min={2} max={1000} integer onChange={(v) => setConfig((c) => { c.features.max_categories = v; })} width={80} />
      </Row>
      <div className="sum">
        <div className="kv"><span>Feature width</span><b>{est?.ready ? (est.in_exact ? fmt(est.in_dim) : `up to ${fmt(est.in_dim)}`) : "–"}</b></div>
        {!emb && <p className="field-hint">The exact width is known after the first run.</p>}
      </div>
    </>
  );
}

export function OutputInspector() {
  const cfg = useStore((s) => s.config)!;
  const est = useStore((s) => s.estimate);
  const setConfig = useStore((s) => s.setConfig);
  const target = useTarget();
  const cls = !est?.ready || est.task !== "regression", multi = !!est?.ready && est.task === "multilabel";
  return (
    <>
      <p className="ins-p">{multi ? "One unit per label. Each gets its own yes or no, so a row can have several labels or none." : cls ? "One unit per label. Softmax turns them into confidences that add up to 1." : "One unit that predicts the number directly."}</p>
      <div className="sum">
        <div className="kv"><span>Task</span><b>{multi ? "Several labels" : cls ? "Classification" : "Regression"}</b></div>
        <div className="kv"><span>Output units</span><b>{est?.ready ? est.out_dim : "–"}</b></div>
        <div className="kv"><span>Loss</span><b>{multi ? "Binary cross-entropy" : cls ? "Cross-entropy" : "Mean squared error"}</b></div>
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
      <Row label="Time limit" hint="Minutes; 0 means none. The best epoch so far is kept.">
        <NumberInput ariaLabel="Time limit in minutes" value={t.max_minutes} min={0} max={10080} onChange={set("max_minutes")} width={100} />
      </Row>
      {dry?.ok && dry.epoch_seconds != null && (
        <div className="sum"><div className="kv"><span>Longest possible run</span><b>about {duration(dry.epoch_seconds * t.epochs)}</b></div></div>
      )}
      <Tuning />
      <Repeat />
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
  const cls = !est?.ready || est.task !== "regression", multi = !!est?.ready && est.task === "multilabel";
  return (
    <>
      <p className="ins-p">Scores the best checkpoint on dev, test and every extra evaluation set{cfg.fields.slice ? `, broken down by ${cfg.fields.slice}` : ""}.</p>
      {multi && (
        <Row label="Label threshold" hint="A label counts at or above this probability">
          <NumberInput ariaLabel="Label threshold" value={cfg.evaluate.label_threshold} min={0.01} max={0.99} onChange={(v) => setConfig((c) => { c.evaluate.label_threshold = v; })} width={80} />
        </Row>
      )}
      {cls && !multi && (
        <Row label="Confidence to answer" hint="Below this, the model asks for clarification instead">
          <NumberInput ariaLabel="Confidence to answer" value={cfg.evaluate.threshold} min={0} max={1} onChange={(v) => setConfig((c) => { c.evaluate.threshold = v; })} width={80} />
        </Row>
      )}
      {cls && !multi && (
        <Switch label="Calibrate confidence" hint="Fits a temperature on dev so 80% confidence means right about 80% of the time"
          checked={cfg.evaluate.calibrate} onChange={(v) => setConfig((c) => { c.evaluate.calibrate = v; })} />
      )}
      <Gates cls={cls} />
      <Golden cls={cls} multi={multi} />
      <div className="field">
        <div className="field-label">Reports</div>
        <p className="field-hint">{cls
          ? "The baseline, accuracy and macro F1 with 95% intervals, per-label precision and recall, confusion matrix, calibration, answer-or-ask curve, slices, confident mistakes, latency."
          : "MAE, RMSE and R², residuals, predicted against true, slices, largest errors, latency."}</p>
      </div>
      {ev && run && (
        <>
          <table className="mini">
            <thead><tr><th>Run {run.id}</th><th className="r">{cls ? "Accuracy" : "MAE"}</th><th className="r">{cls ? "Macro F1" : "R²"}</th></tr></thead>
            <tbody>
              {Object.values(ev.sets).map((r) => (
                <tr key={r.set}><td>{r.set}</td>
                  {r.task !== "regression" ? <><td className="r">{pct(r.accuracy)}</td><td className="r">{pct(r.macro_f1)}</td></> : <><td className="r">{fmt(r.mae, 3)}</td><td className="r">{fmt(r.r2, 3)}</td></>}
                </tr>
              ))}
            </tbody>
          </table>
          <button className="btn" onClick={() => setDrawer(true, "evaluation")}>Open report</button>
          <EvaluateOther />
        </>
      )}
    </>
  );
}

const METRICS = ["macro_f1", "micro_f1", "accuracy", "balanced_accuracy", "weighted_f1", "ece", "golden_pass_rate", "latency_cpu_p95", "mae", "rmse", "r2"];

function Gates({ cls }: { cls: boolean }) {
  const gates = useStore((s) => s.config!.evaluate.gates);
  const setConfig = useStore((s) => s.setConfig);
  const result = useStore((s) => s.activeRun?.summary?.gates);
  const extra = useStore((s) => s.manifest?.extra_sets);
  const sets = ["test", "dev", ...Object.keys(extra ?? {})];
  const edit = (i: number, patch: Partial<Gate>) => setConfig((c) => { c.evaluate.gates[i] = { ...c.evaluate.gates[i], ...patch }; });
  return (
    <div className="field">
      <div className="field-label">Gates</div>
      <p className="field-hint">Pass marks a run must meet. Use recall:LABEL or f1:LABEL for one label. Failed gates show on the run and in the model card.</p>
      <datalist id="msmf-metrics">{METRICS.filter((m) => cls ? !["mae", "rmse", "r2"].includes(m) : ["mae", "rmse", "r2", "latency_cpu_p95"].includes(m)).map((m) => <option key={m} value={m} />)}</datalist>
      {gates.map((g, i) => {
        const r = result?.results.find((x) => x.metric === g.metric && x.set === g.set);
        return (
          <div key={i} className="gate">
            <input className="text" list="msmf-metrics" aria-label={`Gate ${i + 1} metric`} value={g.metric} onChange={(e) => edit(i, { metric: e.target.value.trim() })} />
            <select aria-label={`Gate ${i + 1} comparison`} value={g.op} onChange={(e) => edit(i, { op: e.target.value as Gate["op"] })}><option value=">=">≥</option><option value="<=">≤</option></select>
            <NumberInput ariaLabel={`Gate ${i + 1} value`} value={g.value} onChange={(v) => edit(i, { value: v })} width={64} />
            <select aria-label={`Gate ${i + 1} set`} value={g.set} onChange={(e) => edit(i, { set: e.target.value })}>{sets.map((x) => <option key={x} value={x}>{x}</option>)}</select>
            <button className="btn sm ghost" aria-label={`Remove gate ${i + 1}`} onClick={() => setConfig((c) => { c.evaluate.gates.splice(i, 1); })}>✕</button>
            {r && <span className={`gate-res ${r.passed ? "ok" : "bad"}`}>{r.passed ? "Passed" : "Failed"}, {r.actual == null ? "no value" : fmt(r.actual, 3)}</span>}
          </div>
        );
      })}
      <button className="linkbtn" onClick={() => setConfig((c) => { c.evaluate.gates.push({ metric: cls ? "macro_f1" : "mae", op: cls ? ">=" : "<=", value: cls ? 0.8 : 1, set: "test" }); })}>Add a gate</button>
    </div>
  );
}

/** One value per input column when the model reads several, plain text when it reads one. */
function GoldenInput({ g, i, onChange }: { g: GoldenCase; i: number; onChange: (v: GoldenCase["input"]) => void }) {
  const cols = useStore((s) => s.config!.fields.inputs);
  const columns = useStore((s) => s.manifest?.columns);
  if (cols.length < 2 && typeof g.input === "string") return <input className="text" aria-label={`Golden ${i + 1} input`} placeholder="Input text" value={g.input} onChange={(e) => onChange(e.target.value)} />;
  const row = typeof g.input === "string" ? { [cols[0]]: g.input } : g.input;
  const read = (c: string, v: string) => (columns?.find((x) => x.name === c)?.kind === "numeric" && v.trim() !== "" && String(Number(v)) === v ? Number(v) : v);
  return (
    <span className="golden-cols">{cols.map((c) => (
      <input key={c} className="text" aria-label={`Golden ${i + 1}, ${c}`} placeholder={c} title={c} value={String(row[c] ?? "")} onChange={(e) => onChange({ ...row, [c]: read(c, e.target.value) })} />))}</span>
  );
}

function Golden({ cls, multi }: { cls: boolean; multi: boolean }) {
  const golden = useStore((s) => s.config!.evaluate.golden);
  const setConfig = useStore((s) => s.setConfig);
  const target = useTarget();
  const res = useStore((s) => s.activeRun?.summary?.golden);
  const cases = useStore((s) => s.evaluation?.golden?.cases);
  const labels = target?.classes?.map((c) => c.label) ?? [];
  const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
  const text = (g: GoldenCase) => (Array.isArray(g.expected) ? g.expected.join(", ") : String(g.expected));
  return (
    <div className="field">
      <div className="field-label">Golden tests</div>
      <p className="field-hint">Inputs the model must always get right, checked after every run{res ? `. Last run: ${res.passed} of ${res.n} passed` : ""}.</p>
      {golden.map((g, i) => {
        const last = cases?.find((c) => same(c.input, g.input) && same(c.expected, g.expected));
        const edit = (patch: Partial<GoldenCase>) => setConfig((c) => { Object.assign(c.evaluate.golden[i], patch); });
        return (
          <div key={i} className="golden">
            <GoldenInput g={g} i={i} onChange={(input) => edit({ input })} />
            {cls && !multi && labels.length ? (
              <select aria-label={`Golden ${i + 1} expected label`} value={text(g)} onChange={(e) => edit({ expected: e.target.value })}>
                {!labels.includes(text(g)) && <option value={text(g)}>{text(g) || "Choose"}</option>}
                {labels.map((l) => <option key={l} value={l}>{l}</option>)}
              </select>
            ) : <Expected key={text(g)} i={i} value={text(g)} multi={multi} cls={cls} onChange={(expected) => edit({ expected })} />}
            <button className="btn sm ghost" aria-label={`Remove golden test ${i + 1}`} onClick={() => setConfig((c) => { c.evaluate.golden.splice(i, 1); })}>✕</button>
            {!cls && <span className="gate-res inline mid"><span className="muted">May be off by</span><NumberInput ariaLabel={`Golden ${i + 1} tolerance`} value={g.tolerance ?? 0} min={0} onChange={(tolerance) => edit({ tolerance })} width={70} /></span>}
            {last && <span className={`gate-res ${last.passed ? "ok" : "bad"}`}>{last.passed ? "Passed" : last.error ?? `Failed, got ${Array.isArray(last.got) ? last.got.join(", ") || "no label" : String(last.got)}`}</span>}
          </div>
        );
      })}
      <button className="linkbtn" onClick={() => setConfig((c) => { c.evaluate.golden.push({ input: "", expected: multi ? [] : cls ? labels[0] ?? "" : 0, note: "", tolerance: 0 }); })}>Add a golden test</button>
    </div>
  );
}

function Expected({ i, value, multi, cls, onChange }: { i: number; value: string; multi: boolean; cls: boolean; onChange: (v: GoldenCase["expected"]) => void }) {
  const [text, setText] = useState(value);
  const commit = () => {
    if (text === value) return;
    if (multi) onChange(text.split(",").map((s) => s.trim()).filter(Boolean));
    else if (cls) onChange(text);
    else if (text.trim() !== "" && Number.isFinite(Number(text))) onChange(Number(text));
    else setText(value);
  };
  return <input className="text" aria-label={`Golden ${i + 1} expected`} placeholder={multi ? "Labels, with commas" : "Expected"} value={text} onChange={(e) => setText(e.target.value)} onBlur={commit} onKeyDown={(e) => { if (e.key === "Enter") commit(); }} />;
}

function EvaluateOther() {
  const run = useStore((s) => s.activeRun);
  const datasets = useStore((s) => s.datasets);
  const track = useStore((s) => s.track);
  const notify = useStore((s) => s.notify);
  const openRun = useStore((s) => s.openRun);
  const [ds, setDs] = useState("");
  const [split, setSplit] = useState("");
  const [busy, setBusy] = useState(false);
  if (!run) return null;
  const others = datasets.filter((d) => d.id !== run.dataset_id);
  if (!others.length) return null;
  const picked = others.find((d) => d.id === ds);
  const go = async () => {
    setBusy(true);
    try {
      const job = await track(await api.evaluateOn(run.id, ds, split || undefined));
      if (job.status === "done") { notify(`Scored run ${run.id} on ${ds}.`); void openRun(run.id, "evaluation"); }
      else notify(job.error ?? `Scoring ${job.status}.`, "error");
    } catch (e) { notify((e as Error).message, "error"); }
    setBusy(false);
  };
  return (
    <div className="field">
      <div className="field-label">Score on another dataset</div>
      <p className="field-hint">Check a model trained on synthetic data against real data, without retraining.</p>
      <div className="inline">
        <select className="text" aria-label="Dataset to score on" value={ds} onChange={(e) => { setDs(e.target.value); setSplit(""); }}>
          <option value="">Choose a dataset</option>
          {others.map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version}</option>)}
        </select>
        {picked && <select aria-label="Split to score on" value={split} onChange={(e) => setSplit(e.target.value)}><option value="">Main split</option>
          {[...Object.keys(picked.splits), ...Object.keys(picked.extra_sets)].map((s) => <option key={s}>{s}</option>)}</select>}
        <button className="btn" disabled={!ds || busy} onClick={() => void go()}>{busy ? "Scoring…" : "Score"}</button>
      </div>
    </div>
  );
}

const FORMATS: { id: string; label: string; hint: string; dense?: boolean }[] = [
  { id: "onnx", label: "ONNX", hint: "Runs anywhere with ONNX Runtime: C#, C++, Python, the browser" },
  { id: "onnx-int8", label: "ONNX INT8", hint: "About 4 times smaller and faster on CPU, checked against the full model" },
  { id: "json", label: "JSON weights", hint: "Plain arrays for game engines that run the maths in their own code", dense: true },
  { id: "package", label: "Release package", hint: "A zip with the model, preprocessing, predict.py, the model card and checksums" },
];
const CARD_FIELDS: { key: keyof CardFields; label: string; rows: number; hint: string }[] = [
  { key: "summary", label: "Summary", rows: 2, hint: "One or two sentences: what it predicts, from what" },
  { key: "intended_use", label: "Intended use", rows: 2, hint: "Who uses it, where, for what" },
  { key: "out_of_scope", label: "Out of scope", rows: 2, hint: "Uses it was not built or tested for" },
  { key: "limitations", label: "Known limitations", rows: 2, hint: "Weak labels, slices, input styles" },
  { key: "ethics", label: "Ethics and risks", rows: 2, hint: "Who could be harmed by a wrong answer, and what guards against it" },
  { key: "authors", label: "Authors", rows: 1, hint: "" },
  { key: "license", label: "Licence", rows: 1, hint: "e.g. MIT, or proprietary" },
];

export function ExportInspector() {
  const run = useStore((s) => s.activeRun);
  const cfg = useStore((s) => s.config)!;
  const ex = useStore((s) => s.exports);
  const track = useStore((s) => s.track);
  const notify = useStore((s) => s.notify);
  const refreshExports = useStore((s) => s.refreshExports);
  const setDrawer = useStore((s) => s.setDrawer);
  const [formats, setFormats] = useState<string[]>(["onnx", "onnx-int8", "package"]);
  const [busy, setBusy] = useState<string | null>(null);
  const done = run && (run.status === "done" || run.status === "stopped");
  if (!done) return <p className="ins-p">Train a run first. Every finished run can be exported to ONNX, quantised to INT8 and packed with a model card, and each export is checked against the PyTorch model before you see it.</p>;
  const dense = isDense(run.config.model.template);
  const go = async () => {
    setBusy("Starting…");
    try {
      const job = await track(await api.exportRun(run.id, formats));
      if (job.status === "done") notify(`Exported run ${run.id}.`);
      else notify(job.error ?? `Export ${job.status}.`, "error");
      await refreshExports();
    } catch (e) { notify((e as Error).message, "error"); }
    setBusy(null);
  };
  return (
    <>
      <p className="ins-p">Exports run {run.id}. Each file is checked against the PyTorch model on test rows, so you see how closely it matches before you ship it.</p>
      <div className="field">
        <div className="field-label">Formats</div>
        {FORMATS.filter((f) => !f.dense || dense).map((f) => (
          <label key={f.id} className="check">
            <input type="checkbox" checked={formats.includes(f.id)} onChange={(e) => setFormats(e.target.checked ? [...formats, f.id] : formats.filter((x) => x !== f.id))} />
            <span><b>{f.label}</b><small>{f.hint}</small></span>
          </label>
        ))}
        <button className="btn primary wide" disabled={!formats.length || !!busy} onClick={() => void go()}>{busy ? "Exporting and checking…" : "Export"}</button>
      </div>
      {ex && Object.keys(ex).length > 0 && (
        <div className="card">
          <div className="card-hd"><b>Files</b></div>
          <table className="mini">
            <thead><tr><th>File</th><th className="r">Size</th><th className="r">Match</th></tr></thead>
            <tbody>
              {(["onnx", "onnx-int8", "json", "package"] as const).map((k) => {
                const r = ex[k];
                if (!r) return null;
                const agree = r.parity?.label_agreement ?? r.self_test?.label_agreement;
                return (
                  <tr key={k}>
                    <td><a href={api.fileUrl(run.id, r.file)} download>{r.file.replace(/^exports\//, "")}</a></td>
                    <td className="r">{fmt(r.mb, r.mb < 1 ? 2 : 1)} MB</td>
                    <td className="r" title={r.parity ? `Largest difference in logits ${r.parity.max_abs_diff.toExponential(1)} over ${r.parity.rows} rows` : r.self_test?.skipped}>
                      {agree != null ? pct(agree) : r.parity ? r.parity.max_abs_diff.toExponential(1) : r.self_test?.skipped ? "Not checked" : "–"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {ex.onnx?.parity?.ms_single_p50 != null && <p className="field-hint">One row on CPU with ONNX Runtime: {fmt(ex.onnx.parity.ms_single_p50, 2)} ms.</p>}
        </div>
      )}
      <TryIt runId={run.id} />
      <CardEditor runId={run.id} defaults={cfg.card} />
      <button className="btn wide" onClick={() => setDrawer(true, "card")}>Open the model card</button>
    </>
  );
}

function CardEditor({ runId, defaults }: { runId: number; defaults: CardFields }) {
  const notify = useStore((s) => s.notify);
  const setConfig = useStore((s) => s.setConfig);
  const [open, setOpen] = useState(false);
  const [fields, setFields] = useState<CardFields>(defaults);
  useEffect(() => setFields(defaults), [runId]); // eslint-disable-line react-hooks/exhaustive-deps
  const save = async () => {
    try {
      await api.saveCard(runId, fields);
      setConfig((c) => { c.card = { ...fields }; }); // later runs of this pipeline start from the same words
      notify("Saved the model card.");
    } catch (e) { notify((e as Error).message, "error"); }
  };
  return (
    <div className="field">
      <div className="field-label">Model card</div>
      <p className="field-hint">Metrics, data, gates and exports fill themselves in. Add what only a person knows.</p>
      {!open ? <button className="linkbtn" onClick={() => setOpen(true)}>Write the model card</button> : (
        <>
          {CARD_FIELDS.map((f) => (
            <label key={f.key} className="cardf">
              <span>{f.label}{f.hint && <small>{f.hint}</small>}</span>
              {f.rows > 1 ? <textarea className="text" rows={f.rows} value={fields[f.key]} onChange={(e) => setFields({ ...fields, [f.key]: e.target.value })} />
                : <input className="text" value={fields[f.key]} onChange={(e) => setFields({ ...fields, [f.key]: e.target.value })} />}
            </label>
          ))}
          <div className="inline"><button className="btn sm primary" onClick={() => void save()}>Save card</button><button className="btn sm ghost" onClick={() => setOpen(false)}>Close</button></div>
        </>
      )}
    </div>
  );
}
