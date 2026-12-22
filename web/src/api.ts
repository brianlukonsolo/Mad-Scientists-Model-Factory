// Types mirror msmf/models/spec.py and the API responses.

export type Activation = "relu" | "gelu" | "silu" | "tanh";
export type Template = "linear" | "mlp" | "textcnn" | "transformer" | "image" | "plugin";
export type Task = "classification" | "multilabel" | "regression";
export type Backbone = "resnet18" | "resnet50" | "efficientnet_b0" | "convnext_tiny" | "mobilenet_v3_small";
export interface Layer { units: number; activation: Activation; dropout: number }
export interface Gate { metric: string; op: ">=" | "<="; value: number; set: string }
export interface GoldenCase { input: string | Record<string, unknown>; expected: string | number | string[]; note: string; tolerance?: number }
export interface CardFields { summary: string; intended_use: string; out_of_scope: string; limitations: string; ethics: string; authors: string; license: string }
export interface Config {
  name: string;
  description: string;
  dataset_id: string | null;
  fields: { inputs: string[]; target: string | null; slice: string | null; group: string | null; task: "auto" | Task };
  split: { mode: "files" | "random"; dev: number; test: number; seed: number; folds: number; fold: number };
  features: {
    kind: "tfidf" | "embeddings"; analyzer: "word" | "char_wb" | "both"; max_features: number; ngram_max: number; char_ngram_max: number;
    min_df: number; max_categories: number; encoder: string; encoder_max_length: number;
  };
  model: {
    template: Template; hidden: Layer[]; norm: "none" | "layer" | "batch"; residual: boolean;
    base_model: string; max_length: number; freeze_layers: number;
    embed_dim: number; filters: number; kernel_sizes: number[]; vocab_size: number;
    backbone: Backbone; image_size: number; pretrained: boolean; freeze_backbone: boolean; head_dropout: number;
    plugin: string; plugin_options: Record<string, unknown>;
  };
  train: {
    lr: number; batch_size: number; epochs: number; patience: number; weight_decay: number; warmup: number;
    label_smoothing: number; class_weights: "balanced" | "none"; device: "auto" | "cuda" | "cpu"; precision: "auto" | "fp32"; seed: number;
    max_minutes: number;
  };
  evaluate: { threshold: number; label_threshold: number; calibrate: boolean; gates: Gate[]; golden: GoldenCase[] };
  card: CardFields;
}
export type Actor = "person" | "agent" | "msmf";
export interface Pipeline {
  id: string; name: string; config: Config; layout: Record<string, { x: number; y: number }>; updated: string; revision: number; updated_by?: Actor;
}
export interface Revision { revision: number; saved: string; by: Actor; note: string; name?: string; changes: { path: string; from: unknown; to: unknown }[] }
export interface Activity { t: string; by: Actor; action: string; kind: string; id: string | number; text: string }
export interface FolderRequest { id: number; path: string; reason: string; by: Actor; status: "pending" | "approved" | "declined"; created: string }
export interface Changes { pipelines: string; datasets: string; runs: string; activity: string; releases: string; folders: string }
export interface Release {
  model: string; version: number; run_id: number; stage: "candidate" | "production" | "archived"; notes: string; created: string; updated: string; by: Actor;
  run_status: string; history: { stage: string; when: string; by: Actor; notes: string }[];
}
export interface Backup { name: string; bytes: number; created: string | null; contents: { datasets: string[]; pipelines: string[]; runs: number[] } | null }
export interface Draft { draft: string; splits: Record<string, number>; columns: string[] }
export interface Plugin { name: string; file: string; summary: string; options: Record<string, unknown>; error: string | null; editable: boolean }
export interface ErrorRow { row: number; input: string; true: string | number; pred: string | number; confidence?: number; second?: string; slice?: string; error?: number; src_split?: string; src_row?: number }
export interface ErrorPage { set: string; dataset_id: string; total: number; offset: number; rows: ErrorRow[] }
export interface Interval { a: number; b: number; diff: number; ci95?: [number, number] }
export interface Comparison {
  set: string; n: number; verdict: string; accuracy?: Interval; macro_f1?: Interval; micro_f1?: Interval; mae?: Interval;
  mcnemar?: { only_a_right: number; only_b_right: number; p_value: number };
}
export interface Correction { split: string; row: number; label?: string | number; drop?: boolean }
export interface SpaceItem { type: "float" | "int" | "categorical"; low?: number; high?: number; log?: boolean; choices?: unknown[] }

export interface Column {
  name: string; kind: "text" | "numeric" | "category" | "complex" | "image" | "empty"; missing: number; unique: number; examples: string[];
  stats?: { min: number; max: number; mean: number }; top?: { value: string; count: number }[]; words?: { median: number; max: number };
}
export interface Manifest {
  id: string; name: string; version: number; created: string; source: { kind: string; path: string | null; ref?: string; generator?: string };
  files: { name: string; split: string; rows: number; bytes: number }[]; skipped?: { name: string; reason: string }[];
  splits: Record<string, number>; extra_sets: Record<string, number>; rows: number; profile_split: string;
  columns: Column[]; suggest: { inputs: string[]; target: string | null; slice: string | null; group: string | null };
  description?: string; license?: string | null; synthetic?: boolean;
}
export type DatasetSummary = Pick<Manifest, "id" | "name" | "version" | "created" | "source" | "splits" | "extra_sets" | "rows" | "skipped">;

export interface LayerRow { name: string; kind: "input" | "hidden" | "output"; units: number; activation?: Activation; dropout?: number; params: number; shape?: (number | null)[]; short?: string; label?: string; frozen?: boolean }
export interface Estimate {
  ready: boolean; in_dim: number; in_exact: boolean; out_dim: number; task: Task; train_rows: number | null;
  split: { mode: string; train: number; dev: number; test: number; extra: Record<string, number> } | null;
  layers: LayerRow[]; trainable: number | null; memory: { weights_mb: number; activations_mb: number; total_gb: number } | null; warnings: string[];
}
export interface DryRun { ok: boolean; error?: string; trainable?: number; device?: string; ms_per_batch?: number; peak_mb?: number | null; epoch_seconds?: number; in_dim: number; in_exact: boolean }
export interface TargetProfile { task: Task; classes?: { label: string; count: number }[]; stats?: { min: number; max: number; mean: number; std: number }; missing: number }
export interface Check { level: "ok" | "info" | "warn" | "block"; text: string; examples?: string[] }

export interface Gpu { name: string; full_name: string; util: number; mem_used_gb: number; mem_total_gb: number; temp_c?: number; power_w?: number; power_limit_w?: number }
export interface SystemInfo {
  app: string; short: string; version: string; gpu: Gpu | null; versions: Record<string, string | null>;
  workspace: string; workspace_synced: boolean; queue: { running: number | null; queued: number[] };
  allowed_roots: string[]; in_docker: boolean; agents_restricted: boolean; restricted_by_env: boolean; plugins: { enabled: boolean; installed: Plugin[] }; folder_requests: FolderRequest[];
}

export type RunStatus = "queued" | "running" | "done" | "failed" | "stopped" | "cancelled" | "interrupted";
export interface SetSummary { n: number; accuracy?: number; macro_f1?: number; micro_f1?: number; correct?: number; mae?: number; rmse?: number; r2?: number | null }
export interface GateResult { metric: string; op: string; value: number; set: string; actual: number | null; passed: boolean; note?: string }
export interface RunSummary {
  id: number; name: string; status: RunStatus; created: string; finished?: string; seconds?: number; dataset_id: string | null; error?: string | null;
  summary?: {
    task: string; family?: string; best_epoch: number; epochs_run: number; trainable: number; in_dim: number; out_dim: number; device: string; processor: string;
    stopped: boolean; sets: Record<string, SetSummary>; latency: Record<string, { p50: number; p95: number }>;
    calibration?: { temperature: number; dev_ece_before: number; dev_ece_after: number } | null;
    gates?: { passed: boolean | null; results: GateResult[] } | null;
    golden?: { n: number; passed: number; pass_rate: number } | null;
  };
  progress?: { epoch: number; epochs: number; best_epoch: number }; hidden: number[]; template: string; queue_position: number | null;
  number?: number; tags?: Record<string, unknown> | null; pipeline_id?: string | null;
  by?: Actor; notes?: string; starred?: boolean; resumed?: number;
}
export interface Run extends RunSummary { config: Config; pipeline_id: string | null }

export type RunEvent =
  | { type: "status"; t: number; status: RunStatus; error?: string | null; seconds?: number }
  | { type: "phase"; t: number; text: string }
  | { type: "note"; t: number; text: string }
  | { type: "model"; t: number; layers: LayerRow[]; trainable: number; in_dim: number; out_dim: number; device: string; processor: string; precision: string; task: string; labels: string[]; rows: Record<string, number> }
  | { type: "plan"; t: number; epochs: number; steps_per_epoch: number; batch: number; train_rows: number }
  | { type: "step"; t: number; step: number; epoch: number; loss: number; lr: number; rows_per_s: number }
  | { type: "epoch"; t: number; epoch: number; train_loss: number; dev_loss: number; dev_acc?: number; dev_f1?: number; dev_rmse?: number; lr: number; seconds: number; best: boolean; elapsed_seconds: number }
  | { type: "gpu"; t: number } & Gpu
  | { type: "eval"; t: number; set: string; summary: SetSummary };

export interface PerClass { label: string; precision: number; recall: number; f1: number; support: number }
export interface Baseline { name?: string; label?: string; accuracy?: number; macro_f1?: number; micro_f1?: number; mae?: number; rmse?: number }
export interface MultiReport {
  task: "multilabel"; set: string; n: number; labels: string[]; threshold: number; accuracy: number; correct: number; accuracy_ci: [number, number];
  micro_f1: number; micro_f1_ci: [number, number]; macro_f1: number; macro_f1_ci: [number, number]; hamming_accuracy: number; labels_per_row: number;
  baseline?: Baseline; per_class: PerClass[]; slices?: { name: string; n: number; correct: number; accuracy: number; macro_f1: number }[];
  mistakes: { index: number; text: string | null; true: string; pred: string; confidence: number; slice: string | null }[];
}
export interface ClassReport {
  task: "classification"; set: string; n: number; labels: string[]; accuracy: number; correct: number; balanced_accuracy: number;
  macro_f1: number; micro_f1: number; weighted_f1: number; log_loss: number | null; top3_accuracy?: number;
  accuracy_ci: [number, number]; macro_f1_ci: [number, number];
  baseline?: Baseline;
  per_class: PerClass[];
  confusion: number[][]; confused_pairs: { true: string; pred: string; count: number }[];
  calibration: { ece: number; bins: { lo: number; hi: number; n: number; accuracy: number; confidence: number }[] };
  abstention: { threshold: number; routed: number; right: number; clarified: number; curve: { threshold: number; coverage: number; accuracy: number | null }[] };
  slices?: { name: string; n: number; correct: number; accuracy: number; macro_f1: number }[];
  mistakes: { index: number; text: string | null; true: string; pred: string; confidence: number; slice: string | null }[];
}
export interface RegReport {
  task: "regression"; set: string; n: number; mae: number; rmse: number; r2: number | null; mae_ci: [number, number]; baseline?: Baseline;
  residuals: { counts: number[]; edges: number[] }; scatter: [number, number][];
  slices?: { name: string; n: number; mae: number }[];
  mistakes: { index: number; text: string | null; true: number; pred: number; error: number }[];
}
export type Report = ClassReport | MultiReport | RegReport;
export interface GoldenResult { input: unknown; expected: unknown; got: unknown; passed: boolean; note?: string; error?: string; confidence?: number }
export interface EvalBundle { sets: Record<string, Report>; latency: Record<string, { p50: number; p95: number; n: number }>; training: { history: unknown[] } | null; golden?: { n?: number; passed?: number; cases?: GoldenResult[] } }

export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted";
export interface Job {
  id: string; kind: string; title: string; status: JobStatus; created: string; started?: string; finished?: string; seconds?: number;
  progress?: { done: number; total: number | null; text?: string } | null; error?: string | null; result?: any; has_result?: boolean; by?: Actor; notes?: { t: number; text: string }[];
}
export interface JobRef { job_id: string; kind: string; status: JobStatus; title: string; next?: string }
export interface Parity { rows: number; max_abs_diff: number; label_agreement?: number; macro_f1?: number; ms_per_row_batched: number; ms_single_p50: number | null }
export interface ExportRecord {
  file: string; mb: number; sha256: string; method?: string; opset?: number; parity?: Parity; uses_int8?: boolean;
  self_test?: { rows?: number; label_agreement?: number; max_abs_diff?: number; skipped?: string };
}
export type Exports = Partial<Record<"onnx" | "onnx-int8" | "json" | "package", ExportRecord>>;
export interface SearchHit { source: string; id: string; name?: string; downloads?: number; likes?: number; license?: string | null; description?: string; url: string; rows?: number | string | null; columns?: number | string | null }
export interface ModelType { template: Template; inputs: string; speed: string; summary: string; when: string }

/** A piece of an equation, read from the lesson by msmf/course/maths.py. `tip` explains the symbol. */
export interface MathNode {
  k: "row" | "sym" | "num" | "op" | "word" | "big" | "scr" | "frac" | "sqrt"; s?: string; c?: MathNode[]; a?: MathNode; b?: MathNode;
  lo?: MathNode | null; hi?: MathNode | null; tip?: { name: string; text: string } | null;
}
export interface Step { text: string; go: string | null; at: string | null; do: string | null; wait: string | null }
export type LessonBlock = (
  | { type: "text" | "key"; text: string }
  | { type: "eq"; name: string; math: MathNode; plain: string; words: string; example: string; symbols: { math: MathNode; name: string; text: string }[] }
  | { type: "try"; steps: Step[]; setup: Record<string, unknown>; needs_run: boolean }
  | { type: "quiz"; question: string; options: string[]; answer: number; why: string }
  | { type: "demo"; demo: string; caption: string }
) & { /** The block in words, for reading aloud. */ say: string };
export interface VoiceInfo { id: string; name: string; group: string }
export interface LessonBrief { id: string; title: string; minutes: number; summary: string; guided: boolean }
export interface Lesson extends LessonBrief { part: string; blocks: LessonBlock[]; math: Record<string, MathNode> }
export interface Outline { parts: { id: string; title: string; colour: string; summary: string; lessons: LessonBrief[] }[]; lessons: number; minutes: number }

export class ApiError extends Error {
  constructor(message: string, readonly status = 0, readonly current?: Pipeline) { super(message); }
}

const sleep = (ms: number) => new Promise((r) => window.setTimeout(r, ms));
const AWAY = [502, 503, 504];
/** Told after every request whether the server answered, so that the app can say when it is away. */
let onAnswer: (yes: boolean) => void = () => undefined;
export const listenForServer = (fn: typeof onAnswer) => { onAnswer = fn; };

/** Send a request. Reading is safe to repeat, so it is tried again when the server is away for a moment. */
async function send(url: string, init: RequestInit): Promise<Response> {
  const reading = init.method === "GET";
  for (let tries = 0; ; tries++) {
    const stop = new AbortController();
    const timer = window.setTimeout(() => stop.abort(), reading ? 60_000 : 900_000);
    let r: Response | null = null;
    try { r = await fetch(url, { ...init, signal: stop.signal }); } catch { /* no answer */ } finally { window.clearTimeout(timer); }
    if (r && !AWAY.includes(r.status)) { onAnswer(true); return r; }
    if (reading && tries < 3) { await sleep(300 * 3 ** tries); continue; }
    onAnswer(false);
    throw new ApiError("MSMF is not answering. It may be restarting, so try again in a moment.");
  }
}
/** The server was away or had a problem of its own, so the same request may work later. */
export const passing = (e: unknown) => !(e instanceof ApiError) || e.status === 0 || e.status >= 500;

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }
  const r = await send(url, init);
  if (!r.ok) {
    if (r.status === 422) {
      try {
        const j = await r.json();
        const d = Array.isArray(j.detail) ? j.detail.map((x: { loc?: string[]; msg: string }) => `${(x.loc ?? []).join(".")}: ${x.msg}`).join("; ") : j.detail;
        throw new ApiError(typeof d === "string" ? d : JSON.stringify(d), 422);
      } catch (e) { if (e instanceof ApiError) throw e; }
    }
    let msg = `${r.status} ${r.statusText}`;
    let current: Pipeline | undefined;
    try {
      const j = await r.json();
      current = j.current;
      if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* not JSON */ }
    throw new ApiError(msg, r.status, current);
  }
  const type = r.headers.get("content-type") ?? "";
  if (type.startsWith("audio/")) return r.blob() as Promise<T>;
  return (type.includes("application/json") ? r.json() : r.text()) as Promise<T>;
}

export const api = {
  system: () => req<SystemInfo>("GET", "/api/system"),
  settings: () => req<{ workspace: string; allowed_roots: string[] }>("GET", "/api/settings"),
  saveSettings: (allowed_roots: string[]) => req<{ workspace: string; allowed_roots: string[] }>("PUT", "/api/settings", { allowed_roots }),
  browse: (path?: string) =>
    req<{ path: string | null; parent: string | null; entries: { name: string; path: string; kind: "folder" | "file"; bytes?: number }[]; data_files?: number }>(
      "GET", `/api/fs/browse${path ? `?path=${encodeURIComponent(path)}` : ""}`),
  datasets: () => req<DatasetSummary[]>("GET", "/api/datasets"),
  dataset: (id: string) => req<Manifest>("GET", `/api/datasets/${id}`),
  link: (path: string, about: { name?: string; description?: string; license?: string } = {}) => req<Manifest>("POST", "/api/datasets/link", { path, ...about }),
  upload: (files: File[], about: { name?: string; description?: string; license?: string } = {}) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    Object.entries(about).forEach(([k, v]) => { if (v) fd.append(k, v); });
    return req<Manifest>("POST", "/api/datasets/upload", fd);
  },
  preview: (id: string, split: string, offset = 0, limit = 20) =>
    req<{ split: string; total: number; offset: number; columns: string[]; rows: Record<string, unknown>[] }>("GET", `/api/datasets/${id}/preview?split=${split}&offset=${offset}&limit=${limit}`),
  target: (id: string, column: string, task = "auto") => req<TargetProfile>("GET", `/api/datasets/${id}/target?column=${encodeURIComponent(column)}&task=${task}`),
  checks: (id: string, fields: Config["fields"], split: Config["split"]) => req<Check[]>("POST", `/api/datasets/${id}/checks`, { fields, split }),
  pipelines: () => req<Pipeline[]>("GET", "/api/pipelines"),
  pipeline: (id: string) => req<Pipeline>("GET", `/api/pipelines/${id}`),
  savePipeline: (id: string, config: Config, layout: Pipeline["layout"], revision: number) => req<Pipeline>("PUT", `/api/pipelines/${id}`, { config, layout, revision }),
  createPipeline: (name: string, config?: Config) => req<Pipeline>("POST", "/api/pipelines", { name, config: config && { ...config, name } }),
  deletePipeline: (id: string) => req<unknown>("DELETE", `/api/pipelines/${id}`),
  history: (id: string) => req<Revision[]>("GET", `/api/pipelines/${id}/history?limit=50`),
  restorePipeline: (id: string, revision?: number) => req<Pipeline>("POST", `/api/pipelines/${id}/restore`, { revision }),
  deletedPipelines: () => req<{ id: string; name: string; saved: string }[]>("GET", "/api/deleted-pipelines"),
  estimate: (config: Config) => req<Estimate>("POST", "/api/estimate", config),
  dryrun: (config: Config) => req<DryRun>("POST", "/api/dryrun", config),
  runs: () => req<RunSummary[]>("GET", "/api/runs"),
  run: (id: number) => req<Run>("GET", `/api/runs/${id}`),
  startRun: (config: Config, pipeline_id: string | null) => req<Run>("POST", "/api/runs", { config, pipeline_id }),
  stopRun: (id: number) => req<Run>("POST", `/api/runs/${id}/stop`),
  events: (id: number, since = 0) => req<{ events: RunEvent[]; next: number; status: RunStatus }>("GET", `/api/runs/${id}/events?since=${since}`),
  evaluation: (id: number) => req<EvalBundle>("GET", `/api/runs/${id}/eval`),
  // 0.2: synthetic data, downloads, jobs, export, model cards, sweeps
  modelTypes: () => req<{ templates: ModelType[]; plugins: { enabled: boolean; installed: Plugin[] } }>("GET", "/api/model-types"),
  generate: (kind: string, spec: unknown, name?: string, dry_run = false, about: { description?: string; license?: string } = {}) =>
    req<JobRef & { dry_run?: boolean; examples?: unknown[]; rows?: Record<string, unknown>[]; templates_per_class?: Record<string, number>; report?: unknown }>(
      "POST", "/api/datasets/generate", { kind, spec, name, dry_run, ...about }),
  search: (query: string, source: string) => req<SearchHit[]>("GET", `/api/datasets/search?query=${encodeURIComponent(query)}&source=${source}&limit=12`),
  download: (body: { source: string; ref: string; name?: string; config?: string; splits?: string[]; max_rows?: number; sha256?: string; description?: string; dry_run?: boolean }) =>
    req<JobRef & { dry_run?: boolean; license?: string | null; gated?: boolean; configs?: Record<string, Record<string, string>>; note?: string }>(
      "POST", "/api/datasets/download", body),
  deleteDataset: (id: string) => req<unknown>("DELETE", `/api/datasets/${id}`),
  datasetCardUrl: (id: string, target?: string | null) => `/api/datasets/${id}/card${target ? `?target=${encodeURIComponent(target)}` : ""}`,
  jobs: () => req<Job[]>("GET", "/api/jobs?limit=30"),
  job: (id: string, wait = 0) => req<Job>("GET", `/api/jobs/${id}?wait=${wait}`),
  cancelJob: (id: string) => req<unknown>("POST", `/api/jobs/${id}/cancel`),
  exportRun: (id: number, formats: string[]) => req<JobRef>("POST", `/api/runs/${id}/export`, { formats }),
  exports: (id: number) => req<Exports>("GET", `/api/runs/${id}/exports`),
  fileUrl: (id: number, file: string) => `/api/runs/${id}/files/${file.replace(/^exports\//, "")}`,
  card: (id: number) => req<string>("GET", `/api/runs/${id}/card`),
  saveCard: (id: number, fields: Partial<CardFields>) => req<unknown>("PUT", `/api/runs/${id}/card`, { fields }),
  predict: (id: number, inputs: unknown[], top_k = 3, threshold?: number) =>
    req<{ predictions: { label?: string; labels?: string[]; clarify?: boolean; value?: number; confidence?: number; top?: { label: string; p: number }[] }[] }>("POST", `/api/runs/${id}/predict`, { inputs, top_k, threshold }),
  sweep: (pid: string, trials: number, space?: Record<string, SpaceItem>, max_minutes_per_trial?: number) =>
    req<JobRef>("POST", `/api/pipelines/${pid}/sweep`, { trials, space, max_minutes_per_trial }),
  voices: () => req<{ voices: VoiceInfo[]; default: string; ready: boolean }>("GET", "/api/speech/voices"),
  speak: (text: string, voice: string) => req<Blob>("POST", "/api/speech", { text, voice }),
  course: () => req<Outline>("GET", "/api/course"),
  lesson: (id: string) => req<Lesson>("GET", `/api/course/${id}`),
  practice: (lesson: string, step: number) => req<{ id: string; dataset_id: string; created: boolean; run: number | null }>("POST", `/api/course/practice?lesson=${encodeURIComponent(lesson)}&step=${step}`),
  sweepSpace: (pid: string) => req<Record<string, SpaceItem>>("GET", `/api/pipelines/${pid}/sweep-space`),
  repeat: (pid: string, seeds: number, folds: number) => req<JobRef>("POST", `/api/pipelines/${pid}/repeat`, { seeds, folds }),
  evaluateOn: (id: number, dataset_id: string, split?: string) => req<JobRef>("POST", `/api/runs/${id}/evaluate`, { dataset_id, split }),
  // 0.4: everything an agent can do, on the canvas too
  changes: () => req<Changes>("GET", "/api/changes"),
  activity: (by?: Actor) => req<Activity[]>("GET", `/api/activity?limit=100${by ? `&by=${by}` : ""}`),
  guideUrl: (topic?: string) => `/api/guide${topic ? `?topic=${topic}` : ""}`,
  restrictAgents: (restricted: boolean) => req<{ agents_restricted: boolean }>("PUT", "/api/settings/agents", { restricted }),
  plugin: (name: string) => req<Plugin & { code: string }>("GET", `/api/plugins/${encodeURIComponent(name)}`),
  savePlugin: (name: string, code: string) => req<Plugin>("PUT", `/api/plugins/${encodeURIComponent(name)}`, { code }),
  deletePlugin: (name: string) => req<{ deleted: string }>("DELETE", `/api/plugins/${encodeURIComponent(name)}`),
  folderRequests: () => req<FolderRequest[]>("GET", "/api/folders?status=pending"),
  decideFolder: (id: number, approve: boolean) => req<FolderRequest>("POST", `/api/folders/${id}`, { approve }),
  drafts: () => req<Draft[]>("GET", "/api/drafts"),
  writeRows: (draft: string, split: string, rows: Record<string, unknown>[]) => req<Draft>("POST", `/api/drafts/${encodeURIComponent(draft)}`, { split, rows }),
  finalizeDraft: (draft: string, about: { name?: string; description?: string; license?: string; synthetic?: boolean }) =>
    req<Manifest>("POST", `/api/drafts/${encodeURIComponent(draft)}/finalize`, about),
  deleteDraft: (draft: string) => req<unknown>("DELETE", `/api/drafts/${encodeURIComponent(draft)}`),
  correct: (id: string, changes: Correction[], target: string) => req<{ id: string; rows: number }>("POST", `/api/datasets/${id}/correct`, { changes, target }),
  errors: (id: number, q: Record<string, string | number | boolean | undefined>) =>
    req<ErrorPage>("GET", `/api/runs/${id}/errors?${new URLSearchParams(Object.entries(q).filter(([, v]) => v !== undefined && v !== "").map(([k, v]) => [k, String(v)]))}`),
  compare: (a: number, b: number, set: string) => req<Comparison>("GET", `/api/compare?a=${a}&b=${b}&set=${encodeURIComponent(set)}`),
  deleteRun: (id: number) => req<unknown>("DELETE", `/api/runs/${id}`),
  resumeRun: (id: number, epochs?: number) => req<Run>("POST", `/api/runs/${id}/resume`, { epochs }),
  applyRun: (id: number, pipeline_id?: string) => req<Pipeline>("POST", `/api/runs/${id}/apply`, { pipeline_id }),
  annotateRun: (id: number, body: { notes?: string; starred?: boolean }) => req<unknown>("PUT", `/api/runs/${id}/notes`, body),
  log: (kind: "run" | "job", id: string | number) => req<{ total_lines: number; log: string; error: string | null }>("GET", `/api/logs/${kind}/${id}?lines=400`),
  runFiles: (id: number) => req<{ name: string; bytes: number }[]>("GET", `/api/runs/${id}/list`),
  runFileUrl: (id: number, name: string) => `/api/runs/${id}/download/${name.split("/").map(encodeURIComponent).join("/")}`,
  predictDataset: (id: number, body: { dataset_id?: string; split?: string; path?: string; format: string; threshold?: number }) =>
    req<JobRef>("POST", `/api/runs/${id}/predict-dataset`, body),
  releases: () => req<Release[]>("GET", "/api/releases"),
  release: (model: string, body: { run_id: number; stage: Release["stage"]; notes: string; force?: boolean }) =>
    req<Release>("POST", `/api/releases/${encodeURIComponent(model)}`, body),
  rollback: (model: string) => req<Release>("POST", `/api/releases/${encodeURIComponent(model)}/rollback`, {}),
  backups: () => req<Backup[]>("GET", "/api/backups"),
  backup: (only: { datasets?: string[]; pipelines?: string[]; runs?: number[] } = {}) => req<JobRef>("POST", "/api/backups", only),
  backupUrl: (name: string) => `/api/backups/${encodeURIComponent(name)}`,
  uploadBackup: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return req<{ backup: string }>("POST", "/api/backups/upload", fd);
  },
  restoreBackup: (name: string) => req<JobRef>("POST", `/api/backups/${encodeURIComponent(name)}/restore`),
  deleteBackup: (name: string) => req<unknown>("DELETE", `/api/backups/${encodeURIComponent(name)}`),
};

/** Wait for a job, calling onTick with each update. Resolves with the finished job. */
export async function followJob(id: string, onTick?: (j: Job) => void): Promise<Job> {
  for (;;) {
    let j: Job;
    try { j = await api.job(id, 5); } catch (e) {
      if (!passing(e)) throw e;
      await sleep(2000); // the job goes on without us
      continue;
    }
    onTick?.(j);
    if (!["queued", "running"].includes(j.status)) return j;
  }
}

export const FINAL: RunStatus[] = ["done", "failed", "stopped", "cancelled", "interrupted"];

// ---------- formatting ----------
export const when = (t: string | null | undefined) => (t ? t.replace("T", " ").slice(0, 16) : "–");
export const WHO: Record<Actor, string> = { person: "Person", agent: "Agent", msmf: "MSMF" };
export const fmt = (n: number | null | undefined, digits = 0) =>
  n == null || Number.isNaN(n) ? "–" : n.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits });
export const pct = (n: number | null | undefined, digits = 1) => (n == null ? "–" : `${(n * 100).toFixed(digits)}%`);
export const compact = (n: number) =>
  n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}k` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : `${n}`;
export const duration = (s: number | null | undefined) => {
  if (s == null) return "–";
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)} s`;
  const m = Math.floor(s / 60), r = Math.round(s % 60);
  return m < 60 ? `${m} min ${r} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
};
