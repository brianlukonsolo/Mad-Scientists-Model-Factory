// Types mirror msmf/models/spec.py and the API responses.

export type Activation = "relu" | "gelu" | "silu" | "tanh";
export interface Layer { units: number; activation: Activation; dropout: number }
export interface Config {
  name: string;
  dataset_id: string | null;
  fields: { inputs: string[]; target: string | null; slice: string | null; group: string | null; task: "auto" | "classification" | "regression" };
  split: { mode: "files" | "random"; dev: number; test: number; seed: number };
  features: { max_features: number; ngram_max: number; min_df: number; max_categories: number };
  model: { template: "linear" | "mlp"; hidden: Layer[]; norm: "none" | "layer" | "batch"; residual: boolean };
  train: {
    lr: number; batch_size: number; epochs: number; patience: number; weight_decay: number; warmup: number;
    label_smoothing: number; class_weights: "balanced" | "none"; device: "auto" | "cuda" | "cpu"; precision: "auto" | "fp32"; seed: number;
  };
  evaluate: { threshold: number };
}
export interface Pipeline { id: string; name: string; config: Config; layout: Record<string, { x: number; y: number }>; updated: string }

export interface Column {
  name: string; kind: "text" | "numeric" | "category" | "complex" | "empty"; missing: number; unique: number; examples: string[];
  stats?: { min: number; max: number; mean: number }; top?: { value: string; count: number }[]; words?: { median: number; max: number };
}
export interface Manifest {
  id: string; name: string; version: number; created: string; source: { kind: "link" | "upload"; path: string | null };
  files: { name: string; split: string; rows: number; bytes: number }[]; skipped?: { name: string; reason: string }[];
  splits: Record<string, number>; extra_sets: Record<string, number>; rows: number; profile_split: string;
  columns: Column[]; suggest: { inputs: string[]; target: string | null; slice: string | null; group: string | null };
}
export type DatasetSummary = Pick<Manifest, "id" | "name" | "version" | "created" | "source" | "splits" | "extra_sets" | "rows" | "skipped">;

export interface LayerRow { name: string; kind: "input" | "hidden" | "output"; units: number; activation?: Activation; dropout?: number; params: number; shape: (number | null)[] }
export interface Estimate {
  ready: boolean; in_dim: number; in_exact: boolean; out_dim: number; task: "classification" | "regression"; train_rows: number | null;
  split: { mode: string; train: number; dev: number; test: number; extra: Record<string, number> } | null;
  layers: LayerRow[]; trainable: number; memory: { weights_mb: number; activations_mb: number; total_gb: number }; warnings: string[];
}
export interface DryRun { ok: boolean; error?: string; device?: string; ms_per_batch?: number; peak_mb?: number | null; epoch_seconds?: number; in_dim: number; in_exact: boolean }
export interface TargetProfile { task: "classification" | "regression"; classes?: { label: string; count: number }[]; stats?: { min: number; max: number; mean: number; std: number }; missing: number }
export interface Check { level: "ok" | "info" | "warn" | "block"; text: string; examples?: string[] }

export interface Gpu { name: string; full_name: string; util: number; mem_used_gb: number; mem_total_gb: number; temp_c?: number; power_w?: number; power_limit_w?: number }
export interface SystemInfo {
  app: string; short: string; version: string; gpu: Gpu | null; versions: Record<string, string | null>;
  workspace: string; workspace_synced: boolean; queue: { running: number | null; queued: number[] };
  allowed_roots: string[]; in_docker: boolean;
}

export type RunStatus = "queued" | "running" | "done" | "failed" | "stopped" | "cancelled" | "interrupted";
export interface SetSummary { n: number; accuracy?: number; macro_f1?: number; correct?: number; mae?: number; rmse?: number; r2?: number | null }
export interface RunSummary {
  id: number; name: string; status: RunStatus; created: string; finished?: string; seconds?: number; dataset_id: string | null; error?: string | null;
  summary?: { task: string; best_epoch: number; epochs_run: number; trainable: number; in_dim: number; out_dim: number; device: string; processor: string; stopped: boolean; sets: Record<string, SetSummary>; latency: Record<string, { p50: number; p95: number }> };
  progress?: { epoch: number; epochs: number; best_epoch: number }; hidden: number[]; template: string; queue_position: number | null;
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

export interface ClassReport {
  task: "classification"; set: string; n: number; labels: string[]; accuracy: number; correct: number; balanced_accuracy: number;
  macro_f1: number; micro_f1: number; weighted_f1: number; log_loss: number | null; top3_accuracy?: number;
  accuracy_ci: [number, number]; macro_f1_ci: [number, number];
  per_class: { label: string; precision: number; recall: number; f1: number; support: number }[];
  confusion: number[][]; confused_pairs: { true: string; pred: string; count: number }[];
  calibration: { ece: number; bins: { lo: number; hi: number; n: number; accuracy: number; confidence: number }[] };
  abstention: { threshold: number; routed: number; right: number; clarified: number; curve: { threshold: number; coverage: number; accuracy: number | null }[] };
  slices?: { name: string; n: number; correct: number; accuracy: number; macro_f1: number }[];
  mistakes: { index: number; text: string | null; true: string; pred: string; confidence: number; slice: string | null }[];
}
export interface RegReport {
  task: "regression"; set: string; n: number; mae: number; rmse: number; r2: number | null; mae_ci: [number, number];
  residuals: { counts: number[]; edges: number[] }; scatter: [number, number][];
  slices?: { name: string; n: number; mae: number }[];
  mistakes: { index: number; text: string | null; true: number; pred: number; error: number }[];
}
export type Report = ClassReport | RegReport;
export interface EvalBundle { sets: Record<string, Report>; latency: Record<string, { p50: number; p95: number; n: number }>; training: { history: unknown[] } | null }

export class ApiError extends Error {}

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* not JSON */ }
    throw new ApiError(msg);
  }
  return r.json() as Promise<T>;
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
  link: (path: string, name?: string) => req<Manifest>("POST", "/api/datasets/link", { path, name }),
  upload: (files: File[], name?: string) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    if (name) fd.append("name", name);
    return req<Manifest>("POST", "/api/datasets/upload", fd);
  },
  preview: (id: string, split?: string) => req<{ split: string; columns: string[]; rows: Record<string, unknown>[] }>("GET", `/api/datasets/${id}/preview${split ? `?split=${split}` : ""}`),
  target: (id: string, column: string) => req<TargetProfile>("GET", `/api/datasets/${id}/target?column=${encodeURIComponent(column)}`),
  checks: (id: string, fields: Config["fields"], split: Config["split"]) => req<Check[]>("POST", `/api/datasets/${id}/checks`, { fields, split }),
  pipelines: () => req<Pipeline[]>("GET", "/api/pipelines"),
  savePipeline: (id: string, config: Config, layout?: Pipeline["layout"]) => req<Pipeline>("PUT", `/api/pipelines/${id}`, { config, layout }),
  estimate: (config: Config) => req<Estimate>("POST", "/api/estimate", config),
  dryrun: (config: Config) => req<DryRun>("POST", "/api/dryrun", config),
  runs: () => req<RunSummary[]>("GET", "/api/runs"),
  run: (id: number) => req<Run>("GET", `/api/runs/${id}`),
  startRun: (config: Config, pipeline_id: string | null) => req<Run>("POST", "/api/runs", { config, pipeline_id }),
  stopRun: (id: number) => req<Run>("POST", `/api/runs/${id}/stop`),
  events: (id: number, since = 0) => req<{ events: RunEvent[]; next: number; status: RunStatus }>("GET", `/api/runs/${id}/events?since=${since}`),
  evaluation: (id: number) => req<EvalBundle>("GET", `/api/runs/${id}/eval`),
};

export const FINAL: RunStatus[] = ["done", "failed", "stopped", "cancelled", "interrupted"];

// ---------- formatting ----------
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
