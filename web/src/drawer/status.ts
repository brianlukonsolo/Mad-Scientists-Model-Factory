import type { JobStatus, RunStatus } from "../api";

type Look = { kind: "ok" | "warn" | "bad" | "muted" | "run"; label: string };
export const STATUS: Record<RunStatus, Look> = {
  queued: { kind: "muted", label: "Queued" }, running: { kind: "run", label: "Training" }, done: { kind: "ok", label: "Done" },
  failed: { kind: "bad", label: "Failed" }, stopped: { kind: "warn", label: "Stopped" }, cancelled: { kind: "muted", label: "Cancelled" },
  interrupted: { kind: "bad", label: "Interrupted" },
};
export const JOB: Record<JobStatus, Look> = {
  queued: { kind: "muted", label: "Queued" }, running: { kind: "run", label: "Working" }, done: { kind: "ok", label: "Done" },
  failed: { kind: "bad", label: "Failed" }, cancelled: { kind: "muted", label: "Cancelled" }, interrupted: { kind: "bad", label: "Interrupted" },
};
