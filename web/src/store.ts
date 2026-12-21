import { create } from "zustand";
import {
  api, ApiError, FINAL, followJob, type Config, type DatasetSummary, type DryRun, type EvalBundle, type Estimate, type Exports, type Job, type JobRef,
  type Layer, type Manifest, type Pipeline, type Run, type RunEvent, type RunSummary, type SystemInfo, type Template,
} from "./api";

export type NodeId = "data" | "fields" | "split" | "features" | "layers" | "output" | "trainer" | "evaluator" | "export";
export type DrawerTab = "training" | "evaluation" | "runs" | "card" | "jobs";

/** Starting points per model family, matching TEMPLATE_DEFAULTS in msmf/models/spec.py. */
export const TEMPLATE_TRAIN: Record<Template, Partial<Config["train"]>> = {
  linear: { lr: 1e-3, batch_size: 128, epochs: 30, patience: 4, warmup: 0.05 },
  mlp: { lr: 3e-4, batch_size: 128, epochs: 20, patience: 3, warmup: 0.05 },
  textcnn: { lr: 1e-3, batch_size: 64, epochs: 15, patience: 3, warmup: 0.05 },
  transformer: { lr: 3e-5, batch_size: 32, epochs: 5, patience: 2, warmup: 0.1 },
  image: { lr: 3e-4, batch_size: 64, epochs: 15, patience: 3, warmup: 0.05 },
};
export const TEMPLATE_NAME: Record<Template, string> = {
  linear: "Linear", mlp: "Dense network", textcnn: "Text CNN", transformer: "Transformer fine-tune", image: "Image CNN",
};
export const isDense = (t: Template | undefined) => t === "linear" || t === "mlp";

export const DEFAULT_LAYOUT: Record<NodeId, { x: number; y: number }> = {
  data: { x: 0, y: 0 }, fields: { x: 413, y: 0 }, split: { x: 826, y: 0 },
  features: { x: 0, y: 268 }, layers: { x: 366, y: 232 }, output: { x: 872, y: 268 },
  trainer: { x: 0, y: 560 }, evaluator: { x: 413, y: 560 }, export: { x: 858, y: 560 },
};

/** Only positions the user moved are saved, so better defaults reach old pipelines. */
function movedOnly(layout: Record<string, { x: number; y: number }>) {
  const out: Record<string, { x: number; y: number }> = {};
  for (const [k, v] of Object.entries(layout)) {
    const d = DEFAULT_LAYOUT[k as NodeId];
    if (!d || Math.abs(d.x - v.x) > 1 || Math.abs(d.y - v.y) > 1) out[k] = v;
  }
  return out;
}

export const PRESETS: Record<string, number[]> = { Tiny: [128], Small: [256, 128], Medium: [512, 256, 128], Large: [1024, 512, 256, 128] };

export function funnel(first: number, count: number): number[] {
  const out: number[] = [];
  let u = first;
  for (let i = 0; i < count; i++) { out.push(Math.max(16, Math.round(u))); u /= 2; }
  return out;
}

export function layerShape(hidden: Layer[]): "funnel" | "constant" | "custom" {
  if (hidden.length < 2) return "funnel";
  const u = hidden.map((l) => l.units);
  if (u.every((x) => x === u[0])) return "constant";
  const f = funnel(u[0], u.length);
  return f.every((x, i) => x === u[i]) ? "funnel" : "custom";
}

interface State {
  ready: boolean;
  error: string | null;
  system: SystemInfo | null;
  pipeline: Pipeline | null;
  config: Config | null;
  layout: Record<string, { x: number; y: number }>;
  saveState: "saved" | "saving" | "unsaved" | "error";
  selected: NodeId;
  datasets: DatasetSummary[];
  manifest: Manifest | null;
  estimate: Estimate | null;
  estimateError: string | null;
  dryrun: DryRun | null;
  dryrunBusy: boolean;
  runs: RunSummary[];
  activeRun: Run | null;
  events: RunEvent[];
  evaluation: EvalBundle | null;
  drawerOpen: boolean;
  drawerTab: DrawerTab;
  reportSet: string;
  toast: { text: string; kind: "info" | "error" } | null;
  jobs: Job[];
  exports: Exports | null;

  init: () => Promise<void>;
  setConfig: (fn: (c: Config) => void) => void;
  setLayout: (id: string, pos: { x: number; y: number }) => void;
  resetLayout: () => void;
  select: (id: NodeId) => void;
  useDataset: (m: Manifest) => void;
  refreshDatasets: () => Promise<void>;
  checkShapes: () => Promise<void>;
  startRun: () => Promise<void>;
  stopRun: () => Promise<void>;
  openRun: (id: number, tab?: DrawerTab) => Promise<void>;
  setDrawer: (open: boolean, tab?: DrawerTab) => void;
  setReportSet: (s: string) => void;
  notify: (text: string, kind?: "info" | "error") => void;
  setTemplate: (t: Template) => void;
  refreshJobs: () => Promise<void>;
  /** Follow a background job; resolves with the finished job and refreshes the jobs list. */
  track: (ref: JobRef) => Promise<Job>;
  refreshExports: () => Promise<void>;
}

let saveTimer: number | undefined;
let estimateTimer: number | undefined;
let estimateSeq = 0;
let socket: WebSocket | null = null;
let pollTimer: number | undefined;
let toastTimer: number | undefined;
let started = false;
let tick = 0;

export const useStore = create<State>((set, get) => {
  const scheduleSave = () => {
    set({ saveState: "unsaved" });
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(async () => {
      const { pipeline, config, layout } = get();
      if (!pipeline || !config) return;
      set({ saveState: "saving" });
      try {
        const doc = await api.savePipeline(pipeline.id, config, movedOnly(layout));
        set({ pipeline: doc, saveState: "saved" });
      } catch (e) {
        set({ saveState: "error" });
        get().notify(`Could not save the pipeline: ${(e as Error).message}`, "error");
      }
    }, 600);
  };

  const scheduleEstimate = () => {
    window.clearTimeout(estimateTimer);
    estimateTimer = window.setTimeout(async () => {
      const cfg = get().config;
      if (!cfg) return;
      const seq = ++estimateSeq;
      try {
        const est = await api.estimate(cfg);
        if (seq === estimateSeq) set({ estimate: est, estimateError: null });
      } catch (e) {
        if (seq === estimateSeq) set({ estimateError: (e as Error).message });
      }
    }, 200);
  };

  const ingest = (evs: RunEvent[]) => {
    if (!evs.length) return;
    set((s) => ({ events: s.events.concat(evs) }));
  };

  const finishRun = async (id: number) => {
    const [run, runs, system] = await Promise.all([api.run(id), api.runs(), api.system()]);
    set({ activeRun: run, runs, system, exports: null });
    scheduleEstimate(); // a finished run knows the exact feature width
    if (run.status === "done" || run.status === "stopped") {
      try {
        const ev = await api.evaluation(id);
        const sets = Object.keys(ev.sets);
        set({ evaluation: ev, reportSet: sets.includes("test") ? "test" : sets[0] ?? "test" });
      } catch { /* no evaluation written */ }
      void get().refreshExports();
    }
  };

  const follow = (id: number, since: number) => {
    socket?.close();
    window.clearInterval(pollTimer);
    let next = since;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/runs/${id}?since=${since}`);
    socket = ws;
    ws.onmessage = (m) => {
      if (get().activeRun?.id !== id) return;
      const data = JSON.parse(m.data) as { events: RunEvent[]; next: number; final?: string };
      next = data.next;
      ingest(data.events);
      const st = data.events.filter((e) => e.type === "status").pop();
      if (st && st.type === "status") set((s) => (s.activeRun ? { activeRun: { ...s.activeRun, status: st.status, error: st.error } } : {}));
      if (data.final) void finishRun(id);
    };
    ws.onerror = () => {
      // Fall back to polling when the socket cannot connect.
      ws.close();
      if (socket !== ws) return;
      socket = null;
      pollTimer = window.setInterval(async () => {
        if (get().activeRun?.id !== id) return window.clearInterval(pollTimer);
        const r = await api.events(id, next);
        next = r.next;
        ingest(r.events);
        if (FINAL.includes(r.status)) {
          window.clearInterval(pollTimer);
          void finishRun(id);
        }
      }, 1000);
    };
  };

  return {
    ready: false, error: null, system: null, pipeline: null, config: null, layout: {}, saveState: "saved", selected: "layers",
    datasets: [], manifest: null, estimate: null, estimateError: null, dryrun: null, dryrunBusy: false,
    runs: [], activeRun: null, events: [], evaluation: null, drawerOpen: false, drawerTab: "training", reportSet: "test", toast: null,
    jobs: [], exports: null,

    init: async () => {
      if (started) return;
      started = true;
      try {
        const [system, pipelines, datasets, runs, jobs] = await Promise.all([api.system(), api.pipelines(), api.datasets(), api.runs(), api.jobs().catch(() => [])]);
        const pipeline = pipelines[0];
        let manifest: Manifest | null = null;
        if (pipeline.config.dataset_id) manifest = await api.dataset(pipeline.config.dataset_id).catch(() => null);
        set({ system, pipeline, config: pipeline.config, layout: { ...DEFAULT_LAYOUT, ...pipeline.layout }, datasets, runs, jobs, manifest, ready: true,
              selected: manifest ? "layers" : "data" });
        scheduleEstimate();
        const latest = runs[0];
        if (latest) await get().openRun(latest.id, latest.status === "running" || latest.status === "queued" ? "training" : "evaluation");
        if (latest && (latest.status === "running" || latest.status === "queued")) set({ drawerOpen: true });
        window.setInterval(async () => {
          try { set({ system: await api.system() }); } catch { /* server restarting */ }
          // Agents start jobs over MCP too, so keep the list fresh while anything is working.
          if (get().jobs.some((j) => j.status === "queued" || j.status === "running") || ++tick % 10 === 0) void get().refreshJobs();
        }, 3000);
      } catch (e) {
        set({ error: e instanceof ApiError ? e.message : `Cannot reach the MSMF server. Start it with "msmf up". (${(e as Error).message})` });
      }
    },

    setConfig: (fn) => {
      const cfg = get().config;
      if (!cfg) return;
      const next = structuredClone(cfg);
      fn(next);
      set({ config: next, dryrun: null });
      scheduleSave();
      scheduleEstimate();
    },

    setLayout: (id, pos) => {
      set((s) => ({ layout: { ...s.layout, [id]: pos } }));
      scheduleSave();
    },

    resetLayout: () => {
      set({ layout: { ...DEFAULT_LAYOUT } });
      scheduleSave();
    },

    select: (id) => set({ selected: id }),

    useDataset: (m) => {
      const cfg = get().config;
      if (!cfg) return;
      const cols = new Set(m.columns.map((c) => c.name));
      const keep = cfg.fields.inputs.length > 0 && cfg.fields.inputs.every((c) => cols.has(c)) && !!cfg.fields.target && cols.has(cfg.fields.target);
      set({ manifest: m });
      get().setConfig((c) => {
        c.dataset_id = m.id;
        if (!keep) {
          c.fields = { inputs: m.suggest.inputs, target: m.suggest.target, slice: m.suggest.slice, group: m.suggest.group, task: "auto" };
        }
        if (!("train" in m.splits)) c.split.mode = "random";
      });
      void get().refreshDatasets();
    },

    refreshDatasets: async () => set({ datasets: await api.datasets() }),

    checkShapes: async () => {
      const cfg = get().config;
      if (!cfg) return;
      set({ dryrunBusy: true, selected: "layers" });
      try {
        const r = await api.dryrun(cfg);
        set({ dryrun: r });
        if (!r.ok) get().notify(r.error ?? "The dry run failed.", "error");
      } catch (e) {
        get().notify((e as Error).message, "error");
      } finally {
        set({ dryrunBusy: false });
      }
    },

    startRun: async () => {
      const { config, pipeline } = get();
      if (!config) return;
      try {
        const run = await api.startRun(config, pipeline?.id ?? null);
        set({ activeRun: run, events: [], evaluation: null, drawerOpen: true, drawerTab: "training", runs: await api.runs() });
        follow(run.id, 0);
      } catch (e) {
        get().notify((e as Error).message, "error");
      }
    },

    stopRun: async () => {
      const run = get().activeRun;
      if (!run) return;
      try {
        const r = await api.stopRun(run.id);
        set({ activeRun: { ...run, ...r } });
        get().notify(run.status === "queued" ? "Removed the run from the queue." : "Stopping after the current step. The best checkpoint so far will still be evaluated.");
      } catch (e) {
        get().notify((e as Error).message, "error");
      }
    },

    openRun: async (id, tab) => {
      const [run, ev] = await Promise.all([api.run(id), api.events(id, 0)]);
      set({ activeRun: run, events: ev.events, evaluation: null, ...(tab ? { drawerTab: tab } : {}) });
      if (FINAL.includes(run.status)) {
        socket?.close();
        await finishRun(id);
      } else follow(id, ev.next);
    },

    setDrawer: (open, tab) => set((s) => ({ drawerOpen: open, drawerTab: tab ?? s.drawerTab })),
    setReportSet: (reportSet) => set({ reportSet }),
    notify: (text, kind = "info") => {
      window.clearTimeout(toastTimer);
      set({ toast: { text, kind } });
      toastTimer = window.setTimeout(() => set({ toast: null }), kind === "error" ? 8000 : 4000);
    },

    setTemplate: (t) => get().setConfig((c) => {
      const was = c.model.template;
      c.model.template = t;
      if (t === "mlp" && !c.model.hidden.length) c.model.hidden = [{ units: 256, activation: "gelu", dropout: 0.1 }];
      // Pretrained families need very different learning rates, so switching family resets the trainer to that family's defaults.
      if (!(isDense(was) && isDense(t))) Object.assign(c.train, TEMPLATE_TRAIN[t]);
    }),

    refreshJobs: async () => {
      try { set({ jobs: await api.jobs() }); } catch { /* server restarting */ }
    },

    track: async (ref) => {
      void get().refreshJobs();
      const upd = (j: Job) => set((s) => ({ jobs: s.jobs.some((x) => x.id === j.id) ? s.jobs.map((x) => (x.id === j.id ? { ...x, ...j } : x)) : [j, ...s.jobs] }));
      const job = await followJob(ref.job_id, upd);
      void get().refreshJobs();
      return job;
    },

    refreshExports: async () => {
      const run = get().activeRun;
      if (!run || !["done", "stopped"].includes(run.status)) return set({ exports: null });
      try { set({ exports: await api.exports(run.id) }); } catch { set({ exports: null }); }
    },
  };
});

// ---------- derived run data ----------
export function deriveRun(events: RunEvent[]) {
  const steps: Extract<RunEvent, { type: "step" }>[] = [];
  const epochs: Extract<RunEvent, { type: "epoch" }>[] = [];
  const notes: { t: number; text: string }[] = [];
  let model: Extract<RunEvent, { type: "model" }> | null = null;
  let plan: Extract<RunEvent, { type: "plan" }> | null = null;
  let gpu: Extract<RunEvent, { type: "gpu" }> | null = null;
  let phase = "Waiting in the queue";
  let start: number | null = null;
  for (const e of events) {
    if (e.type === "step") steps.push(e);
    else if (e.type === "epoch") epochs.push(e);
    else if (e.type === "note") notes.push(e);
    else if (e.type === "model") model = e;
    else if (e.type === "plan") plan = e;
    else if (e.type === "gpu") gpu = e;
    else if (e.type === "phase") phase = e.text;
    else if (e.type === "status" && e.status === "running" && start == null) start = e.t;
  }
  return { steps, epochs, notes, model, plan, gpu, phase, start };
}
