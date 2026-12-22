import { create } from "zustand";
import {
  api, ApiError, FINAL, followJob, listenForServer, passing, type Config, type DatasetSummary, type DryRun, type EvalBundle, type Estimate, type Exports, type Job, type JobRef,
  type Layer, type Manifest, type Pipeline, type Run, type RunEvent, type RunSummary, type SystemInfo, type Template,
  type Changes,
} from "./api";
import { merge3, same } from "./merge";

export type NodeId = "data" | "fields" | "split" | "features" | "layers" | "output" | "trainer" | "evaluator" | "export";
export type DrawerTab = "data" | "training" | "evaluation" | "errors" | "runs" | "releases" | "card" | "jobs" | "activity" | "workspace";

/** Starting points per model family, matching TEMPLATE_DEFAULTS in msmf/models/spec.py. */
export const TEMPLATE_TRAIN: Record<Template, Partial<Config["train"]>> = {
  linear: { lr: 1e-3, batch_size: 128, epochs: 30, patience: 4, warmup: 0.05 },
  mlp: { lr: 3e-4, batch_size: 128, epochs: 20, patience: 3, warmup: 0.05 },
  textcnn: { lr: 1e-3, batch_size: 64, epochs: 15, patience: 3, warmup: 0.05 },
  transformer: { lr: 3e-5, batch_size: 32, epochs: 5, patience: 2, warmup: 0.1 },
  image: { lr: 3e-4, batch_size: 64, epochs: 15, patience: 3, warmup: 0.05 },
  plugin: { lr: 3e-4, batch_size: 128, epochs: 20, patience: 3, warmup: 0.05 },
};
export const TEMPLATE_NAME: Record<Template, string> = {
  linear: "Linear", mlp: "Dense network", textcnn: "Text CNN", transformer: "Transformer fine-tune", image: "Image CNN", plugin: "Custom plugin",
};
export const isDense = (t: Template | undefined) => t === "linear" || t === "mlp";
/** Models that read the feature block (TF-IDF or embeddings) rather than raw text or images. */
export const usesFeatures = (t: Template | undefined) => isDense(t) || t === "plugin";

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
  /** false while the server does not answer. */
  online: boolean;
  ready: boolean;
  error: string | null;
  system: SystemInfo | null;
  pipelines: Pipeline[];
  /** The pipeline as last saved. `config` holds the edits on screen. */
  pipeline: Pipeline | null;
  /** Settings changed here and by someone else at the same time, to different values. */
  conflict: { theirs: Pipeline; merged: Config; paths: string[] } | null;
  past: Config[];
  future: Config[];
  changes: Changes | null;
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
  undo: () => void;
  /** Give up edits that the server refuses, and go back to what is saved. */
  revert: () => void;
  redo: () => void;
  openPipeline: (id: string) => Promise<void>;
  newPipeline: (name: string, copy: boolean) => Promise<void>;
  deletePipeline: (id: string) => Promise<void>;
  /** Show a pipeline document that the server just returned (restored, or changed by applying a run). */
  adopt: (doc: Pipeline) => Promise<void>;
  resolveConflict: (keep: "mine" | "theirs") => void;
  /** Save pending edits now, before something that reads the saved pipeline. */
  flush: () => Promise<void>;
  refreshRuns: () => Promise<void>;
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
let saving: Promise<void> | null = null;
let polling = false;
let lastEdit = 0;

/** Edits the server does not have yet. They outlive a reload, a crash of the page and a server that is away. */
const UNSAVED = "msmf.unsaved";
interface Unsaved { id: string; base: Config; config: Config; layout: State["layout"] }
const keepUnsaved = (u: Unsaved | null) => { try { if (u) localStorage.setItem(UNSAVED, JSON.stringify(u)); else localStorage.removeItem(UNSAVED); } catch { /* private window, or no room */ } };
const readUnsaved = (): Unsaved | null => {
  try {
    const u = JSON.parse(localStorage.getItem(UNSAVED) ?? "null") as Unsaved | null;
    return u && typeof u.id === "string" && [u.base, u.config].every((c) => c?.model && c.train && c.fields && c.evaluate && c.features) ? u : null;
  } catch { return null; }
};
let retryTimer: number | undefined;
let retryIn = 2000;

const LAST = "msmf.pipeline";
const remember = (id: string) => { try { localStorage.setItem(LAST, id); } catch { /* private window */ } };
const remembered = () => { try { return localStorage.getItem(LAST); } catch { return null; } };

export const useStore = create<State>((set, get) => {
  listenForServer((online) => { if (get().online !== online) set({ online }); });

  const scheduleSave = () => {
    set({ saveState: "unsaved" });
    const { pipeline, config, layout } = get();
    if (pipeline && config) keepUnsaved({ id: pipeline.id, base: pipeline.config, config, layout: movedOnly(layout) });
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => void save(), 600);
  };

  const save = async (): Promise<void> => {
    window.clearTimeout(saveTimer);
    window.clearTimeout(retryTimer);
    if (saving) { await saving; if (get().saveState === "saved") return; }
    const { pipeline, config, layout, conflict } = get();
    if (!pipeline || !config || conflict) return;
    const work = (async () => {
      set({ saveState: "saving" });
      try {
        const doc = await api.savePipeline(pipeline.id, config, movedOnly(layout), pipeline.revision);
        if (get().pipeline?.id !== doc.id) return;
        set((s) => ({ pipeline: doc, pipelines: s.pipelines.map((p) => (p.id === doc.id ? doc : p)) }));
        retryIn = 2000;
        if (get().config === config && get().layout === layout) { keepUnsaved(null); set({ saveState: "saved" }); }
        else scheduleSave(); // edited while saving
      } catch (e) {
        if (get().pipeline?.id !== pipeline.id) return;
        if (e instanceof ApiError && e.status === 409 && e.current) return meet(e.current);
        set({ saveState: "error" });
        if (passing(e)) { // keep trying until the server is back
          retryTimer = window.setTimeout(() => void save(), retryIn);
          retryIn = Math.min(retryIn * 1.5, 15_000);
        }
        if (get().online) get().notify(`Could not save the pipeline: ${(e as Error).message}`, "error");
      }
    })();
    saving = work;
    await work;
    if (saving === work) saving = null;
  };

  /** Someone else saved this pipeline. Bring their change in, and keep the edits made here. */
  const meet = (theirs: Pipeline) => {
    const { pipeline, config } = get();
    if (!pipeline || !config || pipeline.id !== theirs.id) return;
    const who = theirs.updated_by === "agent" ? "An agent" : "Someone else";
    const { merged, clashes } = merge3(pipeline.config, config, theirs.config);
    if (clashes.length) return set({ conflict: { theirs, merged, paths: clashes }, saveState: "unsaved" });
    const mineToo = !same(merged, theirs.config);
    set({ pipeline: theirs, config: merged, past: [], future: [], dryrun: null, saveState: mineToo ? "unsaved" : "saved" });
    get().notify(`${who} changed this pipeline. ${mineToo ? "Your edits were kept and merged with theirs." : "It is up to date."}`);
    if (mineToo) scheduleSave();
    scheduleEstimate();
    void syncManifest();
  };

  const syncManifest = async () => {
    const id = get().config?.dataset_id ?? null;
    if (id === (get().manifest?.id ?? null)) return;
    const m = id ? await api.dataset(id).catch(() => null) : null;
    if ((get().config?.dataset_id ?? null) === id) set({ manifest: m });
  };

  /** The blocks and the drawer show runs of the open pipeline, so opening one brings up its own latest run, or none. */
  const showLatestRun = async (tab?: DrawerTab) => {
    const pid = get().pipeline?.id;
    const latest = get().runs.find((r) => r.pipeline_id === pid);
    if (latest) return get().openRun(latest.id, tab);
    socket?.close();
    window.clearInterval(pollTimer);
    set({ activeRun: null, events: [], evaluation: null, exports: null });
  };

  const show = async (doc: Pipeline) => {
    remember(doc.id);
    window.clearTimeout(saveTimer);
    window.clearTimeout(retryTimer);
    set({ pipeline: doc, config: doc.config, layout: { ...DEFAULT_LAYOUT, ...doc.layout }, saveState: "saved", conflict: null, past: [], future: [],
          estimate: null, estimateError: null, dryrun: null });
    await syncManifest();
    set({ selected: get().manifest ? "layers" : "data" });
    scheduleEstimate();
    await showLatestRun();
  };

  /** Notice what agents, other tabs and other MSMF processes did. */
  const poll = async () => {
    if (polling) return;
    polling = true;
    try {
      const now = await api.changes();
      const was = get().changes;
      if (!was) return set({ changes: now });
      if (now.pipelines !== was.pipelines) {
        const pipelines = await api.pipelines();
        set({ pipelines });
        const open = get().pipeline;
        const mine = pipelines.find((p) => p.id === open?.id);
        if (open && !mine) {
          get().notify(`${open.name} was deleted. You can bring it back from the pipeline menu.`, "error");
          await show(pipelines[0]);
        } else if (open && mine && mine.revision > open.revision && !saving && !get().conflict) meet(mine);
      }
      if (now.datasets !== was.datasets) await get().refreshDatasets();
      if (now.runs !== was.runs) await get().refreshRuns();
      if (now.folders !== was.folders) set({ system: await api.system() });
      set({ changes: now }); // only now, so that anything that failed above is looked at again
    } catch { /* server restarting */ } finally { polling = false; }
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
    let got;
    try { got = await Promise.all([api.run(id), api.runs(), api.system()]); } catch (e) {
      if (passing(e) && get().activeRun?.id === id) window.setTimeout(() => void finishRun(id), 3000);
      return;
    }
    const [run, runs, system] = got;
    if (get().activeRun?.id !== id) return set({ runs, system });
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
    let next = since, over = false;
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
      if (data.final) { over = true; void finishRun(id); }
    };
    ws.onclose = () => {
      // The connection dropped before the run ended, or never opened: ask for news instead.
      if (over || socket !== ws) return;
      socket = null;
      let asking = false;
      pollTimer = window.setInterval(async () => {
        if (get().activeRun?.id !== id) return window.clearInterval(pollTimer);
        if (asking) return;
        asking = true;
        let r;
        try { r = await api.events(id, next); } catch { return; /* asked again in a second */ } finally { asking = false; }
        if (get().activeRun?.id !== id) return;
        next = r.next;
        ingest(r.events);
        if (FINAL.includes(r.status)) {
          window.clearInterval(pollTimer);
          void finishRun(id);
        }
      }, 1000);
    };
  };

  /** Opening something else now would lose edits. */
  const stay = () => {
    if (get().conflict) throw new Error("First choose which version of this pipeline to keep.");
    if (get().saveState !== "saved") throw new Error(get().online ? "This pipeline has a change that could not be saved. Undo it first." : "MSMF is not answering, and this pipeline has unsaved changes. Try again once it is back.");
  };

  return {
    online: true, ready: false, error: null, system: null, pipelines: [], conflict: null, past: [], future: [], changes: null, pipeline: null, config: null, layout: {}, saveState: "saved", selected: "layers",
    datasets: [], manifest: null, estimate: null, estimateError: null, dryrun: null, dryrunBusy: false,
    runs: [], activeRun: null, events: [], evaluation: null, drawerOpen: false, drawerTab: "training", reportSet: "test", toast: null,
    jobs: [], exports: null,

    init: async () => {
      if (started) return;
      started = true;
      try {
        const [system, pipelines, datasets, runs, jobs] = await Promise.all([api.system(), api.pipelines(), api.datasets(), api.runs(), api.jobs().catch(() => [])]);
        const kept = readUnsaved();
        const pipeline = pipelines.find((p) => p.id === (kept?.id ?? remembered())) ?? pipelines.find((p) => p.id === remembered()) ?? pipelines[0];
        let manifest: Manifest | null = null;
        if (pipeline.config.dataset_id) manifest = await api.dataset(pipeline.config.dataset_id).catch(() => null);
        set({ system, pipelines, pipeline, config: pipeline.config, layout: { ...DEFAULT_LAYOUT, ...pipeline.layout }, datasets, runs, jobs, manifest, ready: true, error: null,
              selected: manifest ? "layers" : "data" });
        if (kept?.id === pipeline.id && !same(kept.base, kept.config)) {
          const { merged } = merge3(kept.base, kept.config, pipeline.config);
          if (!same(merged, pipeline.config)) {
            set({ config: merged, past: [pipeline.config] });
            scheduleSave();
            get().notify("Brought back changes that were not saved yet.");
          }
        } else keepUnsaved(null);
        void syncManifest();
        scheduleEstimate();
        const latest = runs.find((r) => r.pipeline_id === pipeline.id);
        await showLatestRun(latest?.status === "running" || latest?.status === "queued" ? "training" : "evaluation").catch(() => undefined);
        if (latest && (latest.status === "running" || latest.status === "queued")) set({ drawerOpen: true });
        window.setInterval(async () => {
          try { set({ system: await api.system() }); } catch { /* server restarting */ }
          void get().refreshJobs();
        }, 3000);
        void poll();
        window.setInterval(() => void poll(), 2000);
      } catch (e) {
        started = false;
        set({ error: (e as Error).message });
        window.setTimeout(() => void get().init(), 3000);
      }
    },

    setConfig: (fn) => {
      const cfg = get().config;
      if (!cfg) return;
      const next = structuredClone(cfg);
      fn(next);
      // Typing in one box is one step to undo, not one per key.
      const quick = Date.now() - lastEdit < 700 && get().past.length > 0;
      lastEdit = Date.now();
      set((s) => ({ config: next, dryrun: null, past: quick ? s.past : [...s.past.slice(-49), cfg], future: [] }));
      scheduleSave();
      scheduleEstimate();
    },

    undo: () => {
      const { past, config, future } = get();
      if (!past.length || !config) return;
      lastEdit = 0;
      set({ config: past[past.length - 1], past: past.slice(0, -1), future: [config, ...future], dryrun: null });
      scheduleSave(); scheduleEstimate(); void syncManifest();
    },

    revert: () => {
      const { pipeline, config, past } = get();
      if (!pipeline || !config) return;
      window.clearTimeout(saveTimer); window.clearTimeout(retryTimer);
      keepUnsaved(null);
      set({ config: pipeline.config, layout: { ...DEFAULT_LAYOUT, ...pipeline.layout }, past: [...past, config], future: [], saveState: "saved", dryrun: null });
      scheduleEstimate(); void syncManifest();
    },

    redo: () => {
      const { past, config, future } = get();
      if (!future.length || !config) return;
      lastEdit = 0;
      set({ config: future[0], past: [...past, config], future: future.slice(1), dryrun: null });
      scheduleSave(); scheduleEstimate(); void syncManifest();
    },

    flush: async () => { if (get().saveState !== "saved") await save(); },

    openPipeline: async (id) => {
      await get().flush();
      stay();
      await show(await api.pipeline(id));
    },

    newPipeline: async (name, copy) => {
      await get().flush();
      stay();
      const doc = await api.createPipeline(name, copy ? get().config ?? undefined : undefined);
      set((s) => ({ pipelines: [doc, ...s.pipelines] }));
      await show(doc);
    },

    deletePipeline: async (id) => {
      await api.deletePipeline(id);
      if (get().pipeline?.id === id) { window.clearTimeout(saveTimer); keepUnsaved(null); }
      const pipelines = await api.pipelines();
      set({ pipelines });
      if (get().pipeline?.id === id) await show(pipelines[0]);
    },

    adopt: async (doc) => {
      set({ pipelines: await api.pipelines() });
      await show(doc);
    },

    resolveConflict: (keep) => {
      const c = get().conflict;
      if (!c) return;
      if (keep === "theirs") {
        set({ conflict: null, pipeline: c.theirs, config: c.theirs.config, past: [], future: [], saveState: "saved" });
      } else {
        set({ conflict: null, pipeline: c.theirs, config: c.merged, past: [], future: [], saveState: "unsaved" });
        scheduleSave();
      }
      scheduleEstimate();
      void syncManifest();
    },

    refreshRuns: async () => {
      const known = new Set(get().runs.map((r) => r.id));
      const runs = await api.runs();
      set({ runs });
      // A run an agent or another tab started here is followed live, unless you are reading a report or watching a run.
      const fresh = runs.find((r) => !known.has(r.id) && r.pipeline_id === get().pipeline?.id && !FINAL.includes(r.status));
      const at = get();
      if (fresh && (!at.activeRun || (FINAL.includes(at.activeRun.status) && (!at.drawerOpen || at.drawerTab === "training")))) return at.openRun(fresh.id, "training");
      const open = get().activeRun;
      const now = open && runs.find((r) => r.id === open.id);
      if (open && now && FINAL.includes(now.status) && !FINAL.includes(open.status)) { set({ activeRun: { ...open, status: now.status } }); await finishRun(open.id); }
      else if (open && !now) { socket?.close(); set({ activeRun: null, events: [], evaluation: null, exports: null }); }
      else if (open && now && FINAL.includes(open.status) && !FINAL.includes(now.status)) await get().openRun(open.id); // resumed by an agent
      else if (open && now) set({ activeRun: { ...open, notes: now.notes, starred: now.starred } });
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
      await get().flush();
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
      if (!(usesFeatures(was) && usesFeatures(t))) Object.assign(c.train, TEMPLATE_TRAIN[t]);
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
