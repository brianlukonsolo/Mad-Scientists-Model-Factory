import { create } from "zustand";
import { api, type Lesson, type Outline, type Step } from "../api";
import { useStore } from "../store";

const KEY = "msmf-learn";

/** Where the reader is in the course. It lives in this browser, because it belongs to the person and not to the workspace. */
interface Saved {
  done: Record<string, true>;
  answers: Record<string, number>;
  last: string | null;
  /** null until the reader has chosen between guided learning and only reading. */
  guided: boolean | null;
  guide: Guide | null;
}
export interface Guide { lesson: string; title: string; steps: Step[]; at: number; pid: string; from: string | null; baseRun: number }

interface Learn extends Saved {
  /** "" is the course overview, null means that the canvas is showing. */
  page: string | null;
  outline: Outline | null;
  error: string | null;
  open: (page: string | null) => void;
  load: () => Promise<void>;
  finish: (id: string, done: boolean) => void;
  answer: (id: string, choice: number) => void;
  setGuided: (on: boolean) => void;
  start: (l: Lesson) => Promise<void>;
  goTo: (at: number) => void;
  leave: (back: "lesson" | "canvas") => Promise<void>;
}

const fresh: Saved = { done: {}, answers: {}, last: null, guided: null, guide: null };
function read(): Saved {
  try { return { ...fresh, ...JSON.parse(localStorage.getItem(KEY) ?? "{}") }; } catch { return fresh; }
}
const pageOf = (hash: string) => { const m = /^#learn(?:\/([\w-]+))?$/.exec(hash); return m ? m[1] ?? "" : null; };
const latestRun = () => Math.max(0, ...useStore.getState().runs.map((r) => r.id));

export const useLearn = create<Learn>((set, get) => {
  const keep = (patch: Partial<Saved>) => {
    set(patch);
    const { done, answers, last, guided, guide } = get();
    try { localStorage.setItem(KEY, JSON.stringify({ done, answers, last, guided, guide })); } catch { /* private window */ }
  };
  window.addEventListener("hashchange", () => set({ page: pageOf(location.hash) }));
  return {
    ...read(), page: pageOf(location.hash), outline: null, error: null,
    open: (page) => {
      if (page) keep({ last: page });
      if (page === null) { history.pushState(null, "", location.pathname + location.search); set({ page: null }); } else location.hash = page ? `learn/${page}` : "learn";
    },
    load: async () => {
      if (get().outline) return;
      try { set({ outline: await api.course(), error: null }); } catch (e) { set({ error: (e as Error).message }); }
    },
    finish: (id, yes) => { const done = { ...get().done }; if (yes) done[id] = true; else delete done[id]; keep({ done }); },
    answer: (id, choice) => keep({ answers: { ...get().answers, [id]: choice } }),
    setGuided: (guided) => keep({ guided }),
    start: async (l) => {
      const steps = l.blocks.flatMap((b) => (b.type === "try" ? b.steps : []));
      const app = useStore.getState();
      try {
        await app.flush();
        const p = await api.practice();
        const from = get().guide?.from ?? (app.pipeline && app.pipeline.id !== p.id ? app.pipeline.id : null);
        if (app.pipeline?.id !== p.id) {
          useStore.setState({ pipelines: await api.pipelines() });
          await app.refreshDatasets();
          await app.openPipeline(p.id);
        }
        keep({ guide: { lesson: l.id, title: l.title, steps, at: 0, pid: p.id, from, baseRun: latestRun() } });
        get().open(null);
      } catch (e) { app.notify((e as Error).message, "error"); }
    },
    goTo: (at) => { const g = get().guide; if (g) keep({ guide: { ...g, at, baseRun: latestRun() } }); },
    leave: async (back) => {
      const g = get().guide;
      keep({ guide: null });
      if (!g) return;
      if (back === "lesson") get().open(g.lesson);
      const app = useStore.getState();
      // Give people their own pipeline back, unless they opened another one meanwhile.
      if (back === "canvas" && g.from && app.pipeline?.id === g.pid && app.pipelines.some((p) => p.id === g.from)) await app.openPipeline(g.from);
    },
  };
});
