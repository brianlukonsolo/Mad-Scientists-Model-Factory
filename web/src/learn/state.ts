import { create } from "zustand";
import { api, type Lesson, type Outline, type Step } from "../api";
import { useCorrections } from "../corrections";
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
export interface Guide {
  lesson: string; title: string; steps: Step[];
  /** Steps that the guide put before the lesson's own, such as training a first model. */
  extra: number;
  at: number; pid: string; from: string | null;
  /** The newest run and job when the step began, so that only newer ones count. */
  baseRun: number; baseJob: number;
}

interface Learn extends Saved {
  /** "" is the course overview, null means that the canvas is showing. */
  page: string | null;
  outline: Outline | null;
  error: string | null;
  busy: boolean;
  open: (page: string | null) => void;
  load: () => Promise<void>;
  finish: (id: string, done: boolean) => void;
  answer: (id: string, choice: number) => void;
  setGuided: (on: boolean) => void;
  start: (l: Lesson) => Promise<void>;
  goTo: (at: number) => void;
  /** Put the practice project into the state this step expects, whatever happened to it. */
  repair: () => Promise<void>;
  /** After a reload: check that the lesson is still the same, and open its project again. */
  resume: () => Promise<void>;
  leave: (back: "lesson" | "canvas") => Promise<void>;
}

const isMap = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown): v is string => typeof v === "string";
/** Only what has the right shape is used, so that a damaged or old entry cannot stop the course. */
function read(): Saved {
  let v: Record<string, unknown> = {};
  try { const x: unknown = JSON.parse(localStorage.getItem(KEY) ?? "{}"); if (isMap(x)) v = x; } catch { /* start fresh */ }
  const g = v.guide as Guide;
  const good = isMap(g) && str(g.lesson) && str(g.title) && str(g.pid) && [g.at, g.extra, g.baseRun, g.baseJob].every((n) => Number.isInteger(n) && n >= 0)
    && Array.isArray(g.steps) && g.at < g.steps.length && g.steps.every((s) => isMap(s) && str(s.text));
  return {
    done: isMap(v.done) ? Object.fromEntries(Object.keys(v.done).map((k) => [k, true as const])) : {},
    answers: isMap(v.answers) ? Object.fromEntries(Object.entries(v.answers).filter((e): e is [string, number] => typeof e[1] === "number")) : {},
    last: str(v.last) ? v.last : null, guided: typeof v.guided === "boolean" ? v.guided : null, guide: good ? g : null,
  };
}
const pageOf = (hash: string) => { const m = /^#learn(?:\/([\w-]+))?$/.exec(hash); return m ? m[1] ?? "" : null; };
const bases = () => {
  const { runs, jobs } = useStore.getState();
  return { baseRun: Math.max(0, ...runs.map((r) => r.id)), baseJob: Math.max(0, ...jobs.map((j) => Number(j.id.replace(/\D/g, "")) || 0)) };
};
const FIRST_MODEL: Step = { go: null, at: "Run pipeline", do: "run", wait: null, text: "This lesson looks at a trained model, and there is none yet. Train one first. It takes a few seconds." };
const stepsOf = (l: Lesson) => l.blocks.flatMap((b) => (b.type === "try" ? b.steps : []));
const say = (e: unknown) => useStore.getState().notify((e as Error).message, "error");

export const useLearn = create<Learn>((set, get) => {
  const keep = (patch: Partial<Saved>) => {
    set(patch);
    const { done, answers, last, guided, guide } = get();
    try { localStorage.setItem(KEY, JSON.stringify({ done, answers, last, guided, guide })); } catch { /* private window */ }
  };
  /** Open the practice project as it should be before a step, and return the id of a run worth looking at. */
  const prepare = async (lesson: string, step: number) => {
    const app = useStore.getState();
    await app.flush();
    const p = await api.practice(lesson, step);
    useCorrections.getState().clear();
    if (app.pipeline?.id === p.id) app.revert(); // the lesson's settings take the place of anything unsaved here
    useStore.setState({ pipelines: await api.pipelines(), runs: await api.runs() });
    await app.refreshDatasets();
    await app.openPipeline(p.id);
    await app.refreshJobs();
    return p;
  };
  window.addEventListener("hashchange", () => set({ page: pageOf(location.hash) }));
  return {
    ...read(), page: pageOf(location.hash), outline: null, error: null, busy: false,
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
      if (get().busy) return;
      set({ busy: true });
      try {
        const app = useStore.getState();
        const here = app.pipeline?.id ?? null;
        const p = await prepare(l.id, 0);
        const from = get().guide?.from ?? (here !== p.id ? here : null);
        const needs = l.blocks.some((b) => b.type === "try" && b.needs_run);
        const extra = needs && !p.run ? 1 : 0;
        if (needs && p.run) await app.openRun(p.run);
        app.setDrawer(false);
        keep({ guide: { lesson: l.id, title: l.title, steps: [...(extra ? [FIRST_MODEL] : []), ...stepsOf(l)], extra, at: 0, pid: p.id, from, ...bases() } });
        get().open(null);
      } catch (e) { say(e); }
      set({ busy: false });
    },
    goTo: (at) => { const g = get().guide; if (g && at >= 0 && at < g.steps.length) keep({ guide: { ...g, at, ...bases() } }); },
    repair: async () => {
      const g = get().guide;
      if (!g || get().busy) return;
      set({ busy: true });
      try {
        const p = await prepare(g.lesson, Math.max(0, g.at - g.extra));
        if (p.run) await useStore.getState().openRun(p.run);
        keep({ guide: { ...g, pid: p.id, ...bases() } });
      } catch (e) { say(e); }
      set({ busy: false });
    },
    resume: async () => {
      const g = get().guide;
      if (!g) return;
      let l: Lesson;
      try { l = await api.lesson(g.lesson); } catch (e) { if ((e as { status?: number }).status === 400) keep({ guide: null }); return; }
      if (JSON.stringify(g.steps.slice(g.extra)) !== JSON.stringify(stepsOf(l))) return get().start(l); // the course was updated
      const app = useStore.getState();
      if (app.pipeline?.id !== g.pid && app.pipelines.some((p) => p.id === g.pid)) await app.openPipeline(g.pid).catch(say);
    },
    leave: async (back) => {
      const g = get().guide;
      keep({ guide: null });
      if (!g) return;
      if (back === "lesson") get().open(g.lesson);
      const app = useStore.getState();
      // Give people their own pipeline back, unless they opened another one meanwhile.
      if (g.from && app.pipeline?.id === g.pid && app.pipelines.some((p) => p.id === g.from)) await app.openPipeline(g.from).catch(say);
    },
  };
});
