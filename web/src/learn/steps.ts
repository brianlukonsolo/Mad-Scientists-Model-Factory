import type { Step } from "../api";
import { useCorrections } from "../corrections";
import { useStore } from "../store";
import { arrived, blockOf, findControl, findPart, shows, tabOf, valueOf, visible } from "./target";
import type { Guide } from "./state";

export type Phase = "offline" | "away" | "go" | "do" | "look" | "wait" | "done" | "failed" | "missing";
/** What the guide knows about the step it is on. It is worked out again several times a second from the real state of the app. */
export interface View { phase: Phase; note?: string; ready?: boolean; early?: boolean; /** The control is there and can be used. */ can?: boolean }
/** What happened since the step began. */
export interface Memory { acted: number; el: HTMLElement | null; first: string | null; seen: number; early: boolean | null; toast: unknown }
export const blank = (): Memory => ({ acted: 0, el: null, first: null, seen: Date.now(), early: null, toast: useStore.getState().toast });

export const parse = (step: Step) => {
  const [, kind, rest] = /^(\w+):?(.*)$/s.exec(step.do ?? "") ?? [, "", ""];
  const [, path, want] = kind === "set" ? /^([^=]+)=(.*)$/.exec(rest!) ?? [] : [, undefined, kind === "pick" ? rest : undefined];
  return { kind: kind!, path, want: want ?? "", sample: kind === "fill" ? rest! : kind === "change" ? rest!.split("|")[0] : want ?? "", choices: kind === "change" ? rest!.split("|") : [] };
};
export const isNumber = (s: string) => s.trim() !== "" && Number.isFinite(Number(s));
export const equal = (a: string, b: string) => a.trim() === b || (isNumber(a) && isNumber(b) && Number(a) === Number(b));
/** Boxes to type in. Everything else is clicked or chosen. */
export const typed = (el: Element | null): el is HTMLInputElement | HTMLTextAreaElement =>
  !!el && (el.matches("textarea") || (el.matches("input") && !["checkbox", "radio", "file"].includes((el as HTMLInputElement).type)));

/** Why what is in the box cannot be used, or null when it is right. */
export function wrong(step: Step, el: HTMLElement, m: Memory): string | null {
  const v = valueOf(el).trim();
  const { kind, want, choices } = parse(step);
  if (kind === "set" || kind === "pick") return equal(v, want) ? null : v === "" ? `Type ${want}.` : `That is ${v}. This step needs ${want}.`;
  if (kind === "change") return !choices.includes(v) ? `Type one of these: ${choices.join(", ")}.` : v === m.first ? `The label is already ${v}. Type the one you think is right.` : null;
  if (el.getAttribute("aria-label") === "File name") return /^[A-Za-z]\w{2,30}$/.test(v) ? null : "Use letters, numbers and _, and start with a letter.";
  return /\p{L}{2}/u.test(v) ? (v.length > 300 ? "That is long. A sentence is enough." : null) : "Type a few words first.";
}

const setting = (path: string) => path.split(".").reduce<unknown>((o, k) => (o as Record<string, unknown> | undefined)?.[k], useStore.getState().config);
const newest = (g: Guide) => {
  const s = useStore.getState();
  const mine = s.runs.filter((r) => r.pipeline_id === g.pid && r.id > g.baseRun);
  const live = s.activeRun && s.activeRun.pipeline_id === g.pid && s.activeRun.id > g.baseRun ? s.activeRun : null;
  return live && (!mine[0] || live.id >= mine[0].id) ? { status: live.status, id: live.id } : mine[0];
};
export const jobNumber = (id: string) => Number(id.replace(/\D/g, ""));

function finished(step: Step, g: Guide, m: Memory): boolean {
  const { kind, path, want } = parse(step);
  if (kind === "set") return equal(String(setting(path!) ?? ""), want);
  if (kind === "change") return Object.keys(useCorrections.getState().changes).length > 0;
  if (kind === "press") {
    if (!step.wait) return m.acted > 0;
    return step.wait.startsWith("!") ? m.acted > 0 && !shows(step, step.wait.slice(1)) && !visible(m.el) : shows(step, step.wait);
  }
  if (kind === "run") { const r = newest(g); return !!r && ["done", "stopped"].includes(r.status) && (useStore.getState().activeRun?.id !== r.id || !!useStore.getState().evaluation); }
  if (kind === "job") return useStore.getState().jobs.some((j) => jobNumber(j.id) > g.baseJob && j.by !== "agent" && j.status === "done");
  return m.acted > 0;
}

/** Look at the app and say where the person is in this step. */
export function sense(step: Step, g: Guide, m: Memory): View {
  const s = useStore.getState();
  if (!s.online) return { phase: "offline" };
  if (s.pipeline?.id !== g.pid && !(g.lesson === "next-steps" && g.at > 0)) return { phase: "away" };
  if (!arrived(step)) {
    const [kind, id] = step.go!.split(":");
    m.el = null; m.seen = Date.now();
    if (kind === "node" && s.drawerOpen) s.setDrawer(false); // the canvas needs the room
    return visible(kind === "node" ? blockOf(id) : tabOf(id)) ? { phase: "go" } : { phase: "go", note: "It is hidden at this window size, so let the guide open it." };
  }
  const now = Date.now();
  if (!step.do) {
    if (!step.at || findPart(step)) { m.seen = now; return { phase: "look" }; }
    return now - m.seen > 3000 ? { phase: "missing" } : { phase: "look" };
  }
  const { kind } = parse(step);
  const el = findControl(step);
  const off = !!(el as HTMLButtonElement | null)?.disabled;
  if (el) { if (m.first === null) m.first = valueOf(el); m.el = el; if (!off) m.seen = now; }
  const done = finished(step, g, m);
  if (m.early === null && (el || done)) m.early = done;
  if (done) return { phase: "done", early: !!m.early };
  const trouble = m.acted && s.toast && s.toast !== m.toast && s.toast.kind === "error" ? s.toast.text : null;
  if (kind === "run") {
    const r = newest(g);
    if (r?.status === "queued") return { phase: "wait", note: "Waiting for another run to finish first." };
    if (r && ["running", "done", "stopped"].includes(r.status)) return { phase: "wait", note: r.status === "running" ? "Training. The guide moves on by itself when it is finished." : "Writing the report." };
    if (r) return { phase: "failed", note: r.status === "cancelled" ? "The run was cancelled before it started." : `The run ${r.status === "interrupted" ? "was interrupted" : "failed"}. The Training tab says why.` };
  }
  if (kind === "job") {
    const j = s.jobs.filter((x) => jobNumber(x.id) > g.baseJob && x.by !== "agent").sort((a, b) => jobNumber(b.id) - jobNumber(a.id))[0];
    if (j && ["queued", "running"].includes(j.status)) return { phase: "wait", note: j.progress?.text ? `Working: ${j.progress.text}` : "Working. The guide moves on by itself when it is finished." };
    if (j) return { phase: "failed", note: j.error?.split("\n")[0] ?? `It was ${j.status}.` };
  }
  if (trouble) return { phase: "failed", note: trouble };
  if (m.acted && (step.wait || kind === "run" || kind === "job")) return now - m.acted > 25_000 ? { phase: "failed", note: "Nothing has come back yet." } : { phase: "wait", note: "Working…" };
  if (!el || off) return now - m.seen > 4000 ? { phase: "missing" } : { phase: "do", note: el ? "This opens up in a moment." : "Getting this ready…" };
  return { phase: "do", can: true, ready: typed(el) && !wrong(step, el, m) };
}
