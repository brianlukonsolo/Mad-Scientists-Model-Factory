import { useEffect, useState } from "react";
import type { Step } from "../api";
import { useStore, type DrawerTab, type NodeId } from "../store";
import { Markdown } from "../ui/Markdown";
import { useLearn, type Guide as GuideState } from "./state";
import "./learn.css";

const label = (e: Element) => (e.getAttribute("aria-label") ?? "").trim();
const words = (e: Element) => [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join("").trim();

/** The control a step talks about, found by the words people see on it. */
function find(scope: string, name: string): Element | null {
  const els = [...document.querySelectorAll(scope)].flatMap((r) => [...r.querySelectorAll("*")]).filter((e) => !e.closest(".guide") && (e as HTMLElement).offsetParent !== null);
  const hit = els.find((e) => label(e) === name || words(e) === name) ?? els.find((e) => label(e).startsWith(name) || words(e).startsWith(name));
  return hit?.closest("button, .field, .kv, .row, .toggle, .tile, .panel, label") ?? hit ?? null;
}

/** What to point at now: first the way to the right block or tab, and once that is open, the control itself. */
function target(step: Step): Element | null {
  const s = useStore.getState();
  const [kind, id] = step.go?.split(":") ?? [];
  if (kind === "node" && s.selected !== id) return document.querySelector(`.react-flow__node[data-id="${id}"] .block`);
  if (kind === "tab" && !(s.drawerOpen && s.drawerTab === id)) return document.querySelector(`.drawer-bar [data-tab="${id}"]`);
  if (!step.at) return null;
  return find(kind === "node" ? ".inspector" : kind === "tab" ? ".drawer" : ".top", step.at);
}

function Ring({ step }: { step: Step }) {
  const [box, setBox] = useState<DOMRect | null>(null);
  useEffect(() => {
    let shown: Element | null = null;
    const look = () => {
      const el = target(step);
      if (el && el !== shown && !el.closest(".react-flow")) el.scrollIntoView({ block: "center" });
      shown = el;
      const r = el?.getBoundingClientRect() ?? null;
      setBox((b) => (b && r && b.x === r.x && b.y === r.y && b.width === r.width && b.height === r.height ? b : r));
    };
    look();
    const t = window.setInterval(look, 200);
    return () => window.clearInterval(t);
  }, [step]);
  return box && box.width > 0 ? <div className="guide-ring" aria-hidden style={{ left: box.x - 5, top: box.y - 5, width: box.width + 10, height: box.height + 10 }} /> : null;
}

/** Whether the person has done what the step asks. Steps without a check are for looking, so they never block. */
function useCheck(g: GuideState): { done: boolean; waiting?: string } | null {
  const s = useStore();
  const { check, go } = g.steps[g.at] ?? {};
  if (!check) return null;
  if (check === "run") {
    const mine = s.runs.filter((r) => r.pipeline_id === g.pid && r.id > g.baseRun);
    const live = s.activeRun && s.activeRun.pipeline_id === g.pid && s.activeRun.id > g.baseRun ? s.activeRun.status : undefined;
    if (mine.some((r) => r.status === "done") || live === "done") return { done: true };
    const st = live ?? mine[0]?.status;
    return { done: false, waiting: st === "queued" || st === "running" ? "Training. This step finishes by itself." : st === "failed" ? "The run failed. The Training tab says why." : undefined };
  }
  if (check.startsWith("node:")) return { done: s.selected === (check.slice(5) as NodeId) };
  if (check.startsWith("tab:")) return { done: s.drawerOpen && s.drawerTab === (check.slice(4) as DrawerTab) };
  const [, path, op, want] = /^cfg:([\w.]+)(>=|<=|=)(.+)$/.exec(check) ?? [];
  const got = path?.split(".").reduce<unknown>((o, k) => (o as Record<string, unknown> | undefined)?.[k], s.config);
  if (go?.startsWith("node:") && s.selected !== go.slice(5)) return { done: false }; // look at the setting, even if it is right already
  return { done: op === "=" ? String(got) === want : op === ">=" ? Number(got) >= Number(want) : Number(got) <= Number(want) };
}

function Strip({ g }: { g: GuideState }) {
  const { goTo, leave } = useLearn();
  const pid = useStore((s) => s.pipeline?.id);
  const openPipeline = useStore((s) => s.openPipeline);
  const check = useCheck(g);
  const step = g.steps[g.at];
  const last = g.at === g.steps.length - 1;
  const away = pid !== g.pid && g.lesson !== "next-steps";
  const show = () => {
    const [kind, id] = step.go?.split(":") ?? [];
    if (kind === "node") useStore.getState().select(id as NodeId);
    if (kind === "tab") useStore.getState().setDrawer(true, id as DrawerTab);
  };
  const next = () => (last ? void leave("lesson") : goTo(g.at + 1));
  return (
    <section className="guide" aria-label={`Guided lesson: ${g.title}`}>
      <div className="guide-dots" role="img" aria-label={`Step ${g.at + 1} of ${g.steps.length}`}>{g.steps.map((_, i) => <i key={i} className={i < g.at ? "past" : i === g.at ? "now" : ""} />)}</div>
      <div className="guide-body" aria-live="polite">
        <small>{g.title}, step {g.at + 1} of {g.steps.length}</small>
        {away ? <p>This step is about the practice project, and you have another pipeline open.</p> : <Markdown text={step.text} />}
        {!away && check?.done && <p className="okline">Done.</p>}
        {!away && check?.waiting && <p className="muted">{check.waiting}</p>}
      </div>
      <div className="guide-btns">
        {g.at > 0 && <button className="btn sm ghost" onClick={() => goTo(g.at - 1)}>Back</button>}
        {away ? <button className="btn sm primary" onClick={() => void openPipeline(g.pid)}>Open the practice project</button> : <>
          {step.go && <button className="btn sm" onClick={show}>Show me</button>}
          <button className={`btn sm ${!check || check.done ? "primary" : ""}`} onClick={next}>{last ? "Back to the lesson" : !check || check.done ? "Next" : "Skip"}</button></>}
        <button className="btn sm ghost" onClick={() => void leave("canvas")}>Leave the guide</button>
      </div>
      {!away && <Ring step={step} />}
    </section>
  );
}

export function Guide() {
  const g = useLearn((s) => s.guide);
  const ready = useStore((s) => s.ready);
  return g && ready && g.steps[g.at] ? <Strip g={g} /> : null;
}
