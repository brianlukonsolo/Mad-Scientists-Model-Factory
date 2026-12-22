import { useReactFlow } from "@xyflow/react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { Step } from "../api";
import { useStore } from "../store";
import { sentences, useSpeech } from "../speech";
import { Markdown } from "../ui/Markdown";
import { VoiceChoice, VoiceSwitch } from "../ui/Voice";
import { useLearn, type Guide as GuideState } from "./state";
import { blank, equal, isNumber, parse, sense, typed, wrong, type Memory, type View } from "./steps";
import { around, blockOf, findControl, findPart, pressEnter, setValue, tabOf, travel, valueOf, visible } from "./target";
import "./learn.css";

interface Box { x: number; y: number; w: number; h: number }
const GAP = 7, EDGE = 14;

/** Where an element is on the screen, cut to the part of its panel that can be seen. */
function boxOf(el: Element): Box | null {
  const r = el.getBoundingClientRect();
  const frame = el.closest(".inspector, .drawer-body, .canvas")?.getBoundingClientRect();
  const top = Math.max(r.top - GAP, frame?.top ?? 0, 0), bottom = Math.min(r.bottom + GAP, frame?.bottom ?? innerHeight, innerHeight);
  const left = Math.max(r.left - GAP, frame?.left ?? 0, 0), right = Math.min(r.right + GAP, frame?.right ?? innerWidth, innerWidth);
  return right - left > 6 && bottom - top > 6 ? { x: left, y: top, w: right - left, h: bottom - top } : null;
}
const rounded = ({ x, y, w, h }: Box) => {
  const r = Math.min(11, w / 2, h / 2);
  return `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`;
};
const overlap = (a: Box, b: Box) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(v, Math.max(lo, hi)));

type Side = "left" | "right" | "top" | "bottom" | "none";
/** Put the card beside the target, on the side where it covers none of it. */
function place(holes: Box[], w: number, h: number): { x: number; y: number; side: Side; tip: number } {
  const t = holes[0];
  if (!t) return { x: (innerWidth - w) / 2, y: (innerHeight - h) / 2, side: "none", tip: 0 };
  const fit = (x: number, y: number) => ({ x: clamp(x, EDGE, innerWidth - w - EDGE), y: clamp(y, EDGE, innerHeight - h - EDGE) });
  const cy = t.y + Math.min(t.h, innerHeight) / 2 - h / 2, cx = t.x + t.w / 2 - w / 2, off = 18;
  const spots: { side: Side; x: number; y: number }[] = [
    { side: "left", ...fit(t.x - w - off, cy) }, { side: "right", ...fit(t.x + t.w + off, cy) },
    { side: "bottom", ...fit(cx, t.y + t.h + off) }, { side: "top", ...fit(cx, t.y - h - off) },
  ];
  const cost = (s: { x: number; y: number }) => holes.reduce((a, b, i) => a + overlap({ ...s, w, h }, b) * (i ? 1 : 4), 0);
  const best = spots.reduce((a, b) => (cost(b) < cost(a) ? b : a));
  const across = best.side === "left" || best.side === "right";
  const tip = across ? clamp(t.y + t.h / 2 - best.y, 22, h - 22) : clamp(t.x + t.w / 2 - best.x, 22, w - 22);
  return { ...best, side: overlap({ ...best, w, h }, t) > 0 ? "none" : best.side, tip };
}

const words = (e: Element | null) => (e?.textContent ?? "").replace(/\s+/g, " ").trim();

/** What to do now, in one sentence that names the control by the words on it. */
function ask(step: Step, view: View, el: HTMLElement | null): string | null {
  const [where, id] = step.go?.split(":") ?? [];
  if (view.phase === "go") return where === "node" ? `Click the **${words(blockOf(id)?.querySelector(".block-hd b") ?? null) || id}** block.` : `Open the **${words(tabOf(id)) || id}** tab.`;
  if (view.phase !== "do" || !el) return null;
  const { kind, want, sample, choices } = parse(step);
  if (el.matches("select")) return `Choose **${want}** from the list.`;
  if (el.matches("[role=switch]")) return `Switch on **${step.at}**.`;
  if (el.matches("[type=checkbox]")) return "Tick the highlighted box.";
  if (!typed(el)) return `Click **${kind === "set" ? step.at : words(el) || step.at}**.`;
  if (kind === "set" || kind === "pick") return `Type **${want}**, then press Enter.`;
  if (kind === "change") return `Type ${choices.slice(0, -1).join(", ")} or ${choices.at(-1)}, then press Enter.`;
  return valueOf(el) ? "Change it if you like, then press Enter." : `For example: "${sample}". Then press Enter.`;
}

function Strip({ g }: { g: GuideState }) {
  const { goTo, leave, repair } = useLearn();
  const fixing = useLearn((s) => s.busy);
  const step = g.steps[g.at];
  const last = g.at === g.steps.length - 1;
  const [view, setView] = useState<View>({ phase: "look" });
  const [no, setNo] = useState<string | null>(null);
  const card = useRef<HTMLElement>(null), scrim = useRef<HTMLDivElement>(null), ring = useRef<HTMLDivElement>(null);
  const memory = useRef<Memory>(blank());
  const now = useRef({ view, step });
  now.current = { view, step };
  const acting = useRef(false);
  const flow = useReactFlow();

  /** Do something to the page on the person's behalf. The guard lets it through. */
  const act = useCallback((work: () => void) => { acting.current = true; try { work(); } finally { acting.current = false; } }, []);
  const refuse = useCallback((why: string | null) => {
    setNo(why);
    card.current?.animate?.([{ transform: "translateX(0)" }, { transform: "translateX(-7px)" }, { transform: "translateX(6px)" }, { transform: "translateX(0)" }], { duration: 220 });
  }, []);
  const since = useRef(0);
  useEffect(() => { since.current = Date.now(); }, [step]);
  const next = useCallback(() => {
    if (Date.now() - since.current < 400) return; // a click meant for the step that has just ended
    if (last) void leave("lesson"); else goTo(g.at + 1);
  }, [last, leave, goTo, g.at]);
  /** Put back what was in a box that was left half typed. */
  const tidy = useCallback(() => {
    const m = memory.current, el = m.el;
    if (step.do && parse(step).kind !== "fill" && typed(el) && el.isConnected && m.first !== null && !m.acted) act(() => setValue(el, m.first!));
  }, [step, act]);
  const commit = useCallback(() => {
    const m = memory.current, el = findControl(step);
    if (!el) return;
    const why = wrong(step, el, m);
    if (why) return refuse(why);
    m.acted = Date.now();
    setNo(null);
    if (parse(step).kind !== "fill") act(() => pressEnter(el));
  }, [step, act, refuse]);
  /** "Do it for me": the same clicks and keys, made by the guide, so that nobody is ever stuck. */
  const perform = useCallback(() => {
    if (now.current.view.phase === "go") return travel(step);
    const el = findControl(step), m = memory.current;
    if (!el) return;
    const { kind, want, sample, choices } = parse(step);
    if (typed(el)) {
      if (kind !== "fill" || wrong(step, el, m)) act(() => setValue(el, kind === "change" ? choices.find((c) => c !== m.first)! : sample));
      window.setTimeout(commit, 60);
    } else {
      m.acted = Date.now();
      act(() => { if (el instanceof HTMLSelectElement) setValue(el, want); else el.click(); });
    }
  }, [step, act, commit]);

  // ---------- follow the state of the app ----------
  useEffect(() => {
    memory.current = blank();
    setNo(null);
    const look = () => setView((was) => { const v = sense(step, g, memory.current); return JSON.stringify(v) === JSON.stringify(was) ? was : v; });
    look();
    const t = window.setInterval(look, 150);
    return () => window.clearInterval(t);
  }, [step, g]);
  useEffect(() => {
    if (view.phase !== "done" || view.early || last) return;
    const t = window.setTimeout(next, parse(step).kind === "press" || typed(memory.current.el) ? 650 : 900);
    return () => window.clearTimeout(t);
  }, [view, last, next, step]);

  // ---------- keep the light on the target ----------
  const targets = useCallback((): { sharp: Element[]; ring: Element | null } => {
    const { view: v } = now.current;
    const [kind, id] = step.go?.split(":") ?? [];
    if (["offline", "away", "missing"].includes(v.phase)) return { sharp: [], ring: null };
    if (v.phase === "go") { const el = kind === "node" ? blockOf(id) : tabOf(id); return visible(el) ? { sharp: [el], ring: el } : { sharp: [], ring: null }; }
    const drawer = document.querySelector(".drawer.open");
    if ((v.phase === "wait" || v.phase === "failed") && parse(step).kind === "run" && drawer) return { sharp: [drawer], ring: null };
    if (step.do) {
      const found = findControl(step), el = found ?? memory.current.el;
      return visible(el) ? { sharp: [around(el)], ring: v.phase === "do" ? el : null } : { sharp: [], ring: null };
    }
    if (step.at) { const el = findPart(step); return el ? { sharp: [el], ring: el } : { sharp: [], ring: null }; }
    if (kind === "tab") return drawer ? { sharp: [drawer], ring: null } : { sharp: [], ring: null };
    const block = blockOf(id), panel = document.querySelector(".inspector");
    return { sharp: [block, panel].filter(visible), ring: block };
  }, [step]);

  useLayoutEffect(() => {
    let frame = 0, shown: Element | null = null, fits = 0, lastFit = 0;
    const draw = () => {
      const t = targets();
      const lead = t.ring ?? t.sharp[0] ?? null;
      if (lead && lead !== shown) {
        shown = lead;
        const scroller = lead.closest(".inspector, .drawer-body");
        if (scroller && lead !== scroller) {
          const a = lead.getBoundingClientRect(), b = scroller.getBoundingClientRect();
          if (a.top < b.top + 12 || a.bottom > b.bottom - 12) lead.scrollIntoView({ block: a.height > b.height - 40 ? "start" : "center" });
        }
      }
      const pane = lead?.closest(".react-flow__node") && document.querySelector(".canvas")?.getBoundingClientRect();
      if (pane && fits < 4 && Date.now() - lastFit > 700) { // someone moved the canvas, so the block is out of sight
        const r = lead!.getBoundingClientRect();
        if (r.left < pane.left || r.right > pane.right || r.top < pane.top || r.bottom > pane.bottom) { fits++; lastFit = Date.now(); void flow.fitView({ padding: 0.08, maxZoom: 1.1 }); }
      }
      const holes = t.sharp.map(boxOf).filter((b): b is Box => !!b);
      if (scrim.current) scrim.current.style.clipPath = holes.length ? `path(evenodd, "M0 0H${innerWidth}V${innerHeight}H0Z${holes.map(rounded).join("")}")` : "none";
      const r = t.ring && boxOf(t.ring);
      if (ring.current) {
        ring.current.style.display = r ? "" : "none";
        if (r) Object.assign(ring.current.style, { left: `${r.x}px`, top: `${r.y}px`, width: `${r.w}px`, height: `${r.h}px` });
      }
      const c = card.current;
      if (c) {
        const p = place(holes, c.offsetWidth, c.offsetHeight);
        c.style.left = `${Math.round(p.x)}px`; c.style.top = `${Math.round(p.y)}px`;
        c.dataset.side = p.side; c.style.setProperty("--tip", `${Math.round(p.tip)}px`);
      }
    };
    const loop = () => { draw(); frame = requestAnimationFrame(loop); };
    loop();
    const slow = window.setInterval(draw, 400); // frames stop while the window is hidden
    return () => { cancelAnimationFrame(frame); window.clearInterval(slow); };
  }, [targets, flow]);

  // ---------- put the keyboard where it is needed ----------
  const settle = useCallback(() => {
    const { view: v } = now.current;
    const el = v.phase === "do" ? findControl(step) : null;
    const to = el && !(el as HTMLButtonElement).disabled ? el : card.current?.querySelector<HTMLElement>("[data-main]") ?? card.current;
    if (!to || document.activeElement === to) return;
    act(() => { to.focus({ preventScroll: true }); if (typed(to) && !now.current.view.ready) to.select(); });
  }, [step, act]);
  useEffect(() => setNo(null), [view.phase]);
  useEffect(() => { const t = window.setTimeout(settle, 60); return () => window.clearTimeout(t); }, [view.phase, view.early, settle]);

  // ---------- nothing but the target and the card can be used ----------
  useEffect(() => {
    const inCard = (n: EventTarget | null) => !!card.current && n instanceof Node && card.current.contains(n);
    const control = () => (now.current.view.phase === "do" ? findControl(step) : null);
    const stop = (e: Event) => { e.preventDefault(); e.stopImmediatePropagation(); };
    const hint = () => {
      const { view: v } = now.current, el = control();
      refuse(v.phase === "go" || (v.phase === "do" && !typed(el)) ? "Only the highlighted part can be clicked now." : v.phase === "do" ? "Finish the highlighted box first." : null);
    };
    const pointer = (e: Event) => {
      if (acting.current) return;
      const t = e.target as Node;
      if (inCard(t)) {
        // The card is not outside a menu, and pressing its buttons must not end the typing.
        if (e.type === "mousedown" || e.type === "pointerdown") { e.stopImmediatePropagation(); if (e.type === "mousedown" && !(t instanceof Element && t.closest("select, input"))) e.preventDefault(); }
        return;
      }
      const el = control();
      if (el && (el === t || el.contains(t))) {
        if (e.type === "dblclick" || e.type === "contextmenu" || e.type === "auxclick") return typed(el) ? undefined : stop(e);
        if (e.type === "click" && !typed(el) && !(el instanceof HTMLSelectElement)) memory.current.acted = Date.now();
        return;
      }
      if (e.type === "click" && now.current.view.phase === "go" && targets().sharp.some((h) => h.contains(t))) { stop(e); return travel(step); }
      const near = targets().sharp.some((h) => h.contains(t));
      stop(e);
      if (e.type === "pointerdown" && !near) hint();
      if (e.type === "click") settle();
    };
    const wheel = (e: WheelEvent) => {
      if (inCard(e.target)) return;
      // Long tables and panels may be scrolled inside the light. The rest of the screen stays where it is.
      const hole = targets().sharp.find((h) => h.contains(e.target as Node));
      for (let n = e.target as Element | null; hole && n && (hole.contains(n) || n.contains(hole)); n = n.parentElement) {
        const room = n.scrollHeight > n.clientHeight + 1 && /auto|scroll/.test(getComputedStyle(n).overflowY);
        if (room && (hole.contains(n) || hole.getBoundingClientRect().height > n.clientHeight)) return e.stopImmediatePropagation();
      }
      stop(e);
    };
    const focusable = () => [control(), ...(card.current?.querySelectorAll<HTMLElement>("button:not(:disabled), select, input") ?? [])].filter((e): e is HTMLElement => !!e && !(e as HTMLButtonElement).disabled);
    const key = (e: KeyboardEvent) => {
      if (acting.current) return;
      const combo = e.ctrlKey || e.metaKey || e.altKey;
      if (/^F\d+$/.test(e.key) || (combo && !/^[zy]$/i.test(e.key))) return; // the browser's own shortcuts
      const el = control(), t = e.target as Node;
      if (e.key === "Tab") {
        stop(e);
        const list = focusable(), i = list.indexOf(document.activeElement as HTMLElement);
        const to = list[(i + (e.shiftKey ? -1 : 1) + list.length) % list.length];
        return act(() => to?.focus({ preventScroll: true }));
      }
      if (e.key === "Escape") return stop(e); // it would close a menu the step needs
      if (inCard(t)) return;
      if (el && (el === t || el.contains(t))) {
        if (!typed(el)) { if ((e.key === "Enter" || e.key === " ") && !(el instanceof HTMLSelectElement)) memory.current.acted = Date.now(); return; }
        if (e.key === "Enter") { stop(e); commit(); }
        return;
      }
      if (typed(el) && e.key.length === 1 && !combo) return act(() => el.focus({ preventScroll: true })); // keep what is being typed
      stop(e);
      settle();
    };
    const focus = (e: FocusEvent) => {
      if (acting.current || inCard(e.target)) return;
      const el = control();
      if (el && (el === e.target || el.contains(e.target as Node))) return;
      e.stopImmediatePropagation();
      window.setTimeout(settle);
    };
    // Leaving a box, or switching to another window, must not store half a number.
    const blur = (e: FocusEvent) => { const el = control(); if (typed(el) && el === e.target) e.stopImmediatePropagation(); };
    const input = (e: Event) => { if (e.target === control()) setNo(null); };
    const change = (e: Event) => {
      const el = control();
      if (acting.current || !(el instanceof HTMLSelectElement) || e.target !== el) return;
      const { want } = parse(step);
      if (equal(el.value, want)) { memory.current.acted = Date.now(); return; }
      const got = el.value;
      stop(e);
      el.value = memory.current.first ?? "";
      refuse(`That is ${got}. This step needs ${want}.`);
    };
    const on: [string, (e: never) => void][] = [
      ...["pointerdown", "mousedown", "pointerup", "mouseup", "click", "dblclick", "auxclick", "contextmenu", "dragstart", "dragover", "drop"].map((n): [string, (e: never) => void] => [n, pointer]),
      ["wheel", wheel], ["keydown", key], ["focusin", focus], ["focusout", blur], ["input", input], ["change", change],
    ];
    const how = { capture: true, passive: false } as const;
    on.forEach(([n, f]) => window.addEventListener(n, f as EventListener, how));
    return () => on.forEach(([n, f]) => window.removeEventListener(n, f as EventListener, how));
  }, [step, targets, act, commit, refuse, settle]);

  // ---------- the card ----------
  const { phase, note, ready, early } = view;
  const { kind, want } = parse(step);
  const el = memory.current.el;
  const lead = ask(step, view, phase === "do" ? findControl(step) : el);
  const box = phase === "do" && typed(el) ? el : null;
  const forward = phase === "look" || phase === "done" || (phase === "do" && !!ready);
  // ---------- read the card aloud ----------
  const on = useSpeech((s) => s.on);
  const speaking = useSpeech((s) => s.status === "loading" || s.status === "playing");
  const aloud = { offline: null, away: "The practice project is not open any more. Open it again to carry on with this step.", go: lead, look: step.text, do: `${step.text} ${lead ?? ""}`,
    wait: note, done: early ? `${step.text} This is already done.` : last ? "Done." : null, failed: note, missing: "The part this step needs is not on the screen. Put the project right, or go back a step." }[phase] ?? null;
  const words = useRef(aloud);
  words.current = aloud;
  const said = useRef("");
  const read = useCallback(() => { if (words.current) useSpeech.getState().say("guide", sentences(words.current)); }, []);
  const moment = `${g.at} ${phase} ${early}`, whole = lead !== null || (phase !== "do" && phase !== "go");
  useEffect(() => {
    if (!on) { said.current = ""; return; }
    if (said.current === moment || !words.current) return;
    const t = window.setTimeout(() => { said.current = moment; read(); }, phase === "wait" ? 1300 : whole ? 200 : 1500); // a control's name, or what is being waited for, may come a moment later
    return () => window.clearTimeout(t);
  }, [on, moment, whole, phase, read]);
  useEffect(() => () => useSpeech.getState().stop(), []);
  const retry = () => { memory.current = blank(); goTo(g.at); };
  const go = (at: number) => { tidy(); goTo(at); };
  const skip = phase === "missing" || phase === "failed" || ((kind === "run" || kind === "job") && (phase === "do" || phase === "wait"));
  // Say early that a number is going the wrong way, but not while it could still become the right one.
  const drift = box && kind === "set" && !ready && isNumber(want) && valueOf(box) && valueOf(box) !== memory.current.first && !want.startsWith(valueOf(box).trim()) ? `This step needs ${want}.` : null;
  const notice = phase === "done" ? null : no ?? drift;
  useEffect(() => {
    if (!notice || !on) return;
    const t = window.setTimeout(() => useSpeech.getState().say("notice", [notice]), no ? 0 : 900);
    return () => window.clearTimeout(t);
  }, [notice, no, on]);
  const button = (label: string, onClick: () => void, main = false, disabled = false) => <button className={`btn sm ${main ? "primary" : ""}`} data-main={main || undefined} disabled={disabled || fixing} onClick={onClick}>{label}</button>;
  return (
    <>
      <div className="spot-scrim" ref={scrim} aria-hidden />
      <div className="spot-ring" ref={ring} key={`${g.at}${phase === "go"}`} aria-hidden />
      <section className="spot-card" ref={card} tabIndex={-1} aria-label={`Guided lesson: ${g.title}`}>
        <header>
          <small>{g.title}</small>
          <button className="linkbtn" onClick={() => { tidy(); void leave("canvas"); }}>Leave the guide</button>
        </header>
        <div className="spot-bar" role="img" aria-label={`Step ${g.at + 1} of ${g.steps.length}`}>{g.steps.map((_, i) => <i key={i} className={i < g.at ? "past" : i === g.at ? "now" : ""} />)}</div>
        <div aria-live="polite">
          {phase === "offline" ? <p>MSMF is not answering. This step waits here, and carries on when MSMF is back.</p>
            : phase === "away" ? <p>The practice project is not open any more. Open it again to carry on with this step.</p>
            : phase === "missing" ? <><Markdown text={step.text} /><p className="spot-no">The part this step needs is not on the screen. Put the project right, or go back a step.</p></>
            : phase === "go" ? <div className="spot-ask"><Markdown text={lead ?? ""} /></div>
            : <><Markdown text={step.text} />{lead && <div className="spot-ask"><Markdown text={lead} /></div>}</>}
          {phase === "done" && <p className="spot-yes">{early ? "This is already done." : "Done."}</p>}
          {phase === "wait" && <p className="spot-wait"><i />{note}</p>}
          {phase === "failed" && <p className="spot-no">{note}</p>}
          {(phase === "do" || phase === "go") && note && <p className="muted">{note}</p>}
          {(no || drift) && phase !== "done" && <p className="spot-no" role="alert">{no ?? drift}</p>}
          {fixing && <p className="spot-wait"><i />Putting the practice project right…</p>}
        </div>
        <footer>
          {g.at > 0 && phase !== "offline" && button("Back", () => go(g.at - 1))}
          <span />
          {skip && button("Skip this step", () => { tidy(); next(); })}
          {phase === "go" && button("Open it for me", perform)}
          {phase === "do" && !ready && button("Do it for me", perform, false, !view.can)}
          {phase === "failed" && button("Try again", retry, true)}
          {(phase === "failed" || phase === "missing") && button("Put it right", () => void repair().then(() => { memory.current = blank(); }), phase === "missing")}
          {phase === "away" && button("Open the practice project", () => void repair(), true)}
          {forward && button(last ? "Finish" : "Next", () => (phase === "do" ? commit() : next()), true)}
        </footer>
        <div className="spot-voice">
          <VoiceSwitch />
          {on && aloud && <button type="button" className="linkbtn" disabled={speaking} onClick={read}>Say it again</button>}
          {on && <VoiceChoice />}
        </div>
      </section>
    </>
  );
}

export function Guide() {
  const g = useLearn((s) => s.guide);
  const ready = useStore((s) => s.ready);
  const clash = useStore((s) => !!s.conflict);
  useEffect(() => { if (ready) void useLearn.getState().resume(); }, [ready]);
  return g && ready && !clash && g.steps[g.at] ? <Strip g={g} /> : null;
}
