import type { Step } from "../api";
import { useStore, type DrawerTab, type NodeId } from "../store";

/** Finding the control a step talks about, by the words people see on it. */
const own = (e: Element) => [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join("").trim();
export const visible = (e: Element | null | undefined): e is HTMLElement => !!e && e.isConnected && e.getClientRects().length > 0;
const CONTROL = "button, input, select, textarea";

/** The name of a control: its label, its own words, the bold words inside it, or the words beside a switch. */
const nameOf = (e: Element) => (e.getAttribute("aria-label") || own(e) || e.querySelector("b")?.textContent || (e.closest("label") && own(e.closest("label")!.querySelector("span") ?? e)) || "").trim();

function named(els: Element[], name: string, by: (e: Element) => string): Element | undefined {
  return els.find((e) => by(e) === name) ?? els.find((e) => by(e).startsWith(name));
}
const scopeOf = (step: Step) => (step.go?.startsWith("node:") ? ".inspector" : step.go ? ".drawer-body" : ".top");
const within = (scope: string, what: string) => [...document.querySelectorAll(scope)].flatMap((r) => [...r.querySelectorAll(what)]).filter(visible);

export function findControl(step: Step): HTMLElement | null {
  const els = within(scopeOf(step), CONTROL) as (HTMLElement & { checked?: boolean })[];
  const free = els.filter((e) => !e.checked);
  return (named(free.filter((e) => !(e as HTMLButtonElement).disabled), step.at!, nameOf) ?? named(free, step.at!, nameOf) ?? null) as HTMLElement | null;
}

/** The thing to look at: the row, field or panel that carries these words. */
export function findPart(step: Step): Element | null {
  const labelled = (e: Element) => (e.getAttribute("aria-label") ?? "").trim() || own(e);
  const hit = named(within(scopeOf(step), "*"), step.at!, labelled);
  if (!hit) return null;
  if (hit.hasAttribute("aria-label") && !hit.matches(`${CONTROL}, [role=radiogroup]`)) return hit;
  return hit.closest(".kv, .frow, .col, .toggle, .field, .tile, .panel, .card, button") ?? hit;
}

/** Is this text on the screen? Steps use it to know that pressing something has worked. */
export function shows(step: Step, words: string): boolean {
  const scopes = step.go ? scopeOf(step) : ".top, .inspector";
  return within(scopes, "*").some((e) => { const n = (e.getAttribute("aria-label") ?? "").trim() || own(e); return n === words || n.startsWith(words); });
}

export const blockOf = (id: string) => document.querySelector<HTMLElement>(`.react-flow__node[data-id="${id}"] .block`);
export const tabOf = (id: string) => document.querySelector<HTMLElement>(`.drawer-bar [data-tab="${id}"]`);

/** Is the block or tab of this step open? */
export function arrived(step: Step): boolean {
  if (!step.go) return true;
  const s = useStore.getState();
  const [kind, id] = step.go.split(":");
  return kind === "node" ? s.selected === id : s.drawerOpen && s.drawerTab === id;
}
export function travel(step: Step) {
  const [kind, id] = step.go!.split(":");
  if (kind === "node") useStore.getState().select(id as NodeId); else useStore.getState().setDrawer(true, id as DrawerTab);
}

/** What stays sharp around a control: its whole row when it is a box, so that its name can be read, and only itself when it is a button. */
export const around = (c: Element) => (c.matches("input, select, textarea, [role=switch]") ? c.closest(".frow, .toggle, .gate, .golden, .col, tr") ?? c : c);

// ---------- changing controls the way a person does, so that React notices ----------
export function setValue(el: HTMLElement, value: string) {
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement : el instanceof HTMLSelectElement ? HTMLSelectElement : HTMLInputElement;
  Object.getOwnPropertyDescriptor(proto.prototype, "value")!.set!.call(el, value);
  el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? "change" : "input", { bubbles: true }));
}
export const pressEnter = (el: HTMLElement) => el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
export const valueOf = (el: Element | null) => (el as HTMLInputElement | null)?.value ?? "";
