import { useEffect, useState, type ReactNode } from "react";
import type { MathNode } from "../api";
import { useSpeech } from "../speech";
import { tipAloud } from "./aloud";

const RELATION = new Set(["=", "+", "−", "×", "·", "÷", "≤", "≥", "≠", "≈", "∈", "←", "→", "⊙", "±", "∼", "∣", "<", ">", ":"]);
const OPEN = new Set(["(", "[", ",", "⌊"]);

/** A symbol with its meaning. Hovering, tapping or focusing it shows the explanation in the tooltip that Tooltips draws. */
function Sym({ node, className, children }: { node: MathNode; className: string; children: ReactNode }) {
  if (!node.tip) return <span className={className}>{children}</span>;
  const quiet = node.k === "op" || node.k === "num"; // plus and equals signs explain themselves to the keyboard's Tab order
  return (
    <span className={`${className} tip`} tabIndex={quiet ? undefined : 0} data-name={node.tip.name} data-text={node.tip.text}
      aria-label={quiet ? undefined : `${node.tip.name}. ${node.tip.text}`} role={quiet ? undefined : "note"}>{children}</span>
  );
}

function Draw({ n, unary = false }: { n: MathNode; unary?: boolean }): ReactNode {
  switch (n.k) {
    case "row": return n.c!.map((x, i) => {
      const before = n.c![i - 1];
      return <Draw key={i} n={x} unary={!before || (before.k === "op" && (RELATION.has(before.s!) || OPEN.has(before.s!))) || before.k === "big"} />;
    });
    case "frac": return <span className="m-frac"><span><Draw n={n.a!} /></span><span><Draw n={n.b!} /></span></span>;
    case "sqrt": return <Sym node={n} className="m-sqrt"><i>√</i><span><Draw n={n.a!} /></span></Sym>;
    case "big": return <Sym node={n} className="m-big"><small>{n.hi && <Draw n={n.hi} />}</small><b>{n.s}</b><small>{n.lo && <Draw n={n.lo} />}</small></Sym>;
    case "scr": return (
      <Sym node={n} className="m-scr"><Draw n={n.b!} />
        <span className={n.lo && n.hi ? "m-both" : n.hi ? "m-sup" : "m-sub"}>{n.hi && <span><Draw n={n.hi} /></span>}{n.lo && <span><Draw n={n.lo} /></span>}</span></Sym>
    );
    case "word": return <Sym node={n} className="m-word">{n.s}</Sym>;
    case "num": return <Sym node={n} className="m-num">{n.s}</Sym>;
    case "op": return <Sym node={n} className={`m-op ${RELATION.has(n.s!) && !unary ? "rel" : ""} ${n.s === "," ? "comma" : ""}`}>{n.s}</Sym>;
    default: return <Sym node={n} className="m-sym">{n.s}</Sym>;
  }
}

export function MathView({ node, big = false }: { node: MathNode; big?: boolean }) {
  return <span className={`math ${big ? "math-lg" : ""}`}><Draw n={node} /></span>;
}

/** One tooltip for every symbol inside its children. It stays within the window and works with mouse, touch and keyboard. */
export function Tooltips({ children }: { children: ReactNode }) {
  const [tip, setTip] = useState<{ name: string; text: string; x: number; y: number; below: boolean } | null>(null);
  const show = (target: EventTarget) => {
    const el = (target as HTMLElement).closest<HTMLElement>(".tip");
    if (!el) return setTip(null);
    const r = el.getBoundingClientRect();
    const below = r.top < 130;
    setTip({ name: el.dataset.name!, text: el.dataset.text!, x: Math.min(Math.max(r.left + r.width / 2, 150), window.innerWidth - 150), y: below ? r.bottom + 8 : r.top - 8, below });
  };
  const words = tip ? `${tip.name}. ${tip.text}` : null;
  useEffect(() => {
    if (!words) return;
    const t = window.setTimeout(() => tipAloud(words), 450); // not for symbols that the pointer only passes
    return () => { window.clearTimeout(t); useSpeech.getState().stop("tip"); };
  }, [words]);
  useEffect(() => {
    if (!tip) return;
    const off = (e: Event) => {
      if (e instanceof KeyboardEvent) { if (e.key === "Escape") setTip(null); return; }
      // Tabbing to a symbol can scroll the equation: keep its explanation next to it while it is in view.
      const el = document.activeElement?.closest(".tip");
      const top = el?.getBoundingClientRect().top ?? -1;
      if (el && top > 58 && top < window.innerHeight) show(el); else setTip(null);
    };
    window.addEventListener("scroll", off, true);
    window.addEventListener("keydown", off);
    return () => { window.removeEventListener("scroll", off, true); window.removeEventListener("keydown", off); };
  }, [tip]);
  return (
    <div className="tips" onPointerOver={(e) => show(e.target)} onPointerDown={(e) => show(e.target)} onPointerLeave={() => setTip(null)}
      onFocus={(e) => show(e.target)} onBlur={() => setTip(null)}>
      {children}
      {tip && <div role="tooltip" className={`symtip ${tip.below ? "below" : ""}`} style={{ left: tip.x, top: tip.y }}><b>{tip.name}</b>{tip.text}</div>}
    </div>
  );
}
