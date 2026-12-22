import { useEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { tipAloud } from "../learn/aloud";

export function Stepper({ value, min, max, onChange, size = "lg", label }: {
  value: number; min: number; max: number; onChange: (v: number) => void; size?: "lg" | "sm"; label: string;
}) {
  return (
    <div className={`stepper stepper-${size}`} role="group" aria-label={label} onPointerDown={(e) => e.stopPropagation()}>
      <button type="button" aria-label={`Fewer ${label.toLowerCase()}`} disabled={value <= min} onClick={() => onChange(value - 1)}>−</button>
      <output aria-live="polite">{value}</output>
      <button type="button" aria-label={`More ${label.toLowerCase()}`} disabled={value >= max} onClick={() => onChange(value + 1)}>+</button>
    </div>
  );
}

export function Seg<T extends string>({ value, options, onChange, label }: {
  value: T; options: { value: T; label: string; disabled?: boolean }[]; onChange: (v: T) => void; label: string;
}) {
  return (
    <div className="seg" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value} className={value === o.value ? "on" : ""}
          disabled={o.disabled} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export function Switch({ checked, onChange, label, hint }: { checked: boolean; onChange: (v: boolean) => void; label: string; hint?: string }) {
  return (
    <label className="toggle">
      <span>
        {label}
        {hint && <small>{hint}</small>}
      </span>
      <button type="button" role="switch" aria-checked={checked} className={`sw ${checked ? "on" : ""}`} onClick={() => onChange(!checked)} />
    </label>
  );
}

const PARTIAL = /^-?\d*\.?\d*(e[-+]?\d*)?$/i, PARTIAL_INT = /^-?\d*$/;

/** A number box that takes nothing but a number in range. Enter or leaving the box commits it; what cannot be used is refused, and it
 *  says why instead of quietly changing the value. */
export function NumberInput({ value, onChange, min, max, step, width, ariaLabel, integer }: {
  value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; width?: number; ariaLabel: string; integer?: boolean;
}) {
  const [text, setText] = useState(String(value));
  const [why, setWhy] = useState<string | null>(null);
  const box = useRef<HTMLInputElement>(null);
  useEffect(() => { setText(String(value)); setWhy(null); }, [value]);
  useEffect(() => {
    if (!why) return;
    tipAloud(why);
    const t = window.setTimeout(() => setWhy(null), 5000);
    return () => window.clearTimeout(t);
  }, [why]);
  const problem = (v: number) => (text.trim() === "" || !Number.isFinite(v) ? "Type a number." : min != null && v < min ? `The lowest value is ${min}.` : max != null && v > max ? `The highest value is ${max}.` : null);
  const commit = (leaving: boolean) => {
    const v = Number(text);
    const bad = problem(v);
    if (bad) {
      setWhy(leaving ? `${bad} It stays at ${value}.` : bad);
      if (leaving) setText(String(value));
      return;
    }
    setText(String(v)); setWhy(null);
    if (v !== value) onChange(v);
  };
  const type = (raw: string) => {
    const t = raw.trim();
    if (t.includes(",")) return setWhy(integer ? "Type the number without commas." : "Use a point for decimals, as in 0.01.");
    if (!(integer ? PARTIAL_INT : PARTIAL).test(t)) return setWhy(integer && /^-?[\d.]+$/.test(t) ? "Only whole numbers fit here." : "Only a number fits here.");
    if (t.startsWith("-") && min != null && min >= 0) return setWhy(`The lowest value is ${min}.`);
    setText(t); setWhy(null);
  };
  const at = why ? box.current?.getBoundingClientRect() : null;
  return (
    <>
      <input ref={box} className="num" type="text" inputMode={integer ? "numeric" : "decimal"} autoComplete="off" maxLength={24} aria-label={ariaLabel} aria-invalid={!!why} value={text} style={width ? { width } : undefined}
        onChange={(e) => type(e.target.value)} onBlur={() => commit(true)} onKeyDown={(e) => { if (e.key === "Enter") commit(false); }} data-step={step} />
      {at && at.width > 0 && createPortal(<div className="numwhy" role="alert" style={{ top: at.bottom + 6, right: Math.max(8, window.innerWidth - at.right) }}>{why}</div>, document.body)}
    </>
  );
}

export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="field">
      <div className="field-label">{label}</div>
      {children}
      {hint && <div className="field-hint">{hint}</div>}
    </div>
  );
}

export function Row({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <div className="frow">
      <span>{label}{hint && <small>{hint}</small>}</span>
      <div>{children}</div>
    </div>
  );
}

export function Tag({ kind, children }: { kind: "ok" | "warn" | "bad" | "muted" | "run" | "later"; children: ReactNode }) {
  return <span className={`tag tag-${kind}`}>{children}</span>;
}

export function KV({ k, v }: { k: ReactNode; v: ReactNode }) {
  return <div className="kv"><span>{k}</span><b>{v}</b></div>;
}

/** A button for something that cannot be undone: the first click asks, the second one does it. */
export function DeleteButton({ onConfirm, label = "Delete", ask = "Really delete?", title, disabled }: {
  onConfirm: () => void; label?: string; ask?: string; title?: string; disabled?: boolean;
}) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = window.setTimeout(() => setArmed(false), 4000);
    return () => window.clearTimeout(t);
  }, [armed]);
  return (
    <button type="button" className={`btn sm ${armed ? "danger" : "ghost"}`} title={title} disabled={disabled}
      onClick={(e) => { e.stopPropagation(); if (armed) onConfirm(); setArmed(!armed); }}>{armed ? ask : label}</button>
  );
}

export function Pager({ offset, limit, total, onChange }: { offset: number; limit: number; total: number; onChange: (offset: number) => void }) {
  if (total <= limit && offset === 0) return <span className="muted">{total.toLocaleString("en-US")} rows</span>;
  return (
    <span className="pager">
      <button type="button" className="btn sm" disabled={offset === 0} onClick={() => onChange(Math.max(0, offset - limit))}>Previous</button>
      <span className="muted">{(offset + 1).toLocaleString("en-US")} to {Math.min(offset + limit, total).toLocaleString("en-US")} of {total.toLocaleString("en-US")}</span>
      <button type="button" className="btn sm" disabled={offset + limit >= total} onClick={() => onChange(offset + limit)}>Next</button>
    </span>
  );
}
