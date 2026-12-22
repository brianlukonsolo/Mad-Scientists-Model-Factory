import { useEffect, useState, type ReactNode } from "react";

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

/** A number box that only commits valid values, on blur or Enter. */
export function NumberInput({ value, onChange, min, max, step, width, ariaLabel, integer }: {
  value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; width?: number; ariaLabel: string; integer?: boolean;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    let v = Number(text);
    if (text.trim() === "" || Number.isNaN(v)) return setText(String(value));
    if (integer) v = Math.round(v);
    if (min != null) v = Math.max(min, v);
    if (max != null) v = Math.min(max, v);
    setText(String(v));
    if (v !== value) onChange(v);
  };
  return (
    <input className="num" type="text" inputMode="decimal" aria-label={ariaLabel} value={text} style={width ? { width } : undefined}
      onChange={(e) => setText(e.target.value)} onBlur={commit} onKeyDown={(e) => { if (e.key === "Enter") commit(); }} data-step={step} />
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
