import { useId } from "react";
import { compact, fmt, type LayerRow } from "../api";

interface Props {
  rows: LayerRow[];
  width: number;
  variant: "node" | "full";
  active?: number | null;
  onPick?: (hiddenIndex: number) => void;
}

/** Layers drawn to scale: each bar's width is proportional to its units, joined by tapered connectors. */
export function LayerStack({ rows, width, variant, active, onPick }: Props) {
  const hatch = useId().replace(/:/g, "");
  const full = variant === "full";
  const rowH = full ? 24 : 13;
  const gap = full ? 18 : 9;
  const labelW = full ? (rows.some((r) => r.label) ? 84 : 64) : 50;
  const rightW = full ? 96 : 70;
  const barMax = width - labelW - rightW - (full ? 16 : 10);
  const cx = labelW + (full ? 8 : 5) + barMax / 2;
  const hidden = rows.filter((r) => r.kind === "hidden");
  const out = rows.find((r) => r.kind === "output");
  const maxUnits = Math.max(1, ...hidden.map((r) => r.units), out?.units ?? 1);
  const widthOf = (r: LayerRow) => (r.kind === "input" ? barMax : Math.max(r.kind === "output" ? (full ? 22 : 12) : 6, (r.units / maxUnits) * barMax));
  const height = rows.length * rowH + (rows.length - 1) * gap + 2;
  let hiddenIdx = -1;

  return (
    <svg className={`stack stack-${variant}`} width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img"
      aria-label={rows.map((r) => `${r.name} ${r.units} units`).join(", ")}>
      <defs>
        <pattern id={hatch} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill="#F3F0FF" />
          <line x1="0" y1="0" x2="0" y2="6" stroke="#B9A8FB" strokeWidth="2" />
        </pattern>
      </defs>
      {rows.slice(0, -1).map((r, i) => {
        const a = widthOf(r), b = widthOf(rows[i + 1]);
        const y1 = i * (rowH + gap) + rowH + 1, y2 = y1 + gap;
        return <polygon key={`c${i}`} points={`${cx - a / 2},${y1} ${cx + a / 2},${y1} ${cx + b / 2},${y2} ${cx - b / 2},${y2}`} fill="#E9E3FF" opacity={0.85} />;
      })}
      {rows.map((r, i) => {
        const y = i * (rowH + gap) + 1;
        const w = widthOf(r);
        const isHidden = r.kind === "hidden";
        if (isHidden) hiddenIdx += 1;
        const hi = hiddenIdx;
        const on = isHidden && active === hi;
        const fill = r.kind === "input" ? `url(#${hatch})` : r.kind === "output" ? "#1E2321" : on ? "#5B3FD6" : r.frozen ? "#B9A8FB" : "#7A5AF8";
        const label = r.kind === "input" ? "Input" : r.kind === "output" ? "Output" : full ? r.label ?? r.name : r.short ?? `L${hi + 1}`;
        const tip = r.kind === "input"
          ? `Input: ${fmt(r.units)} features (not drawn to scale)`
          : `${r.name}: ${fmt(r.units)} units${r.activation ? `, ${r.activation}` : ""}${r.dropout ? `, dropout ${r.dropout}` : ""}, ${fmt(r.params)} parameters${r.frozen ? ", frozen" : ""}`;
        return (
          <g key={i} className={isHidden && onPick ? "stack-row pick" : "stack-row"} onClick={isHidden && onPick ? () => onPick(hi) : undefined}>
            <title>{tip}</title>
            <rect x={0} y={y - gap / 2} width={width} height={rowH + gap} fill="transparent" />
            <text x={0} y={y + rowH / 2} dominantBaseline="central" className="stack-label">{label}</text>
            <rect x={cx - w / 2} y={y} width={w} height={rowH} rx={full ? 4 : 3} fill={fill}
              stroke={r.kind === "input" ? "#B9A8FB" : "none"} strokeWidth={1} />
            <text x={width} y={y + rowH / 2} dominantBaseline="central" textAnchor="end" className="stack-num">
              <tspan className="stack-units">{r.kind === "input" ? compact(r.units) : fmt(r.units)}</tspan>
              {r.kind !== "input" && <tspan className="stack-params" dx={full ? 10 : 6}>{compact(r.params)}</tspan>}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** Rows computed locally from the config, used until the server estimate arrives. */
export function localRows(hidden: { units: number; activation: string; dropout: number }[], inDim: number, outDim: number): LayerRow[] {
  const rows: LayerRow[] = [{ name: "Input", kind: "input", units: inDim, params: 0, shape: [null, inDim] }];
  let prev = inDim;
  hidden.forEach((l, i) => {
    rows.push({ name: `Layer ${i + 1}`, kind: "hidden", units: l.units, activation: l.activation as LayerRow["activation"], dropout: l.dropout, params: prev * l.units + l.units, shape: [null, l.units] });
    prev = l.units;
  });
  rows.push({ name: "Output", kind: "output", units: outDim, params: prev * outDim + outDim, shape: [null, outDim] });
  return rows;
}

/**
 * Rows for the pretrained and convolutional families, from the server estimate.
 * Repeated encoder layers fold into one bar so a 22-layer encoder still fits on a block.
 */
export function familyRows(rows: LayerRow[]): LayerRow[] {
  const out: LayerRow[] = [];
  const enc = rows.filter((r) => /^Encoder layer/.test(r.name));
  for (const r of rows) {
    if (/^Encoder layer/.test(r.name)) {
      if (r === enc[0]) {
        const frozen = enc.filter((e) => e.name.includes("frozen")).length;
        out.push({ ...r, name: `${enc.length} encoder layers${frozen ? `, ${frozen} frozen` : ""}`, short: `×${enc.length}`, label: `Encoder ×${enc.length}`,
                   params: enc.reduce((a, e) => a + e.params, 0), frozen: frozen === enc.length });
      }
      continue;
    }
    const short = r.name === "Word embeddings" || r.name === "Token embeddings" ? "Emb" : r.name.startsWith("Conv width") ? `C${r.name.slice(11)}`
      : r.name.includes("backbone") ? "CNN" : undefined;
    const label = short === "Emb" ? "Embeddings" : short === "CNN" ? "Backbone" : short ? `Conv ${r.name.slice(11)}` : undefined;
    out.push({ ...r, short, label, frozen: r.name.includes("(frozen)") });
  }
  return out;
}
