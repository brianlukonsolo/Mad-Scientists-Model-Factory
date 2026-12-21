import { useMemo, useRef, useState, type ReactNode } from "react";
import { fmt } from "../api";

// Validated categorical slots (light surface): blue, orange. Sequential: one blue ramp.
export const SERIES = ["#257de0", "#f47230"];
const SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];

export interface Series { name: string; color: string; points: [number, number][]; markers?: boolean; dashed?: boolean }

function ticks(lo: number, hi: number, n = 4): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function Tip({ x, y, w, children }: { x: number; y: number; w: number; children: ReactNode }) {
  const left = x > w * 0.6 ? undefined : x + 12;
  const right = x > w * 0.6 ? w - x + 12 : undefined;
  return <div className="chart-tip" style={{ left, right, top: Math.max(0, y - 10) }}>{children}</div>;
}

export function LineChart({ series, width, height, xLabel, yFormat = (v) => fmt(v, 3), yDomain, xFormat = (v) => fmt(v, 1), reference }: {
  series: Series[]; width: number; height: number; xLabel: string; yFormat?: (v: number) => string; yDomain?: [number, number];
  xFormat?: (v: number) => string; reference?: [number, number][];
}) {
  const [hover, setHover] = useState<number | null>(null);
  const ref = useRef<SVGSVGElement>(null);
  const pad = { l: 46, r: series.length > 1 ? 70 : 14, t: 10, b: 30 };
  const all = series.flatMap((s) => s.points);
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs, reference ? 0 : Infinity), x1 = Math.max(...xs, reference ? 1 : -Infinity);
  let [y0, y1] = yDomain ?? [Math.min(...ys), Math.max(...ys)];
  if (!yDomain) { const span = y1 - y0 || Math.abs(y1) || 1; y0 -= span * 0.06; y1 += span * 0.06; if (Math.min(...ys) >= 0 && y0 < 0) y0 = 0; }
  const W = width - pad.l - pad.r, H = height - pad.t - pad.b;
  const sx = (v: number) => pad.l + (x1 === x0 ? W / 2 : ((v - x0) / (x1 - x0)) * W);
  const sy = (v: number) => pad.t + H - ((v - y0) / (y1 - y0 || 1)) * H;
  const path = (pts: [number, number][]) => pts.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join("");
  const yt = ticks(y0, y1), xt = ticks(x0, x1, 5);

  if (!all.length) return <div className="chart-empty" style={{ width, height }}>Waiting for the first numbers</div>;

  const nearest = (s: Series, x: number) => s.points.reduce((b, p) => (Math.abs(p[0] - x) < Math.abs(b[0] - x) ? p : b), s.points[0]);
  const hx = hover;
  return (
    <div className="chart" style={{ width, height }}>
      <svg ref={ref} width={width} height={height}
        onMouseMove={(e) => {
          const r = ref.current!.getBoundingClientRect();
          const v = x0 + ((e.clientX - r.left - pad.l) / W) * (x1 - x0);
          setHover(Math.min(x1, Math.max(x0, v)));
        }}
        onMouseLeave={() => setHover(null)}>
        {yt.map((v) => (
          <g key={`y${v}`}>
            <line x1={pad.l} x2={pad.l + W} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={pad.l - 8} y={sy(v)} textAnchor="end" dominantBaseline="central" className="axis">{yFormat(v)}</text>
          </g>
        ))}
        {xt.map((v) => <text key={`x${v}`} x={sx(v)} y={pad.t + H + 16} textAnchor="middle" className="axis">{xFormat(v)}</text>)}
        <text x={pad.l + W} y={height - 2} textAnchor="end" className="axis">{xLabel}</text>
        {reference && <path d={path(reference)} className="ref" />}
        {series.map((s) => (
          <g key={s.name}>
            <path d={path(s.points)} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.dashed ? "5 4" : undefined} />
            {s.markers && s.points.map((p, i) => <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={4} fill={s.color} stroke="#fff" strokeWidth={2} />)}
            {series.length > 1 && s.points.length > 0 && (
              <text x={sx(s.points.at(-1)![0]) + 8} y={sy(s.points.at(-1)![1])} dominantBaseline="central" className="direct">{s.name}</text>
            )}
          </g>
        ))}
        {hx != null && (
          <g>
            <line x1={sx(hx)} x2={sx(hx)} y1={pad.t} y2={pad.t + H} className="cross" />
            {series.map((s) => { const p = nearest(s, hx); return p && <circle key={s.name} cx={sx(p[0])} cy={sy(p[1])} r={4.5} fill={s.color} stroke="#fff" strokeWidth={2} />; })}
          </g>
        )}
      </svg>
      {hx != null && (
        <Tip x={sx(hx)} y={pad.t} w={width}>
          {series.map((s) => { const p = nearest(s, hx); return p && <div key={s.name}><i style={{ background: s.color }} />{s.name}<b>{yFormat(p[1])}</b><small>at {xFormat(p[0])}</small></div>; })}
        </Tip>
      )}
      {series.length > 1 && (
        <div className="legend">{series.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}</div>
      )}
    </div>
  );
}

/** Confusion matrix: rows are true labels, columns predictions, shaded by the share of each true label. */
export function Confusion({ labels, matrix, size }: { labels: string[]; matrix: number[][]; size: number }) {
  const [hover, setHover] = useState<[number, number] | null>(null);
  const k = labels.length;
  const lab = Math.min(96, Math.max(...labels.map((l) => l.length)) * 7 + 8);
  const cell = Math.max(14, Math.floor((size - lab) / k));
  const totals = matrix.map((r) => r.reduce((a, b) => a + b, 0));
  const shade = (v: number) => SEQ[Math.min(SEQ.length - 1, Math.round(v * (SEQ.length - 1)))];
  const w = lab + cell * k, h = lab + cell * k;
  return (
    <div className="chart" style={{ width: w, height: h }}>
      <svg width={w} height={h} role="table" aria-label="Confusion matrix">
        {labels.map((l, i) => (
          <g key={l}>
            <text x={lab - 6} y={lab + i * cell + cell / 2} textAnchor="end" dominantBaseline="central" className={`axis ${hover?.[0] === i ? "strong" : ""}`}>{l}</text>
            <text transform={`translate(${lab + i * cell + cell / 2},${lab - 6}) rotate(-50)`} className={`axis ${hover?.[1] === i ? "strong" : ""}`}>{l}</text>
          </g>
        ))}
        {matrix.map((row, i) => row.map((v, j) => {
          const share = totals[i] ? v / totals[i] : 0;
          return (
            <g key={`${i}-${j}`} onMouseEnter={() => setHover([i, j])} onMouseLeave={() => setHover(null)}>
              <rect x={lab + j * cell + 1} y={lab + i * cell + 1} width={cell - 2} height={cell - 2} rx={2} fill={v ? shade(share) : "#F4F6F5"}
                stroke={i === j ? "#1E2321" : "none"} strokeWidth={i === j ? 1 : 0} />
              {v > 0 && cell >= 22 && (
                <text x={lab + j * cell + cell / 2} y={lab + i * cell + cell / 2} textAnchor="middle" dominantBaseline="central"
                  className="cellnum" fill={share > 0.55 ? "#fff" : "#1E2321"}>{v}</text>
              )}
            </g>
          );
        }))}
      </svg>
      {hover && (
        <Tip x={lab + hover[1] * cell + cell} y={lab + hover[0] * cell} w={w}>
          <div>True <b>{labels[hover[0]]}</b></div>
          <div>Predicted <b>{labels[hover[1]]}</b></div>
          <div><b>{fmt(matrix[hover[0]][hover[1]])}</b> rows, {totals[hover[0]] ? ((matrix[hover[0]][hover[1]] / totals[hover[0]]) * 100).toFixed(1) : 0}% of {labels[hover[0]]}</div>
        </Tip>
      )}
    </div>
  );
}

export function Histogram({ counts, edges, width, height, xLabel }: { counts: number[]; edges: number[]; width: number; height: number; xLabel: string }) {
  const [hover, setHover] = useState<number | null>(null);
  const pad = { l: 40, r: 10, t: 8, b: 30 };
  const W = width - pad.l - pad.r, H = height - pad.t - pad.b;
  const max = Math.max(...counts, 1);
  const bw = W / counts.length;
  const xt = ticks(edges[0], edges.at(-1)!, 4);
  const sx = (v: number) => pad.l + ((v - edges[0]) / (edges.at(-1)! - edges[0] || 1)) * W;
  return (
    <div className="chart" style={{ width, height }}>
      <svg width={width} height={height}>
        {ticks(0, max, 3).map((v) => <g key={v}><line x1={pad.l} x2={pad.l + W} y1={pad.t + H - (v / max) * H} y2={pad.t + H - (v / max) * H} className="grid" /><text x={pad.l - 6} y={pad.t + H - (v / max) * H} textAnchor="end" dominantBaseline="central" className="axis">{fmt(v)}</text></g>)}
        {counts.map((c, i) => (
          <rect key={i} x={pad.l + i * bw + 1} y={pad.t + H - (c / max) * H} width={Math.max(1, bw - 2)} height={(c / max) * H} rx={2}
            fill={hover === i ? SERIES[0] : "#6aabf1"} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />
        ))}
        {xt.map((v) => <text key={v} x={sx(v)} y={pad.t + H + 16} textAnchor="middle" className="axis">{fmt(v, 2)}</text>)}
        <text x={pad.l + W} y={height - 2} textAnchor="end" className="axis">{xLabel}</text>
      </svg>
      {hover != null && <Tip x={pad.l + hover * bw + bw} y={pad.t} w={width}><div>{fmt(edges[hover], 2)} to {fmt(edges[hover + 1], 2)}</div><div><b>{fmt(counts[hover])}</b> rows</div></Tip>}
    </div>
  );
}

export function Scatter({ points, width, height }: { points: [number, number][]; width: number; height: number }) {
  const pad = { l: 46, r: 12, t: 8, b: 30 };
  const W = width - pad.l - pad.r, H = height - pad.t - pad.b;
  const vals = points.flat();
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const s = (v: number) => (v - lo) / (hi - lo || 1);
  const t = useMemo(() => ticks(lo, hi, 4), [lo, hi]);
  return (
    <div className="chart" style={{ width, height }}>
      <svg width={width} height={height}>
        {t.map((v) => <g key={v}><line x1={pad.l} x2={pad.l + W} y1={pad.t + H - s(v) * H} y2={pad.t + H - s(v) * H} className="grid" /><text x={pad.l - 6} y={pad.t + H - s(v) * H} textAnchor="end" dominantBaseline="central" className="axis">{fmt(v, 1)}</text><text x={pad.l + s(v) * W} y={pad.t + H + 16} textAnchor="middle" className="axis">{fmt(v, 1)}</text></g>)}
        <line x1={pad.l} y1={pad.t + H} x2={pad.l + W} y2={pad.t} className="ref" />
        {points.map(([a, b], i) => <circle key={i} cx={pad.l + s(a) * W} cy={pad.t + H - s(b) * H} r={3} fill={SERIES[0]} opacity={0.55}><title>true {fmt(a, 2)}, predicted {fmt(b, 2)}</title></circle>)}
        <text x={pad.l + W} y={height - 2} textAnchor="end" className="axis">true value, predicted on the vertical</text>
      </svg>
    </div>
  );
}

/** Horizontal bars as HTML, with the value printed beside each bar. */
export function Bars({ rows, max = 1, format, color = SERIES[0] }: { rows: { label: string; value: number; note?: string }[]; max?: number; format: (v: number) => string; color?: string }) {
  return (
    <div className="hbars">
      {rows.map((r) => (
        <div key={r.label} className="hbar" title={`${r.label}: ${format(r.value)}${r.note ? `, ${r.note}` : ""}`}>
          <span>{r.label}</span>
          <i><em style={{ width: `${Math.max(0, Math.min(1, r.value / max)) * 100}%`, background: color }} /></i>
          <b>{format(r.value)}</b>
        </div>
      ))}
    </div>
  );
}
