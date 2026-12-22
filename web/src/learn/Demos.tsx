import { useMemo, useState, type ReactNode } from "react";
import { SERIES } from "../ui/charts";

const [BLUE, ORANGE] = SERIES;
const LABELS = ["refund", "delivery", "technical", "praise"];
const pc = (v: number) => `${Math.round(v * 100)}%`;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
/** Repeatable "random" numbers between -1 and 1, so a diagram looks the same every time. */
const noise = (i: number) => { const x = Math.sin(i * 127.1 + 11.7) * 43758.5453; return 2 * (x - Math.floor(x)) - 1; };

function Slider({ label, value, min, max, step = 0.1, onChange, show }: { label: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; show?: string }) {
  return <label className="dslide"><span>{label}</span><input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} aria-valuetext={show} /><output>{show ?? value.toFixed(1)}</output></label>;
}
const line = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");
/** A plot area that maps data to the picture, with a frame and named axes. */
function Plot({ x, y, xLabel, yLabel, label, children, height = 220 }: {
  x: [number, number]; y: [number, number]; xLabel: string; yLabel: string; label: string; height?: number;
  children: (sx: (v: number) => number, sy: (v: number) => number) => ReactNode;
}) {
  const W = 520, H = height, L = 34, B = 26;
  const sx = (v: number) => L + ((v - x[0]) / (x[1] - x[0])) * (W - L - 10), sy = (v: number) => H - B - ((v - y[0]) / (y[1] - y[0])) * (H - B - 10);
  return (
    <svg className="dplot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      <path d={`M${L} 8V${H - B}H${W - 8}`} fill="none" stroke="#9AA8A1" />
      <text x={(W + L) / 2} y={H - 6} textAnchor="middle">{xLabel}</text><text transform={`translate(14 ${(H - B) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
      {children(sx, sy)}
    </svg>
  );
}
function Bar({ name, value, max = 1, text, color = BLUE }: { name: string; value: number; max?: number; text: string; color?: string }) {
  return <div className="dbar"><span>{name}</span><i><em style={{ width: `${Math.max(0, Math.min(1, value / max)) * 100}%`, background: color }} /></i><b>{text}</b></div>;
}

function Neuron() {
  const [v, set] = useState({ cloud: 0.8, wind: 0.5, wc: 3, ww: 1, b: -2 });
  const z = v.cloud * v.wc + v.wind * v.ww + v.b;
  const s = (k: keyof typeof v) => (x: number) => set({ ...v, [k]: x });
  return (
    <>
      <div className="dcols"><div><Slider label="Clouds" value={v.cloud} min={0} max={1} onChange={s("cloud")} /><Slider label="Wind" value={v.wind} min={0} max={1} onChange={s("wind")} /></div>
        <div><Slider label="Weight of clouds" value={v.wc} min={-4} max={4} onChange={s("wc")} /><Slider label="Weight of wind" value={v.ww} min={-4} max={4} onChange={s("ww")} /><Slider label="Bias" value={v.b} min={-4} max={4} onChange={s("b")} /></div></div>
      <p className="dsum">({v.cloud.toFixed(1)} × {v.wc.toFixed(1)}) + ({v.wind.toFixed(1)} × {v.ww.toFixed(1)}) + ({v.b.toFixed(1)}) = <b>{z.toFixed(2)}</b></p>
      <div className="dcentre" role="img" aria-label={`Score ${z.toFixed(2)}`}><i style={{ left: z < 0 ? `${50 + (Math.max(z, -8) / 8) * 50}%` : "50%", width: `${(Math.min(Math.abs(z), 8) / 8) * 50}%`, background: z < 0 ? ORANGE : BLUE }} /></div>
      <p className="dsay">{z > 0 ? "Above zero: take the umbrella." : "Zero or below: leave it at home."}</p>
    </>
  );
}

function Descent() {
  const [lr, setLr] = useState(0.1);
  const [path, setPath] = useState([-4]);
  const loss = (w: number) => 0.5 * w * w;
  const w = path.at(-1)!;
  const step = (n: number) => setPath((p) => { const q = [...p]; for (let i = 0; i < n; i++) q.push(Math.max(-60, Math.min(60, q.at(-1)! - lr * q.at(-1)!))); return q; });
  const shown = path.filter((v) => Math.abs(v) <= 5.2);
  return (
    <>
      <Slider label="Learning rate" value={lr} min={0.02} max={2.2} step={0.02} show={lr.toFixed(2)} onChange={(v) => { setLr(v); setPath([-4]); }} />
      <Plot x={[-5.2, 5.2]} y={[0, 14]} xLabel="weight" yLabel="loss" label={`A valley. The weight is ${w.toFixed(2)} and the loss is ${loss(w).toFixed(2)} after ${path.length - 1} steps`}>
        {(sx, sy) => <>
          <path d={line(range(105).map((i) => { const x = -5.2 + i * 0.1; return [sx(x), sy(loss(x))]; }))} fill="none" stroke="#9AA8A1" strokeWidth="2.5" />
          <path d={line(shown.map((v) => [sx(v), sy(loss(v))]))} fill="none" stroke={ORANGE} strokeWidth="1.5" />
          {shown.map((v, i) => <circle key={i} cx={sx(v)} cy={sy(loss(v))} r={i === shown.length - 1 && Math.abs(w) <= 5.2 ? 7 : 3} fill={ORANGE} />)}
        </>}
      </Plot>
      <div className="dbtns"><button className="btn sm primary" onClick={() => step(1)}>Step</button><button className="btn sm" onClick={() => step(10)}>10 steps</button><button className="btn sm ghost" onClick={() => setPath([-4])}>Start again</button>
        <span>{path.length - 1} {path.length === 2 ? "step" : "steps"}, loss {Math.abs(w) >= 60 ? "off the chart" : loss(w).toFixed(loss(w) < 0.1 ? 4 : 2)}</span></div>
      <p className="dsay">{lr < 0.06 ? "Tiny steps. It will get there, but it takes very long." : lr < 1 ? "It moves steadily down to the bottom." : lr < 2 ? "It jumps across the valley each time, but still gets closer." : lr === 2 ? "It jumps from side to side and never gets lower." : "Every jump lands higher than the last. This is what a training run looks like when the loss explodes."}</p>
    </>
  );
}

const soft = (z: number[], t = 1) => { const m = Math.max(...z), e = z.map((x) => Math.exp((x - m) / t)), s = e.reduce((a, b) => a + b, 0); return e.map((x) => x / s); };
function Softmax() {
  const [z, setZ] = useState([1, 2, 0.1, -1]);
  const p = soft(z);
  return <div className="dcols"><div>{LABELS.map((l, i) => <Slider key={l} label={l} value={z[i]} min={-5} max={5} onChange={(v) => setZ(z.map((x, j) => (j === i ? v : x)))} />)}</div>
    <div className="dbars">{LABELS.map((l, i) => <Bar key={l} name={l} value={p[i]} text={`${(p[i] * 100).toFixed(1)}%`} />)}</div></div>;
}

const CURVES: Record<string, (z: number) => number> = {
  ReLU: (z) => Math.max(0, z), GELU: (z) => 0.5 * z * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3))), SiLU: (z) => z / (1 + Math.exp(-z)), Tanh: Math.tanh,
};
function Activation() {
  const [name, setName] = useState("ReLU");
  const [z, setZ] = useState(-1);
  const f = CURVES[name];
  return (
    <>
      <div className="seg" role="radiogroup" aria-label="Curve">{Object.keys(CURVES).map((k) => <button key={k} role="radio" aria-checked={k === name} className={k === name ? "on" : ""} onClick={() => setName(k)}>{k}</button>)}</div>
      <Plot x={[-4, 4]} y={[-1.2, 4]} xLabel="input" yLabel="output" label={`${name}: input ${z.toFixed(1)} gives ${f(z).toFixed(2)}`}>
        {(sx, sy) => <>
          <path d={`M${sx(-4)} ${sy(0)}H${sx(4)}M${sx(0)} ${sy(-1.2)}V${sy(4)}`} stroke="#DDE5E0" />
          <path d={line(range(161).map((i) => [sx(-4 + i / 20), sy(f(-4 + i / 20))]))} fill="none" stroke={BLUE} strokeWidth="3" /><circle cx={sx(z)} cy={sy(f(z))} r="7" fill={ORANGE} />
        </>}
      </Plot>
      <Slider label="Input" value={z} min={-4} max={4} onChange={setZ} /><p className="dsay">{name} turns {z.toFixed(1)} into <b>{f(z).toFixed(2)}</b>.</p>
    </>
  );
}

function Size() {
  const [w, setW] = useState(512);
  const [d, setD] = useState(3);
  const units = range(d).map(() => w);
  const params = [...units, 4].map((u, i) => (i ? units[i - 1] : 684) * u + u);
  const total = params.reduce((a, b) => a + b, 0), most = Math.max(...params);
  return (
    <>
      <Slider label="Units in each layer" value={Math.log2(w)} min={4} max={12} step={1} show={String(w)} onChange={(v) => setW(2 ** v)} />
      <Slider label="Hidden layers" value={d} min={1} max={6} step={1} show={String(d)} onChange={setD} />
      <div className="dbars">{params.map((p, i) => <Bar key={i} name={i === d ? "Output, 4 units" : `Layer ${i + 1}`} value={p} max={most} text={p.toLocaleString("en")} />)}</div>
      <p className="dsay"><b>{total.toLocaleString("en")}</b> parameters, about {total * 4 < 1e6 ? `${Math.round((total * 4) / 1e3)} KB` : `${((total * 4) / 1e6).toFixed(1)} MB`} at 4 bytes each. The input has 684 features, as in the practice project.</p>
    </>
  );
}

/** Least squares fit of a polynomial, solved with elimination. The tiny ridge keeps the high degrees stable. */
function fit(xs: number[], ys: number[], deg: number): (x: number) => number {
  const n = deg + 1, A = range(n).map((r) => [...range(n).map((c) => xs.reduce((s, x) => s + x ** (r + c), 0) + (r === c ? 1e-9 : 0)), xs.reduce((s, x, i) => s + ys[i] * x ** r, 0)]);
  for (let c = 0; c < n; c++) {
    const best = range(n).slice(c).reduce((a, b) => (Math.abs(A[b][c]) > Math.abs(A[a][c]) ? b : a), c);
    [A[c], A[best]] = [A[best], A[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const k = A[r][c] / A[c][c]; for (let j = c; j <= n; j++) A[r][j] -= k * A[c][j]; }
  }
  return (x) => range(n).reduce((s, i) => s + (A[i][n] / A[i][i]) * x ** i, 0);
}
function Overfit() {
  const [deg, setDeg] = useState(1);
  const truth = (x: number) => Math.sin(x * 2.8);
  const tx = range(10).map((i) => -1 + (2 * i) / 9), ty = tx.map((x, i) => truth(x) + 0.32 * noise(i + 3)), vx = range(40).map((i) => -0.98 + i * 0.05), vy = vx.map((x, i) => truth(x) + 0.32 * noise(i + 50));
  const f = fit(tx, ty, deg);
  const mse = (xs: number[], ys: number[]) => xs.reduce((s, x, i) => s + (f(x) - ys[i]) ** 2, 0) / xs.length;
  const a = mse(tx, ty), b = mse(vx, vy);
  return (
    <>
      <Slider label="Freedom of the curve" value={deg} min={1} max={9} step={1} show={String(deg)} onChange={setDeg} />
      <Plot x={[-1.05, 1.05]} y={[-1.9, 1.9]} xLabel="input" yLabel="answer" label={`Error on training dots ${a.toFixed(3)}, on new dots ${b.toFixed(3)}`}>
        {(sx, sy) => <>
          <path d={line(range(106).map((i) => [sx(-1.05 + i * 0.02), sy(truth(-1.05 + i * 0.02))]))} fill="none" stroke="#9AA8A1" strokeWidth="2" strokeDasharray="5 5" />
          <path d={line(range(201).map((i) => [sx(-1 + i * 0.01), sy(Math.max(-1.9, Math.min(1.9, f(-1 + i * 0.01))))]))} fill="none" stroke={BLUE} strokeWidth="3" />
          {tx.map((x, i) => <circle key={x} cx={sx(x)} cy={sy(ty[i])} r="5.5" fill={ORANGE} />)}
        </>}
      </Plot>
      <div className="dbars"><Bar name="Error on training dots" value={a} max={0.5} text={a.toFixed(3)} color={ORANGE} /><Bar name="Error on new dots" value={b} max={0.5} text={b.toFixed(3)} /></div>
      <p className="dsay">{deg < 3 ? "Too stiff: it misses the pattern. This is underfitting." : deg < 6 ? "It follows the hidden pattern, shown as a dashed line." : "It chases every training dot. The training error shrinks while the error on new dots grows: overfitting."}</p>
    </>
  );
}

const ANSWERS = range(80).map((i) => { const c = 0.3 + 0.69 * ((i + 0.5) / 80); return { c, ok: (noise(i + 200) + 1) / 2 < c * 0.97 }; });
function Threshold() {
  const [t, setT] = useState(0.6);
  const yes = ANSWERS.filter((a) => a.c >= t), ok = yes.filter((a) => a.ok).length;
  return (
    <>
      <Slider label="Answer when at least" value={t} min={0.3} max={0.95} step={0.01} show={pc(t)} onChange={setT} />
      <div className="ddots" role="img" aria-label={`${yes.length} of 80 answered, ${ok} right`}>{ANSWERS.map((a, i) => <i key={i} className={a.c < t ? "ask" : a.ok ? "ok" : "no"} />)}</div>
      <p className="dkey"><i className="ok" /> right <i className="no" /> wrong <i className="ask" /> passed to a person. Least sure first.</p>
      <div className="dbars"><Bar name="Messages answered" value={yes.length / 80} text={pc(yes.length / 80)} /><Bar name="Accuracy of the answers" value={yes.length ? ok / yes.length : 0} text={yes.length ? pc(ok / yes.length) : "–"} color={ORANGE} /></div>
    </>
  );
}

const TEXTS: [string, number, number][] = [["my parcel is late", 0.95, 0.3], ["the package has not arrived", 0.9, 0.42], ["I want my money back", 0.1, 0.98], ["please refund me", 0.2, 0.94], ["the screen is broken", -0.9, 0.35], ["I love this lamp", -0.35, -0.92]];
function Embedding() {
  const [a, setA] = useState(0);
  const [b, setB] = useState(1);
  const cos = (TEXTS[a][1] * TEXTS[b][1] + TEXTS[a][2] * TEXTS[b][2]) / (Math.hypot(TEXTS[a][1], TEXTS[a][2]) * Math.hypot(TEXTS[b][1], TEXTS[b][2]));
  const pick = (v: number, set: (n: number) => void, name: string, c: string) => <label className="dpick"><i style={{ background: c }} />{name}<select value={v} onChange={(e) => set(Number(e.target.value))}>{TEXTS.map((t, i) => <option key={t[0]} value={i}>{t[0]}</option>)}</select></label>;
  return (
    <div className="dcols">
      <div>{pick(a, setA, "First", BLUE)}{pick(b, setB, "Second", ORANGE)}
        <p className="dsay">Similarity <b>{cos.toFixed(2)}</b>. {cos > 0.9 ? "Nearly the same direction, so nearly the same meaning." : cos > 0.3 ? "Somewhat related." : cos > -0.3 ? "Hardly related." : "Pointing away from each other."}</p>
        <p className="muted">Placed by hand, in two directions, to show the idea. Real embeddings have hundreds.</p></div>
      <svg className="dplot dsquare" viewBox="-130 -130 260 260" role="img" aria-label={`Two arrows with similarity ${cos.toFixed(2)}`}>
        <circle r="112" fill="none" stroke="#DDE5E0" /><path d="M-120 0H120M0 -120V120" stroke="#DDE5E0" />
        {TEXTS.map((t, i) => <g key={t[0]}><path d={`M0 0L${t[1] * 100} ${-t[2] * 100}`} stroke={i === a ? BLUE : i === b ? ORANGE : "#C3CFC7"} strokeWidth={i === a || i === b ? 4 : 1.5} /><circle cx={t[1] * 100} cy={-t[2] * 100} r={i === a || i === b ? 7 : 4} fill={i === a ? BLUE : i === b ? ORANGE : "#C3CFC7"} /></g>)}
      </svg>
    </div>
  );
}

const SENT = ["hello", "my", "new", "lamp", "will", "not", "turn", "on", "please", "help"], LOOKS = ["not", "turn", "on"];
function Convolution() {
  const [at, setAt] = useState(0);
  const scores = range(SENT.length - 2).map((i) => LOOKS.filter((w, k) => SENT[i + k] === w).length / 3);
  return (
    <>
      <p>The filter looks for <b>“{LOOKS.join(" ")}”</b>.</p>
      <div className="dwords">{SENT.map((w, i) => <span key={i} className={i >= at && i < at + 3 ? "in" : ""}>{w}</span>)}</div>
      <div className="dbtns"><button className="btn sm" disabled={!at} onClick={() => setAt(at - 1)} aria-label="Slide left">←</button><button className="btn sm primary" disabled={at === scores.length - 1} onClick={() => setAt(at + 1)} aria-label="Slide right">→</button>
        <span>Match here: <b>{pc(scores[at])}</b></span></div>
      <div className="dcolsbar" role="img" aria-label={`Best match so far ${pc(Math.max(...scores.slice(0, at + 1)))}`}>{scores.map((s, i) => <i key={i} style={{ height: `${i <= at ? 6 + s * 60 : 2}px`, background: i === at ? ORANGE : BLUE, opacity: i <= at ? 1 : 0.25 }} />)}</div>
      <p className="dsay">Max pooling keeps the highest match so far: <b>{pc(Math.max(...scores.slice(0, at + 1)))}</b>.</p>
    </>
  );
}

const WORDS = ["the", "lamp", "fell", "on", "the", "table", "and", "it", "broke"];
const LOOK: Record<number, number[]> = {
  1: [18, 30, 20, 2, 2, 5, 1, 7, 15], 2: [3, 42, 18, 12, 3, 16, 2, 2, 2], 5: [4, 6, 18, 22, 20, 24, 2, 2, 2], 7: [4, 62, 6, 1, 3, 14, 1, 3, 6], 8: [2, 30, 14, 1, 2, 5, 3, 30, 13],
};
function Attention() {
  const [w, setW] = useState(7);
  return (
    <>
      <div className="dwords big">{WORDS.map((x, i) => {
        const p = LOOK[w][i];
        const style = { background: `color-mix(in srgb, ${BLUE} ${p}%, white)`, color: p > 55 ? "#fff" : undefined };
        return LOOK[i] ? <button key={i} aria-pressed={i === w} className={i === w ? "on" : ""} style={style} onClick={() => setW(i)}>{x}<small>{p}%</small></button> : <span key={i} style={style}>{x}<small>{p}%</small></span>;
      })}</div>
      <p className="dsay">“{WORDS[w]}” looks most at “{WORDS[LOOK[w].indexOf(Math.max(...LOOK[w]))]}”. Pick any outlined word.</p>
      <p className="muted">Made-up numbers that show the idea. In a real model they are learned, and every head has its own.</p>
    </>
  );
}

function Schedule() {
  const [warm, setWarm] = useState(0.05);
  const [top, setTop] = useState(-2);
  const rate = (s: number) => 10 ** top * (s < warm ? s / warm : 0.05 + 0.95 * 0.5 * (1 + Math.cos((Math.PI * (s - warm)) / (1 - warm))));
  const show = (10 ** top).toPrecision(2).replace(/\.?0+$/, "");
  return (
    <>
      <Slider label="Warm-up share" value={warm} min={0.01} max={0.5} step={0.01} show={pc(warm)} onChange={setWarm} /><Slider label="Top learning rate" value={top} min={-4} max={-1.5} step={0.25} show={show} onChange={setTop} />
      <Plot x={[0, 1]} y={[0, 0.032]} xLabel="training, from start to end" yLabel="learning rate" label={`The rate rises for ${pc(warm)} of training to ${show} and then falls along a curve`} height={190}>
        {(sx, sy) => <path d={line(range(201).map((i) => [sx(i / 200), sy(rate(i / 200))]))} fill="none" stroke={BLUE} strokeWidth="3" />}
      </Plot>
    </>
  );
}

function Quantise() {
  const [bits, setBits] = useState(3);
  const n = 2 ** (bits - 1) - 1, q = (v: number) => Math.round(v * n) / n;
  const pts = range(401).map((i) => i / 400), wave = (x: number) => Math.sin(x * 6.28);
  const err = pts.reduce((s, x) => s + Math.abs(wave(x) - q(wave(x))), 0) / pts.length;
  return (
    <>
      <Slider label="Bits for each number" value={bits} min={2} max={8} step={1} show={String(bits)} onChange={setBits} />
      <Plot x={[0, 1]} y={[-1.1, 1.1]} xLabel="position" yLabel="value" label={`${bits} bits, average error ${err.toFixed(4)}`} height={190}>
        {(sx, sy) => <><path d={line(pts.map((x) => [sx(x), sy(wave(x))]))} fill="none" stroke="#9AA8A1" strokeWidth="2" /><path d={line(pts.map((x) => [sx(x), sy(q(wave(x)))]))} fill="none" stroke={BLUE} strokeWidth="2.5" /></>}
      </Plot>
      <p className="dsay">{2 * n + 1} different values, average error <b>{err.toFixed(4)}</b>. The file is {(32 / bits).toFixed(bits % 2 && bits !== 8 ? 1 : 0)} times smaller than with 32 bits.</p>
    </>
  );
}

const DOTS = range(45).map((i) => { const c = [[2.2, 7], [7.4, 7.6], [5.2, 2.4]][i % 3]; return [c[0] + 1.5 * noise(i + 300), c[1] + 1.5 * noise(i + 400)] as [number, number]; });
const CENTRES: [number, number][] = [[1, 1], [2.5, 1.5], [9, 5]];
const THREE = [BLUE, ORANGE, "#0B6E62"];
function Clusters() {
  const [c, setC] = useState(CENTRES);
  const [n, setN] = useState(0);
  const near = useMemo(() => DOTS.map((d) => c.reduce((b, k, i) => (Math.hypot(d[0] - k[0], d[1] - k[1]) < Math.hypot(d[0] - c[b][0], d[1] - c[b][1]) ? i : b), 0)), [c]);
  const step = () => { setC(c.map((k, i) => { const m = DOTS.filter((_, j) => near[j] === i); return m.length ? [m.reduce((s, d) => s + d[0], 0) / m.length, m.reduce((s, d) => s + d[1], 0) / m.length] : k; })); setN(n + 1); };
  const J = DOTS.reduce((s, d, i) => s + (d[0] - c[near[i]][0]) ** 2 + (d[1] - c[near[i]][1]) ** 2, 0);
  return (
    <>
      <Plot x={[0, 10]} y={[0, 10]} xLabel="first number" yLabel="second number" label={`45 points in 3 groups after ${n} steps, total ${J.toFixed(0)}`}>
        {(sx, sy) => <>{DOTS.map((d, i) => <circle key={i} cx={sx(d[0])} cy={sy(d[1])} r="4.5" fill={THREE[near[i]]} opacity=".75" />)}
          {c.map((k, i) => <path key={i} d="M-9 0H9M0 -9V9" transform={`translate(${sx(k[0])} ${sy(k[1])})`} stroke={THREE[i]} strokeWidth="5" strokeLinecap="round" />)}</>}
      </Plot>
      <div className="dbtns"><button className="btn sm primary" onClick={step}>Step</button><button className="btn sm ghost" onClick={() => { setC(CENTRES); setN(0); }}>Start again</button><span>{n} {n === 1 ? "step" : "steps"}, total distance {J.toFixed(0)}. The crosses are the centres.</span></div>
    </>
  );
}

const DEMOS: Record<string, () => ReactNode> = {
  neuron: Neuron, descent: Descent, softmax: Softmax, activation: Activation, size: Size, overfit: Overfit, threshold: Threshold, embedding: Embedding,
  convolution: Convolution, attention: Attention, schedule: Schedule, quantise: Quantise, clusters: Clusters,
};
export function Demo({ name, caption }: { name: string; caption: string }) {
  const D = DEMOS[name];
  return D ? <figure className="demo"><figcaption>{caption}</figcaption><D /></figure> : null;
}
