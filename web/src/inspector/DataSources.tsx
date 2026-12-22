import { useState } from "react";
import { api, fmt, type SearchHit } from "../api";
import { useStore } from "../store";
import { About, NO_ABOUT } from "./About";
import { Seg } from "../ui/controls";

type Kind = "template" | "tabular" | "llm" | "copula";

const EXAMPLES: Record<Kind, (datasetId?: string) => unknown> = {
  template: () => ({
    classes: {
      trade: { templates: ["(what|show me what) do you (sell|have)", "(can|could) I buy (a|some) {item}", "how much for (the|a) {item}", "I want to sell (my|this) {item}", "(any|got) {item} for sale"] },
      quest: { templates: ["(got|have you got) any (work|jobs) [for me]", "is there (a quest|anything to do) [around here]", "I seek (adventure|glory)", "who needs (help|a hero)", "(any|got) monsters to (slay|fight)"] },
      smalltalk: { templates: ["(nice|lovely|awful) weather [today]", "how are you [doing]", "(hello|hi|greetings) [there] [friend]", "what's your name", "(tell me|any) news [from town]"] },
    },
    slots: { item: ["sword", "shield", "potion", "bow", "arrows", "bread", "herbs", "map", "lantern", "rope", "helmet", "ring"] },
    rows_per_class: { train: 300, dev: 40, test: 60 },
    noise: { lowercase: 0.2, drop_punctuation: 0.2, typo: 0.05 },
    seed: 1,
  }),
  llm: () => ({
    task_description: "Lines a player types to an NPC in a fantasy game",
    classes: {
      trade: { description: "wants to buy or sell something", examples: ["what do you sell?"] },
      quest: { description: "asks for work, a quest or a task", examples: ["got any jobs?"] },
      smalltalk: { description: "chats about the weather, news or the NPC", examples: ["nice day, isn't it"] },
    },
    rows_per_class: { train: 200, dev: 30, test: 40 },
    styles: ["casual", "terse", "polite", "angry", "with typos"],
    per_call: 10, verify: true, min_words: 2, max_words: 25,
  }),
  tabular: () => ({
    columns: [
      { name: "level", type: "int", dist: "uniform", min: 1, max: 60 },
      { name: "gold", dist: "lognormal", mean: 4, std: 1, decimals: 0 },
      { name: "class", type: "category", values: ["mage", "rogue", "knight"], weights: [0.3, 0.3, 0.4] },
      { name: "power", formula: "level * 2 + log1p(gold)", noise_std: 3 },
    ],
    target: { name: "tier", default: "low", noise: 0.03, rules: [{ when: "power > 90", label: "high" }, { when: "power > 50", label: "mid" }] },
    rows: { train: 5000, dev: 600, test: 800 },
    seed: 1,
  }),
  copula: (id) => ({ dataset_id: id ?? "your-dataset-v1", rows: 5000, exclude: [] }),
};

const KIND_HINT: Record<Kind, string> = {
  template: "Fills in sentence patterns: (a|b) picks one, [x] is optional, {slot} draws from slots. Exact labels, instant, no GPU. Patterns are split between train and test, so the score measures new phrasings.",
  llm: "Asks a local model (Ollama or llama.cpp on this computer) to write varied examples per label, removes duplicates, and double-checks each label blind.",
  tabular: "Numbers and categories from distributions, formulas and labelling rules. Good for game stats, logs and telemetry.",
  copula: "Samples more rows that keep each column's distribution and the correlations of a real table you already linked.",
};

function Preview({ data }: { data: Record<string, unknown>[] }) {
  if (!data.length) return null;
  const cols = Object.keys(data[0]).filter((c) => c !== "template").slice(0, 5);
  return (
    <div className="preview-wrap">
      <table className="mini">
        <thead><tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>{data.slice(0, 12).map((r, i) => <tr key={i}>{cols.map((c) => <td key={c}>{String(r[c] ?? "")}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

export function GeneratePanel() {
  const manifest = useStore((s) => s.manifest);
  const useDataset = useStore((s) => s.useDataset);
  const track = useStore((s) => s.track);
  const notify = useStore((s) => s.notify);
  const [kind, setKind] = useState<Kind>("template");
  const [name, setName] = useState("npc-intents");
  const [about, setAbout] = useState(NO_ABOUT);
  const [text, setText] = useState(JSON.stringify(EXAMPLES.template(), null, 2));
  const [preview, setPreview] = useState<Record<string, unknown>[] | null>(null);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const pick = (k: Kind) => {
    setKind(k);
    setText(JSON.stringify(EXAMPLES[k](manifest?.id), null, 2));
    setPreview(null);
    setErr(null);
  };
  const parse = () => {
    try { return JSON.parse(text) as unknown; } catch (e) { setErr(`The spec is not valid JSON: ${(e as Error).message}`); return null; }
  };
  const doPreview = async () => {
    const spec = parse();
    if (!spec) return;
    setBusy("Previewing…");
    setErr(null);
    try {
      const r = await api.generate(kind, spec, name, true);
      if (r.job_id) {
        const job = await track(r);
        if (job.status !== "done") throw new Error(job.error ?? `Preview ${job.status}`);
        setPreview(job.result.rows ?? []);
        setWarnings(job.result.report?.warnings ?? []);
      } else {
        setPreview((r.examples ?? r.rows ?? []) as Record<string, unknown>[]);
        setWarnings(((r as { warnings?: string[] }).warnings) ?? []);
      }
    } catch (e) { setErr((e as Error).message); }
    setBusy(null);
  };
  const doGenerate = async () => {
    const spec = parse();
    if (!spec) return;
    setBusy("Generating…");
    setErr(null);
    try {
      const job = await track(await api.generate(kind, spec, name || undefined, false, about));
      if (job.status !== "done") throw new Error(job.error ?? `Generation ${job.status}`);
      const m = await api.dataset(job.result.dataset_id);
      useDataset(m);
      notify(`Generated ${m.name}: ${fmt(m.rows)} rows.${job.result.warnings?.length ? ` ${job.result.warnings[0]}` : ""}`);
    } catch (e) { setErr((e as Error).message); }
    setBusy(null);
  };

  return (
    <>
      <div className="field">
        <div className="field-label">Generator</div>
        <Seg label="Generator" value={kind} onChange={pick}
          options={[{ value: "template", label: "Patterns" }, { value: "llm", label: "Local LLM" }, { value: "tabular", label: "Table" }, { value: "copula", label: "Copy" }]} />
        <div className="field-hint">{KIND_HINT[kind]}</div>
      </div>
      <div className="field">
        <div className="field-label">Dataset name</div>
        <input className="text" value={name} onChange={(e) => setName(e.target.value)} aria-label="Dataset name" />
      </div>
      <About value={about} onChange={setAbout} />
      <div className="field">
        <div className="field-label">Spec <a className="linkbtn" href={api.guideUrl("synthetic")} target="_blank" rel="noreferrer">format guide</a></div>
        <textarea className="text code" rows={14} spellCheck={false} value={text} onChange={(e) => setText(e.target.value)} aria-label="Generator spec as JSON" />
      </div>
      <div className="inline">
        <button className="btn" disabled={!!busy} onClick={() => void doPreview()}>Preview</button>
        <button className="btn primary" disabled={!!busy} onClick={() => void doGenerate()}>{busy === "Generating…" ? "Generating…" : "Generate dataset"}</button>
      </div>
      {busy && <p className="busy">{busy}</p>}
      {err && <p className="errline">{err}</p>}
      {warnings.map((w) => <p key={w} className="warnline">{w}</p>)}
      {preview && <Preview data={preview} />}
    </>
  );
}

export function DownloadPanel() {
  const useDataset = useStore((s) => s.useDataset);
  const track = useStore((s) => s.track);
  const notify = useStore((s) => s.notify);
  const [source, setSource] = useState("huggingface");
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [chosen, setChosen] = useState<SearchHit | null>(null);
  const [info, setInfo] = useState<Awaited<ReturnType<typeof api.download>> | null>(null);
  const [config, setConfig] = useState<string>("");
  const [maxRows, setMaxRows] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [url, setUrl] = useState("");
  const [sha, setSha] = useState("");
  const [description, setDescription] = useState("");
  const [splits, setSplits] = useState<string[] | null>(null);

  const search = async () => {
    if (!q.trim()) return;
    setBusy("Searching…"); setErr(null); setChosen(null); setInfo(null);
    try { setHits(await api.search(q.trim(), source)); } catch (e) { setErr((e as Error).message); }
    setBusy(null);
  };
  const choose = async (h: SearchHit) => {
    setChosen(h); setInfo(null); setConfig(""); setSplits(null);
    if (h.source !== "huggingface") return;
    try {
      const r = await api.download({ source: h.source, ref: h.id, dry_run: true });
      setInfo(r);
      setConfig(Object.keys(r.configs ?? {})[0] ?? "");
    } catch (e) { setErr((e as Error).message); }
  };
  const download = async (src: string, ref: string) => {
    setBusy("Downloading and profiling…"); setErr(null);
    try {
      const job = await track(await api.download({ source: src, ref, config: config || undefined, max_rows: maxRows ? Number(maxRows) : undefined,
        splits: splits ?? undefined, sha256: src === "url" && sha.trim() ? sha.trim() : undefined, description: description || undefined }));
      if (job.status !== "done") throw new Error(job.error ?? `Download ${job.status}`);
      const m = await api.dataset(job.result.dataset_id);
      useDataset(m);
      notify(`Downloaded ${m.name}: ${fmt(m.rows)} rows. Check its licence before you ship a model trained on it.`);
    } catch (e) { setErr((e as Error).message); }
    setBusy(null);
  };

  return (
    <>
      <div className="field">
        <div className="field-label">Search</div>
        <Seg label="Source" value={source} onChange={(v) => { setSource(v); setHits(null); setChosen(null); setInfo(null); setConfig(""); setSplits(null); }}
          options={[{ value: "huggingface", label: "Hugging Face" }, { value: "openml", label: "OpenML" }, { value: "kaggle", label: "Kaggle" }, { value: "url", label: "A URL" }]} />
      </div>
      {source === "url" || source === "kaggle" ? (
        <div className="field">
          <input className="text" placeholder={source === "url" ? "https://… a CSV, JSONL, Parquet or zip" : "owner/dataset, from the page address"} value={url} onChange={(e) => setUrl(e.target.value)} aria-label={source === "url" ? "File URL" : "Kaggle dataset"} />
          {source === "url" && <input className="text" placeholder="SHA-256 to check, if you have it" value={sha} onChange={(e) => setSha(e.target.value)} aria-label="SHA-256 checksum" />}
          <input className="text" placeholder="What the data is, optional" value={description} onChange={(e) => setDescription(e.target.value)} aria-label="Description" />
          <button className="btn primary wide" disabled={!url.trim() || !!busy} onClick={() => void download(source, url.trim())}>Download</button>
          <div className="field-hint">{source === "kaggle" && "Needs KAGGLE_USERNAME and KAGGLE_KEY in .env. "}Archives are unpacked safely. Pickle files are never loaded.</div>
        </div>
      ) : (
        <div className="inline">
          <input className="text" placeholder={source === "huggingface" ? "e.g. intent classification" : "e.g. credit"} value={q} onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") void search(); }} aria-label="Search datasets" />
          <button className="btn" disabled={!q.trim() || !!busy} onClick={() => void search()}>Search</button>
        </div>
      )}
      {busy && <p className="busy">{busy}</p>}
      {err && <p className="errline">{err}</p>}
      {hits && hits.length === 0 && <p className="muted pad">Nothing found. Try other words.</p>}
      {hits && hits.length > 0 && (
        <ul className="hits">
          {hits.map((h) => (
            <li key={`${h.source}:${h.id}`}>
              <button className={chosen?.id === h.id ? "on" : ""} onClick={() => void choose(h)}>
                <b>{h.name ?? h.id}</b>
                <span>{h.downloads != null ? `${fmt(h.downloads)} downloads` : h.rows != null ? `${fmt(Number(h.rows))} rows, ${fmt(Number(h.columns))} columns` : ""}
                  {h.license ? `, ${h.license}` : ""}</span>
                {h.description && <small>{h.description}</small>}
              </button>
            </li>
          ))}
        </ul>
      )}
      {chosen && (
        <div className="card">
          <div className="card-hd"><b>{chosen.name ?? chosen.id}</b><a className="linkbtn" href={chosen.url} target="_blank" rel="noreferrer">Open page</a></div>
          {info && (
            <>
              <div className="kv"><span>Licence</span><b>{info.license ?? "Not stated"}</b></div>
              {info.gated && <p className="warnline">This dataset is gated: accept its terms on the Hub and set HF_TOKEN in .env first.</p>}
              {Object.keys(info.configs ?? {}).length > 1 && (
                <div className="field">
                  <div className="field-label">Subset</div>
                  <select className="text" value={config} onChange={(e) => { setConfig(e.target.value); setSplits(null); }} aria-label="Subset">
                    {Object.keys(info.configs!).map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                </div>
              )}
              {config && info.configs?.[config] && (
                <div className="field">
                  <div className="field-label">Splits to download</div>
                  <div className="tagrow">{Object.entries(info.configs[config]).map(([s, b]) => {
                    const all = Object.keys(info.configs![config]);
                    const on = (splits ?? all).includes(s);
                    return <label key={s} className="tick"><input type="checkbox" checked={on} onChange={() => {
                      const next = on ? (splits ?? all).filter((x) => x !== s) : [...(splits ?? all), s];
                      if (next.length) setSplits(next.length === all.length ? null : next);
                    }} /> {s} {b}</label>;
                  })}</div>
                </div>
              )}
            </>
          )}
          <div className="frow"><span>Most rows per split<small>Leave empty for all</small></span>
            <div><input className="num" style={{ width: 100 }} value={maxRows} onChange={(e) => setMaxRows(e.target.value.replace(/\D/g, ""))} aria-label="Most rows per split" /></div></div>
          <button className="btn primary wide" disabled={!!busy || !!info?.gated} onClick={() => void download(chosen.source, chosen.id)}>Download</button>
        </div>
      )}
    </>
  );
}
