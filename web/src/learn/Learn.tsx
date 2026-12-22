import { useEffect, useRef, useState } from "react";
import { api, type Lesson, type LessonBlock, type LessonBrief, type Outline } from "../api";
import { useStore } from "../store";
import { Markdown } from "../ui/Markdown";
import { Demo } from "./Demos";
import { MathView, Tooltips } from "./MathView";
import { useLearn } from "./state";
import "./learn.css";

const time = (min: number) => (min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${min % 60 ? `${min % 60} min` : ""}`.trim());
const all = (o: Outline) => o.parts.flatMap((p) => p.lessons);

/** The course as a flask: every finished lesson pours in a little of its part's colour. */
function Flask({ outline }: { outline: Outline }) {
  const done = useLearn((s) => s.done);
  const total = outline.lessons;
  const count = all(outline).filter((l) => done[l.id]).length;
  let level = 0;
  const top = 78, bottom = 292, h = bottom - top;
  const layers = outline.parts.map((p) => {
    const n = p.lessons.filter((l) => done[l.id]).length;
    const height = (n / total) * h;
    level += height;
    return { id: p.id, colour: p.colour, y: bottom - level, height };
  });
  const body = "M92 20 V112 L30 262 Q20 292 52 292 H188 Q220 292 210 262 L148 112 V20 Z";
  return (
    <figure className="flask">
      <svg viewBox="0 0 240 306" role="img" aria-label={`${count} of ${total} lessons finished`}>
        <defs><clipPath id="flask-body"><path d={body} /></clipPath></defs>
        <path d={body} fill="var(--paper)" />
        <g clipPath="url(#flask-body)">{layers.map((l) => <rect key={l.id} x="0" width="240" y={l.y} height={l.height} fill={`var(--${l.colour})`} />)}</g>
        <path d={body} fill="none" stroke="var(--ink)" strokeWidth="5" strokeLinejoin="round" />
        <path d="M80 17 H160" stroke="var(--ink)" strokeWidth="9" strokeLinecap="round" />
        {[0.25, 0.5, 0.75].map((q) => <path key={q} d={`M${120 - 8} ${bottom - q * h} h16`} stroke="var(--ink)" strokeWidth="2.5" strokeLinecap="round" opacity=".55" />)}
      </svg>
      <figcaption>{count === 0 ? "Empty, for now. Each lesson you finish pours in some colour." : count === total ? "Full. You finished the whole course." : `${count} of ${total} lessons finished`}</figcaption>
    </figure>
  );
}

function Home({ outline }: { outline: Outline }) {
  const { done, last, guided, open, setGuided } = useLearn();
  const lessons = all(outline);
  const next = lessons.find((l) => l.id === last && !done[l.id]) ?? lessons.find((l) => !done[l.id]) ?? lessons[0];
  const begin = (g: boolean) => { setGuided(g); open(next.id); };
  const started = guided !== null;
  return (
    <div className="lhome">
      <div className="lhero">
        <div>
          <h1>Learn machine learning by building it</h1>
          <p>{outline.lessons} short lessons, from "what is a model?" to the methods behind today's largest ones. No maths needed to begin: every equation comes in symbols, plain algebra and words, and every symbol explains itself when you point at it.</p>
          {started ? (
            <div className="lstart">
              <button className="btn primary" onClick={() => open(next.id)}>{Object.keys(done).length || last ? "Continue" : "Start"}: {next.title}</button>
              <Mode />
            </div>
          ) : (
            <div className="lchoice">
              <button onClick={() => begin(true)}><b>Start guided learning</b><span>Lessons take you into the app and show you where to click, on a practice project. Your own pipelines are not touched.</span></button>
              <button onClick={() => begin(false)}><b>Just read</b><span>Lessons, diagrams and questions only. You can switch at any time.</span></button>
            </div>
          )}
        </div>
        <Flask outline={outline} />
      </div>
      <ol className="lparts">
        {outline.parts.map((p) => (
          <li key={p.id} style={{ ["--part" as string]: `var(--${p.colour})` }}>
            <header><h2>{p.title}</h2><p>{p.summary}</p><small>{p.lessons.length} lessons, {time(p.lessons.reduce((a, l) => a + l.minutes, 0))}</small></header>
            <ul>{p.lessons.map((l) => (
              <li key={l.id}><button onClick={() => open(l.id)} className={done[l.id] ? "done" : ""}><Tick on={!!done[l.id]} /><span><b>{l.title}</b><small>{l.summary}</small></span></button></li>
            ))}</ul>
          </li>
        ))}
      </ol>
      <p className="lnote">Your progress is kept in this browser. AI agents can read the same lessons with the msmf_course tool.</p>
    </div>
  );
}

function Tick({ on }: { on: boolean }) {
  return <svg className="tick-i" width="18" height="18" viewBox="0 0 18 18" role="img" aria-label={on ? "Finished" : "Not finished"}><circle cx="9" cy="9" r="7.5" />{on && <path d="M5.4 9.4l2.4 2.4 4.8-5.2" />}</svg>;
}

function Mode() {
  const guided = useLearn((s) => s.guided);
  const setGuided = useLearn((s) => s.setGuided);
  return (
    <label className="lmode"><button type="button" role="switch" aria-checked={!!guided} className={`sw ${guided ? "on" : ""}`} onClick={() => setGuided(!guided)} aria-label="Guided learning" />
      <span>Guided learning {guided ? "is on" : "is off"}</span></label>
  );
}

function Side({ outline, id }: { outline: Outline; id: string }) {
  const done = useLearn((s) => s.done);
  const open = useLearn((s) => s.open);
  const here = useRef<HTMLButtonElement>(null);
  useEffect(() => { here.current?.scrollIntoView({ block: "nearest" }); }, [id]);
  return (
    <nav className="lside" aria-label="Lessons">
      <button className="linkbtn" onClick={() => open("")}>All lessons</button>
      {outline.parts.map((p) => {
        const mine = p.lessons.some((l) => l.id === id);
        return (
          <details key={`${p.id}${mine}`} open={mine} style={{ ["--part" as string]: `var(--${p.colour})` }}>
            <summary><i />{p.title}<small>{p.lessons.filter((l) => done[l.id]).length}/{p.lessons.length}</small></summary>
            {p.lessons.map((l) => <button key={l.id} ref={l.id === id ? here : undefined} aria-current={l.id === id ? "page" : undefined} onClick={() => open(l.id)}><Tick on={!!done[l.id]} />{l.title}</button>)}
          </details>
        );
      })}
      <Mode />
    </nav>
  );
}

function Equation({ b }: { b: Extract<LessonBlock, { type: "eq" }> }) {
  return (
    <section className="leq" aria-label={b.name}>
      <h4>{b.name}</h4>
      <div className="leq-math"><MathView node={b.math} big /></div>
      <dl>
        <div><dt>In plain algebra</dt><dd className="plain">{b.plain}</dd></div>
        <div><dt>In words</dt><dd>{b.words}</dd></div>
        {b.example && <div><dt>Example</dt><dd>{b.example}</dd></div>}
      </dl>
      {b.symbols.length > 0 && (
        <details><summary>What each symbol means</summary>
          <ul>{b.symbols.map((s, i) => <li key={i}><MathView node={s.math} /><span><b>{s.name}</b> {s.text}</span></li>)}</ul></details>
      )}
    </section>
  );
}

function Quiz({ id, b }: { id: string; b: Extract<LessonBlock, { type: "quiz" }> }) {
  const choice = useLearn((s) => s.answers[id]);
  const answer = useLearn((s) => s.answer);
  const right = choice === b.answer;
  return (
    <section className="lquiz">
      <h4>Check yourself</h4>
      <p>{b.question.split("`").map((t, i) => (i % 2 ? <code key={i}>{t}</code> : t))}</p>
      <div>{b.options.map((o, i) => (
        <button key={i} aria-pressed={choice === i} className={choice === i ? (right ? "right" : "wrong") : ""} onClick={() => answer(id, i)}>{o}</button>
      ))}</div>
      <p role="status" className={choice === undefined ? "" : right ? "okline" : "warnline"}>
        {choice === undefined ? "" : right ? `Yes. ${b.why.replaceAll("`", "")}` : "Not that one. Have another look and try again."}</p>
    </section>
  );
}

function Try({ lesson, b }: { lesson: Lesson; b: Extract<LessonBlock, { type: "try" }> }) {
  const guided = useLearn((s) => s.guided);
  const start = useLearn((s) => s.start);
  const open = useLearn((s) => s.open);
  const busy = useLearn((s) => s.busy);
  const guide = useLearn((s) => (s.guide?.lesson === lesson.id && s.guide.at > 0 ? s.guide : null));
  const list = <ol>{b.steps.map((s, i) => <li key={i}><Markdown text={s.text} /></li>)}</ol>;
  const button = <button className={`btn ${guided ? "primary" : ""}`} disabled={busy} onClick={() => void start(lesson)}>{busy ? "Opening the practice project…" : guide ? "Start again" : "Do this in the app"}</button>;
  const buttons = <div className="lstart">{guide && <button className="btn primary" disabled={busy} onClick={() => open(null)}>Carry on from step {guide.at + 1}</button>}{button}</div>;
  return (
    <section className={`ltry ${guided ? "on" : ""}`}>
      <h4>Try it in the app</h4>
      {guided ? <><p>The app highlights one thing at a time and blurs the rest, so you cannot click the wrong thing. It uses the practice project.</p>{list}{buttons}</> : <details><summary>{b.steps.length} steps on the practice project</summary>{list}{buttons}</details>}
    </section>
  );
}

function LessonPage({ outline, id }: { outline: Outline; id: string }) {
  const { done, open, finish } = useLearn();
  const [lesson, setLesson] = useState<Lesson | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tries, setTries] = useState(0);
  const top = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let live = true;
    setLesson(null); setError(null);
    api.lesson(id).then((l) => { if (live) { setLesson(l); top.current?.scrollTo(0, 0); } }, (e: Error) => { if (live) setError(e.message); });
    return () => { live = false; };
  }, [id, tries]);
  const lessons = all(outline);
  const at = lessons.findIndex((l) => l.id === id);
  const next: LessonBrief | undefined = lessons[at + 1], prev: LessonBrief | undefined = lessons[at - 1];
  const part = outline.parts.find((p) => p.lessons.some((l) => l.id === id));
  return (
    <div className="lread">
      <Side outline={outline} id={id} />
      <div className="lscroll" ref={top}>
        {error ? <p className="lmsg">{error} <button className="linkbtn" onClick={() => setTries(tries + 1)}>Try again</button> <button className="linkbtn" onClick={() => open("")}>See all lessons</button></p> : !lesson ? <p className="lmsg">Opening the lesson…</p> : (
          <article className="lesson" style={{ ["--part" as string]: `var(--${part?.colour ?? "primary"})` }}>
            <header><h1>{lesson.title}</h1><p>{lesson.summary}</p><small>{part?.title}, about {time(lesson.minutes)}</small></header>
            {lesson.blocks.map((b, i) => (b.type === "text" ? <Markdown key={i} text={b.text} math={lesson.math} /> : b.type === "eq" ? <Equation key={i} b={b} />
              : b.type === "demo" ? <Demo key={i} name={b.demo} caption={b.caption} /> : b.type === "quiz" ? <Quiz key={i} id={id} b={b} />
              : b.type === "try" ? <Try key={i} lesson={lesson} b={b} /> : <aside key={i} className="lkey"><b>Remember</b><Markdown text={b.text} math={lesson.math} /></aside>))}
            <footer>
              {prev && <button className="btn" onClick={() => open(prev.id)}>Back</button>}
              {done[id] && <button className="linkbtn" onClick={() => finish(id, false)}>Mark as not finished</button>}
              <button className="btn primary" onClick={() => { finish(id, true); open(next ? next.id : ""); }}>{next ? `${done[id] ? "Next" : "Finish and go on"}: ${next.title}` : "Finish the course"}</button>
            </footer>
          </article>
        )}
      </div>
    </div>
  );
}

export function Learn({ page }: { page: string }) {
  const { outline, error, load } = useLearn();
  const ready = useStore((s) => s.ready);
  const online = useStore((s) => s.online);
  useEffect(() => { if (online) void load(); }, [load, online]);
  if (error && !outline) return <main className="learn"><p className="lmsg">The course could not be loaded: {error} <button className="linkbtn" onClick={() => void load()}>Try again</button></p></main>;
  if (!outline || !ready) return <main className="learn"><p className="lmsg">Opening the course…</p></main>;
  return <main className="learn"><Tooltips key={page}>{page ? <LessonPage outline={outline} id={page} /> : <Home outline={outline} />}</Tooltips></main>;
}
