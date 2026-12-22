import { create } from "zustand";
import { api, type VoiceInfo } from "./api";

const KEY = "msmf-voice";
export const SLOW = 0.5, FAST = 2;

/** loading: the voice is working. blocked: the browser plays no sound before the first click or key press. */
type Status = "idle" | "loading" | "playing" | "paused" | "blocked" | "failed";
interface Speech {
  /** Read guidance aloud without being asked. On until the person turns it off. */
  on: boolean;
  voice: string;
  rate: number;
  voices: VoiceInfo[];
  status: Status;
  /** Who is speaking, such as "guide" or "lesson:neuron", and which part of the text. */
  id: string | null;
  part: number;
  error: string | null;
  setOn: (on: boolean) => void;
  setVoice: (voice: string) => void;
  setRate: (rate: number) => void;
  loadVoices: () => Promise<void>;
  /** Read these parts in order. Whatever was being read stops. */
  say: (id: string, parts: string[], from?: number) => void;
  pause: () => void;
  resume: () => void;
  /** Stop, or stop only what this speaker is saying. */
  stop: (id?: string) => void;
}

/** This person's choices live in their browser. Anything damaged falls back to the defaults. */
function read(): { on: boolean; voice: string; rate: number } {
  let v: Record<string, unknown> = {};
  try { v = (JSON.parse(localStorage.getItem(KEY) ?? "{}") ?? {}) as Record<string, unknown>; } catch { /* start fresh */ }
  const rate = typeof v.rate === "number" && v.rate >= SLOW && v.rate <= FAST ? v.rate : 1;
  return { on: v.on !== false, voice: typeof v.voice === "string" ? v.voice : "af_heart", rate };
}

/** Whole sentences, a few at a time, so that the first words come quickly. */
export function sentences(text: string, about = 180): string[] {
  const out: string[] = [];
  for (const s of text.split(/(?<=[.!?:])\s+/)) {
    const last = out.at(-1);
    if (last && last.length + s.length < about && out.length > 1) out[out.length - 1] = `${last} ${s}`; else if (/[\p{L}\p{N}]/u.test(s)) out.push(s);
  }
  return out;
}

const audio = new Audio();
audio.preservesPitch = true;
const made = new Map<string, Promise<string>>(); // voice and text -> address of the sound
let turn = 0;
let ready = false; // the sound of the current part is in the player
let parts: string[] = [];
let done: (() => void) | null = null;

/** Ask for the sound of a text once, and keep the newest ones. */
function sound(voice: string, text: string): Promise<string> {
  const key = `${voice}|${text}`;
  const had = made.get(key);
  if (had) return had;
  const p = api.speak(text, voice).then((b) => URL.createObjectURL(b));
  made.set(key, p);
  p.catch(() => made.delete(key));
  if (made.size > 80) {
    const [old, url] = made.entries().next().value!;
    made.delete(old);
    void url.then((u) => { if (u !== audio.src) URL.revokeObjectURL(u); }, () => undefined);
  }
  return p;
}

export const useSpeech = create<Speech>((set, get) => {
  const keep = (patch: Partial<Pick<Speech, "on" | "voice" | "rate">>) => {
    set(patch);
    const { on, voice, rate } = get();
    try { localStorage.setItem(KEY, JSON.stringify({ on, voice, rate })); } catch { /* private window */ }
  };
  const pace = () => { audio.defaultPlaybackRate = audio.playbackRate = get().rate; };
  const start = async () => {
    try { await audio.play(); set({ status: "playing" }); } catch (e) {
      if ((e as Error).name === "NotAllowedError") set({ status: "blocked" });
      else if ((e as Error).name !== "AbortError") throw e;
    }
  };
  const quiet = () => { turn++; audio.pause(); done?.(); done = null; };
  const run = async (id: string, from: number) => {
    const mine = turn;
    ready = false;
    set({ id, part: from, status: "loading", error: null });
    try {
      for (let i = from; i < parts.length; i++) {
        const { voice } = get();
        ready = false;
        const wait = sound(voice, parts[i]);
        if (i + 1 < parts.length) void wait.then(() => { if (mine === turn) sound(voice, parts[i + 1]).catch(() => undefined); }, () => undefined);
        const url = await wait;
        if (mine !== turn) return;
        const ended = new Promise<void>((ok, bad) => { done = ok; audio.onended = () => ok(); audio.onerror = () => bad(new Error("The sound could not be played.")); });
        audio.src = url;
        ready = true;
        pace();
        // Someone may have pressed Pause while this part was being made.
        set({ part: i });
        if (get().status !== "paused") await Promise.race([start(), ended]);
        await ended;
        if (mine !== turn) return;
      }
      set({ id: null, status: "idle", part: 0 });
    } catch (e) {
      if (mine === turn) set({ status: "failed", id: null, error: (e as Error).message });
    }
  };
  // A browser stays silent until the first click or key press on a page: carry on then.
  const wake = (e: Event) => { if (get().status === "blocked" && !(e.target instanceof Element && e.target.closest("[data-voice]"))) void start().catch(() => undefined); };
  window.addEventListener("pointerdown", wake, true);
  window.addEventListener("keydown", wake, true);
  return {
    ...read(), voices: [], status: "idle", id: null, part: 0, error: null,
    setOn: (on) => { keep({ on }); if (!on) get().stop(); },
    setVoice: (voice) => {
      keep({ voice });
      const { id, part } = get();
      if (id && id !== "sample") { quiet(); void run(id, part); return; } // carry on with the new voice
      const name = get().voices.find((v) => v.id === voice)?.name ?? "your guide";
      get().say("sample", [`Hello, I am ${name}. This is how I read the lessons.`]);
    },
    setRate: (r) => { keep({ rate: Math.round(Math.min(FAST, Math.max(SLOW, r)) * 10) / 10 }); audio.playbackRate = get().rate; },
    loadVoices: async () => {
      if (get().voices.length) return;
      try {
        const v = await api.voices();
        set({ voices: v.voices });
        if (!v.voices.some((x) => x.id === get().voice)) keep({ voice: v.default });
      } catch { /* the default voice still works, and the list is asked for again next time */ }
    },
    say: (id, texts, from = 0) => { quiet(); parts = texts; if (texts.length) void run(id, from); else set({ id: null, status: "idle" }); },
    pause: () => { audio.pause(); set({ status: "paused" }); },
    resume: () => { if (get().status === "paused") { if (ready) void start().catch(() => undefined); else set({ status: "loading" }); } },
    stop: (id) => { if (id && get().id !== id) return; quiet(); set({ id: null, status: "idle", part: 0 }); },
  };
});
