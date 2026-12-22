import { useEffect, useId, useState } from "react";
import { FAST, SLOW, useSpeech } from "../speech";

export function SpeakerIcon({ on = true }: { on?: boolean }) {
  return (
    <svg width="17" height="17" viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M3 7v4h2.6L9 14V4L5.6 7z" fill="currentColor" />{on ? <path d="M11.6 6.6a3.4 3.4 0 010 4.8M13.8 4.6a6.2 6.2 0 010 8.8" /> : <path d="M12 7l4 4M16 7l-4 4" />}
    </svg>
  );
}

/** Turns reading guidance aloud on and off with one press. */
export function VoiceSwitch() {
  const on = useSpeech((s) => s.on);
  const setOn = useSpeech((s) => s.setOn);
  return <button type="button" data-voice className={`voice-on ${on ? "on" : ""}`} aria-pressed={on} title={on ? "Turn the voice off" : "Turn the voice on"} onClick={() => setOn(!on)}><SpeakerIcon on={on} />{on ? "Voice on" : "Voice off"}</button>;
}

/** The voice and its speed. A new voice introduces itself, and a new speed is heard at once. */
export function VoiceChoice() {
  const { voice, rate, voices, status, error, setVoice, setRate, loadVoices } = useSpeech();
  const [open, setOpen] = useState(false);
  const id = useId();
  useEffect(() => { void loadVoices(); }, [loadVoices, open]);
  const groups = [...new Set(voices.map((v) => v.group))];
  const name = voices.find((v) => v.id === voice)?.name ?? "Voice";
  return (
    <>
      <button type="button" data-voice className="linkbtn" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>{name}, {rate}× speed</button>
      {open && (
        <div className="voice-panel" id={id} data-voice>
          <label><span>Voice</span>
            <select value={voice} onChange={(e) => setVoice(e.target.value)}>
              {!voices.length && <option value={voice}>{name}</option>}
              {groups.map((g) => <optgroup key={g} label={g}>{voices.filter((v) => v.group === g).map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}</optgroup>)}
            </select></label>
          <label><span>Speed</span><input type="range" min={SLOW} max={FAST} step={0.1} value={rate} aria-valuetext={`${rate} times normal`} onChange={(e) => setRate(Number(e.target.value))} /><output>{rate}×</output></label>
        </div>
      )}
      {status === "failed" && <p className="voice-bad" role="status">The voice is not working: {error}</p>}
      {status === "blocked" && <p className="voice-note" role="status">Click anywhere to hear the voice.</p>}
    </>
  );
}
