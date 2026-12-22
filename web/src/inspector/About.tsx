import { useState } from "react";

export const NO_ABOUT = { description: "", license: "" };

/** What a dataset is and how it may be used. Both end up in the dataset card. */
export function About({ value, onChange }: { value: typeof NO_ABOUT; onChange: (v: typeof NO_ABOUT) => void }) {
  const [open, setOpen] = useState(false);
  if (!open) return <button className="linkbtn" onClick={() => setOpen(true)}>Add a description or licence</button>;
  return (
    <div className="field">
      <input className="text" placeholder="What the data is and where it came from" aria-label="Description" value={value.description} onChange={(e) => onChange({ ...value, description: e.target.value })} />
      <input className="text" placeholder="Licence, e.g. CC-BY-4.0" aria-label="Licence" value={value.license} onChange={(e) => onChange({ ...value, license: e.target.value })} />
    </div>
  );
}
