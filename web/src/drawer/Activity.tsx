import { useEffect, useState } from "react";
import { api, WHO, type Activity as Item, type Actor } from "../api";
import { useStore } from "../store";
import { Seg, Tag } from "../ui/controls";

export function Activity() {
  const stamp = useStore((s) => s.changes?.activity);
  const { openRun, openPipeline, notify } = useStore.getState();
  const [by, setBy] = useState<Actor | "all">("all");
  const [items, setItems] = useState<Item[] | null>(null);
  useEffect(() => { api.activity(by === "all" ? undefined : by).then(setItems, (e) => { setItems((was) => was ?? []); notify((e as Error).message, "error"); }); }, [by, stamp]); // eslint-disable-line react-hooks/exhaustive-deps
  const open = (i: Item) => {
    const gone = () => notify("That no longer exists.", "error");
    if (i.kind === "run") void openRun(Number(i.id), "evaluation").catch(gone);
    if (i.kind === "pipeline") void openPipeline(String(i.id)).catch(gone);
  };
  return (
    <div>
      <div className="evalbar"><Seg label="Who" value={by} onChange={setBy} options={[{ value: "all", label: "Everyone" }, { value: "person", label: "People" }, { value: "agent", label: "Agents" }]} />
        <span className="muted">Everything done here and over MCP, newest first.</span></div>
      {items && !items.length && <p className="drawer-empty">Nothing yet.</p>}
      <ul className="feed">{items?.map((i, n) => (
        <li key={`${i.t}-${n}`}>
          <time>{i.t.replace("T", " ").slice(0, 19)}</time><Tag kind={i.by === "agent" ? "run" : i.by === "person" ? "ok" : "muted"}>{WHO[i.by]}</Tag>
          {i.action !== "deleted" && (i.kind === "run" || i.kind === "pipeline") ? <button className="linkbtn" onClick={() => open(i)}>{i.text}</button> : <span>{i.text}</span>}
        </li>))}</ul>
    </div>
  );
}
