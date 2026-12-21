import type { ReactNode } from "react";
import { CATEGORY } from "../canvas/nodes";
import { useStore, type NodeId } from "../store";
import { DataInspector } from "./DataInspector";
import { LayersInspector } from "./LayersInspector";
import { EvaluatorInspector, ExportInspector, FeaturesInspector, FieldsInspector, OutputInspector, SplitInspector, TrainerInspector } from "./panels";

const PANELS: Record<NodeId, () => ReactNode> = {
  data: DataInspector, fields: FieldsInspector, split: SplitInspector, features: FeaturesInspector, layers: LayersInspector,
  output: OutputInspector, trainer: TrainerInspector, evaluator: EvaluatorInspector, export: ExportInspector,
};

export function Inspector() {
  const selected = useStore((s) => s.selected);
  const ready = useStore((s) => !!s.config);
  const Panel = PANELS[selected];
  const c = CATEGORY[selected];
  return (
    <aside className="inspector" aria-label={`${c.title} settings`}>
      <div className="ins-h"><i style={{ background: c.color }} /><h2>{c.title}</h2></div>
      {ready && <Panel />}
    </aside>
  );
}
