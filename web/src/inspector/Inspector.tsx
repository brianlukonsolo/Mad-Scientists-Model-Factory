import type { ReactNode } from "react";
import { CATEGORY } from "../canvas/nodes";
import { usesFeatures, TEMPLATE_NAME, useStore, type NodeId } from "../store";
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
  const template = useStore((s) => s.config?.model.template);
  const fkind = useStore((s) => s.config?.features.kind);
  const Panel = PANELS[selected];
  const c = CATEGORY[selected];
  // The model and feature blocks change their name with the model family.
  const title = selected === "layers" && template && template !== "mlp" ? TEMPLATE_NAME[template]
    : selected === "features" && template && !usesFeatures(template) ? { textcnn: "Word ids", transformer: "Tokenizer", image: "Image prep" }[template as "textcnn"]
    : selected === "features" && fkind === "embeddings" ? "Sentence embeddings" : c.title;
  return (
    <aside className="inspector" aria-label={`${title} settings`}>
      <div className="ins-h"><i style={{ background: c.color }} /><h2>{title}</h2></div>
      {ready && <Panel />}
    </aside>
  );
}
