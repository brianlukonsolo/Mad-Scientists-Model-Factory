import {
  Background, BackgroundVariant, BaseEdge, ControlButton, Controls, EdgeLabelRenderer, ReactFlow, getBezierPath,
  type Edge, type EdgeProps, type NodeMouseHandler, useReactFlow,
} from "@xyflow/react";
import { useEffect, useMemo, useRef } from "react";
import { fmt } from "../api";
import { useStore, type NodeId } from "../store";
import { BlockNodeView, type BlockNode } from "./nodes";

type WireEdge = Edge<{ label?: string }, "wire">;

function Wire({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data }: EdgeProps<WireEdge>) {
  const [path, lx, ly] = getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, curvature: 0.35 });
  return (
    <>
      <BaseEdge id={id} path={path} style={{ stroke: "var(--ink)", strokeWidth: 1.6 }} />
      {data?.label && (
        <EdgeLabelRenderer>
          <div className="wire-chip" style={{ transform: `translate(-50%, -50%) translate(${lx}px, ${ly}px)` }}>{data.label}</div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}

const nodeTypes = { block: BlockNodeView };
const edgeTypes = { wire: Wire };
const ORDER: NodeId[] = ["data", "fields", "split", "features", "layers", "output", "trainer", "evaluator", "export"];
const ROW_BREAKS = new Set(["split", "output"]);
// Leave room on the left for the zoom controls.
const FIT_PADDING = { top: "24px", right: "24px", bottom: "24px", left: "64px" } as const;

export function Canvas() {
  const layout = useStore((s) => s.layout);
  const setLayout = useStore((s) => s.setLayout);
  const select = useStore((s) => s.select);
  const est = useStore((s) => s.estimate);
  const batch = useStore((s) => s.config?.train.batch_size ?? 0);
  const model = useStore((s) => s.config?.model);

  const nodes: BlockNode[] = useMemo(
    () => ORDER.map((id) => ({ id, type: "block", position: layout[id] ?? { x: 0, y: 0 }, data: { id }, draggable: true, selectable: false })),
    [layout],
  );

  const edges: WireEdge[] = useMemo(() => {
    const labels: Partial<Record<NodeId, string>> = {};
    if (est?.ready) {
      labels.split = `${fmt(est.train_rows)} training rows`;
      if (est.task !== "regression") labels.output = `${est.out_dim} ${est.task === "multilabel" ? "labels" : "classes"}`;
      const t = model?.template ?? "mlp";
      const hidden = t === "mlp" ? model?.hidden ?? [] : [];
      // What flows along each wire, per model family: a batch of feature vectors, token ids, word ids or images.
      labels.features = t === "transformer" ? `${fmt(batch)} × ${model!.max_length} tokens` : t === "textcnn" ? `${fmt(batch)} × ${model!.max_length} words`
        : t === "image" ? `${fmt(batch)} × 3 × ${model!.image_size}²` : `${fmt(batch)} × ${est.in_exact ? fmt(est.in_dim) : `≤${fmt(est.in_dim)}`}`;
      labels.layers = t === "textcnn" ? `${fmt(batch)} × ${fmt(model!.filters * model!.kernel_sizes.length)}`
        : t === "transformer" || t === "image" || t === "plugin" ? `${fmt(batch)} × ${fmt(est.layers.at(-2)?.units ?? 0)}`
        : `${fmt(batch)} × ${fmt(hidden.length ? hidden[hidden.length - 1].units : est.in_dim)}`;
    }
    return ORDER.slice(0, -1).map((id, i) => ({
      id: `${id}-${ORDER[i + 1]}`, source: id, target: ORDER[i + 1], type: "wire",
      sourceHandle: ROW_BREAKS.has(id) ? "b" : "r", targetHandle: ROW_BREAKS.has(id) ? "t" : "l",
      data: { label: labels[id] }, selectable: false, focusable: false,
    }));
  }, [est, batch, model]);

  const onNodeClick: NodeMouseHandler<BlockNode> = (_, n) => select(n.data.id);

  // Keep the whole pipeline in view when the canvas changes size (window resize, drawer open).
  const { fitView } = useReactFlow();
  const wrap = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let t: number | undefined;
    const ro = new ResizeObserver(() => {
      window.clearTimeout(t);
      t = window.setTimeout(() => void fitView({ padding: FIT_PADDING, maxZoom: 1.1, duration: 200 }), 60);
    });
    if (wrap.current) ro.observe(wrap.current);
    return () => { ro.disconnect(); window.clearTimeout(t); };
  }, [fitView]);

  return (
    <div className="canvas" ref={wrap}>
      <ReactFlow<BlockNode, WireEdge>
        nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
        onNodesChange={(changes) => {
          for (const c of changes) if (c.type === "position" && c.position && !c.dragging) setLayout(c.id, c.position);
          for (const c of changes) if (c.type === "position" && c.position && c.dragging) useStore.setState((s) => ({ layout: { ...s.layout, [c.id]: c.position! } }));
        }}
        onNodeClick={onNodeClick}
        nodesConnectable={false} elementsSelectable={false} deleteKeyCode={null}
        fitView fitViewOptions={{ padding: FIT_PADDING, maxZoom: 1.1 }} minZoom={0.35} maxZoom={1.6}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={22} size={1.6} color="#C3CFC7" />
        <Controls showInteractive={false} position="bottom-left">
          <ControlButton title="Put the blocks back in their places" aria-label="Tidy up the blocks"
            onClick={() => { useStore.getState().resetLayout(); window.setTimeout(() => void fitView({ padding: FIT_PADDING, maxZoom: 1.1, duration: 200 }), 30); }}>
            <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden><path d="M2 2h5v5H2zM9 2h5v5H9zM2 9h5v5H2zM9 9h5v5H9z" fill="currentColor" /></svg>
          </ControlButton>
        </Controls>
      </ReactFlow>
    </div>
  );
}
