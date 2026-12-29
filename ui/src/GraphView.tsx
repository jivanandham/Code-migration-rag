import { Controls, type Edge, Handle, type Node, type NodeProps, Panel, Position, ReactFlow, ReactFlowProvider, useReactFlow } from "@xyflow/react";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { arrange, BAND, CARD } from "./layout";
import { DOING } from "./steps";
import type { Run, Unit } from "./types";

type CardNode = Node<{ unit: Unit; look: string; label: string; selected: boolean; dim: boolean; onSelect: (id: string) => void }, "card">;
type BandNode = Node<{ shaded: boolean }, "band">;
type LabelNode = Node<{ layer: number; shaded: boolean }, "label">;

const LABELS: Record<string, string> = {
  pending: "Not started", in_progress: "In progress", migrated: "Migrated", escalated: "Needs you", waiting: "Needs your approval",
};

const Card = memo(({ data }: NodeProps<CardNode>) => (
  <>
    <Handle type="target" position={Position.Top} isConnectable={false} />
    <button
      className={`card ${data.look}${data.selected ? " selected" : ""}${data.dim ? " dim" : ""}`}
      style={CARD} aria-pressed={data.selected} title={`${data.unit.id}\n${data.label}`}
      onClick={() => data.onSelect(data.unit.id)}
    >
      <span className="card-face">
        <span className="card-name">{data.unit.name === "__module__" ? "Top-level code" : data.unit.name}</span>
        <span className="card-state">{data.look === "pending" ? data.unit.file.split("/").pop() : data.label}</span>
      </span>
    </button>
    <Handle type="source" position={Position.Bottom} isConnectable={false} />
  </>
));

const BandRow = memo(({ data }: NodeProps<BandNode>) => (
  <div className={`band${data.shaded ? " shaded" : ""}`} />
));

/** Apart from its band, so that lines run behind the words and not through them */
const BandLabel = memo(({ data }: NodeProps<LabelNode>) => (
  <div className={`band-label${data.shaded ? " shaded" : ""}`}>
    {data.layer === 0 ? "Step 1: needs no other code" : `Step ${data.layer + 1}: builds on ${data.layer === 1 ? "step 1" : `steps 1 to ${data.layer}`}`}
  </div>
));

const nodeTypes = { card: Card, band: BandRow, label: BandLabel };

interface Props {
  run: Run;
  focus: string;
  selected: string;
  onSelect: (id: string) => void;
  active: boolean;
}

/** More cards than this are unreadable when all are shown at once */
const MANY = 60;

/** On large graphs, keeps the unit being worked on in view until the person moves the graph */
function Follow({ layout, focus, on }: { layout: ReturnType<typeof arrange>; focus: string; on: boolean }) {
  const flow = useReactFlow();
  const placed = useRef(false);
  useEffect(() => {
    const card = layout.cards.find((c) => c.unit.id === focus) ?? layout.cards[layout.cards.length - 1];
    if (!on || !card) return;
    const calm = !placed.current || window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    placed.current = true;
    void flow.setCenter(card.x + CARD.width / 2, card.y + CARD.height / 2, { zoom: Math.max(0.8, flow.getZoom()), duration: calm ? 0 : 400 });
  }, [flow, layout, focus, on]);
  return null;
}

export function GraphView({ run, focus, selected, onSelect, active }: Props) {
  const [moved, setMoved] = useState(false);
  const large = run.units.length > MANY;
  // The layout depends on the units and their links, not on progress
  const shape = run.units.map((u) => u.id).join("\n");
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const layout = useMemo(() => arrange(run.units, run.dependencies), [shape, run.dependencies]);
  const units = useMemo(() => new Map(run.units.map((u) => [u.id, u])), [run.units]);

  const near = useMemo(() => {
    const ids = new Set([focus]);
    for (const [a, b] of run.dependencies) {
      if (a === focus) ids.add(b);
      if (b === focus) ids.add(a);
    }
    return ids;
  }, [focus, run.dependencies]);

  const nodes = useMemo<(CardNode | BandNode | LabelNode)[]>(() => [
    ...layout.bands.map((b): BandNode => ({
      id: `band-${b.layer}`, type: "band", position: { x: 0, y: b.y }, zIndex: -1, selectable: false, focusable: false,
      width: layout.width, height: b.height, data: { shaded: b.layer % 2 === 0 },
    })),
    ...layout.bands.map((b): LabelNode => ({
      id: `label-${b.layer}`, type: "label", position: { x: BAND.left - 6, y: b.y + 7 }, zIndex: 5, selectable: false, focusable: false,
      data: { layer: b.layer, shaded: b.layer % 2 === 0 },
    })),
    ...layout.cards.map(({ unit, x, y }): CardNode => {
      const now = units.get(unit.id) ?? unit;
      const look = run.waiting === unit.id ? "waiting" : now.status;
      const step = run.current?.unit === unit.id ? DOING[run.current.step] : undefined;
      return {
        id: unit.id, type: "card", position: { x, y }, zIndex: 10, width: CARD.width, height: CARD.height, focusable: false,
        data: {
          unit: now, look, label: LABELS[look] ?? look, selected: selected === unit.id,
          dim: selected !== "" && !near.has(unit.id), onSelect,
        },
        ariaLabel: `${unit.id}: ${step ?? LABELS[look] ?? look}`,
      };
    }),
  ], [layout, units, run.waiting, run.current, selected, near, onSelect]);

  const edges = useMemo<Edge[]>(() => run.dependencies
    // Thousands of faint lines help nobody; then only the focused unit's are drawn
    .filter(([a, b]) => run.dependencies.length <= 400 || a === focus || b === focus)
    .map(([a, b]) => {
      const strong = focus !== "" && (a === focus || b === focus);
      return { id: `${a}>${b}`, source: a, target: b, focusable: false, className: strong ? "strong" : "", zIndex: strong ? 1 : 0 };
    }), [run.dependencies, focus]);

  return (
    <ReactFlowProvider>
      <ReactFlow
        className="light"
        nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView={!large} fitViewOptions={{ padding: 0.04, maxZoom: 1.1 }}
        minZoom={0.1} maxZoom={1.8} nodesDraggable={false} nodesConnectable={false} elementsSelectable={false}
        onlyRenderVisibleElements={run.units.length > 300} deleteKeyCode={null}
        onMoveStart={(event) => { if (event) setMoved(true); }}
      >
        <Controls showInteractive={false} onZoomIn={() => setMoved(true)} onZoomOut={() => setMoved(true)} onFitView={() => setMoved(true)} />
        <Follow layout={layout} focus={focus} on={large && !moved && !selected} />
        {large && active && moved && (
          <Panel position="top-right"><button onClick={() => { setMoved(false); if (selected) onSelect(selected); }}>Follow the migration</button></Panel>
        )}
      </ReactFlow>
    </ReactFlowProvider>
  );
}
