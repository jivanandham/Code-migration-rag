import type { Unit } from "./types";

export const CARD = { width: 172, height: 48 };
const GAP = { x: 16, y: 14 };
export const BAND = { left: 28, top: 38, bottom: 18 };

export interface Placed {
  unit: Unit;
  x: number;
  y: number;
}
export interface Band {
  layer: number;
  y: number;
  height: number;
  count: number;
}
export interface Layout {
  cards: Placed[];
  bands: Band[];
  width: number;
  height: number;
}

/** Layer 0 needs nothing; every other unit sits above everything it needs. */
export function layers(ids: string[], dependencies: [string, string][]): Map<string, number> {
  const needs = new Map<string, string[]>(ids.map((id) => [id, []]));
  for (const [unit, needed] of dependencies) if (unit !== needed && needs.has(needed)) needs.get(unit)?.push(needed);
  const layer = new Map<string, number>();
  const open = new Set<string>();
  for (const root of ids) {
    // A stack instead of recursion: call chains in old code can be very long
    const stack = [root];
    while (stack.length) {
      const id = stack[stack.length - 1]!;
      if (layer.has(id)) {
        stack.pop();
        continue;
      }
      const waiting = open.has(id) ? [] : needs.get(id)!.filter((n) => !layer.has(n) && !open.has(n));
      open.add(id);
      if (waiting.length) {
        stack.push(...waiting);
        continue;
      }
      // Units that need each other in a circle: the one still open is left out
      const below = needs.get(id)!.map((n) => layer.get(n) ?? -1);
      layer.set(id, Math.max(-1, ...below) + 1);
      stack.pop();
    }
  }
  return layer;
}

/** Lines that are not full are centred. */
function indent(count: number, index: number, columns: number) {
  const line = Math.min(columns, count - Math.floor(index / columns) * columns);
  return (columns - line) / 2;
}

export function arrange(units: Unit[], dependencies: [string, string][]): Layout {
  const layer = layers(units.map((u) => u.id), dependencies);
  const rows: Unit[][] = [];
  for (const u of units) (rows[layer.get(u.id)!] ??= []).push(u);
  const widest = Math.max(0, ...rows.map((r) => r.length));
  const columns = Math.min(Math.max(4, Math.ceil(Math.sqrt(units.length * 1.4))), Math.max(4, widest), 14);

  // Put each unit near the ones it needs, so lines stay short
  const column = new Map<string, number>();
  const needs = new Map<string, string[]>();
  for (const [unit, needed] of dependencies) needs.set(unit, [...(needs.get(unit) ?? []), needed]);
  const middle = (columns - 1) / 2;
  for (const row of rows) {
    const wish = new Map(row.map((u) => {
      const at = (needs.get(u.id) ?? []).flatMap((n) => column.get(n) ?? []);
      return [u.id, at.length ? at.reduce((a, b) => a + b, 0) / at.length : middle] as const;
    }));
    row.sort((a, b) => wish.get(a.id)! - wish.get(b.id)! || a.file.localeCompare(b.file) || a.id.localeCompare(b.id));
    row.forEach((u, i) => column.set(u.id, (i % columns) + indent(row.length, i, columns)));
  }

  const width = BAND.left * 2 + columns * CARD.width + (columns - 1) * GAP.x;
  const cards: Placed[] = [];
  const bands: Band[] = [];
  let y = 0;
  for (let l = rows.length - 1; l >= 0; l--) {
    const row = rows[l]!;
    const lines = Math.ceil(row.length / columns);
    const height = BAND.top + lines * CARD.height + (lines - 1) * GAP.y + BAND.bottom;
    bands.push({ layer: l, y, height, count: row.length });
    row.forEach((unit, i) => cards.push({
      unit,
      x: BAND.left + column.get(unit.id)! * (CARD.width + GAP.x),
      y: y + BAND.top + Math.floor(i / columns) * (CARD.height + GAP.y),
    }));
    y += height;
  }
  return { cards, bands, width, height: y };
}
