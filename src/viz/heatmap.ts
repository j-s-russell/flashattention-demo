// Canvas heatmap for small matrices, with tile highlights and a hover tooltip.
import type { Mat } from '../math/attention';
import { cssVar, fmtNum, h } from './dom';

export interface Highlight {
  r0: number;
  c0: number;
  r1: number; // exclusive
  c1: number; // exclusive
  color: string; // css color or var name like '--sram'
  fill?: boolean;
  dash?: boolean;
}

export interface HeatOpts {
  cell: number;
  /** 'div' = diverging around 0, 'seq' = 0..range sequential, 'ghost' = only highlight states */
  scale?: 'div' | 'seq';
  range?: number;
  highlights?: Highlight[];
  /** per-cell override, e.g. to dim cells: return alpha in [0,1] */
  alpha?: (r: number, c: number) => number;
  name?: string;
  /** names for rows/cols in tooltip */
  rowLabel?: string;
  colLabel?: string;
}

const hexToRgb = (hex: string): [number, number, number] => {
  const s = hex.replace('#', '');
  const n = parseInt(s.length === 3 ? s.replace(/./g, (c) => c + c) : s, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const mix = (a: [number, number, number], b: [number, number, number], t: number) =>
  `rgb(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(
    a[2] + (b[2] - a[2]) * t,
  )})`;

const resolve = (c: string) => (c.startsWith('--') ? cssVar(c) : c);

let tooltip: HTMLDivElement | null = null;
export function showTip(x: number, y: number, html: string) {
  if (!tooltip) {
    tooltip = h('div', { class: 'tooltip', role: 'tooltip' });
    document.body.append(tooltip);
  }
  tooltip.innerHTML = html;
  tooltip.style.display = 'block';
  const w = tooltip.offsetWidth;
  const left = x + 14 + w > window.innerWidth ? x - w - 14 : x + 14;
  tooltip.style.left = `${left + window.scrollX}px`;
  tooltip.style.top = `${y + 14 + window.scrollY}px`;
}
export function hideTip() {
  if (tooltip) tooltip.style.display = 'none';
}

interface CanvasData {
  m: Mat | null;
  opts: HeatOpts;
}
const store = new WeakMap<HTMLCanvasElement, CanvasData>();

export function heatCanvas(): HTMLCanvasElement {
  const c = h('canvas', { class: 'heat' });
  c.addEventListener('mousemove', (e) => {
    const d = store.get(c);
    if (!d || !d.m) return;
    const rect = c.getBoundingClientRect();
    const col = Math.floor(((e.clientX - rect.left) / rect.width) * d.m.c);
    const row = Math.floor(((e.clientY - rect.top) / rect.height) * d.m.r);
    if (row < 0 || col < 0 || row >= d.m.r || col >= d.m.c) return hideTip();
    const v = d.m.data[row * d.m.c + col];
    showTip(
      e.clientX,
      e.clientY,
      `<b>${d.opts.name ?? ''}</b>[${row}, ${col}] = <code>${v === -Infinity ? '−∞ (masked)' : fmtNum(v, 4)}</code>`,
    );
  });
  c.addEventListener('mouseleave', hideTip);
  return c;
}

export function drawHeat(canvas: HTMLCanvasElement, m: Mat | null, rows: number, cols: number, opts: HeatOpts) {
  store.set(canvas, { m, opts });
  const dpr = window.devicePixelRatio || 1;
  const cell = opts.cell;
  const W = cols * cell;
  const H = rows * cell;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const mid = hexToRgb(cssVar('--heat-mid') || '#efefef');
  const pos = hexToRgb(cssVar('--heat-pos') || '#ec4647');
  const neg = hexToRgb(cssVar('--heat-neg') || '#257de0');
  const seqHi = hexToRgb(cssVar('--heat-seq') || '#1757ac');
  const empty = cssVar('--cell-empty') || '#2a2a2a';
  const masked = cssVar('--cell-masked') || '#111';
  const range = opts.range ?? 2;
  const gap = cell >= 8 ? 1 : 0;

  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      let color: string;
      if (!m) color = empty;
      else {
        const v = m.data[r * m.c + c];
        if (v === -Infinity) color = masked;
        else if (Number.isNaN(v)) color = '#ff00ff';
        else if (opts.scale === 'seq') color = mix(mid, seqHi, Math.min(1, Math.max(0, v / range)));
        else {
          const t = Math.max(-1, Math.min(1, v / range));
          color = t >= 0 ? mix(mid, pos, t) : mix(mid, neg, -t);
        }
      }
      ctx.globalAlpha = opts.alpha ? opts.alpha(r, c) : 1;
      ctx.fillStyle = color;
      ctx.fillRect(c * cell, r * cell, cell - gap, cell - gap);
    }
  ctx.globalAlpha = 1;

  for (const hl of opts.highlights ?? []) {
    const col = resolve(hl.color);
    const x = hl.c0 * cell;
    const y = hl.r0 * cell;
    const w = (hl.c1 - hl.c0) * cell - gap;
    const hh = (hl.r1 - hl.r0) * cell - gap;
    if (hl.fill) {
      ctx.globalAlpha = 0.28;
      ctx.fillStyle = col;
      ctx.fillRect(x, y, w, hh);
      ctx.globalAlpha = 1;
    }
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.setLineDash(hl.dash ? [4, 3] : []);
    ctx.strokeRect(x + 1, y + 1, Math.max(0, w - 2), Math.max(0, hh - 2));
    ctx.setLineDash([]);
  }
}

/** A labeled matrix "card": title above a heatmap canvas. */
export function matCard(title: string, sub = '') {
  const canvas = heatCanvas();
  const subEl = h('span', { class: 'mat-sub' }, sub);
  const el = h('figure', { class: 'mat' }, h('figcaption', { html: title }, subEl), canvas);
  return { el, canvas, setSub: (s: string) => (subEl.textContent = s) };
}

/** Render a vector (e.g. m or ℓ) as a column of numbers. */
export function vecColumn(values: ArrayLike<number> | null, rows: number, cellH: number, active?: [number, number]) {
  const wrap = h('div', { class: 'vec' });
  wrap.style.setProperty('--cell-h', `${cellH}px`);
  for (let r = 0; r < rows; r++) {
    const v = values ? values[r] : NaN;
    const span = h('span', {}, values ? fmtNum(v, 2) : '');
    if (active && r >= active[0] && r < active[1]) span.classList.add('on');
    wrap.append(span);
  }
  return wrap;
}
