// Minimal SVG line chart: log/linear axes, crosshair tooltip that snaps to the nearest x,
// legend, reference lines, point annotations, and a table view. No dependencies.
import { h } from './dom';
import { hideTip, showTip } from './heatmap';

export interface Series {
  name: string;
  color: string; // CSS var name, e.g. '--series-1'
  points: Array<{ x: number; y: number | null; note?: string }>;
  dashed?: boolean;
}

export interface ChartOpts {
  series: Series[];
  xLog?: boolean;
  yLog?: boolean;
  xLabel: string;
  yLabel: string;
  xFmt?: (v: number) => string;
  yFmt?: (v: number) => string;
  refLines?: Array<{ y: number; label: string }>;
  vMarker?: { x: number; label?: string };
  /** annotations drawn as an × with a label (e.g. "OOM"); y omitted = pinned to the top */
  marks?: Array<{ x: number; y?: number; label: string; color: string }>;
  /** explicit y tick values (e.g. powers of 1024 for bytes) */
  yTicks?: number[];
  /** draw series names at line ends (default true; off when they would collide) */
  endLabels?: boolean;
  height?: number;
  yMin?: number;
  yMax?: number;
}

const NS = 'http://www.w3.org/2000/svg';
const s = (tag: string, attrs: Record<string, string | number> = {}) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
};

function ticks(lo: number, hi: number, log: boolean): number[] {
  if (log) {
    const out: number[] = [];
    const a = Math.floor(Math.log10(lo));
    const b = Math.ceil(Math.log10(hi));
    const step = Math.max(1, Math.ceil((b - a) / 6));
    for (let e = a; e <= b; e += step) out.push(10 ** e);
    return out.filter((t) => t >= lo * 0.999 && t <= hi * 1.001);
  }
  const span = hi - lo || 1;
  const raw = span / 5;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((st) => span / st <= 6) ?? mag * 10;
  const out: number[] = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(Number(t.toPrecision(12)));
  return out;
}

export function createChart(container: HTMLElement) {
  const svg = s('svg', { class: 'chart', role: 'img' }) as SVGSVGElement;
  const legend = h('div', { class: 'legend' });
  const table = h('details', { class: 'table-view' });
  container.append(legend, svg, table);
  let opts: ChartOpts | null = null;

  const render = () => {
    if (!opts) return;
    const o = opts;
    const W = Math.max(320, container.clientWidth || 600);
    const H = o.height ?? 300;
    const m = { l: 74, r: 96, t: 18, b: 44 };
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('width', String(W));
    svg.setAttribute('height', String(H));
    svg.setAttribute('aria-label', `${o.yLabel} vs ${o.xLabel}`);
    svg.replaceChildren();

    const xs = o.series.flatMap((se) => se.points.map((p) => p.x));
    const ys = [
      ...o.series.flatMap((se) => se.points.map((p) => p.y).filter((y): y is number => y !== null && y > 0)),
      ...(o.refLines ?? []).map((r) => r.y),
      ...(o.marks ?? []).map((r) => r.y).filter((y): y is number => y !== undefined),
    ];
    let x0 = Math.min(...xs);
    let x1 = Math.max(...xs);
    let y0 = o.yMin ?? (o.yLog ? Math.min(...ys) / 1.5 : 0);
    let y1 = o.yMax ?? (o.yLog ? Math.max(...ys) * 1.5 : Math.max(...ys) * 1.1);
    if (o.yLog) {
      y0 = 10 ** Math.floor(Math.log10(y0));
      y1 = 10 ** Math.ceil(Math.log10(y1));
    }
    if (x0 === x1) x1 = x0 + 1;
    const fx = (v: number) =>
      m.l + ((o.xLog ? Math.log(v) - Math.log(x0) : v - x0) / (o.xLog ? Math.log(x1) - Math.log(x0) : x1 - x0)) * (W - m.l - m.r);
    const fy = (v: number) =>
      H - m.b - ((o.yLog ? Math.log(v) - Math.log(y0) : v - y0) / (o.yLog ? Math.log(y1) - Math.log(y0) : y1 - y0)) * (H - m.t - m.b);
    const xFmt = o.xFmt ?? String;
    const yFmt = o.yFmt ?? String;

    // grid + axes
    const g = s('g', { class: 'axes' });
    const yTicks = o.yTicks ? o.yTicks.filter((t) => t >= y0 && t <= y1) : ticks(y0, y1, !!o.yLog);
    for (const t of yTicks) {
      const y = fy(t);
      g.append(s('line', { x1: m.l, x2: W - m.r, y1: y, y2: y, class: 'grid' }));
      const tx = s('text', { x: m.l - 8, y: y + 4, 'text-anchor': 'end', class: 'tick' });
      tx.textContent = yFmt(t);
      g.append(tx);
    }
    const xTicks = o.xLog ? [...new Set(xs)].sort((a, b) => a - b) : ticks(x0, x1, false);
    const every = Math.ceil(xTicks.length / Math.max(2, Math.floor((W - m.l - m.r) / 56)));
    xTicks.forEach((t, idx) => {
      if (idx % every) return;
      const tx = s('text', { x: fx(t), y: H - m.b + 18, 'text-anchor': 'middle', class: 'tick' });
      tx.textContent = xFmt(t);
      g.append(tx);
    });
    g.append(s('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'axis' }));
    const xl = s('text', { x: (m.l + W - m.r) / 2, y: H - 6, 'text-anchor': 'middle', class: 'axis-label' });
    xl.textContent = o.xLabel;
    const yl = s('text', {
      x: -(m.t + H - m.b) / 2,
      y: 12,
      transform: 'rotate(-90)',
      'text-anchor': 'middle',
      class: 'axis-label',
    });
    yl.textContent = o.yLabel;
    g.append(xl, yl);
    svg.append(g);

    for (const r of o.refLines ?? []) {
      if (r.y < y0 || r.y > y1) continue;
      const y = fy(r.y);
      svg.append(s('line', { x1: m.l, x2: W - m.r, y1: y, y2: y, class: 'ref' }));
      const t = s('text', { x: W - m.r + 6, y: y + 4, class: 'ref-label' });
      t.textContent = r.label;
      svg.append(t);
    }
    if (o.vMarker) {
      const x = fx(o.vMarker.x);
      svg.append(s('line', { x1: x, x2: x, y1: m.t, y2: H - m.b, class: 'vmark' }));
      if (o.vMarker.label) {
        const t = s('text', { x: x + 4, y: m.t + 10, class: 'ref-label' });
        t.textContent = o.vMarker.label;
        svg.append(t);
      }
    }

    // series
    for (const se of o.series) {
      const col = `var(${se.color})`;
      let d = '';
      let pen = false;
      for (const p of se.points) {
        if (p.y === null || p.y <= 0 || p.y < y0 || p.y > y1) {
          pen = false;
          continue;
        }
        d += `${pen ? 'L' : 'M'}${fx(p.x).toFixed(1)},${fy(p.y).toFixed(1)}`;
        pen = true;
      }
      svg.append(
        s('path', {
          d,
          fill: 'none',
          stroke: col,
          'stroke-width': 2,
          'stroke-linejoin': 'round',
          'stroke-linecap': 'round',
          'stroke-dasharray': se.dashed ? '6 4' : 'none',
        }),
      );
      for (const p of se.points) {
        if (p.y === null || p.y <= 0 || p.y < y0 || p.y > y1) continue;
        svg.append(s('circle', { cx: fx(p.x), cy: fy(p.y), r: 3.5, fill: col, class: 'dot' }));
      }
      // direct label at the last valid point
      const last = [...se.points].reverse().find((p) => p.y !== null && p.y > 0 && p.y >= y0 && p.y <= y1);
      if (last && o.series.length <= 4 && o.endLabels !== false) {
        const t = s('text', { x: fx(last.x) + 8, y: fy(last.y!) + 4, class: 'end-label' });
        t.textContent = se.name;
        svg.append(t);
      }
    }
    for (const mk of o.marks ?? []) {
      const x = fx(mk.x);
      const y = mk.y === undefined ? m.t + 8 : fy(mk.y);
      const col = `var(${mk.color})`;
      svg.append(s('path', { d: `M${x - 5},${y - 5}L${x + 5},${y + 5}M${x + 5},${y - 5}L${x - 5},${y + 5}`, stroke: col, 'stroke-width': 2.5 }));
      const t = s('text', { x: x + 8, y: y - 6, class: 'end-label' });
      t.textContent = mk.label;
      svg.append(t);
    }

    // crosshair
    const cross = s('line', { y1: m.t, y2: H - m.b, class: 'crosshair', visibility: 'hidden' });
    svg.append(cross);
    const hit = s('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent' });
    svg.append(hit);
    const uniqX = [...new Set(xs)].sort((a, b) => a - b);
    hit.addEventListener('pointermove', (ev) => {
      const e = ev as PointerEvent;
      const rect = svg.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * W;
      let best = uniqX[0];
      for (const x of uniqX) if (Math.abs(fx(x) - px) < Math.abs(fx(best) - px)) best = x;
      cross.setAttribute('x1', String(fx(best)));
      cross.setAttribute('x2', String(fx(best)));
      cross.setAttribute('visibility', 'visible');
      const rows = o.series
        .map((se) => {
          const p = se.points.find((q) => q.x === best);
          if (!p) return '';
          const val = p.y === null ? (p.note ?? '—') : yFmt(p.y);
          return `<div class="tip-row"><i style="background:var(${se.color})"></i><b>${val}</b> <span></span></div>`;
        })
        .join('');
      showTip(e.clientX, e.clientY, `<div class="tip-head">${o.xLabel}: ${xFmt(best)}</div>${rows}`);
      // series names via textContent (untrusted-safe)
      document.querySelectorAll('.tooltip .tip-row span').forEach((sp, i) => {
        const se = o.series.filter((q) => q.points.some((p) => p.x === best))[i];
        if (se) sp.textContent = se.name;
      });
    });
    hit.addEventListener('pointerleave', () => {
      cross.setAttribute('visibility', 'hidden');
      hideTip();
    });

    // legend
    legend.replaceChildren(
      ...o.series.map((se) =>
        h(
          'span',
          { class: 'legend-item' },
          h('i', { class: `key ${se.dashed ? 'dashed' : ''}`, style: `--c: var(${se.color})` }),
          se.name,
        ),
      ),
    );

    // table view
    const head = h('tr', {}, h('th', {}, o.xLabel), ...o.series.map((se) => h('th', {}, se.name)));
    const body = uniqX.map((x) =>
      h(
        'tr',
        {},
        h('td', {}, xFmt(x)),
        ...o.series.map((se) => {
          const p = se.points.find((q) => q.x === x);
          return h('td', {}, p ? (p.y === null ? (p.note ?? '—') : yFmt(p.y)) : '');
        }),
      ),
    );
    const wasOpen = table.open;
    table.replaceChildren(h('summary', {}, 'Table view'), h('table', {}, h('thead', {}, head), h('tbody', {}, ...body)));
    table.open = wasOpen;
  };

  let lastW = 0;
  new ResizeObserver(() => {
    if (container.clientWidth !== lastW) {
      lastW = container.clientWidth;
      render();
    }
  }).observe(container);
  return {
    update(o: ChartOpts) {
      opts = o;
      render();
    },
  };
}
