// 10: FA1 vs FA2 work partitioning: loop order, parallelism over sequence length, and SM occupancy.
import { $, h, onThemeChange, slider, stat } from '../viz/dom';
import { drawHeat, heatCanvas } from '../viz/heatmap';
import { createStepper } from '../viz/stepper';
import type { Mat } from '../math/attention';

const T = 8; // illustrative tiles per side

export function mountFA2() {
  const root = $('w-fa2');
  let N = 16384;
  let BH = 8;
  const SMS = 108;
  const c1 = heatCanvas();
  const c2 = heatCanvas();
  const s1 = h('div', { class: 'muted', style: 'font-size:.85rem' });
  const s2 = h('div', { class: 'muted', style: 'font-size:.85rem' });
  const stats = h('div', { class: 'stats' });

  const stepper = createStepper({
    onFrame: (k) => draw(k),
    caption: (k) =>
      k === 0
        ? 'One (batch, head) pair. Outlined cells are the tiles being computed at this time step; light cells are finished. Press play.'
        : k < T
          ? `Step ${k}: FA1’s single thread block is still in column ${Math.floor((k - 1) / T) + 1}. FA2’s ${T} thread blocks each own one Q block and move across their row together.`
          : k === T
            ? `FA2 is finished after ${T} steps (if there are enough SMs). FA1 needs ${T * T}.`
            : `FA1 keeps sweeping: step ${k} of ${T * T}.`,
    defaultSpeed: 250,
  });
  root.append(
    h('div', { class: 'widget-title' }, 'Who computes which tile, when? (one batch × head; 8 × 8 tiles shown)'),
    h(
      'div',
      { class: 'controls' },
      slider({ label: 'sequence length N', min: 10, max: 16, value: 14, map: (v) => 2 ** v, format: (v) => v.toLocaleString(), onInput: (v) => ((N = v), draw(stepper.index())) }).el,
      slider({ label: 'batch × heads', min: 0, max: 8, value: 3, map: (v) => 2 ** v, onInput: (v) => ((BH = v), draw(stepper.index())) }).el,
    ),
    h(
      'div',
      { class: 'mat-row', style: 'gap:2.5rem' },
      h('figure', { class: 'mat' }, h('figcaption', {}, 'FlashAttention-1: outer loop over K/V'), c1, s1),
      h('figure', { class: 'mat' }, h('figcaption', {}, 'FlashAttention-2: outer loop over Q (parallel)'), c2, s2),
    ),
    stats,
    stepper.el,
  );

  const draw = (t: number) => {
    // values encode thread-block id (+1) for active tiles; 0 = untouched, -inf = done
    const g1: Mat = { r: T, c: T, data: new Float64Array(T * T) };
    const g2: Mat = { r: T, c: T, data: new Float64Array(T * T) };
    for (let s = 0; s < t; s++) {
      // FA1: tile s in column-major order
      const j = Math.floor(s / T);
      const i = s % T;
      g1.data[i * T + j] = s === t - 1 ? 1 : 0.3;
    }
    for (let i = 0; i < T; i++)
      for (let j = 0; j < Math.min(t, T); j++) g2.data[i * T + j] = j === Math.min(t, T) - 1 && t <= T ? 1 : 0.3;
    const hl = (cells: Array<[number, number]>) => cells.map(([i, j]) => ({ r0: i, r1: i + 1, c0: j, c1: j + 1, color: '--cur' }));
    const cur1: Array<[number, number]> = t > 0 ? [[(t - 1) % T, Math.floor((t - 1) / T)]] : [];
    const cur2: Array<[number, number]> = t > 0 && t <= T ? Array.from({ length: T }, (_, i) => [i, t - 1] as [number, number]) : [];
    drawHeat(c1, g1, T, T, { cell: 24, scale: 'seq', range: 1, name: 'FA1 tile (1 = active, 0.3 = done)', highlights: hl(cur1) });
    drawHeat(c2, g2, T, T, { cell: 24, scale: 'seq', range: 1, name: 'FA2 tile (1 = active, 0.3 = done)', highlights: hl(cur2) });
    s1.textContent = `1 thread block per (batch, head); writes Oᵢ after every tile`;
    s2.textContent = `${T} thread blocks per (batch, head); Oᵢ stays on chip, written once`;

    // occupancy model at real sizes (Br = Bc = 128)
    const tiles = Math.ceil(N / 128);
    const occ1 = Math.min(BH, SMS) / SMS;
    const occ2 = Math.min(BH * tiles, SMS) / SMS;
    const time1 = Math.ceil(BH / SMS) * tiles * tiles;
    const time2 = Math.ceil((BH * tiles) / SMS) * tiles;
    stats.replaceChildren(
      stat('FA1 SM occupancy', `${(occ1 * 100).toFixed(0)}%`, `${Math.min(BH, SMS)} of ${SMS} SMs busy (A100)`, occ1 < 0.5 ? 'bad' : ''),
      stat('FA2 SM occupancy', `${(occ2 * 100).toFixed(0)}%`, `${tiles} Q blocks × ${BH} = ${tiles * BH} thread blocks`, occ2 >= 0.99 ? 'good' : ''),
      stat('tile-steps to finish', `${time1.toLocaleString()} → ${time2.toLocaleString()}`, `≈ ${(time1 / time2).toFixed(1)}× from parallelism alone`),
      stat('Oᵢ writes to HBM', `${(tiles * tiles).toLocaleString()} → ${tiles}`, 'per (batch, head)'),
    );
  };
  stepper.setCount(T * T + 1);
  onThemeChange(() => draw(stepper.index()));
}
