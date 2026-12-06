// 05: the centerpiece. Algorithm 1 step by step: HBM tensors, SRAM tiles, the never-materialized S,
// pseudocode, HBM traffic, and a live exactness check against standard attention.
import {
  flashForward,
  maxAbsDiff,
  randn,
  record,
  slice,
  standardAttention,
  standardIO,
  type FwdState,
  type Mat,
  type MaskOpts,
} from '../math/attention';
import { $, button, fmtCount, fmtNum, h, onThemeChange, slider, stat, toggle } from '../viz/dom';
import { drawHeat, matCard, vecColumn, type Highlight } from '../viz/heatmap';
import { createStepper } from '../viz/stepper';

const CODE = [
  'for j in 1..Tc:                  # outer: K/V blocks',
  '  load Kⱼ, Vⱼ  HBM → SRAM',
  '  for i in 1..Tr:                # inner: Q blocks',
  '    load Qᵢ, Oᵢ, ℓᵢ, mᵢ  HBM → SRAM',
  '    Sᵢⱼ = τ·Qᵢ Kⱼᵀ                 # Br×Bc, on chip',
  '    m̃ = rowmax(S); P̃ = exp(S − m̃); ℓ̃ = rowsum(P̃)',
  '    mⁿ = max(mᵢ, m̃);  α = e^(mᵢ−mⁿ);  β = e^(m̃−mⁿ)',
  '    ℓⁿ = α·ℓᵢ + β·ℓ̃',
  '    Oᵢ ← (α·ℓᵢ·Oᵢ + β·P̃Vⱼ) / ℓⁿ',
  '    write Oᵢ, ℓᵢ ← ℓⁿ, mᵢ ← mⁿ   SRAM → HBM',
];
const PHASE_LINES: Record<FwdState['phase'], number[]> = {
  init: [],
  loadKV: [0, 1],
  loadQ: [2, 3],
  scores: [4],
  stats: [5, 6, 7],
  update: [8, 9],
  skip: [2],
  done: [],
};

export function mountForward() {
  const root = $('w-forward');
  const p = { N: 16, d: 4, Br: 4, Bc: 4, causal: false, seed: 1 };
  let Q: Mat, K: Mat, V: Mat;
  let ref: ReturnType<typeof standardAttention>;
  let frames: FwdState[] = [];

  const build = () => {
    Q = randn(p.N, p.d, p.seed * 10 + 1, 1.3);
    K = randn(p.N, p.d, p.seed * 10 + 2, 1.3);
    V = randn(p.N, p.d, p.seed * 10 + 3);
    const o: MaskOpts = { causal: p.causal };
    ref = standardAttention(Q, K, V, o);
    frames = record(flashForward(Q, K, V, p.Br, p.Bc, o));
  };
  build();

  // ---- HBM side
  const cQ = matCard('Q');
  const cK = matCard('K');
  const cV = matCard('V');
  const cO = matCard('O');
  const lCol = h('div');
  const mCol = h('div');
  const cS = matCard('S', '(never stored — one tile at a time)');
  const hbmTitle = h('span', {});
  const hbm = h(
    'div',
    { class: 'mem-panel hbm' },
    h('div', { class: 'mem-title' }, h('span', {}, 'HBM'), hbmTitle),
    h(
      'div',
      { class: 'mat-row' },
      cQ.el,
      cK.el,
      cV.el,
      h('div', { class: 'mat-row', style: 'gap:2px' }, cO.el, h('figure', { class: 'mat' }, h('figcaption', {}, 'ℓ'), lCol), h('figure', { class: 'mat' }, h('figcaption', {}, 'm'), mCol)),
    ),
    h('div', { style: 'margin-top:.75rem' }, cS.el),
  );

  // ---- SRAM side
  const sQ = matCard('Qᵢ');
  const sK = matCard('Kⱼ');
  const sV = matCard('Vⱼ');
  const sS = matCard('Sᵢⱼ');
  const sP = matCard('P̃ᵢⱼ');
  const sO = matCard('Oᵢ');
  const sStats = h('div', { class: 'mat-row', style: 'gap:6px' });
  const sramTitle = h('span');
  const sram = h(
    'div',
    { class: 'mem-panel sram' },
    h('div', { class: 'mem-title' }, h('span', {}, 'SRAM (on chip)'), sramTitle),
    h('div', { class: 'mat-row' }, sK.el, sV.el, sQ.el, sO.el),
    h('div', { class: 'mat-row', style: 'margin-top:.6rem' }, sS.el, sP.el, sStats),
  );

  const code = h('div', { class: 'code' });
  const stats = h('div', { class: 'stats' });

  const nextIdx = (k: number, pred: (f: FwdState) => boolean) => {
    for (let n = k + 1; n < frames.length; n++) if (pred(frames[n])) return n;
    return frames.length - 1;
  };
  const stepper = createStepper({
    onFrame: (k) => draw(k),
    caption: (k) => caption(frames[k]),
    jumps: [
      { label: 'next tile ⇥', title: 'Jump to the next completed tile', target: (k) => nextIdx(k, (f) => f.phase === 'update' || f.phase === 'skip') },
      { label: 'next Kⱼ ⇥⇥', title: 'Jump to the next K/V block', target: (k) => nextIdx(k, (f) => f.phase === 'loadKV' || f.phase === 'done') },
    ],
  });

  const rebuild = (keep = false) => {
    build();
    stepper.setCount(frames.length, keep);
  };
  const brS = slider({ label: 'Br', min: 1, max: 16, value: p.Br, onInput: (v) => ((p.Br = v), rebuild()) });
  const bcS = slider({ label: 'Bc', min: 1, max: 16, value: p.Bc, onInput: (v) => ((p.Bc = v), rebuild()) });

  root.append(
    h('div', { class: 'widget-title' }, 'FlashAttention forward pass, live'),
    h(
      'div',
      { class: 'controls' },
      slider({
        label: 'N',
        min: 4,
        max: 32,
        step: 4,
        value: p.N,
        onInput: (v) => {
          p.N = v;
          brS.input.max = bcS.input.max = String(v);
          rebuild();
        },
      }).el,
      slider({ label: 'd', min: 2, max: 8, value: p.d, onInput: (v) => ((p.d = v), rebuild()) }).el,
      brS.el,
      bcS.el,
      toggle('causal', p.causal, (v) => ((p.causal = v), rebuild())).el,
      button('🎲 new Q, K, V', () => {
        p.seed++;
        rebuild(true);
      }),
    ),
    h('div', { class: 'flash-grid' }, hbm, h('div', {}, sram, h('div', { style: 'margin-top:.75rem' }, code))),
    stats,
    stepper.el,
  );

  function caption(f: FwdState): string {
    const i = f.i + 1;
    const j = f.j + 1;
    switch (f.phase) {
      case 'init':
        return `Initialize O = 0, ℓ = 0, m = −∞ in HBM. Tiles: T<sub>r</sub> = ${f.Tr} query blocks × T<sub>c</sub> = ${f.Tc} key blocks.`;
      case 'loadKV':
        return `<b>Outer loop j = ${j}</b>: load K<sub>${j}</sub> and V<sub>${j}</sub> into SRAM. They stay there while every Q block streams past.`;
      case 'loadQ':
        return `Load Q<sub>${i}</sub> plus the running O<sub>${i}</sub>, ℓ<sub>${i}</sub>, m<sub>${i}</sub> for these ${f.Br} rows.`;
      case 'scores':
        return `Compute the ${f.Sij!.r}×${f.Sij!.c} tile S<sub>${i}${j}</sub> = τQ<sub>${i}</sub>K<sub>${j}</sub>ᵀ entirely on chip. It is never written to HBM.`;
      case 'stats': {
        const grew = f.alpha && Array.from(f.alpha).some((a) => a > 0 && a < 1 - 1e-12);
        return `Tile statistics: row max m̃, P̃ = exp(S − m̃), row sum ℓ̃. Merge with the running stats: ${
          grew ? 'some rows found a <b>new max</b>, so their old O and ℓ get scaled down by e<sup>m−m_new</sup> (the α column).' : 'no row max increased, so old values are kept (α = 1, or 0 on first visit).'
        }`;
      }
      case 'update':
        return `Rescale the old O<sub>${i}</sub>, add P̃V<sub>${j}</sub>, renormalize by ℓ<sup>new</sup>, and write O<sub>${i}</sub>, ℓ<sub>${i}</sub>, m<sub>${i}</sub> back to HBM.`;
      case 'skip':
        return `Tile (${i}, ${j}) is entirely masked (causal), so it is <b>skipped</b>: no loads, no compute.`;
      case 'done':
        return `Done. O equals standard attention to within float rounding, but no N×N matrix was ever written to HBM.`;
    }
  }

  const draw = (k: number) => {
    const f = frames[k];
    const { N, d } = p;
    const cell = Math.max(6, Math.min(14, Math.floor(220 / N)));
    const sc = Math.max(10, Math.min(22, Math.floor(160 / Math.max(p.Br, p.Bc, d))));
    const r0 = f.i >= 0 ? f.i * f.Br : 0;
    const r1 = f.i >= 0 ? Math.min(N, r0 + f.Br) : 0;
    const c0 = f.j >= 0 ? f.j * f.Bc : 0;
    const c1 = f.j >= 0 ? Math.min(N, c0 + f.Bc) : 0;
    const qLoaded = f.i >= 0 && ['loadQ', 'scores', 'stats', 'update'].includes(f.phase);
    const kvLoaded = f.j >= 0 && f.phase !== 'done' && f.phase !== 'init';
    const rowHL = (on: boolean, color: string, w: boolean): Highlight[] => (on ? [{ r0, r1, c0: 0, c1: d, color, fill: w }] : []);
    const kvHL = (on: boolean): Highlight[] => (on ? [{ r0: c0, r1: c1, c0: 0, c1: d, color: '--sram', fill: true }] : []);

    drawHeat(cQ.canvas, Q, N, d, { cell, name: 'Q', highlights: rowHL(qLoaded, '--sram', true) });
    drawHeat(cK.canvas, K, N, d, { cell, name: 'K', highlights: kvHL(kvLoaded) });
    drawHeat(cV.canvas, V, N, d, { cell, name: 'V', highlights: kvHL(kvLoaded) });
    drawHeat(cO.canvas, f.O, N, d, {
      cell,
      name: 'O',
      range: 1,
      highlights: f.phase === 'update' ? rowHL(true, '--cur', false) : rowHL(qLoaded, '--sram', true),
    });
    const act: [number, number] | undefined = qLoaded ? [r0, r1] : undefined;
    lCol.replaceChildren(vecColumn(f.l, N, cell, act));
    mCol.replaceChildren(vecColumn(f.m, N, cell, act));

    // ghost S: alpha by visited state
    const scell = Math.max(5, Math.min(12, Math.floor(260 / N)));
    drawHeat(cS.canvas, ref.S, N, N, {
      cell: scell,
      name: 'S (reference)',
      range: 2.5,
      alpha: (r, c) => {
        const ti = Math.floor(r / f.Br);
        const tj = Math.floor(c / f.Bc);
        if (ti === f.i && tj === f.j && (f.phase === 'scores' || f.phase === 'stats' || f.phase === 'update')) return 1;
        const v = f.visited[ti * f.Tc + tj];
        return v === 1 ? 0.22 : v === 2 ? 0.06 : 0.1;
      },
      highlights:
        f.i >= 0 && f.j >= 0
          ? [{ r0, r1, c0, c1, color: f.phase === 'skip' ? '--text-secondary' : '--cur', dash: f.phase === 'skip' }]
          : f.j >= 0 && f.phase === 'loadKV'
            ? [{ r0: 0, r1: N, c0, c1, color: '--sram', dash: true }]
            : [],
    });

    // SRAM tiles
    const br = r1 - r0;
    const bc = c1 - c0;
    drawHeat(sK.canvas, kvLoaded ? slice(K, c0, c1) : null, Math.max(bc, 1), d, { cell: sc, name: 'Kⱼ' });
    drawHeat(sV.canvas, kvLoaded ? slice(V, c0, c1) : null, Math.max(bc, 1), d, { cell: sc, name: 'Vⱼ' });
    drawHeat(sQ.canvas, qLoaded ? slice(Q, r0, r1) : null, Math.max(br, 1), d, { cell: sc, name: 'Qᵢ' });
    // O_i in SRAM: before update, the old O (frame values are post-update only on 'update')
    drawHeat(sO.canvas, qLoaded ? slice(f.O, r0, r1) : null, Math.max(br, 1), d, {
      cell: sc,
      name: 'Oᵢ',
      range: 1,
      highlights: f.phase === 'update' ? [{ r0: 0, r1: br, c0: 0, c1: d, color: '--cur' }] : [],
    });
    drawHeat(sS.canvas, f.Sij, Math.max(br, 1), Math.max(bc, 1), { cell: sc, name: 'Sᵢⱼ', range: 2.5 });
    drawHeat(sP.canvas, f.Pij, Math.max(br, 1), Math.max(bc, 1), { cell: sc, name: 'P̃ᵢⱼ', scale: 'seq', range: 1 });
    const vcol = (title: string, vals: Float64Array | null) =>
      h('figure', { class: 'mat' }, h('figcaption', {}, title), vecColumn(vals, Math.max(br, 1), sc));
    sStats.replaceChildren(vcol('m̃', f.mTilde), vcol('ℓ̃', f.lTilde), vcol('mⁿ', f.mNew), vcol('ℓⁿ', f.lNew), vcol('α', f.alpha));
    sramTitle.textContent = `${fmtCount(f.sramElems)} elements resident`;
    hbmTitle.textContent = `T_r × T_c = ${f.Tr} × ${f.Tc} tiles`;

    // pseudocode
    const on = PHASE_LINES[f.phase];
    code.replaceChildren(...CODE.map((l, n) => h('div', { class: on.includes(n) ? 'on' : '' }, h('span', { class: 'ln' }, String(n + 1)), l)));

    // stats
    const std = standardIO(N, d);
    const err = maxAbsDiff(f.O, ref.O);
    const total = f.reads + f.writes;
    const flashTotal = frames[frames.length - 1].reads + frames[frames.length - 1].writes;
    stats.replaceChildren(
      stat('HBM reads / writes', `${fmtCount(f.reads)} / ${fmtCount(f.writes)}`, `elements so far (${fmtCount(total)} total)`),
      meterStat('vs. standard attention', total, std.total, `${fmtCount(flashTotal)} at end vs ${fmtCount(std.total)} for standard`),
      stat('tiles computed / skipped', `${f.tilesDone} / ${f.tilesSkipped}`, `of ${f.Tr * f.Tc}`),
      stat('max |O − O_ref|', fmtNum(err, 2), f.phase === 'done' ? 'exact (float64 rounding)' : 'rows not final until all Kⱼ seen', f.phase === 'done' ? 'good' : ''),
    );
  };

  stepper.setCount(frames.length);
  onThemeChange(() => draw(stepper.index()));
}

function meterStat(label: string, v: number, max: number, sub: string) {
  const pct = Math.min(100, (v / max) * 100);
  return h(
    'div',
    { class: 'stat' },
    h('div', { class: 'label' }, label),
    h('div', { class: 'value' }, `${((v / max) * 100).toFixed(0)}%`),
    h('div', { class: `meter ${v > max ? 'over' : ''}` }, h('i', { style: `width:${pct}%` })),
    h('div', { class: 'sub' }, sub),
  );
}
