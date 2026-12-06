// 06: Algorithm 2 step by step (recomputing P tiles), plus a recompute-vs-store tradeoff calculator.
import {
  blockSizes,
  finalState,
  flashBackward,
  flashForward,
  flashIO,
  maxAbsDiff,
  randn,
  record,
  standardBackward,
  type BwdState,
  type Mat,
  type MaskOpts,
} from '../math/attention';
import { $, fmtBytes, fmtCount, fmtNum, h, onThemeChange, select, slider, stat, toggle } from '../viz/dom';
import { drawHeat, matCard, type Highlight } from '../viz/heatmap';
import { createStepper } from '../viz/stepper';
import { GPUS, type GpuKey } from './roofline';

const CODE = [
  'for j in 1..Tc:',
  '  load Kⱼ, Vⱼ;  dK̃ⱼ = 0, dṼⱼ = 0  (SRAM)',
  '  for i in 1..Tr:',
  '    load Qᵢ, Oᵢ, dOᵢ, dQᵢ, ℓᵢ, mᵢ',
  '    Sᵢⱼ = τ·Qᵢ Kⱼᵀ                     # recompute',
  '    Pᵢⱼ = diag(ℓᵢ)⁻¹ exp(Sᵢⱼ − mᵢ)       # recompute',
  '    dṼⱼ += Pᵢⱼᵀ dOᵢ;   dPᵢⱼ = dOᵢ Vⱼᵀ',
  '    Dᵢ = rowsum(dOᵢ ∘ Oᵢ);  dSᵢⱼ = Pᵢⱼ ∘ (dPᵢⱼ − Dᵢ)',
  '    dQᵢ += τ·dSᵢⱼ Kⱼ  → write to HBM',
  '    dK̃ⱼ += τ·dSᵢⱼᵀ Qᵢ',
  '  write dKⱼ ← dK̃ⱼ, dVⱼ ← dṼⱼ  → HBM',
];
const PHASE_LINES: Record<BwdState['phase'], number[]> = {
  init: [],
  loadKV: [0, 1],
  loadQ: [2, 3],
  recompute: [4, 5],
  grads: [6, 7],
  accum: [8, 9],
  writeKV: [10],
  skip: [2],
  done: [],
};

export function mountBackward() {
  mountStepper();
  mountTradeoff();
}

function mountStepper() {
  const root = $('w-backward');
  const p = { N: 12, d: 4, Br: 4, Bc: 4, causal: false };
  let Q: Mat, K: Mat, V: Mat, dO: Mat, O: Mat;
  let refG: ReturnType<typeof standardBackward>;
  let frames: BwdState[] = [];

  const build = () => {
    Q = randn(p.N, p.d, 41, 1.3);
    K = randn(p.N, p.d, 42, 1.3);
    V = randn(p.N, p.d, 43);
    dO = randn(p.N, p.d, 44);
    const o: MaskOpts = { causal: p.causal };
    const fwd = finalState(flashForward(Q, K, V, p.Br, p.Bc, o));
    O = fwd.O;
    refG = standardBackward(Q, K, V, dO, o);
    frames = record(flashBackward(Q, K, V, O, dO, fwd.l, fwd.m, p.Br, p.Bc, o));
  };
  build();

  const cards = {
    Q: matCard('Q'),
    K: matCard('K'),
    V: matCard('V'),
    O: matCard('O'),
    dO: matCard('dO'),
    dQ: matCard('dQ'),
    dK: matCard('dK'),
    dV: matCard('dV'),
    P: matCard('P', '(not stored — recomputed per tile)'),
    sS: matCard('Sᵢⱼ'),
    sP: matCard('Pᵢⱼ'),
    sdP: matCard('dPᵢⱼ'),
    sdS: matCard('dSᵢⱼ'),
    sdK: matCard('dK̃ⱼ'),
    sdV: matCard('dṼⱼ'),
  };
  const code = h('div', { class: 'code' });
  const stats = h('div', { class: 'stats' });

  const hbm = h(
    'div',
    { class: 'mem-panel hbm' },
    h('div', { class: 'mem-title' }, h('span', {}, 'HBM'), h('span', {}, 'saved from forward: O, ℓ, m (no P!)')),
    h('div', { class: 'mat-row' }, cards.Q.el, cards.K.el, cards.V.el, cards.O.el, cards.dO.el),
    h('div', { class: 'mat-row', style: 'margin-top:.6rem' }, cards.dQ.el, cards.dK.el, cards.dV.el, cards.P.el),
  );
  const sram = h(
    'div',
    { class: 'mem-panel sram' },
    h('div', { class: 'mem-title' }, h('span', {}, 'SRAM (on chip)')),
    h('div', { class: 'mat-row' }, cards.sS.el, cards.sP.el, cards.sdP.el, cards.sdS.el),
    h('div', { class: 'mat-row', style: 'margin-top:.6rem' }, cards.sdK.el, cards.sdV.el),
  );

  const nextIdx = (k: number, pred: (f: BwdState) => boolean) => {
    for (let n = k + 1; n < frames.length; n++) if (pred(frames[n])) return n;
    return frames.length - 1;
  };
  const stepper = createStepper({
    onFrame: (k) => draw(k),
    caption: (k) => caption(frames[k]),
    jumps: [{ label: 'next tile ⇥', title: 'Jump to the next tile', target: (k) => nextIdx(k, (f) => f.phase === 'accum' || f.phase === 'skip') }],
  });
  const rebuild = () => {
    build();
    stepper.setCount(frames.length);
  };

  root.append(
    h('div', { class: 'widget-title' }, 'FlashAttention backward pass, live'),
    h(
      'div',
      { class: 'controls' },
      slider({ label: 'N', min: 4, max: 24, step: 4, value: p.N, onInput: (v) => ((p.N = v), rebuild()) }).el,
      slider({ label: 'Br', min: 1, max: 12, value: p.Br, onInput: (v) => ((p.Br = v), rebuild()) }).el,
      slider({ label: 'Bc', min: 1, max: 12, value: p.Bc, onInput: (v) => ((p.Bc = v), rebuild()) }).el,
      toggle('causal', p.causal, (v) => ((p.causal = v), rebuild())).el,
    ),
    h('div', { class: 'flash-grid' }, hbm, h('div', {}, sram, h('div', { style: 'margin-top:.75rem' }, code))),
    stats,
    stepper.el,
  );

  function caption(f: BwdState): string {
    const i = f.i + 1;
    const j = f.j + 1;
    switch (f.phase) {
      case 'init':
        return 'Inputs in HBM: Q, K, V, the output O, the incoming gradient dO, and the forward statistics ℓ, m. dQ starts at 0.';
      case 'loadKV':
        return `<b>Outer loop j = ${j}</b>: load K<sub>${j}</sub>, V<sub>${j}</sub> and zero the on-chip accumulators dK̃<sub>${j}</sub>, dṼ<sub>${j}</sub>.`;
      case 'loadQ':
        return `Load Q<sub>${i}</sub>, O<sub>${i}</sub>, dO<sub>${i}</sub>, dQ<sub>${i}</sub> and the statistics ℓ<sub>${i}</sub>, m<sub>${i}</sub> (just 2 numbers per row).`;
      case 'recompute':
        return `<b>Recompute</b> S<sub>${i}${j}</sub> = τQ<sub>${i}</sub>K<sub>${j}</sub>ᵀ and P<sub>${i}${j}</sub> = exp(S − m)/ℓ. Because ℓ and m are the <em>final</em> statistics, this tile of P is exactly the normalized attention — no online rescaling needed.`;
      case 'grads':
        return `Accumulate dṼ<sub>${j}</sub> += Pᵀ dO<sub>${i}</sub>; compute dP = dO V<sub>${j}</sub>ᵀ and the softmax gradient dS = P ∘ (dP − D).`;
      case 'accum':
        return `Add this tile's contribution to dQ<sub>${i}</sub> (written back to HBM) and to dK̃<sub>${j}</sub> (kept on chip).`;
      case 'writeKV':
        return `All Q blocks seen for this K/V block: write the finished dK<sub>${j}</sub>, dV<sub>${j}</sub> to HBM.`;
      case 'skip':
        return `Tile (${i}, ${j}) is fully masked: skipped.`;
      case 'done':
        return 'Done. dQ, dK, dV match the standard backward pass, which needed the full N×N matrix P.';
    }
  }

  const draw = (k: number) => {
    const f = frames[k];
    const { N, d } = p;
    const cell = Math.max(6, Math.min(12, Math.floor(160 / N)));
    const sc = Math.max(10, Math.min(20, Math.floor(110 / Math.max(p.Br, p.Bc, d))));
    const r0 = f.i >= 0 ? f.i * f.Br : 0;
    const r1 = f.i >= 0 ? Math.min(N, r0 + f.Br) : 0;
    const c0 = f.j >= 0 ? f.j * f.Bc : 0;
    const c1 = f.j >= 0 ? Math.min(N, c0 + f.Bc) : 0;
    const qOn = f.i >= 0 && ['loadQ', 'recompute', 'grads', 'accum'].includes(f.phase);
    const kvOn = f.j >= 0 && !['done', 'init'].includes(f.phase);
    const rows = (on: boolean, color = '--sram', fill = true): Highlight[] => (on ? [{ r0, r1, c0: 0, c1: d, color, fill }] : []);
    const kvRows = (on: boolean, color = '--sram', fill = true): Highlight[] => (on ? [{ r0: c0, r1: c1, c0: 0, c1: d, color, fill }] : []);

    drawHeat(cards.Q.canvas, Q, N, d, { cell, name: 'Q', highlights: rows(qOn) });
    drawHeat(cards.K.canvas, K, N, d, { cell, name: 'K', highlights: kvRows(kvOn) });
    drawHeat(cards.V.canvas, V, N, d, { cell, name: 'V', highlights: kvRows(kvOn) });
    drawHeat(cards.O.canvas, O, N, d, { cell, name: 'O', range: 1, highlights: rows(qOn) });
    drawHeat(cards.dO.canvas, dO, N, d, { cell, name: 'dO', highlights: rows(qOn) });
    drawHeat(cards.dQ.canvas, f.dQ, N, d, { cell, name: 'dQ', range: 0.6, highlights: rows(f.phase === 'accum', '--cur', false) });
    drawHeat(cards.dK.canvas, f.dK, N, d, { cell, name: 'dK', range: 0.6, highlights: kvRows(f.phase === 'writeKV', '--cur', false) });
    drawHeat(cards.dV.canvas, f.dV, N, d, { cell, name: 'dV', range: 0.6, highlights: kvRows(f.phase === 'writeKV', '--cur', false) });
    const pcell = Math.max(5, Math.min(10, Math.floor(160 / N)));
    drawHeat(cards.P.canvas, refG.P, N, N, {
      cell: pcell,
      name: 'P (reference)',
      scale: 'seq',
      range: 0.5,
      alpha: (r, c) => {
        const ti = Math.floor(r / f.Br);
        const tj = Math.floor(c / f.Bc);
        if (ti === f.i && tj === f.j && qOn && f.phase !== 'loadQ') return 1;
        return 0.08;
      },
      highlights: f.i >= 0 && f.j >= 0 ? [{ r0, r1, c0, c1, color: '--cur', dash: f.phase === 'skip' }] : [],
    });
    const br = Math.max(1, r1 - r0);
    const bc = Math.max(1, c1 - c0);
    drawHeat(cards.sS.canvas, f.Sij, br, bc, { cell: sc, name: 'Sᵢⱼ', range: 2.5 });
    drawHeat(cards.sP.canvas, f.Pij, br, bc, { cell: sc, name: 'Pᵢⱼ', scale: 'seq', range: 0.5 });
    drawHeat(cards.sdP.canvas, f.dPij, br, bc, { cell: sc, name: 'dPᵢⱼ', range: 2 });
    drawHeat(cards.sdS.canvas, f.dSij, br, bc, { cell: sc, name: 'dSᵢⱼ', range: 0.3 });
    drawHeat(cards.sdK.canvas, f.dKj, bc, d, { cell: sc, name: 'dK̃ⱼ', range: 0.6 });
    drawHeat(cards.sdV.canvas, f.dVj, bc, d, { cell: sc, name: 'dṼⱼ', range: 0.6 });

    const on = PHASE_LINES[f.phase];
    code.replaceChildren(...CODE.map((l, n) => h('div', { class: on.includes(n) ? 'on' : '' }, h('span', { class: 'ln' }, String(n + 1)), l)));

    const done = f.phase === 'done';
    const err = Math.max(maxAbsDiff(f.dQ, refG.dQ), maxAbsDiff(f.dK, refG.dK), maxAbsDiff(f.dV, refG.dV));
    stats.replaceChildren(
      stat('HBM reads / writes', `${fmtCount(f.reads)} / ${fmtCount(f.writes)}`, 'elements'),
      stat('recompute FLOPs', fmtCount(f.recomputeFlops), `${f.flops ? ((f.recomputeFlops / f.flops) * 100).toFixed(0) : 0}% of backward matmul FLOPs`),
      stat('saved for backward', `${2 * N} numbers`, `ℓ, m (vs. N² = ${N * N} for P)`),
      stat('max |grad − grad_ref|', fmtNum(err, 2), done ? 'dQ, dK, dV exact' : 'not finished', done ? 'good' : ''),
    );
  };
  stepper.setCount(frames.length);
  onThemeChange(() => draw(stepper.index()));
}

/** Recompute vs. store: memory saved and roofline-estimated time for one attention layer (fwd + bwd). */
function mountTradeoff() {
  const root = $('w-recompute-tradeoff');
  let N = 4096;
  let d = 64;
  let gpu: GpuKey = 'a100';
  const BH = 8 * 16;
  const out = h('div');
  root.append(
    h('div', { class: 'widget-title' }, 'Store P or recompute it? Training step for one attention layer (batch 8 × 16 heads, FP16)'),
    h(
      'div',
      { class: 'controls' },
      slider({ label: 'N', min: 9, max: 15, value: 12, map: (v) => 2 ** v, format: (v) => v.toLocaleString(), onInput: (v) => ((N = v), render()) }).el,
      slider({ label: 'd', min: 5, max: 7, value: 6, map: (v) => 2 ** v, onInput: (v) => ((d = v), render()) }).el,
      select(
        'GPU',
        Object.entries(GPUS).map(([k, g]) => [k as GpuKey, g.name]),
        gpu,
        (v) => ((gpu = v), render()),
      ).el,
    ),
    out,
  );
  const render = () => {
    const g = GPUS[gpu];
    const b = 2;
    const NN = N * N;
    const Nd = N * d;
    // FLOPs (matmuls): fwd 4N²d, bwd 8N²d; flash bwd recomputes QKᵀ (+2N²d)
    const stdFlops = 12 * NN * d;
    const flashFlops = 14 * NN * d;
    // HBM elements: standard fwd (S,P written+read) and bwd (Algorithm 3: P read twice, dP & dS written+read)
    const stdFwd = 4 * Nd + 4 * NN;
    const stdBwd = 2 * NN + 2 * NN + 3 * NN + 8 * Nd;
    const M = (g.sramKB * 1024) / b / 2;
    const { Br, Bc } = blockSizes(M, d);
    const fFwd = flashIO(N, d, Br, Bc).total;
    const Tc = Math.ceil(N / Bc);
    const fBwd = 4 * Nd + Tc * (6 * Nd + 2 * N);
    const t = (flops: number, elems: number) => Math.max(flops / (g.tflops * 1e12), (elems * b) / (g.bw * 1e9)) * BH * 1e3;
    const tStd = t(stdFlops, stdFwd + stdBwd);
    const tFlash = t(flashFlops, fFwd + fBwd);
    const memStd = NN * b * BH;
    const memFlash = 2 * N * 4 * BH;
    out.replaceChildren(
      h(
        'div',
        { class: 'stats' },
        stat('extra FLOPs from recompute', `+${(((flashFlops - stdFlops) / stdFlops) * 100).toFixed(0)}%`, `${fmtCount(stdFlops * BH)} → ${fmtCount(flashFlops * BH)}`),
        stat('HBM traffic', `${fmtBytes((stdFwd + stdBwd) * b * BH)} → ${fmtBytes((fFwd + fBwd) * b * BH)}`, `${((stdFwd + stdBwd) / (fFwd + fBwd)).toFixed(1)}× less`, 'good'),
        stat('activation memory kept for bwd', `${fmtBytes(memStd)} → ${fmtBytes(memFlash)}`, 'P (FP16) vs ℓ, m (FP32)', 'good'),
        stat('roofline time (fwd + bwd)', `${tStd.toFixed(1)} → ${tFlash.toFixed(1)} ms`, `≈ ${(tStd / tFlash).toFixed(1)}× faster despite more FLOPs`, tFlash < tStd ? 'good' : 'bad'),
      ),
      h(
        'p',
        { class: 'muted', style: 'font-size:.85rem;margin:.6rem 0 0' },
        'Rule of thumb: recomputation wins when the op being recomputed is cheap relative to the bytes it saves. Rebuilding a P tile costs 2·Br·Bc·d FLOPs on chip, while storing it costs reading and writing Br·Bc elements through HBM. With hundreds of FLOPs per byte available, the FLOPs are nearly free. Ordinary gradient checkpointing makes the same trade between layers; FlashAttention makes it inside a kernel, at tile granularity.',
      ),
    );
  };
  render();
}
