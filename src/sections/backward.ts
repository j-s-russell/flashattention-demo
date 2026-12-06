// 05: recompute-vs-store tradeoff calculator for the backward pass (Algorithm 2).
import { blockSizes, flashIO } from '../math/attention';
import { $, fmtBytes, fmtCount, h, select, slider, stat } from '../viz/dom';
import { GPUS, type GpuKey } from './gpus';

export function mountBackward() {
  mountTradeoff();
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
