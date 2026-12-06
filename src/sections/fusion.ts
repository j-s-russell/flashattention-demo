// 11: kernel fusion calculator for a chain of memory-bound ops (e.g. bias + GeLU + dropout + residual + LayerNorm).
import { $, fmtBytes, h, select, slider, stat, toggle } from '../viz/dom';
import { GPUS, type GpuKey } from './roofline';

const OPS = [
  { name: 'bias add', flops: 1 },
  { name: 'GeLU', flops: 8 },
  { name: 'dropout', flops: 2 },
  { name: 'residual add', flops: 1, extraInput: true },
  { name: 'LayerNorm', flops: 8 },
];

export function mountFusion() {
  const root = $('w-fusion');
  let tokensLog = 15;
  let hidden = 4096;
  let gpu: GpuKey = 'a100';
  const enabled = OPS.map(() => true);
  const out = h('div');
  const pipe = h('div', { class: 'mat-row', style: 'margin:.75rem 0;gap:.4rem;align-items:center' });

  root.append(
    h('div', { class: 'widget-title' }, 'Fusing a chain of elementwise / reduction ops (FP16)'),
    h(
      'div',
      { class: 'controls' },
      slider({ label: 'tokens', min: 10, max: 18, value: tokensLog, format: (v) => (2 ** v).toLocaleString(), onInput: (v) => ((tokensLog = v), render()) }).el,
      slider({ label: 'hidden', min: 9, max: 14, value: 12, map: (v) => 2 ** v, onInput: (v) => ((hidden = v), render()) }).el,
      select(
        'GPU',
        Object.entries(GPUS).map(([k, g]) => [k as GpuKey, g.name]),
        gpu,
        (v) => ((gpu = v), render()),
      ).el,
    ),
    h('div', { class: 'controls' }, ...OPS.map((o, i) => toggle(o.name, true, (v) => ((enabled[i] = v), render())).el)),
    pipe,
    out,
  );

  const render = () => {
    const g = GPUS[gpu];
    const n = 2 ** tokensLog * hidden;
    const b = 2;
    const ops = OPS.filter((_, i) => enabled[i]);
    // unfused: each op reads its input(s) and writes its output
    const unfused = ops.reduce((s, o) => s + n * b * (2 + (o.extraInput ? 1 : 0)), 0);
    // fused: read the input (+ residual) once, write the result once
    const fused = ops.length ? n * b * (2 + (ops.some((o) => o.extraInput) ? 1 : 0)) : 0;
    const flops = ops.reduce((s, o) => s + o.flops * n, 0);
    const time = (bytes: number) => Math.max(flops / (g.tflops * 1e12), bytes / (g.bw * 1e9)) * 1e3;
    pipe.replaceChildren(
      ...ops.flatMap((o, i) => [
        i ? h('span', { class: 'muted' }, '→') : null,
        h('span', { class: 'badge' }, o.name),
      ]).filter((x): x is HTMLSpanElement => x !== null),
    );
    out.replaceChildren(
      h(
        'div',
        { class: 'stats' },
        stat('kernels', `${ops.length} → ${ops.length ? 1 : 0}`),
        stat('HBM traffic', `${fmtBytes(unfused)} → ${fmtBytes(fused)}`, fused ? `${(unfused / fused).toFixed(1)}× less` : '', 'good'),
        stat('arithmetic intensity', `${(flops / Math.max(1, fused)).toFixed(1)} FLOP/B`, `ridge is ${((g.tflops * 1e12) / (g.bw * 1e9)).toFixed(0)}: still memory-bound`),
        stat('roofline time', ops.length ? `${time(unfused).toFixed(2)} → ${time(fused).toFixed(2)} ms` : '—', 'one forward pass of this block'),
      ),
      h(
        'p',
        { class: 'muted', style: 'font-size:.85rem;margin:.6rem 0 0' },
        'Each unfused op is a separate kernel that round-trips the whole activation through HBM. Fusion keeps intermediates in registers / SRAM. torch.compile does this automatically for chains like this one; LayerNorm needs a row reduction, which compilers handle when the row fits on chip. FlashAttention needed the online-softmax rewrite precisely because its reduction (over N keys) does not fit.',
      ),
    );
  };
  render();
}
