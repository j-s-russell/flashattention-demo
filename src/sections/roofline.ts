// 02: roofline plot of the individual attention kernels vs. the fused FlashAttention kernel.
import { blockSizes, flashIO } from '../math/attention';
import { createChart } from '../viz/chart';
import { $, fmtBytes, h, select, slider } from '../viz/dom';

export const GPUS = {
  a100: { name: 'A100 40GB', tflops: 312, bw: 1555, sramKB: 192 },
  a100_80: { name: 'A100 80GB', tflops: 312, bw: 2039, sramKB: 192 },
  h100: { name: 'H100 SXM', tflops: 989, bw: 3350, sramKB: 228 },
  rtx3090: { name: 'RTX 3090', tflops: 71, bw: 936, sramKB: 128 },
  t4: { name: 'T4', tflops: 65, bw: 320, sramKB: 64 },
} as const;
export type GpuKey = keyof typeof GPUS;

interface Op {
  name: string;
  flops: number;
  bytes: number;
  fused?: boolean;
}

/** Per-head FLOPs and HBM bytes (FP16) for each kernel of standard attention, and for FlashAttention. */
export function attentionOps(N: number, d: number, sramKB: number): Op[] {
  const b = 2;
  const M = (sramKB * 1024) / b / 2; // elements; leave half the SRAM for other buffers
  const { Br, Bc } = blockSizes(M, d);
  const io = flashIO(N, d, Br, Bc);
  return [
    { name: 'S = QKᵀ (matmul)', flops: 2 * N * N * d, bytes: b * (2 * N * d + N * N) },
    { name: 'mask', flops: N * N, bytes: b * 2 * N * N },
    { name: 'softmax', flops: 5 * N * N, bytes: b * 2 * N * N },
    { name: 'dropout', flops: 2 * N * N, bytes: b * 2 * N * N },
    { name: 'O = PV (matmul)', flops: 2 * N * N * d, bytes: b * (N * N + 2 * N * d) },
    { name: 'FlashAttention (fused)', flops: 4 * N * N * d + 8 * N * N, bytes: b * io.total, fused: true },
  ];
}

export function mountRoofline() {
  const root = $('w-roofline');
  let gpu: GpuKey = 'a100';
  let N = 1024;
  let d = 64;
  const chartBox = h('div');
  const table = h('div', { class: 'table-wrap' });
  root.append(
    h('div', { class: 'widget-title' }, 'Roofline: where each attention kernel sits'),
    h(
      'div',
      { class: 'controls' },
      select(
        'GPU',
        Object.entries(GPUS).map(([k, g]) => [k as GpuKey, g.name]),
        gpu,
        (v) => ((gpu = v), render()),
      ).el,
      slider({
        label: 'N',
        min: 8,
        max: 14,
        value: 10,
        map: (v) => 2 ** v,
        format: (v) => v.toLocaleString(),
        onInput: (v) => ((N = v), render()),
      }).el,
      slider({ label: 'd', min: 5, max: 8, value: 6, map: (v) => 2 ** v, onInput: (v) => ((d = v), render()) }).el,
    ),
    chartBox,
    table,
  );
  const chart = createChart(chartBox);

  const render = () => {
    const g = GPUS[gpu];
    const ridge = (g.tflops * 1e12) / (g.bw * 1e9);
    const xs = [0.1, 0.3, 1, 3, 10, 30, ridge, 1000, 3000, 10000].sort((a, b) => a - b);
    const ops = attentionOps(N, d, g.sramKB);
    const perf = (ai: number) => Math.min(g.tflops, (g.bw * ai) / 1000); // TFLOP/s
    chart.update({
      xLog: true,
      yLog: true,
      xLabel: 'arithmetic intensity (FLOPs / byte)',
      yLabel: 'attainable TFLOP/s',
      xFmt: (v) => (v < 1 ? v.toFixed(1) : v >= 1000 ? `${v / 1000}K` : v.toFixed(0)),
      yFmt: (v) => (v < 1 ? v.toPrecision(1) : v.toFixed(0)),
      series: [{ name: `${g.name} roof`, color: '--text-secondary', points: xs.map((x) => ({ x, y: perf(x) })) }],
      marks: ops.map((o, i) => ({
        x: Math.max(0.1, Math.min(10000, o.flops / o.bytes)),
        y: perf(o.flops / o.bytes),
        label: String(i + 1),
        color: o.fused ? '--series-1' : '--series-2',
      })),
      vMarker: { x: ridge, label: `ridge ≈ ${ridge.toFixed(0)} FLOP/B` },
      height: 280,
      yMin: 0.01,
      yMax: 10 ** Math.ceil(Math.log10(g.tflops)),
    });

    const BH = 128; // batch 8 × 16 heads, for wall-clock estimates
    const time = (o: Op) => Math.max(o.flops / (g.tflops * 1e12), o.bytes / (g.bw * 1e9)) * BH * 1e3;
    let stdTotal = 0;
    const rows = ops.map((o, i) => {
      const ai = o.flops / o.bytes;
      const t = time(o);
      if (!o.fused) stdTotal += t;
      return h(
        'tr',
        {},
        h('td', {}, `${i + 1}`),
        h('td', {}, o.name),
        h('td', {}, ai.toFixed(ai < 10 ? 2 : 0)),
        h('td', {}, ai < ridge ? 'memory' : 'compute'),
        h('td', {}, fmtBytes(o.bytes * BH)),
        h('td', {}, `${t.toFixed(t < 1 ? 3 : 2)} ms`),
      );
    });
    const flash = time(ops[ops.length - 1]);
    table.replaceChildren(
      h(
        'table',
        {},
        h(
          'thead',
          {},
          h('tr', {}, ...['#', 'kernel', 'FLOP/B', 'bound', 'HBM traffic', 'roofline time'].map((t) => h('th', {}, t))),
        ),
        h('tbody', {}, ...rows),
      ),
      h(
        'p',
        { class: 'muted', style: 'font-size:.85rem;margin:.5rem 0 0' },
        `Forward pass, batch × heads = 128, FP16. Standard (kernels 1–5): ${stdTotal.toFixed(2)} ms vs. fused: ${flash.toFixed(
          2,
        )} ms → roofline-estimated ${(stdTotal / flash).toFixed(1)}× speedup. Real kernels reach a fraction of the roof, but the ordering holds.`,
      ),
    );
  };
  render();
}
