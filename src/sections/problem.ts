// 01: memory needed for the N×N intermediates vs. the inputs, against hardware capacities.
import { createChart } from '../viz/chart';
import { $, byteTicks, fmtBytes, h, slider, stat } from '../viz/dom';

export function mountProblem() {
  const root = $('w-problem');
  let logN = 13;
  let d = 64;
  let BH = 16 * 8; // batch 8 × 16 heads
  const bytes = 2; // fp16

  const stats = h('div', { class: 'stats' });
  const chartBox = h('div');
  root.append(
    h('div', { class: 'widget-title' }, 'How much memory do the attention intermediates need? (FP16, one layer)'),
    h(
      'div',
      { class: 'controls' },
      slider({
        label: 'Sequence length N',
        min: 9,
        max: 17,
        value: logN,
        format: (v) => (2 ** v).toLocaleString(),
        onInput: (v) => ((logN = v), render()),
      }).el,
      slider({
        label: 'head dim d',
        min: 5,
        max: 8,
        value: 6,
        map: (v) => 2 ** v,
        onInput: (v) => ((d = v), render()),
      }).el,
      slider({
        label: 'batch × heads',
        min: 0,
        max: 9,
        value: 7,
        map: (v) => 2 ** v,
        onInput: (v) => ((BH = v), render()),
      }).el,
    ),
    stats,
    chartBox,
    h(
      'p',
      { class: 'muted', style: 'font-size:.9rem;margin-bottom:0' },
      'S and P are each B·H·N² elements; Q, K, V and O together are 4·B·H·N·d. Reference lines: A100 80 GB HBM capacity and one SM’s shared memory.',
    ),
  );
  const chart = createChart(chartBox);

  const render = () => {
    const N = 2 ** logN;
    const sp = 2 * BH * N * N * bytes;
    const qkvo = 4 * BH * N * d * bytes;
    const fits80 = sp + qkvo <= 80 * 2 ** 30;
    stats.replaceChildren(
      stat('S + P (N×N, stored)', fmtBytes(sp), `${(sp / qkvo).toFixed(1)}× the inputs + output`),
      stat('Q, K, V, O', fmtBytes(qkvo), 'linear in N'),
      stat(
        'Fits in 80 GB HBM?',
        fits80 ? 'yes' : 'no',
        fits80 ? 'for this one layer…' : 'standard attention runs out of memory',
        fits80 ? 'good' : 'bad',
      ),
      stat('FlashAttention extra memory', fmtBytes(2 * BH * N * 4), 'just ℓ and m (FP32), O(N)'),
    );
    const Ns = Array.from({ length: 9 }, (_, k) => 2 ** (9 + k));
    chart.update({
      xLog: true,
      yLog: true,
      xLabel: 'sequence length N',
      yLabel: 'memory (bytes)',
      xFmt: (v) => (v >= 1024 ? `${v / 1024}K` : String(v)),
      yFmt: (v) => fmtBytes(v),
      yTicks: byteTicks(),
      series: [
        { name: 'S + P (standard)', color: '--series-2', points: Ns.map((n) => ({ x: n, y: 2 * BH * n * n * bytes })) },
        { name: 'Q, K, V, O', color: '--series-1', points: Ns.map((n) => ({ x: n, y: 4 * BH * n * d * bytes })) },
      ],
      refLines: [
        { y: 80 * 2 ** 30, label: '80 GB HBM' },
        { y: 192 * 1024, label: '192 KB SRAM/SM' },
      ],
      vMarker: { x: N, label: `N = ${N.toLocaleString()}` },
      height: 300,
    });
  };
  render();
}
