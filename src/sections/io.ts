// 07: HBM access counts, standard vs. FlashAttention, as functions of N and SRAM size M.
import { blockSizes, flashIO, standardIO } from '../math/attention';
import { createChart } from '../viz/chart';
import { $, fmtCount, h, slider, stat } from '../viz/dom';

export function mountIO() {
  const root = $('w-io');
  let N = 4096;
  let d = 64;
  let MKB = 100;
  const stats = h('div', { class: 'stats' });
  const c1Box = h('div');
  const c2Box = h('div');
  root.append(
    h('div', { class: 'widget-title' }, 'HBM accesses (elements, forward pass, one head)'),
    h(
      'div',
      { class: 'controls' },
      slider({ label: 'N', min: 9, max: 17, value: 12, map: (v) => 2 ** v, format: (v) => v.toLocaleString(), onInput: (v) => ((N = v), render()) }).el,
      slider({ label: 'd', min: 4, max: 8, value: 6, map: (v) => 2 ** v, onInput: (v) => ((d = v), render()) }).el,
      slider({ label: 'SRAM M', min: 16, max: 256, step: 4, value: MKB, format: (v) => `${v} KB`, onInput: (v) => ((MKB = v), render()) }).el,
    ),
    stats,
    h('div', { class: 'cols', style: 'margin-top:1rem' }, c1Box, c2Box),
    h(
      'p',
      { class: 'muted', style: 'font-size:.85rem;margin:.5rem 0 0' },
      'M counts FP16 elements (KB × 512). Block sizes follow the paper: Bc = ⌈M/4d⌉, Br = min(Bc, d). FlashAttention counts are exact for this tiling and match the step simulator above.',
    ),
  );
  const c1 = createChart(c1Box);
  const c2 = createChart(c2Box);

  const flash = (n: number, dd: number, mkb: number) => {
    const M = mkb * 512;
    const { Br, Bc } = blockSizes(M, dd);
    return { ...flashIO(n, dd, Br, Bc), Br, Bc };
  };

  const render = () => {
    const M = MKB * 512;
    const std = standardIO(N, d);
    const fl = flash(N, d, MKB);
    stats.replaceChildren(
      stat('block sizes', `Br = ${fl.Br}, Bc = ${fl.Bc}`, `Tc = ${Math.ceil(N / fl.Bc)} passes over Q, O`),
      stat('standard', fmtCount(std.total), `Θ(Nd + N²) → Nd + N² = ${fmtCount(N * d + N * N)}`),
      stat('FlashAttention', fmtCount(fl.total), `Θ(N²d²/M) → ${fmtCount((N * N * d * d) / M)}`),
      stat('reduction', `${(std.total / fl.total).toFixed(1)}×`, 'fewer HBM accesses', std.total > fl.total ? 'good' : 'bad'),
    );
    const Ns = Array.from({ length: 9 }, (_, k) => 2 ** (9 + k));
    const kfmt = (v: number) => (v >= 1024 ? `${v / 1024}K` : String(v));
    c1.update({
      xLog: true,
      yLog: true,
      xLabel: 'sequence length N',
      yLabel: 'HBM accesses',
      xFmt: kfmt,
      yFmt: fmtCount,
      series: [
        { name: 'standard', color: '--series-2', points: Ns.map((n) => ({ x: n, y: standardIO(n, d).total })) },
        { name: 'FlashAttention', color: '--series-1', points: Ns.map((n) => ({ x: n, y: flash(n, d, MKB).total })) },
      ],
      vMarker: { x: N },
      height: 260,
    });
    const Ms = [16, 24, 32, 48, 64, 96, 128, 192, 256];
    c2.update({
      xLog: true,
      yLog: true,
      xLabel: 'SRAM size M (KB)',
      yLabel: 'HBM accesses',
      yFmt: fmtCount,
      series: [
        { name: 'standard', color: '--series-2', dashed: true, points: Ms.map((m) => ({ x: m, y: std.total })) },
        { name: 'FlashAttention', color: '--series-1', points: Ms.map((m) => ({ x: m, y: flash(N, d, m).total })) },
      ],
      vMarker: { x: MKB },
      height: 260,
    });
  };
  render();
}
