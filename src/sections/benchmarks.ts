// 09: paper Figure 2 comparison + charts of bench/bench_sdpa.py output (or a labeled roofline estimate).
import data from '../data/benchmarks.json';
import { blockSizes, flashIO } from '../math/attention';
import { createChart } from '../viz/chart';
import { $, byteTicks, fmtBytes, h, stat } from '../viz/dom';
import { GPUS } from './roofline';

interface Row {
  N: number;
  backend: 'math' | 'flash' | 'efficient';
  fwd_ms: number | null;
  fwd_bwd_ms: number | null;
  peak_mem_mb: number | null;
  oom: boolean;
  max_abs_diff?: number | null;
}
interface BenchFile {
  measured: boolean;
  meta: Record<string, string | number | boolean>;
  results: Row[];
}

export function mountBenchmarks() {
  mountFig2();
  mountBench();
}

function mountFig2() {
  const root = $('w-fig2');
  const metrics: Array<{ label: string; std: number; flash: number; unit: string }> = [
    { label: 'GFLOPs', std: 66.6, flash: 75.2, unit: '' },
    { label: 'HBM reads + writes', std: 40.3, flash: 4.4, unit: ' GB' },
    { label: 'Runtime', std: 41.7, flash: 7.3, unit: ' ms' },
  ];
  root.append(
    h('div', { class: 'widget-title' }, 'Paper, Figure 2 (left): GPT-2 medium attention forward + backward on A100'),
    h(
      'div',
      { class: 'legend' },
      h('span', { class: 'legend-item' }, h('i', { class: 'key', style: '--c: var(--series-2); border-top-width: 8px' }), 'Standard'),
      h('span', { class: 'legend-item' }, h('i', { class: 'key', style: '--c: var(--series-1); border-top-width: 8px' }), 'FlashAttention'),
    ),
  );
  const grid = h('div', { class: 'cols' });
  for (const m of metrics) {
    const max = Math.max(m.std, m.flash);
    const bar = (v: number, color: string, name: string) =>
      h(
        'div',
        { style: 'display:flex;align-items:center;gap:.5rem;margin:.25rem 0', title: `${name}: ${v}${m.unit}` },
        h('div', {
          style: `height:18px;width:${(v / max) * 75}%;background:var(${color});border-radius:0 4px 4px 0;min-width:3px`,
        }),
        h('span', { style: 'font-size:.85rem' }, `${v}${m.unit}`),
      );
    const ratio = m.std / m.flash;
    grid.append(
      h(
        'div',
        {},
        h('div', { style: 'font-weight:600;font-size:.9rem' }, m.label),
        bar(m.std, '--series-2', 'Standard'),
        bar(m.flash, '--series-1', 'FlashAttention'),
        h('div', { class: 'muted', style: 'font-size:.8rem' }, ratio >= 1 ? `${ratio.toFixed(1)}× less` : `${(1 / ratio).toFixed(2)}× more`),
      ),
    );
  }
  root.append(grid);
}

/** Roofline-model stand-in used until real measurements are committed. */
function estimate(meta: BenchFile['meta']): Row[] {
  const g = GPUS.a100;
  const B = Number(meta.batch ?? 4) * Number(meta.heads ?? 16);
  const d = Number(meta.head_dim ?? 64);
  const capMB = 40 * 1024;
  const rows: Row[] = [];
  for (let e = 9; e <= 14; e++) {
    const N = 2 ** e;
    const NN = N * N;
    const Nd = N * d;
    const t = (flops: number, elems: number) => Math.max(flops / (g.tflops * 1e12), (elems * 2) / (g.bw * 1e9)) * B * 1e3;
    // math: fwd writes S,P; keeps P (and S grad buffers) for bwd
    const mathMem = (B * (4 * Nd * 2 + 3 * NN * 2)) / 2 ** 20;
    const mathOOM = mathMem > capMB;
    rows.push({
      N,
      backend: 'math',
      fwd_ms: mathOOM ? null : t(4 * NN * d, 4 * Nd + 4 * NN),
      fwd_bwd_ms: mathOOM ? null : t(12 * NN * d, 12 * Nd + 11 * NN),
      peak_mem_mb: mathOOM ? null : mathMem,
      oom: mathOOM,
    });
    const { Br, Bc } = blockSizes((g.sramKB * 1024) / 4, d);
    const io = flashIO(N, d, Br, Bc).total;
    const Tc = Math.ceil(N / Bc);
    rows.push({
      N,
      backend: 'flash',
      fwd_ms: t(4 * NN * d, io),
      fwd_bwd_ms: t(14 * NN * d, io + 4 * Nd + Tc * (6 * Nd + 2 * N)),
      peak_mem_mb: (B * (8 * Nd * 2 + 2 * N * 4)) / 2 ** 20,
      oom: false,
    });
  }
  return rows;
}

function mountBench() {
  const root = $('w-bench');
  const file = data as unknown as BenchFile;
  const measured = file.measured && file.results.length > 0;
  const rows = measured ? file.results : estimate(file.meta);
  const meta = file.meta;
  // which IO-aware backend ran: FlashAttention (sm80+) or memory-efficient (e.g. T4, sm75)
  const tiled: Row['backend'] = rows.find((r) => r.backend !== 'math')?.backend ?? 'flash';
  const tiledName = tiled === 'efficient' ? 'memory-efficient' : 'flash';
  const tiledLong = tiled === 'efficient' ? 'memory-efficient (tiled) backend' : 'FlashAttention backend';

  const banner = measured
    ? h(
        'div',
        { class: 'callout' },
        `Measured on ${meta.gpu ?? 'GPU'}${meta.compute_capability ? ` (${meta.compute_capability})` : ''} · PyTorch ${meta.torch ?? '?'} · ${meta.dtype ?? 'fp16'} · batch ${meta.batch}, ${meta.heads} heads, d = ${meta.head_dim}${meta.causal ? ', causal' : ''}${meta.date ? ` · ${meta.date}` : ''}.`,
        tiled === 'efficient'
          ? h(
              'p',
              { style: 'margin:.5rem 0 0' },
              'This GPU is older than Ampere (sm80), so PyTorch can’t run its FlashAttention kernel here. The comparison uses SDPA’s memory-efficient backend instead (the xFormers/CUTLASS kernel). It is a different implementation built on the same ideas: tiling, online softmax, no N×N matrix in HBM, and recomputation in the backward pass. The memory scaling and exactness are the same story; absolute speedups differ from FlashAttention’s.',
            )
          : null,
      )
    : h(
        'div',
        { class: 'callout warn' },
        h('span', { class: 'badge warn' }, 'ESTIMATE · NOT MEASURED'),
        ' These curves come from a roofline model of an A100 (peak FLOP/s and bandwidth, no kernel inefficiency), so they overstate both kernels’ speed. Run ',
        h('code', {}, 'python bench/bench_sdpa.py'),
        ' on a CUDA GPU to replace them with real measurements.',
      );

  const c1Box = h('div');
  const c2Box = h('div');
  const statsEl = h('div', { class: 'stats' });
  root.append(
    h('div', { class: 'widget-title' }, `scaled_dot_product_attention: math vs. ${tiledLong}${measured ? '' : ' (model estimate)'}`),
    banner,
    statsEl,
    h('div', { class: 'cols', style: 'margin-top:1rem' }, c1Box, c2Box),
  );
  const Ns = [...new Set(rows.map((r) => r.N))].sort((a, b) => a - b);
  const pick = (b: Row['backend'], key: 'fwd_bwd_ms' | 'peak_mem_mb') =>
    Ns.map((N) => {
      const r = rows.find((q) => q.N === N && q.backend === b);
      return { x: N, y: r && !r.oom ? (r[key] ?? null) : null, note: r?.oom ? 'OOM' : '—' };
    });
  const kfmt = (v: number) => (v >= 1024 ? `${v / 1024}K` : String(v));
  const ooms = rows.filter((r) => r.oom && r.backend === 'math').map((r) => r.N);
  const oomMarks = ooms.map((N, i) => ({ x: N, label: i === 0 ? 'math: OOM' : '', color: '--series-2' }));

  createChart(c1Box).update({
    xLog: true,
    yLog: true,
    xLabel: 'sequence length N',
    yLabel: 'forward + backward (ms)',
    xFmt: kfmt,
    yFmt: (v) => (v < 1 ? v.toPrecision(2) : v.toFixed(v < 10 ? 1 : 0)),
    series: [
      { name: 'math (standard)', color: '--series-2', points: pick('math', 'fwd_bwd_ms') },
      { name: tiledName, color: '--series-1', points: pick(tiled, 'fwd_bwd_ms') },
    ],
    marks: oomMarks,
    endLabels: false,
    height: 260,
  });
  createChart(c2Box).update({
    xLog: true,
    yLog: true,
    xLabel: 'sequence length N',
    yLabel: 'peak memory',
    xFmt: kfmt,
    yFmt: (v) => fmtBytes(v * 2 ** 20),
    yTicks: byteTicks(2 ** 20),
    series: [
      { name: 'math (standard)', color: '--series-2', points: pick('math', 'peak_mem_mb') },
      { name: tiledName, color: '--series-1', points: pick(tiled, 'peak_mem_mb') },
    ],
    marks: oomMarks,
    endLabels: false,
    height: 260,
  });

  const both = Ns.filter((N) => rows.some((r) => r.N === N && r.backend === 'math' && !r.oom && r.fwd_bwd_ms));
  const lastBoth = both[both.length - 1];
  const sp = (N: number) => {
    const m = rows.find((r) => r.N === N && r.backend === 'math');
    const f = rows.find((r) => r.N === N && r.backend === tiled);
    return (m?.fwd_bwd_ms ?? NaN) / (f?.fwd_bwd_ms ?? NaN);
  };
  const diffs = rows.map((r) => r.max_abs_diff).filter((x): x is number => typeof x === 'number');
  statsEl.replaceChildren(
    stat('speedup at N = ' + kfmt(Ns[0]), `${sp(Ns[0]).toFixed(1)}×`, 'fwd + bwd'),
    lastBoth ? stat(`speedup at N = ${kfmt(lastBoth)}`, `${sp(lastBoth).toFixed(1)}×`, 'largest N both run') : stat('speedup', '—'),
    stat('math backend OOM from', ooms.length ? `N = ${kfmt(Math.min(...ooms))}` : 'never', ooms.length ? `${tiledName} keeps going` : 'in this range'),
    diffs.length
      ? stat(`max |O_${tiledName === 'flash' ? 'flash' : 'mem-eff'} − O_math|`, Math.max(...diffs).toExponential(1), 'FP16; different summation order', 'good')
      : stat('exactness', 'see §05', 'measured runs record max |Δ|'),
  );
}
