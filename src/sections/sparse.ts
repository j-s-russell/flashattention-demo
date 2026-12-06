// 08: block-sparse FlashAttention. Paint a block mask; the kernel skips zero blocks.
import { flashForward, flashIO, maxAbsDiff, randn, record, standardAttention, type FwdState } from '../math/attention';
import { $, button, fmtCount, fmtNum, h, onThemeChange, stat } from '../viz/dom';
import { drawHeat, matCard } from '../viz/heatmap';
import { createStepper } from '../viz/stepper';

const N = 32;
const d = 4;
const B = 4;
const T = N / B;

type Preset = 'dense' | 'causal' | 'local' | 'butterfly' | 'global' | 'random';
const PRESETS: Array<[Preset, string]> = [
  ['dense', 'dense'],
  ['causal', 'causal (block)'],
  ['local', 'local window'],
  ['butterfly', 'butterfly'],
  ['global', 'global + local'],
  ['random', 'random'],
];

function preset(kind: Preset, seed = 0): boolean[][] {
  let s = seed + 1;
  const rnd = () => ((s = (s * 16807) % 2147483647), s / 2147483647);
  return Array.from({ length: T }, (_, i) =>
    Array.from({ length: T }, (_, j) => {
      switch (kind) {
        case 'dense':
          return true;
        case 'causal':
          return j <= i;
        case 'local':
          return Math.abs(i - j) <= 1;
        case 'butterfly': {
          const x = i ^ j;
          return x === 0 || (x & (x - 1)) === 0; // differ in at most one bit
        }
        case 'global':
          return i === 0 || j === 0 || Math.abs(i - j) <= 1;
        case 'random':
          return i === j || rnd() < 0.3;
      }
    }),
  );
}

export function mountSparse() {
  const root = $('w-sparse');
  let mask = preset('butterfly');
  let seed = 0;
  const Q = randn(N, d, 71, 1.3);
  const K = randn(N, d, 72, 1.3);
  const V = randn(N, d, 73);
  let frames: FwdState[] = [];
  let ref: ReturnType<typeof standardAttention>;

  const build = () => {
    const o = { blockMask: mask, Br: B, Bc: B };
    ref = standardAttention(Q, K, V, o);
    frames = record(flashForward(Q, K, V, B, B, { blockMask: mask }));
  };
  build();

  const grid = h('div', { class: 'mask-grid', style: `grid-template-columns: repeat(${T}, 22px)`, role: 'grid', 'aria-label': 'block mask' });
  let painting: boolean | null = null;
  const cellBtns: HTMLButtonElement[][] = [];
  for (let i = 0; i < T; i++) {
    cellBtns.push([]);
    for (let j = 0; j < T; j++) {
      const b = h('button', { type: 'button', title: `block (${i + 1}, ${j + 1})`, 'aria-label': `block ${i + 1},${j + 1}` });
      b.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        painting = !mask[i][j];
        mask[i][j] = painting;
        syncGrid();
      });
      b.addEventListener('pointerenter', () => {
        if (painting === null) return;
        mask[i][j] = painting;
        syncGrid();
      });
      b.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          mask[i][j] = !mask[i][j];
          syncGrid();
          rebuild();
        }
      });
      cellBtns[i].push(b);
      grid.append(b);
    }
  }
  window.addEventListener('pointerup', () => {
    if (painting !== null) {
      painting = null;
      rebuild();
    }
  });
  const syncGrid = () => {
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) cellBtns[i][j].classList.toggle('on', mask[i][j]);
  };
  syncGrid();

  const cS = matCard('S tiles visited', `${N}×${N}`);
  const cO = matCard('O', `${N}×${d}`);
  const stats = h('div', { class: 'stats' });
  const stepper = createStepper({
    onFrame: (k) => draw(k),
    caption: (k) => {
      const f = frames[k];
      if (f.phase === 'skip') return `Block (${f.i + 1}, ${f.j + 1}) is zero in the mask: <b>skipped</b>, no HBM traffic, no FLOPs.`;
      if (f.phase === 'done') return 'Done: exact attention under the block mask, computed in time proportional to the nonzero blocks.';
      if (f.phase === 'init') return 'Paint the mask on the left (click or drag), or pick a preset, then press play.';
      if (f.i < 0) return `Load K<sub>${f.j + 1}</sub>, V<sub>${f.j + 1}</sub>.`;
      return `Block (${f.i + 1}, ${f.j + 1}) is nonzero: compute it exactly as in the dense algorithm.`;
    },
    defaultSpeed: 80,
    jumps: [
      {
        label: 'next tile ⇥',
        title: 'Jump to next tile',
        target: (k) => {
          for (let n = k + 1; n < frames.length; n++) if (frames[n].phase === 'update' || frames[n].phase === 'skip') return n;
          return frames.length - 1;
        },
      },
    ],
  });
  const rebuild = () => {
    build();
    stepper.setCount(frames.length);
    stepper.go(frames.length - 1);
  };

  const presetRow = h(
    'div',
    { class: 'controls' },
    ...PRESETS.map(([k, label]) =>
      button(label, () => {
        if (k === 'random') seed++;
        mask = preset(k, seed);
        syncGrid();
        rebuild();
      }),
    ),
  );

  root.append(
    h('div', { class: 'widget-title' }, `Block mask (${T}×${T} blocks of ${B}×${B}) — click or drag to edit`),
    presetRow,
    h(
      'div',
      { class: 'mat-row', style: 'gap:2rem;align-items:flex-start' },
      h('div', {}, grid),
      cS.el,
      cO.el,
    ),
    stats,
    stepper.el,
  );

  const draw = (k: number) => {
    const f = frames[k];
    drawHeat(cS.canvas, ref.S, N, N, {
      cell: 7,
      name: 'S',
      range: 2.5,
      alpha: (r, c) => {
        const ti = Math.floor(r / B);
        const tj = Math.floor(c / B);
        const v = f.visited[ti * T + tj];
        return v === 1 ? 1 : v === 2 ? 0.15 : 0.08;
      },
      highlights: f.i >= 0 && f.j >= 0 ? [{ r0: f.i * B, r1: (f.i + 1) * B, c0: f.j * B, c1: (f.j + 1) * B, color: '--cur', dash: f.phase === 'skip' }] : [],
    });
    drawHeat(cO.canvas, f.O, N, d, { cell: 7, name: 'O', range: 1 });
    const nnz = mask.flat().filter(Boolean).length;
    const s = nnz / (T * T);
    const dense = flashIO(N, d, B, B);
    const sparse = flashIO(N, d, B, B, { blockMask: mask });
    stats.replaceChildren(
      stat('nonzero blocks s', `${(s * 100).toFixed(0)}%`, `${nnz} of ${T * T}`),
      stat('tiles computed / skipped', `${f.tilesDone} / ${f.tilesSkipped}`),
      stat('HBM accesses', fmtCount(sparse.total), `${((sparse.total / dense.total) * 100).toFixed(0)}% of dense FlashAttention`),
      stat('est. speedup vs dense', `${(1 / Math.max(s, 1e-9)).toFixed(1)}×`, 'compute ∝ s (IO ∝ s for large N)'),
      stat('max |O − O_ref|', fmtNum(maxAbsDiff(f.O, ref.O), 2), f.phase === 'done' ? 'vs. standard attention with the same mask' : '', f.phase === 'done' ? 'good' : ''),
    );
  };
  stepper.setCount(frames.length);
  stepper.go(frames.length - 1);
  onThemeChange(() => draw(stepper.index()));
}
