// 03: step through the 3-kernel standard attention, counting HBM traffic.
import { randn, standardAttention, type Mat } from '../math/attention';
import { $, fmtCount, h, onThemeChange, slider, stat } from '../viz/dom';
import { drawHeat, matCard, type Highlight } from '../viz/heatmap';
import { createStepper } from '../viz/stepper';

interface Frame {
  kernel: string;
  caption: string;
  /** which HBM matrices exist so far */
  have: Array<'S' | 'P' | 'O'>;
  /** matrices being read (r) or written (w) this step */
  io: Partial<Record<'Q' | 'K' | 'V' | 'S' | 'P' | 'O', 'r' | 'w'>>;
  reads: number;
  writes: number;
  line: number;
}

export function mountStandard() {
  const root = $('w-standard');
  let N = 16;
  const d = 4;
  let Q: Mat, K: Mat, V: Mat, ref: ReturnType<typeof standardAttention>;
  const gen = () => {
    Q = randn(N, d, 7, 1.2);
    K = randn(N, d, 8, 1.2);
    V = randn(N, d, 9);
    ref = standardAttention(Q, K, V);
  };
  gen();

  const frames = (): Frame[] => {
    const Nd = N * d;
    const NN = N * N;
    let r = 0;
    let w = 0;
    const f: Frame[] = [];
    const push = (fr: Omit<Frame, 'reads' | 'writes'>, dr = 0, dw = 0) => {
      r += dr;
      w += dw;
      f.push({ ...fr, reads: r, writes: w });
    };
    push({ kernel: '—', caption: 'Q, K, V start in HBM.', have: [], io: {}, line: -1 });
    push(
      { kernel: 'kernel 1 · matmul', caption: `Load Q and K from HBM (<b>${2 * Nd}</b> elements read).`, have: [], io: { Q: 'r', K: 'r' }, line: 0 },
      2 * Nd,
    );
    push(
      { kernel: 'kernel 1 · matmul', caption: `Compute S = τQKᵀ and <b>write all N² = ${NN}</b> scores to HBM.`, have: ['S'], io: { S: 'w' }, line: 0 },
      0,
      NN,
    );
    push(
      { kernel: 'kernel 2 · softmax', caption: `Read S back from HBM (<b>${NN}</b> elements).`, have: ['S'], io: { S: 'r' }, line: 1 },
      NN,
    );
    push(
      { kernel: 'kernel 2 · softmax', caption: `Compute P = softmax(S) row-wise and <b>write ${NN}</b> probabilities to HBM.`, have: ['S', 'P'], io: { P: 'w' }, line: 1 },
      0,
      NN,
    );
    push(
      { kernel: 'kernel 3 · matmul', caption: `Read P and V from HBM (<b>${NN + Nd}</b> elements).`, have: ['S', 'P'], io: { P: 'r', V: 'r' }, line: 2 },
      NN + Nd,
    );
    push(
      { kernel: 'kernel 3 · matmul', caption: `Compute O = PV and write O (<b>${Nd}</b> elements).`, have: ['S', 'P', 'O'], io: { O: 'w' }, line: 2 },
      0,
      Nd,
    );
    push({
      kernel: 'done',
      caption: `Done. <b>${fmtCount(r + w)}</b> elements moved, ${((4 * NN) / (r + w) * 100).toFixed(0)}% of it the N×N matrices. P stays in HBM for the backward pass. (Masking and dropout would add two more N² round-trips each.)`,
      have: ['S', 'P', 'O'],
      io: {},
      line: 3,
    });
    return f;
  };
  let fr = frames();

  const cards = {
    Q: matCard('Q', `${N}×${d}`),
    K: matCard('K', `${N}×${d}`),
    V: matCard('V', `${N}×${d}`),
    S: matCard('S = τQKᵀ', `${N}×${N}`),
    P: matCard('P = softmax(S)', `${N}×${N}`),
    O: matCard('O = PV', `${N}×${d}`),
  };
  const code = h('div', { class: 'code' });
  const lines = [
    'S = τ·Q Kᵀ        # read Q,K   write S  (N²)',
    'P = softmax(S)   # read S     write P  (N²)',
    'O = P V          # read P,V   write O',
    'return O         # keep P for backward',
  ];
  const kernelLabel = h('span');
  const stats = h('div', { class: 'stats' });
  const hbm = h(
    'div',
    { class: 'mem-panel hbm' },
    h('div', { class: 'mem-title' }, h('span', {}, 'HBM'), kernelLabel),
    h('div', { class: 'mat-row' }, cards.Q.el, cards.K.el, cards.V.el, cards.S.el, cards.P.el, cards.O.el),
  );

  const stepper = createStepper({
    onFrame: (k) => draw(k),
    caption: (k) => fr[k].caption,
  });

  root.append(
    h('div', { class: 'widget-title' }, 'Standard attention (Algorithm 0)'),
    h(
      'div',
      { class: 'controls' },
      slider({
        label: 'N',
        min: 8,
        max: 32,
        step: 4,
        value: N,
        onInput: (v) => {
          N = v;
          gen();
          fr = frames();
          for (const [k, c] of Object.entries(cards)) c.setSub(k === 'S' || k === 'P' ? `${N}×${N}` : `${N}×${d}`);
          stepper.setCount(fr.length, true);
        },
      }).el,
    ),
    h('div', { class: 'flash-grid' }, hbm, h('div', {}, code, stats)),
    stepper.el,
  );

  const draw = (k: number) => {
    const f = fr[k];
    const cell = Math.max(5, Math.min(12, Math.floor(200 / N)));
    const hl = (name: keyof Frame['io'], rows: number, cols: number): Highlight[] =>
      f.io[name] ? [{ r0: 0, c0: 0, r1: rows, c1: cols, color: f.io[name] === 'r' ? '--sram' : '--cur' }] : [];
    drawHeat(cards.Q.canvas, Q, N, d, { cell, name: 'Q', highlights: hl('Q', N, d) });
    drawHeat(cards.K.canvas, K, N, d, { cell, name: 'K', highlights: hl('K', N, d) });
    drawHeat(cards.V.canvas, V, N, d, { cell, name: 'V', highlights: hl('V', N, d) });
    drawHeat(cards.S.canvas, f.have.includes('S') ? ref.S : null, N, N, { cell, name: 'S', range: 2, highlights: hl('S', N, N) });
    drawHeat(cards.P.canvas, f.have.includes('P') ? ref.P : null, N, N, {
      cell,
      name: 'P',
      scale: 'seq',
      range: 0.4,
      highlights: hl('P', N, N),
    });
    drawHeat(cards.O.canvas, f.have.includes('O') ? ref.O : null, N, d, { cell, name: 'O', range: 1, highlights: hl('O', N, d) });
    kernelLabel.textContent = f.kernel;
    code.replaceChildren(
      ...lines.map((l, i) => h('div', { class: i === f.line ? 'on' : '' }, h('span', { class: 'ln' }, String(i + 1)), l)),
    );
    const stored = (f.have.includes('S') ? N * N : 0) + (f.have.includes('P') ? N * N : 0);
    stats.replaceChildren(
      stat('HBM reads', fmtCount(f.reads), 'elements'),
      stat('HBM writes', fmtCount(f.writes), 'elements'),
      stat('N×N stored in HBM', fmtCount(stored), `= ${f.have.filter((x) => x !== 'O').length} × N²`),
      h(
        'div',
        { class: 'stat' },
        h('div', { class: 'label' }, 'Legend'),
        h('div', { class: 'sub', html: '<span style="color:var(--sram)">■</span> read into chip &nbsp; <span style="color:var(--cur)">■</span> written to HBM' }),
      ),
    );
  };
  stepper.setCount(fr.length);
  onThemeChange(() => draw(stepper.index()));
}
