// 03: online softmax over a single row, chunk by chunk. FA1 renormalizes the output every chunk;
// FA2 (lazy softmax) keeps it unnormalized and divides by ℓ once at the end.
import { rng } from '../math/attention';
import { $, button, fmtNum, h, select, slider, stat } from '../viz/dom';
import { createStepper } from '../viz/stepper';

const L = 16;
type Prec = 'fp16' | 'fp32' | 'fp64';
const MAXEXP: Record<Prec, number> = { fp16: 65504, fp32: 3.4028235e38, fp64: Number.MAX_VALUE };

interface Frame {
  chunk: number; // chunk just processed (-1 = before start, C = normalized)
  m: number;
  l: number;
  o: number; // FA2: unnormalized running output Σ e^{x-m} v
  oN: number; // FA1: normalized running output, updated with the paper's Algorithm 1 rule
  divs: number; // FA1: divisions by ℓ performed so far
  localMax: number;
  rescale: number;
}

export function mountOnlineSoftmax() {
  const root = $('w-online');
  let seed = 3;
  let mag = 3;
  let B = 4;
  let prec: Prec = 'fp16';
  let x: number[] = [];
  let v: number[] = [];
  let frames: Frame[] = [];

  const gen = () => {
    const g = rng(seed);
    x = Array.from({ length: L }, () => g.normal() * mag);
    v = Array.from({ length: L }, () => Math.round((g.next() * 2 - 1) * 10) / 10);
  };
  const build = () => {
    frames = [{ chunk: -1, m: -Infinity, l: 0, o: 0, oN: 0, divs: 0, localMax: NaN, rescale: NaN }];
    let m = -Infinity;
    let l = 0;
    let o = 0;
    let oN = 0;
    const C = Math.ceil(L / B);
    for (let c = 0; c < C; c++) {
      const xs = x.slice(c * B, (c + 1) * B);
      const vs = v.slice(c * B, (c + 1) * B);
      const lm = Math.max(...xs);
      const mNew = Math.max(m, lm);
      const a = m === -Infinity ? 0 : Math.exp(m - mNew);
      let ls = 0;
      let os = 0;
      xs.forEach((xi, k) => {
        const p = Math.exp(xi - mNew);
        ls += p;
        os += p * vs[k];
      });
      const lNew = a * l + ls;
      // FA1: O <- diag(ℓ_new)^-1 (diag(ℓ) e^{m - m_new} O + e^{x - m_new} v)
      oN = (l * a * oN + os) / lNew;
      // FA2: o <- e^{m - m_new} o + e^{x - m_new} v   (no division)
      o = a * o + os;
      l = lNew;
      m = mNew;
      frames.push({ chunk: c, m, l, o, oN, divs: c + 1, localMax: lm, rescale: a });
    }
    frames.push({ chunk: C, m, l, o, oN, divs: C, localMax: NaN, rescale: NaN });
  };
  gen();
  build();

  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.classList.add('bars');
  const stats = h('div', { class: 'stats' });
  const fa1 = h('div', { class: 'stats' });
  const fa2 = h('div', { class: 'stats' });
  const compare = h('div', { class: 'stats' });

  const stepper = createStepper({
    onFrame: (k) => draw(k),
    caption: (k) => {
      const f = frames[k];
      const C = Math.ceil(L / B);
      if (f.chunk < 0) return 'Start with m = −∞, ℓ = 0, o = 0. Nothing has been seen yet.';
      if (f.chunk >= C)
        return `Done. <b>FA1</b> already holds the normalized output, after dividing by ℓ ${C} times. <b>FA2</b> divides once now: o / ℓ = <b>${fmtNum(f.o / f.l, 5)}</b>. Same answer, identical to the two-pass softmax.`;
      const prev = frames[k - 1];
      const changed = f.m !== prev.m;
      return `Chunk ${f.chunk + 1}: local max ${fmtNum(f.localMax, 3)}. ${
        changed
          ? `New running max ${fmtNum(prev.m, 3)} → <b>${fmtNum(f.m, 3)}</b>, so the old ℓ and output are multiplied by e<sup>m_old − m_new</sup> = <b>${fmtNum(f.rescale, 4)}</b>.`
          : 'Running max unchanged (rescale = 1).'
      } Add this chunk's terms. <b>FA1</b> then re-divides its output by the new ℓ; <b>FA2</b> skips that.`;
    },
  });

  const bSlider = slider({
    label: 'chunk size',
    min: 1,
    max: 8,
    value: B,
    onInput: (val) => {
      B = val;
      build();
      stepper.setCount(frames.length);
    },
  });

  root.append(
    h('div', { class: 'widget-title' }, 'Streaming softmax over one row of S (16 scores), with a value vᵢ per position'),
    h(
      'div',
      { class: 'controls' },
      bSlider.el,
      slider({
        label: 'score magnitude',
        min: 1,
        max: 40,
        value: mag,
        onInput: (val) => {
          mag = val;
          gen();
          build();
          stepper.setCount(frames.length, true);
        },
      }).el,
      select<Prec>(
        'naive exp in',
        [
          ['fp16', 'FP16'],
          ['fp32', 'FP32'],
          ['fp64', 'FP64'],
        ],
        prec,
        (p) => ((prec = p), draw(stepper.index())),
      ).el,
      button('🎲 new scores', () => {
        seed++;
        gen();
        build();
        stepper.setCount(frames.length, true);
      }),
    ),
    svg,
    stats,
    h(
      'div',
      { class: 'cols', style: 'margin-top:1rem' },
      h('div', {}, h('div', { class: 'widget-title' }, 'FA1: online softmax (normalize every chunk)'), fa1),
      h('div', {}, h('div', { class: 'widget-title' }, 'FA2: + lazy softmax (divide once at the end)'), fa2),
    ),
    h('div', { class: 'widget-title', style: 'margin-top:1rem' }, 'Why subtract the max? Compare with the naive formula'),
    compare,
    stepper.el,
  );

  const draw = (k: number) => {
    const f = frames[k];
    const C = Math.ceil(L / B);
    const W = Math.max(360, root.clientWidth - 40);
    const H = 230;
    const bw = W / L;
    const top = 110; // logit panel height
    const range = Math.max(1, ...x.map(Math.abs));
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('width', String(W));
    svg.setAttribute('height', String(H));
    svg.replaceChildren();
    const seenUpTo = f.chunk < 0 ? 0 : Math.min(L, (f.chunk + 1) * B);
    const cur0 = f.chunk >= 0 && f.chunk < C ? f.chunk * B : -1;
    const el = (tag: string, a: Record<string, string | number>, text?: string) => {
      const e = document.createElementNS(svgNS, tag);
      for (const [kk, vv] of Object.entries(a)) e.setAttribute(kk, String(vv));
      if (text !== undefined) e.textContent = text;
      svg.append(e);
      return e;
    };
    // chunk bands
    for (let c = 0; c < C; c++) {
      el('rect', {
        x: c * B * bw + 1,
        y: 0,
        width: Math.min(B, L - c * B) * bw - 2,
        height: H,
        rx: 4,
        fill: c * B === cur0 ? 'var(--cur)' : 'var(--surface-2)',
        'fill-opacity': c * B === cur0 ? 0.25 : c % 2 ? 0.0 : 0.6,
      });
    }
    const zero = top / 2 + 6;
    el('line', { x1: 0, x2: W, y1: zero, y2: zero, stroke: 'var(--axis)' });
    el('text', { x: 4, y: 12 }, 'scores xᵢ');
    if (Number.isFinite(f.m)) {
      const my = zero - (f.m / range) * (top / 2 - 10);
      el('line', { x1: 0, x2: seenUpTo * bw, y1: my, y2: my, stroke: 'var(--series-8)', 'stroke-dasharray': '4 3', 'stroke-width': 1.5 });
      el('text', { x: seenUpTo * bw + 4, y: my + 4 }, `m = ${fmtNum(f.m, 2)}`);
    }
    x.forEach((xi, i) => {
      const hgt = (Math.abs(xi) / range) * (top / 2 - 10);
      const seen = i < seenUpTo;
      el('rect', {
        x: i * bw + bw * 0.2,
        y: xi >= 0 ? zero - hgt : zero,
        width: bw * 0.6,
        height: Math.max(1, hgt),
        rx: 2,
        fill: seen ? 'var(--series-2)' : 'var(--axis)',
      });
    });
    // current probability estimates
    const base = H - 16;
    el('text', { x: 4, y: top + 22 }, 'current estimate pᵢ = e^(xᵢ−m)/ℓ  (final softmax as outline)');
    const pH = H - top - 46;
    const ref = softmax(x);
    x.forEach((xi, i) => {
      const pr = ref[i];
      el('rect', {
        x: i * bw + bw * 0.2,
        y: base - pr * pH,
        width: bw * 0.6,
        height: Math.max(0.5, pr * pH),
        fill: 'none',
        stroke: 'var(--text-secondary)',
        'stroke-dasharray': '2 2',
      });
      if (i < seenUpTo && f.l > 0) {
        const p = Math.exp(xi - f.m) / f.l;
        el('rect', { x: i * bw + bw * 0.2, y: base - p * pH, width: bw * 0.6, height: Math.max(0.5, p * pH), rx: 2, fill: 'var(--series-1)' });
      }
      el('text', { x: i * bw + bw / 2, y: H - 3, 'text-anchor': 'middle' }, `v=${v[i]}`);
    });

    const refOut = ref.reduce((s, p, i) => s + p * v[i], 0);
    const done = f.chunk >= C;
    stats.replaceChildren(
      stat('running max m', fmtNum(f.m, 4)),
      stat('running sum ℓ', fmtNum(f.l, 4), 'Σ e^(xᵢ − m) so far'),
      stat('reference output', fmtNum(refOut, 5), 'two-pass softmax · v'),
    );
    fa1.replaceChildren(
      stat('stored output O', f.l > 0 ? fmtNum(f.oN, 5) : '—', 'always normalized (÷ ℓ)'),
      stat('divisions by ℓ', String(f.divs), 'one per chunk', f.divs > 1 ? 'bad' : ''),
    );
    fa2.replaceChildren(
      stat('stored output o', fmtNum(f.o, 4), 'unnormalized Σ e^(xᵢ − m)·vᵢ'),
      stat('final o / ℓ', done ? fmtNum(f.o / f.l, 5) : '—', done ? 'divided once' : 'not divided yet'),
      stat('divisions by ℓ', done ? '1' : '0', 'once, at the end', 'good'),
    );

    // naive vs safe
    const cap = MAXEXP[prec];
    const ex = x.map((xi) => {
      const e = Math.exp(xi);
      return e > cap ? Infinity : e;
    });
    const sum = ex.reduce((a, b) => a + b, 0);
    const naive = ex.map((e) => e / sum);
    const naiveOut = naive.reduce((s, p, i) => s + p * v[i], 0);
    const bad = !Number.isFinite(naiveOut);
    const maxX = Math.max(...x);
    compare.replaceChildren(
      stat('largest score', fmtNum(maxX, 3), `e^x = ${fmtNum(Math.exp(maxX), 3)}`),
      stat(
        `naive Σ e^x / Σ (${prec.toUpperCase()})`,
        bad ? 'NaN / overflow' : fmtNum(naiveOut, 5),
        bad ? `e^x exceeds ${fmtNum(cap, 3)} for x > ${fmtNum(Math.log(cap), 3)}` : 'no overflow at this scale',
        bad ? 'bad' : '',
      ),
      stat('safe / online', fmtNum(refOut, 5), 'all exponents ≤ 0, never overflows', 'good'),
    );
  };

  stepper.setCount(frames.length);
  new ResizeObserver(() => draw(stepper.index())).observe(root);
}

function softmax(x: number[]) {
  const m = Math.max(...x);
  const e = x.map((xi) => Math.exp(xi - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((ei) => ei / s);
}
