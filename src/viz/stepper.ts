// Shared playback controller: first / back / play / step / last, a scrubber, and speed.
// Keyboard (when the widget has focus): ←/→ step, space play/pause, Home/End.
import { h } from './dom';

export interface Stepper {
  el: HTMLElement;
  setCount(n: number, keep?: boolean): void;
  go(k: number): void;
  index(): number;
  pause(): void;
}

export interface StepperOpts {
  onFrame: (k: number) => void;
  /** optional short caption for frame k */
  caption?: (k: number) => string;
  /** extra "jump" buttons, e.g. next tile */
  jumps?: Array<{ label: string; title: string; target: (k: number) => number }>;
  speeds?: Array<[number, string]>;
  defaultSpeed?: number;
}

export function createStepper(opts: StepperOpts): Stepper {
  let count = 1;
  let k = 0;
  let timer: number | null = null;
  const speeds = opts.speeds ?? [
    [1200, '0.5×'],
    [600, '1×'],
    [250, '2×'],
    [80, '5×'],
    [16, 'max'],
  ];
  let delay = opts.defaultSpeed ?? 600;

  const scrub = h('input', { type: 'range', min: 0, max: 0, value: 0, class: 'scrub', 'aria-label': 'step' });
  const counter = h('span', { class: 'step-count' });
  const caption = h('div', { class: 'step-caption', 'aria-live': 'polite' });
  const playBtn = h('button', { class: 'btn btn-play', type: 'button', title: 'Play / pause (space)' }, '▶ Play');

  const render = () => {
    scrub.value = String(k);
    counter.textContent = `${k + 1} / ${count}`;
    if (opts.caption) caption.innerHTML = opts.caption(k);
    opts.onFrame(k);
  };
  const go = (n: number) => {
    k = Math.max(0, Math.min(count - 1, n));
    render();
  };
  const pause = () => {
    if (timer !== null) window.clearTimeout(timer);
    timer = null;
    playBtn.textContent = '▶ Play';
  };
  const tick = () => {
    if (k >= count - 1) return pause();
    go(k + 1);
    timer = window.setTimeout(tick, delay);
  };
  const play = () => {
    if (k >= count - 1) go(0);
    playBtn.textContent = '❚❚ Pause';
    timer = window.setTimeout(tick, delay);
  };
  playBtn.addEventListener('click', () => (timer === null ? play() : pause()));
  scrub.addEventListener('input', () => {
    pause();
    go(Number(scrub.value));
  });

  const btn = (label: string, title: string, f: () => void) =>
    h('button', { class: 'btn', type: 'button', title, onclick: () => (pause(), f()) }, label);

  const speedSel = h('select', { 'aria-label': 'speed', title: 'Playback speed' });
  for (const [ms, label] of speeds) {
    const o = h('option', { value: ms }, label);
    if (ms === delay) o.selected = true;
    speedSel.append(o);
  }
  speedSel.addEventListener('change', () => (delay = Number(speedSel.value)));

  const jumpBtns = (opts.jumps ?? []).map((j) => btn(j.label, j.title, () => go(j.target(k))));

  const el = h(
    'div',
    { class: 'stepper', tabindex: 0 },
    h(
      'div',
      { class: 'stepper-row' },
      btn('⏮', 'Reset (Home)', () => go(0)),
      btn('◀', 'Step back (←)', () => go(k - 1)),
      playBtn,
      btn('▶|', 'Step forward (→)', () => go(k + 1)),
      ...jumpBtns,
      btn('⏭', 'Jump to end (End)', () => go(count - 1)),
      scrub,
      counter,
      speedSel,
    ),
    caption,
  );
  el.addEventListener('keydown', (e) => {
    if ((e.target as HTMLElement).tagName === 'SELECT') return;
    if (e.key === 'ArrowRight') (pause(), go(k + 1));
    else if (e.key === 'ArrowLeft') (pause(), go(k - 1));
    else if (e.key === 'Home') (pause(), go(0));
    else if (e.key === 'End') (pause(), go(count - 1));
    else if (e.key === ' ') timer === null ? play() : pause();
    else return;
    e.preventDefault();
  });

  return {
    el,
    setCount(n, keep = false) {
      pause();
      count = Math.max(1, n);
      scrub.max = String(count - 1);
      go(keep ? Math.min(k, count - 1) : 0);
    },
    go,
    index: () => k,
    pause,
  };
}
