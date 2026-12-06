// Tiny DOM helpers so section code stays readable without a framework.

type Child = Node | string | null | undefined | false;

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number | boolean | ((e: Event) => void)> = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (typeof v === 'function') e.addEventListener(k.replace(/^on/, ''), v as EventListener);
    else if (k === 'class') e.className = String(v);
    else if (k === 'html') e.innerHTML = String(v);
    else if (typeof v === 'boolean') {
      if (v) e.setAttribute(k, '');
    } else e.setAttribute(k, String(v));
  }
  for (const c of children) if (c !== null && c !== undefined && c !== false) e.append(c);
  return e;
}

export const $ = (id: string) => {
  const e = document.getElementById(id);
  if (!e) throw new Error(`missing #${id}`);
  return e;
};

export interface SliderOpts {
  label: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  format?: (v: number) => string;
  /** map slider position -> value (e.g. powers of two) */
  map?: (v: number) => number;
  onInput: (v: number) => void;
}

/** Labeled range input. Returns the wrapper and a setter. */
export function slider(o: SliderOpts) {
  const map = o.map ?? ((v: number) => v);
  const fmt = o.format ?? ((v: number) => String(v));
  const out = h('output', {}, fmt(map(o.value)));
  const input = h('input', {
    type: 'range',
    min: o.min,
    max: o.max,
    step: o.step ?? 1,
    value: o.value,
    'aria-label': o.label,
  });
  input.addEventListener('input', () => {
    const v = map(Number(input.value));
    out.textContent = fmt(v);
    o.onInput(v);
  });
  const wrap = h('label', { class: 'ctl' }, h('span', { class: 'ctl-label' }, o.label), input, out);
  return {
    el: wrap,
    input,
    value: () => map(Number(input.value)),
    set(raw: number) {
      input.value = String(raw);
      out.textContent = fmt(map(raw));
    },
  };
}

export function toggle(label: string, value: boolean, onChange: (v: boolean) => void) {
  const input = h('input', { type: 'checkbox' });
  input.checked = value;
  input.addEventListener('change', () => onChange(input.checked));
  return { el: h('label', { class: 'ctl ctl-toggle' }, input, h('span', {}, label)), input };
}

export function select<T extends string>(
  label: string,
  options: Array<[T, string]>,
  value: T,
  onChange: (v: T) => void,
) {
  const s = h('select', { 'aria-label': label });
  for (const [v, text] of options) {
    const opt = h('option', { value: v }, text);
    if (v === value) opt.selected = true;
    s.append(opt);
  }
  s.addEventListener('change', () => onChange(s.value as T));
  return { el: h('label', { class: 'ctl' }, h('span', { class: 'ctl-label' }, label), s), input: s };
}

export function button(text: string, onClick: () => void, cls = '') {
  return h('button', { class: `btn ${cls}`, type: 'button', onclick: onClick }, text);
}

export const fmtNum = (v: number, digits = 3) => {
  if (!Number.isFinite(v)) return v > 0 ? '∞' : v < 0 ? '−∞' : 'NaN';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) return v.toExponential(Math.max(0, digits - 1)).replace('-', '−');
  return v.toFixed(digits).replace('-', '−');
};

/** Format an element count as a human readable size (fp16 = 2 bytes by default). */
export const fmtBytes = (bytes: number) => {
  const u = ['B', 'KB', 'MB', 'GB', 'TB', 'PB'];
  let i = 0;
  let v = bytes;
  while (v >= 1024 && i < u.length - 1) {
    v /= 1024;
    i++;
  }
  const s = v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2);
  return `${s.replace(/\.0+$/, '')} ${u[i]}`;
};

export const fmtCount = (n: number) => {
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}G`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e4) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
};

export const cssVar = (name: string) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Re-run a callback when the color theme changes (so canvases can redraw). */
export function onThemeChange(cb: () => void) {
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', cb);
  document.addEventListener('themechange', cb);
}

/** Small "stat tile": label, value, optional sub-line. */
export function stat(label: string, value: string, sub = '', cls = '') {
  return h(
    'div',
    { class: 'stat' },
    h('div', { class: 'label' }, label),
    h('div', { class: `value ${cls}` }, value),
    sub ? h('div', { class: 'sub' }, sub) : null,
  );
}

/** Powers of 1024 (1 KB, 1 MB, ...) for byte axes; with in-between 32× steps when sparse. */
export const byteTicks = (bytes = 1) => {
  const out: number[] = [];
  for (let e = 0; e <= 50; e += 5) out.push(2 ** e / bytes);
  return out;
};
