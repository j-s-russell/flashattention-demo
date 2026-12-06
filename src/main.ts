import 'katex/dist/katex.min.css';
import './style.css';
import renderMathInElement from 'katex/contrib/auto-render';

import { mountProblem } from './sections/problem';
import { mountRoofline } from './sections/roofline';
import { mountStandard } from './sections/standard';
import { mountOnlineSoftmax } from './sections/onlineSoftmax';
import { mountForward } from './sections/forward';
import { mountBackward } from './sections/backward';
import { mountIO } from './sections/io';
import { mountSparse } from './sections/sparse';
import { mountBenchmarks } from './sections/benchmarks';
import { mountFA2 } from './sections/fa2';
import { mountFusion } from './sections/fusion';

const mounts: Array<[string, () => void]> = [
  ['problem', mountProblem],
  ['roofline', mountRoofline],
  ['standard', mountStandard],
  ['online softmax', mountOnlineSoftmax],
  ['forward', mountForward],
  ['backward', mountBackward],
  ['io', mountIO],
  ['sparse', mountSparse],
  ['benchmarks', mountBenchmarks],
  ['fa2', mountFA2],
  ['fusion', mountFusion],
];
for (const [name, mount] of mounts) {
  try {
    mount();
  } catch (e) {
    console.error(`failed to mount ${name}`, e);
  }
}

renderMathInElement(document.body, {
  delimiters: [
    { left: '$$', right: '$$', display: true },
    { left: '$', right: '$', display: false },
  ],
  ignoredClasses: ['code', 'step-caption'],
  throwOnError: false,
});

// theme toggle
document.getElementById('theme-toggle')?.addEventListener('click', () => {
  const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('theme', next);
  document.dispatchEvent(new Event('themechange'));
});

// highlight the nav link of the section in view
const links = new Map<string, HTMLAnchorElement>();
document.querySelectorAll<HTMLAnchorElement>('.topnav .links a').forEach((a) => links.set(a.hash.slice(1), a));
const io = new IntersectionObserver(
  (entries) => {
    for (const e of entries)
      if (e.isIntersecting) {
        links.forEach((a) => a.classList.remove('active'));
        const a = links.get(e.target.id);
        a?.classList.add('active');
        if (a?.parentElement) a.parentElement.scrollTo({ left: a.offsetLeft - 60, behavior: 'smooth' });
      }
  },
  { rootMargin: '-40% 0px -55% 0px' },
);
document.querySelectorAll('section.chapter').forEach((s) => io.observe(s));
