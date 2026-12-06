// Run with `npm test`. Checks that the tiled algorithms are *exact* (up to float error)
// against the reference implementation, across shapes, tilings, and masks.
import {
  blockSizes,
  finalState,
  flashBackward,
  flashForward,
  flashIO,
  maxAbsDiff,
  randn,
  rng,
  standardAttention,
  standardBackward,
  type Mat,
  type MaskOpts,
} from './attention';

let failures = 0;
const check = (name: string, err: number, tol = 1e-9) => {
  const ok = Number.isFinite(err) && err < tol;
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  (max err ${err.toExponential(2)})`);
};

const loss = (O: Mat, dO: Mat) => O.data.reduce((s, v, k) => s + v * dO.data[k], 0);

const cases: Array<{ N: number; d: number; Br: number; Bc: number; o: MaskOpts; label: string }> = [];
for (const [N, d, Br, Bc] of [
  [8, 4, 2, 2],
  [16, 4, 4, 8],
  [13, 3, 4, 5], // ragged edges
  [32, 8, 8, 4],
  [24, 6, 6, 6],
] as const) {
  cases.push({ N, d, Br, Bc, o: {}, label: 'dense' });
  cases.push({ N, d, Br, Bc, o: { causal: true }, label: 'causal' });
  const g = rng(N * 31 + d);
  const Tr = Math.ceil(N / Br);
  const Tc = Math.ceil(N / Bc);
  const blockMask = Array.from({ length: Tr }, (_, i) =>
    Array.from({ length: Tc }, (_, j) => i === j || g.next() < 0.5),
  );
  cases.push({ N, d, Br, Bc, o: { blockMask }, label: 'block-sparse' });
}

for (const { N, d, Br, Bc, o, label } of cases) {
  const tag = `N=${N} d=${d} Br=${Br} Bc=${Bc} ${label}`;
  const Q = randn(N, d, 1 + N, 1.5);
  const K = randn(N, d, 2 + N, 1.5);
  const V = randn(N, d, 3 + N);
  const dO = randn(N, d, 4 + N);
  const ref = standardAttention(Q, K, V, { ...o, Br, Bc });
  const fwd = finalState(flashForward(Q, K, V, Br, Bc, o));
  check(`fwd O      ${tag}`, maxAbsDiff(fwd.O, ref.O));

  const bwdRef = standardBackward(Q, K, V, dO, { ...o, Br, Bc });
  const bwd = finalState(flashBackward(Q, K, V, fwd.O, dO, fwd.l, fwd.m, Br, Bc, o));
  check(`bwd dQ     ${tag}`, maxAbsDiff(bwd.dQ, bwdRef.dQ));
  check(`bwd dK     ${tag}`, maxAbsDiff(bwd.dK, bwdRef.dK));
  check(`bwd dV     ${tag}`, maxAbsDiff(bwd.dV, bwdRef.dV));

  // IO counting: generator vs closed form
  const io = flashIO(N, d, Br, Bc, o);
  check(`io count   ${tag}`, Math.abs(io.reads - fwd.reads) + Math.abs(io.writes - fwd.writes), 0.5);
}

// Finite-difference check of the reference backward (so we know the reference is right).
{
  const N = 6;
  const d = 3;
  const Q = randn(N, d, 11);
  const K = randn(N, d, 12);
  const V = randn(N, d, 13);
  const dO = randn(N, d, 14);
  const g = standardBackward(Q, K, V, dO, { causal: true });
  const eps = 1e-6;
  let err = 0;
  for (const [X, G] of [
    [Q, g.dQ],
    [K, g.dK],
    [V, g.dV],
  ] as const) {
    for (let k = 0; k < X.data.length; k++) {
      const x0 = X.data[k];
      X.data[k] = x0 + eps;
      const lp = loss(standardAttention(Q, K, V, { causal: true }).O, dO);
      X.data[k] = x0 - eps;
      const lm = loss(standardAttention(Q, K, V, { causal: true }).O, dO);
      X.data[k] = x0;
      err = Math.max(err, Math.abs((lp - lm) / (2 * eps) - G.data[k]));
    }
  }
  check('reference backward vs finite differences', err, 1e-6);
}

// Block sizes from SRAM size follow the paper.
{
  const { Br, Bc } = blockSizes(4096, 64);
  check('blockSizes(M=4096,d=64) = (16,16)', Math.abs(Br - 16) + Math.abs(Bc - 16), 0.5);
}

if (failures) {
  console.error(`\n${failures} check(s) failed`);
  process.exit(1);
}
console.log('\nall checks passed');
