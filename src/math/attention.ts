// Core numerics for the demo. Everything the visualizations show is computed here:
// a reference (standard) attention, and FlashAttention forward/backward written as
// generators that yield one event per micro-step of Algorithms 1 and 2 of the paper
// (Dao et al., 2022). All counts are in *elements* moved between HBM and SRAM.

export interface Mat {
  r: number;
  c: number;
  data: Float64Array;
}

export const mat = (r: number, c: number, fill = 0): Mat => {
  const data = new Float64Array(r * c);
  if (fill !== 0) data.fill(fill);
  return { r, c, data };
};
export const get = (m: Mat, i: number, j: number) => m.data[i * m.c + j];
export const set = (m: Mat, i: number, j: number, v: number) => {
  m.data[i * m.c + j] = v;
};
export const cloneMat = (m: Mat): Mat => ({ r: m.r, c: m.c, data: m.data.slice() });

/** Copy rows [r0, r1) and cols [c0, c1) into a new matrix. */
export const slice = (m: Mat, r0: number, r1: number, c0 = 0, c1 = m.c): Mat => {
  const out = mat(r1 - r0, c1 - c0);
  for (let i = r0; i < r1; i++)
    for (let j = c0; j < c1; j++) out.data[(i - r0) * out.c + (j - c0)] = m.data[i * m.c + j];
  return out;
};

export const maxAbsDiff = (a: Mat, b: Mat): number => {
  let e = 0;
  for (let k = 0; k < a.data.length; k++) e = Math.max(e, Math.abs(a.data[k] - b.data[k]));
  return e;
};

// ---------- deterministic RNG ----------
export function rng(seed: number) {
  let s = seed >>> 0 || 1;
  const next = () => {
    // mulberry32
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () => {
    const u = Math.max(next(), 1e-12);
    const v = next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  return { next, normal };
}

export const randn = (r: number, c: number, seed: number, scale = 1): Mat => {
  const g = rng(seed);
  const m = mat(r, c);
  for (let k = 0; k < m.data.length; k++) m.data[k] = g.normal() * scale;
  return m;
};

// ---------- masks ----------
export interface MaskOpts {
  causal?: boolean;
  /** Block-level sparsity mask, blockMask[i][j] for Q-block i, K-block j. */
  blockMask?: boolean[][];
  Br?: number;
  Bc?: number;
}

export function allowed(row: number, col: number, o: MaskOpts): boolean {
  if (o.causal && col > row) return false;
  if (o.blockMask && o.Br && o.Bc) {
    const bi = Math.floor(row / o.Br);
    const bj = Math.floor(col / o.Bc);
    if (!o.blockMask[bi]?.[bj]) return false;
  }
  return true;
}

/** True when every entry of tile (i, j) is masked, so the tile can be skipped. */
export function blockSkippable(
  i: number,
  j: number,
  Br: number,
  Bc: number,
  N: number,
  o: MaskOpts,
): boolean {
  if (o.blockMask && !o.blockMask[i]?.[j]) return true;
  if (o.causal) {
    const rowMax = Math.min((i + 1) * Br, N) - 1;
    const colMin = j * Bc;
    if (colMin > rowMax) return true;
  }
  return false;
}

// ---------- standard attention ----------
export interface StdResult {
  S: Mat;
  P: Mat;
  O: Mat;
  /** row max and row sum of exp, i.e. the softmax statistics. */
  m: Float64Array;
  l: Float64Array;
}

export function standardAttention(Q: Mat, K: Mat, V: Mat, o: MaskOpts = {}): StdResult {
  const N = Q.r;
  const d = Q.c;
  const tau = 1 / Math.sqrt(d);
  const S = mat(N, N, -Infinity);
  const P = mat(N, N);
  const O = mat(N, d);
  const m = new Float64Array(N).fill(-Infinity);
  const l = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      if (!allowed(i, j, o)) continue;
      let s = 0;
      for (let k = 0; k < d; k++) s += get(Q, i, k) * get(K, j, k);
      s *= tau;
      set(S, i, j, s);
      if (s > m[i]) m[i] = s;
    }
    if (m[i] === -Infinity) continue; // fully masked row -> zero output
    for (let j = 0; j < N; j++) {
      const s = get(S, i, j);
      const p = s === -Infinity ? 0 : Math.exp(s - m[i]);
      set(P, i, j, p);
      l[i] += p;
    }
    for (let j = 0; j < N; j++) set(P, i, j, get(P, i, j) / l[i]);
    for (let j = 0; j < N; j++) {
      const p = get(P, i, j);
      if (p === 0) continue;
      for (let k = 0; k < d; k++) O.data[i * d + k] += p * get(V, j, k);
    }
  }
  return { S, P, O, m, l };
}

/** HBM traffic (elements) of the 3-kernel standard implementation (Algorithm 0). */
export function standardIO(N: number, d: number) {
  // kernel 1: read Q,K   write S
  // kernel 2: read S     write P
  // kernel 3: read P,V   write O
  const reads = 2 * N * d + N * N + N * N + N * d;
  const writes = N * N + N * N + N * d;
  return { reads, writes, total: reads + writes };
}

export function standardBackward(Q: Mat, K: Mat, V: Mat, dO: Mat, o: MaskOpts = {}) {
  const N = Q.r;
  const d = Q.c;
  const tau = 1 / Math.sqrt(d);
  const { P, O } = standardAttention(Q, K, V, o);
  const dV = mat(N, d);
  const dP = mat(N, N);
  const dS = mat(N, N);
  const dQ = mat(N, d);
  const dK = mat(N, d);
  // dV = P^T dO ; dP = dO V^T
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const p = get(P, i, j);
      let dp = 0;
      for (let k = 0; k < d; k++) {
        dV.data[j * d + k] += p * get(dO, i, k);
        dp += get(dO, i, k) * get(V, j, k);
      }
      set(dP, i, j, dp);
    }
  // D_i = rowsum(dO ∘ O) ; dS = P ∘ (dP - D)
  for (let i = 0; i < N; i++) {
    let D = 0;
    for (let k = 0; k < d; k++) D += get(dO, i, k) * get(O, i, k);
    for (let j = 0; j < N; j++) set(dS, i, j, get(P, i, j) * (get(dP, i, j) - D));
  }
  // dQ = tau dS K ; dK = tau dS^T Q
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const ds = get(dS, i, j) * tau;
      if (ds === 0) continue;
      for (let k = 0; k < d; k++) {
        dQ.data[i * d + k] += ds * get(K, j, k);
        dK.data[j * d + k] += ds * get(Q, i, k);
      }
    }
  return { dQ, dK, dV, P, dS };
}

// ---------- block sizes ----------
/** Paper's choice: Bc = ceil(M / 4d), Br = min(Bc, d). M is SRAM size in elements. */
export function blockSizes(M: number, d: number) {
  const Bc = Math.max(1, Math.ceil(M / (4 * d)));
  const Br = Math.max(1, Math.min(Bc, d));
  return { Br, Bc };
}

/** Closed-form HBM traffic of Algorithm 1 for given tiling (elements). */
export function flashIO(N: number, d: number, Br: number, Bc: number, o: MaskOpts = {}) {
  const Tr = Math.ceil(N / Br);
  const Tc = Math.ceil(N / Bc);
  if (!o.causal && !o.blockMask) {
    // dense closed form: K,V read once; Q,O,l,m read + O,l,m written once per K/V block
    const reads = 2 * N * d + Tc * (2 * N * d + 2 * N);
    const writes = Tc * (N * d + 2 * N);
    return { reads, writes, total: reads + writes };
  }
  let reads = 0;
  let writes = 0;
  for (let j = 0; j < Tc; j++) {
    const bc = Math.min(Bc, N - j * Bc);
    let anyLive = false;
    for (let i = 0; i < Tr; i++) {
      if ((o.causal || o.blockMask) && blockSkippable(i, j, Br, Bc, N, o)) continue;
      anyLive = true;
      const br = Math.min(Br, N - i * Br);
      reads += 2 * br * d + 2 * br; // Q_i, O_i, l_i, m_i
      writes += br * d + 2 * br; // O_i, l_i, m_i
    }
    if (anyLive) reads += 2 * bc * d; // K_j, V_j
  }
  return { reads, writes, total: reads + writes };
}

// ---------- FlashAttention forward (Algorithm 1) ----------
export type FwdPhase = 'init' | 'loadKV' | 'loadQ' | 'scores' | 'stats' | 'update' | 'skip' | 'done';

export interface FwdState {
  phase: FwdPhase;
  i: number; // current Q block (-1 if none)
  j: number; // current K/V block
  Br: number;
  Bc: number;
  Tr: number;
  Tc: number;
  /** HBM-resident outputs / statistics */
  O: Mat;
  l: Float64Array;
  m: Float64Array;
  /** SRAM-resident tiles for the current step (null when not loaded) */
  Sij: Mat | null;
  Pij: Mat | null; // P~_ij = exp(S_ij - m~_ij)
  mTilde: Float64Array | null;
  lTilde: Float64Array | null;
  mNew: Float64Array | null;
  lNew: Float64Array | null;
  /** per-row rescale factor e^{m_i - m_new} applied to old O_i */
  alpha: Float64Array | null;
  reads: number;
  writes: number;
  /** count of tile (i,j) pairs actually computed / skipped so far */
  tilesDone: number;
  tilesSkipped: number;
  /** which (i,j) tiles of S have been computed at any point (for the "ghost S") */
  visited: Uint8Array; // Tr*Tc; 0 = no, 1 = computed, 2 = skipped
  sramElems: number; // elements currently resident in SRAM
}

export function* flashForward(
  Q: Mat,
  K: Mat,
  V: Mat,
  Br: number,
  Bc: number,
  o: MaskOpts = {},
): Generator<FwdState> {
  const N = Q.r;
  const d = Q.c;
  const tau = 1 / Math.sqrt(d);
  const Tr = Math.ceil(N / Br);
  const Tc = Math.ceil(N / Bc);
  const mo: MaskOpts = { ...o, Br, Bc };
  const st: FwdState = {
    phase: 'init',
    i: -1,
    j: -1,
    Br,
    Bc,
    Tr,
    Tc,
    O: mat(N, d),
    l: new Float64Array(N),
    m: new Float64Array(N).fill(-Infinity),
    Sij: null,
    Pij: null,
    mTilde: null,
    lTilde: null,
    mNew: null,
    lNew: null,
    alpha: null,
    reads: 0,
    writes: 0,
    tilesDone: 0,
    tilesSkipped: 0,
    visited: new Uint8Array(Tr * Tc),
    sramElems: 0,
  };
  const clearTile = () => {
    st.Sij = st.Pij = null;
    st.mTilde = st.lTilde = st.mNew = st.lNew = st.alpha = null;
  };
  yield st;

  for (let j = 0; j < Tc; j++) {
    const c0 = j * Bc;
    const c1 = Math.min(N, c0 + Bc);
    const bc = c1 - c0;
    const live: number[] = [];
    for (let i = 0; i < Tr; i++) {
      if (blockSkippable(i, j, Br, Bc, N, mo)) continue;
      live.push(i);
    }
    st.j = j;
    st.i = -1;
    clearTile();
    if (live.length > 0) {
      st.phase = 'loadKV';
      st.reads += 2 * bc * d;
      st.sramElems = 2 * bc * d;
      yield st;
    }
    for (let i = 0; i < Tr; i++) {
      const r0 = i * Br;
      const r1 = Math.min(N, r0 + Br);
      const br = r1 - r0;
      st.i = i;
      clearTile();
      if (!live.includes(i)) {
        st.phase = 'skip';
        st.tilesSkipped++;
        st.visited[i * Tc + j] = 2;
        yield st;
        continue;
      }
      // load Q_i, O_i, l_i, m_i
      st.phase = 'loadQ';
      st.reads += 2 * br * d + 2 * br;
      st.sramElems = 2 * bc * d + 2 * br * d + 2 * br;
      yield st;

      // S_ij = tau Q_i K_j^T  (masked entries = -inf)
      const S = mat(br, bc, -Infinity);
      for (let a = 0; a < br; a++)
        for (let b = 0; b < bc; b++) {
          if (!allowed(r0 + a, c0 + b, mo)) continue;
          let s = 0;
          for (let k = 0; k < d; k++) s += get(Q, r0 + a, k) * get(K, c0 + b, k);
          set(S, a, b, s * tau);
        }
      st.Sij = S;
      st.phase = 'scores';
      st.visited[i * Tc + j] = 1;
      st.sramElems = 2 * bc * d + 2 * br * d + 2 * br + br * bc;
      yield st;

      // m~ = rowmax(S), P~ = exp(S - m~), l~ = rowsum(P~), m_new, l_new
      const mT = new Float64Array(br).fill(-Infinity);
      const lT = new Float64Array(br);
      const P = mat(br, bc);
      const mN = new Float64Array(br);
      const lN = new Float64Array(br);
      const alpha = new Float64Array(br);
      for (let a = 0; a < br; a++) {
        for (let b = 0; b < bc; b++) mT[a] = Math.max(mT[a], get(S, a, b));
        for (let b = 0; b < bc; b++) {
          const s = get(S, a, b);
          const p = s === -Infinity ? 0 : Math.exp(s - mT[a]);
          set(P, a, b, p);
          lT[a] += p;
        }
        const mi = st.m[r0 + a];
        const li = st.l[r0 + a];
        mN[a] = Math.max(mi, mT[a]);
        if (mN[a] === -Infinity) {
          alpha[a] = 1;
          lN[a] = 0;
          continue;
        }
        alpha[a] = mi === -Infinity ? 0 : Math.exp(mi - mN[a]);
        const beta = mT[a] === -Infinity ? 0 : Math.exp(mT[a] - mN[a]);
        lN[a] = alpha[a] * li + beta * lT[a];
      }
      st.Pij = P;
      st.mTilde = mT;
      st.lTilde = lT;
      st.mNew = mN;
      st.lNew = lN;
      st.alpha = alpha;
      st.phase = 'stats';
      yield st;

      // O_i <- diag(l_new)^-1 (diag(l_i) e^{m_i - m_new} O_i + e^{m~ - m_new} P~ V_j)
      for (let a = 0; a < br; a++) {
        const row = r0 + a;
        if (lN[a] === 0) continue;
        const li = st.l[row];
        const beta = mT[a] === -Infinity ? 0 : Math.exp(mT[a] - mN[a]);
        for (let k = 0; k < d; k++) {
          let pv = 0;
          for (let b = 0; b < bc; b++) pv += get(P, a, b) * get(V, c0 + b, k);
          const old = get(st.O, row, k);
          set(st.O, row, k, (li * alpha[a] * old + beta * pv) / lN[a]);
        }
        st.l[row] = lN[a];
        st.m[row] = mN[a];
      }
      st.writes += br * d + 2 * br;
      st.tilesDone++;
      st.phase = 'update';
      yield st;
    }
  }
  st.i = -1;
  st.j = -1;
  clearTile();
  st.sramElems = 0;
  st.phase = 'done';
  yield st;
}

// ---------- FlashAttention backward (Algorithm 2, no dropout) ----------
export type BwdPhase = 'init' | 'loadKV' | 'loadQ' | 'recompute' | 'grads' | 'accum' | 'writeKV' | 'skip' | 'done';

export interface BwdState {
  phase: BwdPhase;
  i: number;
  j: number;
  Br: number;
  Bc: number;
  Tr: number;
  Tc: number;
  dQ: Mat;
  dK: Mat;
  dV: Mat;
  /** SRAM accumulators for the current K/V block */
  dKj: Mat | null;
  dVj: Mat | null;
  Sij: Mat | null;
  Pij: Mat | null;
  dPij: Mat | null;
  dSij: Mat | null;
  reads: number;
  writes: number;
  flops: number; // matmul FLOPs, counting the recompute
  recomputeFlops: number;
  visited: Uint8Array;
}

/**
 * Backward pass using only O, the softmax statistics (l, m) and the inputs.
 * P is never read from HBM: it is recomputed tile by tile.
 */
export function* flashBackward(
  Q: Mat,
  K: Mat,
  V: Mat,
  O: Mat,
  dO: Mat,
  l: Float64Array,
  m: Float64Array,
  Br: number,
  Bc: number,
  o: MaskOpts = {},
): Generator<BwdState> {
  const N = Q.r;
  const d = Q.c;
  const tau = 1 / Math.sqrt(d);
  const Tr = Math.ceil(N / Br);
  const Tc = Math.ceil(N / Bc);
  const mo: MaskOpts = { ...o, Br, Bc };
  // D_i = rowsum(dO_i ∘ O_i)  (FA2 precomputes this; FA1 computes it per tile — same value)
  const D = new Float64Array(N);
  for (let i = 0; i < N; i++) for (let k = 0; k < d; k++) D[i] += get(dO, i, k) * get(O, i, k);

  const st: BwdState = {
    phase: 'init',
    i: -1,
    j: -1,
    Br,
    Bc,
    Tr,
    Tc,
    dQ: mat(N, d),
    dK: mat(N, d),
    dV: mat(N, d),
    dKj: null,
    dVj: null,
    Sij: null,
    Pij: null,
    dPij: null,
    dSij: null,
    reads: 0,
    writes: 0,
    flops: 0,
    recomputeFlops: 0,
    visited: new Uint8Array(Tr * Tc),
  };
  const clearTile = () => {
    st.Sij = st.Pij = st.dPij = st.dSij = null;
  };
  yield st;

  for (let j = 0; j < Tc; j++) {
    const c0 = j * Bc;
    const c1 = Math.min(N, c0 + Bc);
    const bc = c1 - c0;
    st.j = j;
    st.i = -1;
    clearTile();
    st.dKj = mat(bc, d);
    st.dVj = mat(bc, d);
    st.phase = 'loadKV';
    st.reads += 2 * bc * d;
    yield st;

    for (let i = 0; i < Tr; i++) {
      const r0 = i * Br;
      const r1 = Math.min(N, r0 + Br);
      const br = r1 - r0;
      st.i = i;
      clearTile();
      if (blockSkippable(i, j, Br, Bc, N, mo)) {
        st.phase = 'skip';
        st.visited[i * Tc + j] = 2;
        yield st;
        continue;
      }
      // load Q_i, O_i, dO_i, dQ_i, l_i, m_i
      st.phase = 'loadQ';
      st.reads += 4 * br * d + 2 * br;
      yield st;

      // recompute S_ij and P_ij = diag(l)^-1 exp(S - m)
      const S = mat(br, bc, -Infinity);
      const P = mat(br, bc);
      for (let a = 0; a < br; a++)
        for (let b = 0; b < bc; b++) {
          if (!allowed(r0 + a, c0 + b, mo)) continue;
          let s = 0;
          for (let k = 0; k < d; k++) s += get(Q, r0 + a, k) * get(K, c0 + b, k);
          s *= tau;
          set(S, a, b, s);
          if (l[r0 + a] > 0) set(P, a, b, Math.exp(s - m[r0 + a]) / l[r0 + a]);
        }
      st.Sij = S;
      st.Pij = P;
      st.recomputeFlops += 2 * br * bc * d;
      st.flops += 2 * br * bc * d;
      st.visited[i * Tc + j] = 1;
      st.phase = 'recompute';
      yield st;

      // dV_j += P^T dO_i ; dP = dO_i V_j^T ; dS = P ∘ (dP - D_i)
      const dP = mat(br, bc);
      const dS = mat(br, bc);
      for (let a = 0; a < br; a++)
        for (let b = 0; b < bc; b++) {
          const p = get(P, a, b);
          let dp = 0;
          for (let k = 0; k < d; k++) {
            st.dVj.data[b * d + k] += p * get(dO, r0 + a, k);
            dp += get(dO, r0 + a, k) * get(V, c0 + b, k);
          }
          set(dP, a, b, dp);
          set(dS, a, b, p * (dp - D[r0 + a]));
        }
      st.dPij = dP;
      st.dSij = dS;
      st.flops += 4 * br * bc * d;
      st.phase = 'grads';
      yield st;

      // dQ_i += tau dS K_j  (written to HBM) ; dK_j += tau dS^T Q_i  (SRAM)
      for (let a = 0; a < br; a++)
        for (let b = 0; b < bc; b++) {
          const ds = get(dS, a, b) * tau;
          if (ds === 0) continue;
          for (let k = 0; k < d; k++) {
            st.dQ.data[(r0 + a) * d + k] += ds * get(K, c0 + b, k);
            st.dKj.data[b * d + k] += ds * get(Q, r0 + a, k);
          }
        }
      st.flops += 4 * br * bc * d;
      st.writes += br * d;
      st.phase = 'accum';
      yield st;
    }
    // write dK_j, dV_j
    for (let b = 0; b < bc; b++)
      for (let k = 0; k < d; k++) {
        st.dK.data[(c0 + b) * d + k] = st.dKj.data[b * d + k];
        st.dV.data[(c0 + b) * d + k] = st.dVj.data[b * d + k];
      }
    st.i = -1;
    clearTile();
    st.writes += 2 * bc * d;
    st.phase = 'writeKV';
    yield st;
  }
  st.i = -1;
  st.j = -1;
  st.dKj = st.dVj = null;
  clearTile();
  st.phase = 'done';
  yield st;
}

/** Run a generator to completion, deep-copying every yielded state into a frame list. */
export function record<T>(gen: Generator<T>): T[] {
  const frames: T[] = [];
  for (const s of gen) frames.push(structuredClone(s));
  return frames;
}

/** Run a generator and return just its final state. */
export function finalState<T>(gen: Generator<T>): T {
  let last!: T;
  for (const s of gen) last = s;
  return last;
}
