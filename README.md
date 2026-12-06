# FlashAttention, interactively

An interactive explainer of [FlashAttention](https://arxiv.org/abs/2205.14135) (Dao et al., NeurIPS 2022), built for the CS7150 paper presentation.

**Live site:** https://j-s-russell.github.io/flashattention-demo/

Every visualization runs the real algorithm in the browser on small matrices (`src/math/attention.ts`): the tiled forward pass (Algorithm 1) and backward pass (Algorithm 2) are generators that yield one state per micro-step, and the widgets just render those states. Outputs and gradients are checked against standard attention.

## Sections

1. **The problem**: memory of the N×N intermediates vs. GPU capacity
2. **Hardware**: SRAM/HBM hierarchy and a roofline of each attention kernel
3. **Standard attention**: the 3-kernel baseline and its HBM traffic
4. **Online softmax**: running max/sum rescaling, and why the max is subtracted
5. **Tiled forward pass**: Algorithm 1 step by step (HBM vs. SRAM, pseudocode, IO counter, exactness)
6. **Backward + recomputation**: Algorithm 2 step by step, plus a store-vs-recompute calculator
7. **IO complexity**: Θ(Nd + N²) vs. Θ(N²d²/M), interactive in N, d, M
8. **Block-sparse FlashAttention**: paint a block mask and watch tiles get skipped
9. **Benchmarks**: paper results plus a chart of `bench/bench_sdpa.py` output
10. **FA2 / FA3**: loop reordering, sequence parallelism, SM occupancy
11. **Beyond attention**: kernel fusion for ordinary layers
12. **Limitations & discussion**

## Develop

```bash
npm install
npm run dev       # http://localhost:5173/flashattention-demo/
npm test          # exactness tests: tiled fwd/bwd vs. reference, IO counts
npm run build     # typecheck + production build into dist/
```

## Benchmarks

`bench/bench_sdpa.py` compares PyTorch's `scaled_dot_product_attention` math backend (standard attention) against an IO-aware tiled backend in FP16 for N = 512–16K. It records forward and forward+backward time and peak memory, catches out-of-memory errors, and stores max |O_tiled − O_math|.

The tiled backend is picked from the GPU:

| GPU | compute capability | tiled backend |
|---|---|---|
| A100, L4, H100 | sm80+ | FlashAttention |
| T4 (free Colab), V100 | sm75 / sm70 | memory-efficient (xFormers/CUTLASS kernel; same tiling + online-softmax ideas) |

Override with `--tiled flash|efficient`. The site labels whichever backend was measured.

### On free Colab (T4)

1. Runtime → Change runtime type → **T4 GPU**.
2. In a cell:
   ```python
   !git clone https://github.com/j-s-russell/flashattention-demo.git
   %cd flashattention-demo
   !python bench/bench_sdpa.py
   ```
   (Or upload `bench/bench_sdpa.py` by itself and run `!python bench_sdpa.py --out benchmarks.json`.)
3. Download `src/data/benchmarks.json` (or `benchmarks.json`), put it at `src/data/benchmarks.json` in this repo, and commit. The site switches from the labeled roofline estimate to the measured data.

Smoke test without a GPU: `python bench/bench_sdpa.py --dry-run` (CPU, prints JSON only).

## Deploy

Pushing to `main` runs `.github/workflows/deploy.yml`, which tests, builds, and publishes `dist/` to GitHub Pages. One-time setup: in the repo's **Settings → Pages**, set **Source** to **GitHub Actions**.
