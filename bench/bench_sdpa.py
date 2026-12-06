"""Benchmark PyTorch scaled_dot_product_attention: math backend vs. a tiled (IO-aware) backend.

The tiled backend is FlashAttention on Ampere or newer GPUs (sm80+: A100, L4, H100). Older GPUs
such as the Colab T4 (sm75) can't run PyTorch's FlashAttention kernel, so the script falls back to
the memory-efficient backend (xFormers/CUTLASS kernel), which uses the same core ideas: tiling,
online softmax, no N x N matrix in HBM, recomputation in the backward pass.

Measures forward and forward+backward runtime and peak GPU memory for a sweep of sequence
lengths in FP16, records out-of-memory failures, and checks that both backends agree.
Writes JSON that the demo site charts (src/data/benchmarks.json by default).

Usage (on a CUDA GPU):
    python bench/bench_sdpa.py                       # auto: flash on sm80+, efficient otherwise
    python bench/bench_sdpa.py --tiled efficient     # force the memory-efficient backend
    python bench/bench_sdpa.py --causal --batch 8 --heads 16 --head-dim 64
    python bench/bench_sdpa.py --dry-run        # CPU smoke test, prints JSON, writes nothing

Requires PyTorch >= 2.3 (torch.nn.attention.sdpa_kernel).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import pathlib
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = {
    "math": SDPBackend.MATH,
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
}
_REPO_DATA = pathlib.Path(__file__).resolve().parent.parent / "src" / "data"
# Inside the repo: write where the site reads it. Script uploaded on its own: write next to the cwd.
DEFAULT_OUT = _REPO_DATA / "benchmarks.json" if _REPO_DATA.is_dir() else pathlib.Path("benchmarks.json")


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def make_inputs(b: int, h: int, n: int, d: int, device: str, dtype: torch.dtype, seed: int = 0):
    g = torch.Generator(device=device).manual_seed(seed)
    shape = (b, h, n, d)
    q, k, v = (torch.randn(shape, device=device, dtype=dtype, generator=g).requires_grad_() for _ in range(3))
    do = torch.randn(shape, device=device, dtype=dtype, generator=g)
    return q, k, v, do


class Timer:
    """CUDA-event timer on GPU, perf_counter on CPU. Returns median milliseconds."""

    def __init__(self, device: str):
        self.cuda = device.startswith("cuda")

    def __call__(self, fn, warmup: int, repeats: int) -> float:
        for _ in range(warmup):
            fn()
        times = []
        if self.cuda:
            torch.cuda.synchronize()
            for _ in range(repeats):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
        else:
            import time

            for _ in range(repeats):
                t0 = time.perf_counter()
                fn()
                times.append((time.perf_counter() - t0) * 1e3)
        times.sort()
        return times[len(times) // 2]


def run_one(backend: str, n: int, args, device: str, dtype: torch.dtype) -> tuple[dict, torch.Tensor | None]:
    row = {"N": n, "backend": backend, "fwd_ms": None, "fwd_bwd_ms": None, "peak_mem_mb": None, "oom": False}
    timer = Timer(device)
    out = None
    q = k = v = do = None
    try:
        q, k, v, do = make_inputs(args.batch, args.heads, n, args.head_dim, device, dtype)
        with sdpa_kernel(BACKENDS[backend]):
            def fwd():
                with torch.no_grad():
                    return F.scaled_dot_product_attention(q, k, v, is_causal=args.causal)

            def fwd_bwd():
                o = F.scaled_dot_product_attention(q, k, v, is_causal=args.causal)
                o.backward(do)
                q.grad = k.grad = v.grad = None

            row["fwd_ms"] = timer(fwd, args.warmup, args.repeats)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            row["fwd_bwd_ms"] = timer(fwd_bwd, args.warmup, args.repeats)
            if device.startswith("cuda"):
                row["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
            out = fwd().float().cpu()
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        if not is_oom(e):
            raise
        row.update(fwd_ms=None, fwd_bwd_ms=None, peak_mem_mb=None, oom=True)
    # Free everything from this run (including tensors kept alive by the OOM traceback) before the
    # next one, so a math-backend OOM can't cause a spurious OOM for the tiled backend at the same N.
    del q, k, v, do
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return row, out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--causal", action="store_true")
    p.add_argument("--seqlens", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    p.add_argument(
        "--tiled",
        choices=["auto", "flash", "efficient"],
        default="auto",
        help="tiled backend to compare against math (auto: flash on sm80+, efficient otherwise)",
    )
    p.add_argument("--dry-run", action="store_true", help="tiny CPU run in fp32; prints JSON instead of writing")
    args = p.parse_args()

    if args.dry_run:
        device, dtype = "cpu", torch.float32
        args.seqlens, args.batch, args.heads, args.warmup, args.repeats = [128, 256], 1, 2, 1, 2
    else:
        if not torch.cuda.is_available():
            print("CUDA GPU required (use --dry-run for a CPU smoke test).", file=sys.stderr)
            return 1
        device, dtype = "cuda", torch.float16

    if args.tiled == "auto":
        if device == "cuda":
            major, minor = torch.cuda.get_device_capability()
            args.tiled = "flash" if major >= 8 else "efficient"
            print(f"GPU {torch.cuda.get_device_name()} is sm{major}{minor}: using the {args.tiled} backend", file=sys.stderr)
        else:
            args.tiled = "flash"  # PyTorch ships a CPU flash-attention kernel
    tiled = args.tiled

    results = []
    for n in args.seqlens:
        outs = {}
        for backend in ("math", tiled):
            try:
                row, out = run_one(backend, n, args, device, dtype)
            except RuntimeError as e:  # backend unsupported for this config
                print(f"N={n:>6} {backend:>5}: unsupported ({str(e).splitlines()[0]})", file=sys.stderr)
                continue
            outs[backend] = out
            results.append(row)
            status = "OOM" if row["oom"] else f"fwd {row['fwd_ms']:.3f} ms  fwd+bwd {row['fwd_bwd_ms']:.3f} ms"
            mem = f"  peak {row['peak_mem_mb']:.0f} MB" if row["peak_mem_mb"] else ""
            print(f"N={n:>6} {backend:>5}: {status}{mem}", file=sys.stderr)
        if outs.get("math") is not None and outs.get(tiled) is not None:
            diff = (outs["math"] - outs[tiled]).abs().max().item()
            for r in results:
                if r["N"] == n and r["backend"] == tiled:
                    r["max_abs_diff"] = diff
            print(f"N={n:>6} max |O_{tiled} - O_math| = {diff:.2e}", file=sys.stderr)

    meta = {
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu (dry run)",
        "compute_capability": "sm%d%d" % torch.cuda.get_device_capability() if device == "cuda" else None,
        "tiled_backend": tiled,
        "torch": torch.__version__,
        "dtype": str(dtype).replace("torch.", ""),
        "batch": args.batch,
        "heads": args.heads,
        "head_dim": args.head_dim,
        "causal": args.causal,
        "date": dt.date.today().isoformat(),
    }
    doc = {"measured": not args.dry_run, "meta": meta, "results": results}
    text = json.dumps(doc, indent=2)
    if args.dry_run:
        print(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print(f"wrote {args.out.resolve()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
