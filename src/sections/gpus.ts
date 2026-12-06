// Peak FP16 dense TFLOP/s, HBM bandwidth (GB/s), and SRAM per SM (KB), used by the roofline estimates.
export const GPUS = {
  a100: { name: 'A100 40GB', tflops: 312, bw: 1555, sramKB: 192 },
  a100_80: { name: 'A100 80GB', tflops: 312, bw: 2039, sramKB: 192 },
  h100: { name: 'H100 SXM', tflops: 989, bw: 3350, sramKB: 228 },
  rtx3090: { name: 'RTX 3090', tflops: 71, bw: 936, sramKB: 128 },
  t4: { name: 'T4', tflops: 65, bw: 320, sramKB: 64 },
} as const;
export type GpuKey = keyof typeof GPUS;
