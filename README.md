# pixel-rs

A zero-dependency Rust port of the training comparison from
**[Pixel](https://github.com/Summer110622/Pixel) by [@Summer110622](https://github.com/Summer110622)** —
"text as RGB pixels": a language model that reads and writes UTF-8 bytes three at a time, as the
R, G and B channels of one pixel.

> **All credit for the idea, the model, the experiment design and the reference numbers belongs to
> the Pixel authors.** This repository is a from-scratch re-implementation of one of their
> experiments (`experiments/compare_training.py`) to study how it runs outside PyTorch. If you find
> this interesting, please read, star and cite **[the original](https://github.com/Summer110622/Pixel)**
> (MIT). Ported from upstream commit
> [`9c9b829`](https://github.com/Summer110622/Pixel/tree/9c9b829eb6038a87214d5cbe49c6b611c8af6744),
> which includes the chain-rule conditional RGB head from their PR #4.
>
> **Reference port — frozen at [`6a8ae41`](https://github.com/katopz/pixel-rs/tree/6a8ae41000f36fef6858e9b502e33defe7b3c9e2)
> (2026-12-13).** The maintained engine lives elsewhere (the byte-patch engine extraction,
> riir-ai Proposal 067 Part C). Measurement-only work (bench scripts, results, charts) may still
> land; model code and training semantics are frozen.

## Upstream tracking

The port is FROZEN (banner above): upstream moves do not auto-propagate. The
housekeeping lane compares the pin against the live upstream HEAD
(`git ls-remote <upstream-url> HEAD`); on drift, verify the delta through the
engine extraction lane (riir-ai Proposal 067 Part C; runtime twin
`riir-infer-bytepatch`) — never edit this port to chase upstream.

- upstream-url: https://github.com/Summer110622/Pixel
- upstream-pin: `9c9b829eb6038a87214d5cbe49c6b611c8af6744` — the upstream commit
  the port reproduces (includes PR #4's chain-rule head)
- upstream-checked: `9c9b829eb6038a87214d5cbe49c6b611c8af6744` on 2026-12-19 —
  no drift (pin == live HEAD)
- port-freeze: `6a8ae41` (banner `6d4ed8c`) — model code + training semantics
  frozen; bench/measurement commits may still land
- derived consumers: `riir-infer` → `riir-infer-bytepatch` (bit-parity goldens
  recorded at this freeze) · `riir-train` → the byte-patch trainer (via the
  runtime crate) · riir-ai benches 1313/1314/1315 (the measurement records)

## What it does

Like upstream, it trains three parameter-matched causal Transformers on the same 448 synthetic
sentences and scores them on the same 64 held-out rows:

| mode | input | output | params |
|---|---|---|---|
| **RGB** (Pixel) | one pixel = 3 bytes | p(R) · p(G \| R) · p(B \| R, G) | 150,528 |
| **Byte** | one byte | next byte | 150,644 |
| **BPE** | byte-level BPE token (vocab 323) | next token | 150,515 |

The model has 2 layers, 4 heads and hidden size 64. Each mode trains for 3 seeds (7 / 17 / 27) ×
300 AdamW steps at lr 0.002, batch 32. Two metrics: bits per original byte on the held-out rows,
and greedy completion of each row's last 6 bytes.

Everything is in plain Rust with **no crates**: corpus, BPE trainer, forward, a hand-written
backward, and AdamW.
- **Kernels:** NEON 4×16 GEMM register tiles, plus vectorized exp / erf / softmax / GELU / LayerNorm.
- **Threads:** `std::thread::scope` batch sharding.
- **Eval:** a KV-cached incremental greedy decoder.
- **Optional:** on macOS, `PIXEL_GEMM=accelerate` routes the GEMMs through the system's
  Accelerate framework (`cblas_sgemm`); `--features metal` + `PIXEL_GEMM=metal` routes the large
  GEMMs to the GPU through Metal Performance Shaders.

## Results

### Quality — reproduces upstream (bpb / exact 6-byte suffix out of 64)

| mode | seed | pixel-rs | PyTorch (same box) | upstream published |
|---|---|---|---|---|
| RGB | 7 | 0.360 / 21 | 0.407 / 10 | 0.460 / 3 |
| RGB | 17 | 0.369 / 39 | 0.333 / 43 | 0.434 / 36 |
| RGB | 27 | 0.355 / 27 | 0.383 / 26 | 0.340 / 40 |
| Byte | 7 | 0.2213 / 64 | 0.2223 / 64 | 0.2223 / 64 |
| Byte | 17 | 0.2216 / 64 | 0.2224 / 64 | 0.2224 / 64 |
| Byte | 27 | 0.2246 / 64 | 0.2142 / 64 | 0.2142 / 64 |
| BPE | 7 | 0.2094 / 64 | 0.2118 / 64 | 0.2118 / 64 |
| BPE | 17 | 0.2122 / 64 | 0.2117 / 64 | 0.2117 / 64 |
| BPE | 27 | 0.2114 / 64 | 0.2108 / 64 | 0.2108 / 64 |

The ordering matches upstream: BPE ≤ Byte < RGB on bpb, and Byte/BPE complete every row. Expect
agreement in magnitude, not bits — the port uses its own init RNG and reduction order:
- **Byte / BPE:** within ±0.01 bpb of PyTorch.
- **RGB:** the most seed-sensitive mode in *both* implementations. Upstream's own RGB numbers
  differ between macOS (column 2) and their Linux runner (column 3) with identical code.

pixel-rs itself is deterministic: the same binary prints the same numbers on an M3 Max and an M5
Ultra.

### Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/chart-dark.svg">
  <img alt="Median wall-clock and CPU seconds for PyTorch and three pixel-rs arms on an Apple M5 Ultra" src="bench/chart-light.svg">
</picture>

| arm | wall (median) | CPU user+sys (median) | wall vs PyTorch | CPU vs PyTorch |
|---|---|---|---|---|
| PyTorch 2.15.0, `torch.set_num_threads(2)` (upstream script, unmodified) | 14.10 s | 20.82 s | — | — |
| pixel-rs, `PIXEL_EVAL=full` (upstream-shaped eval) | 15.89 s | 31.20 s | 0.89× | 0.67× |
| **pixel-rs, NEON (default, zero deps)** | **14.04 s** | 27.42 s | **1.00×** | 0.76× |
| **pixel-rs, `PIXEL_GEMM=accelerate`** | **6.44 s** | **12.41 s** | **2.19×** | **1.68×** |

How it was measured:
- **Box:** Apple M5 Ultra, macOS 27.2.1, on AC, otherwise idle (load 0.99 at start). The run had
  the machine to itself through an exclusive job queue.
- **Rounds:** all four arms alternate in each of 5 rounds; the table shows medians. The spread is
  about ±0.1 s per arm. Raw rows: [`bench/results.csv`](bench/results.csv).
- **Timing:** total time for all 9 training runs including every evaluation, both programs at 2
  threads. `VECLIB_MAXIMUM_THREADS=1` stops Accelerate from adding its own threads on top.
  PyTorch: Python 3.14, transformers 5.27.0, tokenizers 0.23.3.

**Reading it honestly:**
- **Zero-dep NEON ties PyTorch on wall-clock and uses about 1.3× more CPU.** PyTorch's CPU backend
  is very good. Its GEMMs run on Apple's matrix hardware via Accelerate, which hand-written NEON
  cannot reach. pixel-rs wins back wall time by keeping both cores busy (batch-sharded training
  and eval) and by doing less work in eval.
- **The default eval does less work than upstream's.** Upstream re-runs the whole model for every
  generated token. pixel-rs seeds a KV cache from the teacher-forced pass and decodes one position
  per step. The suffix counts are identical either way; it is the same greedy decision. The
  `PIXEL_EVAL=full` row is the like-for-like arm.
- **Same BLAS, then the rest of the program decides.** Give pixel-rs the GEMM PyTorch uses and it
  finishes 2.2× sooner on 1.7× less CPU. The remaining gap is everything around the matrix
  multiplies: framework dispatch, autograd bookkeeping, and the Python driver loop.
- An earlier measurement on a busier M3 Max showed NEON pixel-rs about 1.5× ahead on wall-clock.
  On a quiet machine that lead disappears, which is why the table above is the one that counts.

### Device arms (GPU and Neural Engine), for the record

Can the GPU or the Apple Neural Engine (ANE) speed up a model this small? No. Each arm hands only
the large GEMMs (≥ 2²⁰ multiply-adds) to the device; the many small attention GEMMs stay on the
CPU, because a device round-trip costs more than they do.

| arm | wall (median, 9 runs) | CPU user | vs NEON | quality |
|---|---|---|---|---|
| NEON (default) | 13.77 s | 26.4 s | 1.00× | — |
| `PIXEL_GEMM=accelerate` | 6.31 s | 11.5 s | **2.18× faster** | Byte/BPE identical to NEON |
| `PIXEL_GEMM=metal` (MPS, `--features metal`) | 26.91 s | 18.5 s | 1.95× slower | byte-identical to NEON (all output) |
| ANE (fp16, private bridge, not in this repo) | 115.73 s | 91.5 s | 8.40× slower | in the seed band (below) |

- **Metal** (`cargo run --release --features metal` + `PIXEL_GEMM=metal`): `MPSMatrixMultiplication`
  through a small Objective-C shim built only when the feature is on, so the default build stays
  zero-dependency. It uses less CPU than NEON but loses on wall-clock: a commit-and-wait per GEMM
  costs more than the math at these shapes. The upside is that its numbers match the CPU to every printed digit.
- **ANE:** measured with a private-API bridge from the author's internal tooling. That code cannot be
  redistributed, so the arm is not part of this repo; only the numbers are. Weights travel as
  runtime inputs, so training never recompiles. To make it train, dimensions are zero-padded to 32,
  and each operand gets a power-of-two scale before the fp16 cast. Without the scaling, fp16
  underflow diverged training. Final bpb / correct, seeds 7 / 17 / 27:
  - RGB 0.341 / 51, 0.379 / 28, 0.340 / 22
  - Byte 0.2220, 0.2215, 0.2257 (64 each)
  - BPE 0.2103, 0.2123, 0.2118 (64 each)

  Per-call fp16 pack/unpack plus a 1–3 ms dispatch is why it is slow.

Measured on the same M5 Ultra through the exclusive queue: 3 interleaved rounds, `THREADS=2`,
`VECLIB_MAXIMUM_THREADS=1`. Every arm's rounds 2 and 3 reproduce round 1's quality rows exactly.
Wall spread is at most 1.1% per arm.

## Verification

```sh
cargo run --release -- --gradcheck        # finite-difference vs analytic gradients (token + RGB)
cargo run --release -- --gradcheck-full   # every parameter tensor, 258 sampled coordinates
cargo run --release -- --gradcheck-pos    # position-embedding gradients, all 256 lanes
cargo run --release -- --selftest         # NEON GEMMs vs scalar references, attention backward
```

All four pass, including with `PIXEL_GEMM=accelerate`. One lesson from building this: a gradcheck
run at a *degenerate* parameter point proves nothing about the branch that point zeroes out.
- **What happened:** an earlier revision initialized one LayerNorm weight to 0 instead of 1. That
  made the MLP's input exactly zero at the gradcheck point, which hid two real backward bugs: a
  transposed matrix in the MLP input-gradient, and a GELU derivative evaluated after the
  activation instead of before it.
- **How it was found:** fixing the init surfaced both. A finite-difference step sweep then
  separated real bugs (stable disagreement) from FD noise.

## Run it

```sh
THREADS=2 cargo run --release            # all 9 runs (3 seeds × 3 modes)
cargo run --release -- Byte 7            # one mode / seed
PIXEL_PHASES=1 cargo run --release       # adds a forward / CE / backward / AdamW time split
sh bench/run.sh 5                        # the full head-to-head (needs git + uv); writes bench/results.csv
python3 bench/chart.py bench/results.csv bench "<your machine>"   # re-render the charts
```

Requires Rust 1.88+ (edition 2024).
- **aarch64:** uses the NEON kernels.
- **Other targets (x86_64 etc.):** portable fallbacks written so LLVM auto-vectorizes them (contiguous axpy inner loops). There are no hand-written AVX kernels; build with `RUSTFLAGS="-C target-cpu=native"` to get AVX2/AVX-512 codegen. The weight-gradient GEMM fallback switched from a strided dot to axpy order: bit-identical output and 8.7–13.5× faster on the training shapes (microbench).
  - **x86 check (SSE2 baseline):** the axpy fallback is output-identical to the previous commit on x86_64 — all 9 final rows (bpb / correct) and all 117 training history lines byte-equal — and total wall is unchanged (old 16.91 s vs new 16.87 s median across interleaved rounds, ratio 0.998).
- **Accelerate and Metal arms:** macOS only (Metal also needs Xcode command-line tools for `xcrun clang`).

## License

MIT, same as upstream. Pixel is © its authors; see
[their repository](https://github.com/Summer110622/Pixel) for the original code, paper and data.
