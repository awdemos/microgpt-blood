# microGPT, Rust port

A faithful, dependency-free Rust port of [microGPT-Blood](../README.md): the same
character-level transformer (4192 parameters: one layer, four heads, 16-wide
embeddings, 16-character context), the same xorshift64 RNG (seed 42 reproduces
runs), the same training loop (backprop, global-norm clipping, Adam with cosine
LR), the same decoder structure (prefix table, fast exponential, unnormalized
sampling), and the same test suite ported one-for-one from
`src/microgpt_tests.blood` (including finite-difference gradient checks for
every matrix and decoder-vs-trainer logit parity within 2e-5).

## Build, run, test

```bash
cargo build --release
./target/release/microgpt              # trains on ../data/names.txt, samples, benchmarks
./target/release/microgpt ../data/names.txt 20000 5000000
cargo test                             # the ported suite, 12 tests
./bench.sh 5                           # release build + 5-run median tok/sec
```

`std` only: no crates, no nightly features. The one `unsafe` surface is
contained in `src/simd.rs` (raw-pointer loads/stores for the NEON/SSE2
intrinsics); the parity test gates every backend against the Trainer.

Measured decode throughput on `data/names.txt` (5-run medians, `./bench.sh 5`,
Apple M5 Ultra, rustc 1.100 stable):

| Decoder | tok/sec |
| --- | --- |
| scalar f32 | 1,495,229 |
| portable 4-lane blocked (LLVM auto-vectorized, partial) | 1,728,764 |
| `core::arch` intrinsics (NEON aarch64 / SSE2 x86-64) | 5,171,292 |

Blood's hand-packed decoder reports 10,036,060 tok/sec on an M5 Pro with
`--lto full`. The remaining gap is Blood's interleaved-head Tile packing
(one vector op scores all four heads) and keeping the whole token in
registers; this port loops per head with 4-lane dots. Repacking is the
documented follow-up.

## Notes on the port

- `std::simd` is still unstable on stable rustc (verified on 1.100), so the
  decoder gets its vectors from `core::arch` intrinsics behind a small `V16`
  API (`src/simd.rs`): NEON on aarch64, SSE2 on x86-64, portable `[f32; 4]`
  elsewhere. Blood's prefix table, fast exp, no-norm-before-MLP identity, and
  unnormalized sampling are all here; Blood's interleaved `Tile`/`Strip`
  weight packing is not (row-major weights, per-head 4-lane dots instead),
  left as a documented follow-up, not a behavior difference.
- Attention softmax and the sampler use the same bit-trick `fast_exp` as
  Blood (within 7% of `exp`); the loss softmax uses `exp`, as in Blood.
- Output format matches Blood's, with `rust fp32` in place of
  `blood fp32+SIMD` on the throughput line.