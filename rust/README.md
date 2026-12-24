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

`std` only: no crates, no `unsafe`, no nightly features.

Measured: median 1,495,229 tok/sec (5 runs, Apple M5 Ultra, rustc 1.100 stable,
`./bench.sh 5`; spread 1,493,098-1,499,028). Blood's hand-vectorized decoder
reports 10,036,060 tok/sec on an M5 Pro with `--lto full`. The gap is Blood's
interleaved Tile/Strip SIMD packing, which this port leaves to LLVM because
`std::simd` is still unstable on stable rustc; re-packing with target intrinsics
is the documented follow-up.

## Notes on the port

- `std::simd` is still unstable on stable rustc (verified on 1.100), so the
  decoder is scalar f32 with Blood's structure intact: the prefix table,
  fast exp, no-norm-before-MLP identity, and unnormalized sampling are all
  here; Blood's interleaved `Tile`/`Strip` weight packing is not (plain
  row-major matmuls instead, left to LLVM to vectorize). Repacking is a
  documented follow-up, not a behavior difference.
- Attention softmax and the sampler use the same bit-trick `fast_exp` as
  Blood (within 7% of `exp`); the loss softmax uses `exp`, as in Blood.
- Output format matches Blood's, with `rust fp32` in place of
  `blood fp32+SIMD` on the throughput line.