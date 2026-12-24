# microGPT-Blood

The most atomic way to train and inference a GPT in pure, dependency-free
[Blood](https://github.com/anomalyco/blood).

A character-level transformer with forward pass, backprop, Adam and
sampling, in one Blood file with nothing beyond `std`. It trains on ~32k
names in under a second and generates new ones.

## Build and run

Needs Blood 0.0.22 and Clang 16+.

```bash
blood build --lto full -o microgpt
./microgpt
```

Or run it on any corpus with one item per line:

```bash
./microgpt data/names.txt
```

```
step 19800 / 20000 | loss 2.4553  (avg 2.2290)
step 19900 / 20000 | loss 2.3410  (avg 2.2441)
step 20000 / 20000 | loss 2.3495  (avg 2.2288)

inference
sample  1: leyley
sample  2: marrie
sample  3: nayan
sample  4: sayley
sample  5: azari
sample  6: shayan
sample  7: avian
sample  8: amari
sample  9: adela
sample 10: nackyn
  blood fp32+SIMD       10036060 tok/sec
```

## Test

```bash
blood test
```

The tests check every matrix's gradient against finite differences, and the
decoder's logits against the training forward pass.

## Notes

The model has 4192 parameters: one layer, four heads, 16-wide embeddings and a
16-character context.

Training and decoding use separate forward passes. Training keeps the
activations that backprop needs. The decoder repacks the weights once and then
runs one token at a time:

- Weights are stored by column, so matrix products add up straight into their
  output registers.
- Queries, keys and values are interleaved across the four heads, so attention
  scores for all heads come from plain vertical multiply-adds.
- The embedding, first norms and first layer's queries, keys and values depend
  only on the token and its position, so they come from a table.
- Softmax, temperature and the weighted draw are one pass.

It decodes 10,036,060 tokens per second on one thread of an Apple M5 Pro (median
of 9 runs). x86-64 hasn't been tried.

Any byte can be a character, and lines can be any length.

## License

MIT
