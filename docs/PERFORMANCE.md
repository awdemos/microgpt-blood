# Performance

microGPT-Blood decodes 10,036,060 tokens per second on one thread of an Apple
M5 Pro. That is the median of 9 runs of the benchmark that `./microgpt` ends
with: 5 million tokens, sampled one at a time. Each token takes about 434 CPU
cycles. x86-64 hasn't been measured.

Build with `--lto full` for these numbers.

## Two forward passes

Training keeps the activations that backprop needs. The decoder repacks the
weights once, then runs one token at a time. A test checks that both give the
same logits.

## How the decoder works

- **Weights by column.** Matrix products add up straight into their output
  registers, 16 rows at a time.
- **Interleaved heads.** Queries, keys and values are interleaved across the
  four heads, so four vertical multiply-adds score one position for all of
  them.
- **Prefix table.** The embedding, first norms and first layer's queries, keys
  and values depend only on the token and its position, so they come from a
  table.
- **No norm before the MLP.** Its output grows with the square of its input, so
  the norm is applied once, to the result.
- **Fast exponential.** Softmax writes the exponent bits of a float directly.
  It is within 7% of `exp`.
- **Sampling without normalising.** The draw is scaled by the sum of the
  weights, so they are never divided by it.

## What limits the speed

Each token depends on the one before it, so the longest chain of dependent
steps matters more than the number of instructions. These changes took the
decoder from about 480 to 434 cycles per token:

| Change | Cycles per token |
| --- | --- |
| Run the two MLP matrices as separate loops, so values stay in registers | 480 → 460 |
| Take the current position's key and value from registers, not the cache | 455 → 445 |
| Find the largest logit while computing the logits | 445 → 437 |
| Use fewer additions in the MLP and output matrix | 437 → 434 |

Smaller changes make up the gap between the first two rows.

Replacing the early exit in the sampling loop with branch-free code made it
slower, at about 495 cycles. The branch is often mispredicted, but predicting it
lets the CPU start the next token early.
