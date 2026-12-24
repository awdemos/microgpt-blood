//! Inference pass: prefix table, fast exp, unnormalized sampling, and
//! 4-lane SIMD matmuls via `crate::simd` (NEON on aarch64, SSE2 on x86-64,
//! portable fallback elsewhere; no nightly, no dependencies).
//!
//! Blood packs weights into interleaved SIMD Tiles/Strips (microgpt.blood
//! lines 525-635): `Tile.pack` permutes rows by INTERLEAVED/IN_ORDER so one
//! 16-wide vector op covers all 4 heads at once (SIMD lane j of `score4` is
//! exactly head j's 4-dim dot product), and `Strip` stores lm_head rows in
//! 4-row groups with row 0 duplicated into padding slots (line 629), which is
//! what makes the sampler's padding-mass correction exact. This port now
//! mirrors that packing: fc1/fc2/wo as 16-wide `Tile`s and lm_head as `Strip`s,
//! with q/k/v head-interleaved so `score4`'s lane j is head j's dot. The math
//! is identical to the scalar Trainer (summation order differs; the parity test
//! holds it within 2e-5).

use std::time::Instant;

use crate::model::{Layout, ATTN_SCALE, BLOCK_SIZE, MLP_DIM, N_EMBD, N_LAYER};
use crate::rng::Rng;
use crate::simd::{fast_exp4 as vfast_exp4, score4, Strip, Tile, INTERLEAVED, IN_ORDER, V16, W16};
use crate::tokenizer::Tokenizer;

/// Largest vocab the fixed logit buffer supports: 256 bytes + BOS = 257,
/// padded up to a multiple of 4.
pub const MAX_LOGITS: usize = 260;

pub struct Logits {
    pub vals: [f32; MAX_LOGITS],
    /// Max logit over all buffer entries (including padding), as in Blood.
    pub top: f32,
}

impl Default for Logits {
    fn default() -> Self {
        Self {
            vals: [0.0; MAX_LOGITS],
            top: f32::NEG_INFINITY,
        }
    }
}

/// One (token, pos) prefix entry: the rmsnorm'd embedding kept for the
/// residual, plus q/k/v (Blood `Prefix`, microgpt.blood line 579).
#[derive(Clone, Copy)]
struct Prefix {
    x_in: W16,
    q: W16,
    k: W16,
    v: W16,
}

pub struct Decoder {
    vocab: u64,
    prefixes: Vec<Prefix>,
    keys: Vec<W16>,
    vals: Vec<W16>,
    /// wo packed as a Blood Tile with INTERLEAVED cols so it consumes the
    /// head-packed attention output directly (wq/wk/wv are packed only long
    /// enough to build the prefix table in `new`, then dropped).
    wo: Tile,
    /// fc1/fc2 packed as Blood Tiles (4 row-blocks of 16x16 each), so the MLP
    /// matvecs keep output rows in vector lanes and skip horizontal sums.
    fc1: [Tile; 4],
    fc2: [Tile; 4],
    /// lm_head packed as Blood Strips (4 vocab rows each) so the vocab
    /// projection emits 4 logits per lane with no horizontal sum.
    lm: Vec<Strip>,
}

// ---- rmsnorm ----

/// Same rmsnorm as Trainer's (scale = 1/sqrt(mean(x^2) + 1e-5)); returns the
/// scale, writes the normalized vector to `out`.
fn rmsnorm(x: &[f32; 16], out: &mut [f32; 16]) -> f32 {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / 16.0 + 1e-5).sqrt();
    for i in 0..16 {
        out[i] = x[i] * scale;
    }
    scale
}

impl Decoder {
    pub fn new(layout: &Layout, w: &[f32]) -> Self {
        let vocab = layout.vocab as usize;
        let l0 = layout.layer(0);
        // Pack wq/wk/wv with INTERLEAVED rows (head j lands on lane j) and wo
        // with INTERLEAVED cols (microgpt.blood 604-607), so attention runs all
        // 4 heads at once and wo consumes the head-packed output directly.
        let wq = Tile::pack(
            &w[l0.wq as usize..],
            N_EMBD as usize,
            &INTERLEAVED,
            &IN_ORDER,
        );
        let wk = Tile::pack(
            &w[l0.wk as usize..],
            N_EMBD as usize,
            &INTERLEAVED,
            &IN_ORDER,
        );
        let wv = Tile::pack(
            &w[l0.wv as usize..],
            N_EMBD as usize,
            &INTERLEAVED,
            &IN_ORDER,
        );
        let wo = Tile::pack(
            &w[l0.wo as usize..],
            N_EMBD as usize,
            &IN_ORDER,
            &INTERLEAVED,
        );
        // Prefix table (Blood lines 637-644): for every (tok, pos),
        // x = embed + wpe, x_in = rmsnorm(x), then q/k/v from the
        // twice-rmsnorm'd vector -- the trainer normalizes the embedding
        // once (scale_init) and again as scale_attn. q/k/v come out of the
        // Tiles head-interleaved (lane j = head j).
        let mut prefixes = Vec::with_capacity(vocab * BLOCK_SIZE as usize);
        for tok in 0..vocab {
            for pos in 0..BLOCK_SIZE as usize {
                let mut x = [0.0f32; 16];
                for i in 0..N_EMBD as usize {
                    x[i] = w[tok * N_EMBD as usize + i]
                        + w[layout.wpe as usize + pos * N_EMBD as usize + i];
                }
                let mut x_in = [0.0f32; 16];
                rmsnorm(&x, &mut x_in);
                let mut xn = [0.0f32; 16];
                rmsnorm(&x_in, &mut xn);
                let xnv = W16::of(xn);
                prefixes.push(Prefix {
                    x_in: W16::of(x_in),
                    q: wq.mul(xnv),
                    k: wk.mul(xnv),
                    v: wv.mul(xnv),
                });
            }
        }
        // Pack fc1 (64x16) and fc2 (16x64) as Blood Tiles (microgpt.blood
        // lines 608-618). fc1 splits into four 16x16 row-blocks; fc2 splits
        // into four 16-row tiles each covering 16 of the 64 input columns.
        let fc1w = &w[l0.fc1 as usize..];
        let fc2w = &w[l0.fc2 as usize..];
        let fc1 = [
            Tile::pack(&fc1w[0..], N_EMBD as usize, &IN_ORDER, &IN_ORDER),
            Tile::pack(
                &fc1w[16 * N_EMBD as usize..],
                N_EMBD as usize,
                &IN_ORDER,
                &IN_ORDER,
            ),
            Tile::pack(
                &fc1w[32 * N_EMBD as usize..],
                N_EMBD as usize,
                &IN_ORDER,
                &IN_ORDER,
            ),
            Tile::pack(
                &fc1w[48 * N_EMBD as usize..],
                N_EMBD as usize,
                &IN_ORDER,
                &IN_ORDER,
            ),
        ];
        let fc2 = [
            Tile::pack(&fc2w[0..], MLP_DIM as usize, &IN_ORDER, &IN_ORDER),
            Tile::pack(&fc2w[16..], MLP_DIM as usize, &IN_ORDER, &IN_ORDER),
            Tile::pack(&fc2w[32..], MLP_DIM as usize, &IN_ORDER, &IN_ORDER),
            Tile::pack(&fc2w[48..], MLP_DIM as usize, &IN_ORDER, &IN_ORDER),
        ];
        // lm_head as Strips: pad the vocab up to a multiple of 4 (row 0 reused
        // for padding rows) so the projection runs 4 logits per lane.
        let n_vocab = 4 * ((layout.vocab as usize + 3) / 4);
        let lm = Strip::pack(
            &w[layout.lm_head as usize..],
            n_vocab,
            layout.vocab as usize,
        );
        Decoder {
            vocab: layout.vocab,
            prefixes,
            keys: vec![W16::zero(); (N_LAYER * BLOCK_SIZE) as usize],
            vals: vec![W16::zero(); (N_LAYER * BLOCK_SIZE) as usize],
            wo,
            fc1,
            fc2,
            lm,
        }
    }

    /// One token's forward pass; writes `vocab` logits into `out.vals` and the
    /// running max into `out.top`.
    pub fn forward(&mut self, token: u64, pos: u64, out: &mut Logits) {
        let (token, pos) = (token as usize, pos as usize);
        let p = self.prefixes[token * BLOCK_SIZE as usize + pos];
        // K/V cache (Blood lines 686-690; N_LAYER == 1 so base is always 0).
        self.keys[pos] = p.k;
        self.vals[pos] = p.v;

        // Packed attention (Blood 686-732): q/k/v are head-interleaved 16-wide
        // vectors, so score4's lane j is head j's 4-dim dot and the softmax
        // runs all 4 heads at once with no horizontal sums.
        let (q, v) = (p.q, p.v);
        let ascale = V16::splat(ATTN_SCALE);
        let own = score4(q, p.k).mul(ascale);
        let mut scores = [V16::splat(0.0); BLOCK_SIZE as usize];
        let mut mx0 = own;
        let mut mx1 = own;
        let mut i = 0;
        while i + 1 < pos {
            scores[i] = score4(q, self.keys[i]).mul(ascale);
            scores[i + 1] = score4(q, self.keys[i + 1]).mul(ascale);
            mx0 = mx0.max(scores[i]);
            mx1 = mx1.max(scores[i + 1]);
            i += 2;
        }
        if i < pos {
            scores[i] = score4(q, self.keys[i]).mul(ascale);
            mx0 = mx0.max(scores[i]);
        }
        let mx = mx0.max(mx1);
        let mut sum0 = vfast_exp4(own.sub(mx));
        let mut sum1 = V16::splat(0.0);
        let mut ao0 = v.scale(sum0);
        let mut ao1 = W16::zero();
        let mut i = 0;
        while i + 1 < pos {
            let e0 = vfast_exp4(scores[i].sub(mx));
            let e1 = vfast_exp4(scores[i + 1].sub(mx));
            sum0 = sum0.add(e0);
            sum1 = sum1.add(e1);
            ao0 = ao0.fma(self.vals[i], e0);
            ao1 = ao1.fma(self.vals[i + 1], e1);
            i += 2;
        }
        if i < pos {
            let e = vfast_exp4(scores[i].sub(mx));
            sum0 = sum0.add(e);
            ao0 = ao0.fma(self.vals[i], e);
        }
        let inv = V16::splat(1.0).div(sum0.add(sum1));
        let ao = ao0.add(ao1).scale(inv);

        // wo matvec + attention residual (Blood 732).
        let mut x = [0.0f32; 16];
        self.wo.mul(ao).add(p.x_in).store(&mut x);

        // MLP WITHOUT a second rmsnorm (Blood's trick, lines 734-750):
        // relu^2 is 2-homogeneous, so fc2(relu^2(x*s)) == s^2 * fc2(relu^2(x));
        // fc1 runs on the unnormalized x and the fc2 result is scaled by s*s.
        // Blood's Tile matvec: the 16 output rows live in vector lanes and the
        // input-column reduction is plain FMA, so there are no horizontal sums.
        let mut ss = 0.0f32;
        for &v in &x {
            ss += v * v;
        }
        let s = 1.0 / (ss / 16.0 + 1e-5).sqrt();
        let xv = W16::of(x);
        let mut h = [W16::zero(); 4];
        for b in 0..4 {
            h[b] = self.fc1[b].mul_long(xv).relu_sq();
        }
        let mut y0 = W16::zero();
        let mut y1 = W16::zero();
        let mut y2 = W16::zero();
        let mut y3 = W16::zero();
        for b in 0..4 {
            y0 = self.fc2[b].mul4(0, h[b].a, y0);
            y1 = self.fc2[b].mul4(4, h[b].b, y1);
            y2 = self.fc2[b].mul4(8, h[b].c, y2);
            y3 = self.fc2[b].mul4(12, h[b].d, y3);
        }
        let xout = W16::of(x).fma(y0.add(y1).add(y2.add(y3)), V16::splat(s * s));
        xout.store(&mut x);

        // lm_head (Blood lines 623-635, 752-767). Padded slots beyond vocab
        // duplicate row 0 (Blood's Strip maps out-of-range rows to 0, line
        // 629), which is what lets sample() subtract (n - vocab) * vals[0].
        let vocab = self.vocab as usize;
        let n = 4 * ((vocab + 3) / 4);
        // lm_head via Strips: 4 logits per lane, no horizontal sum. Padding
        // rows already equal row 0 (Strip::pack), so sample()'s
        // (n - vocab) * vals[0] subtraction stays correct.
        let xlm = W16::of(x);
        for (s, strip) in self.lm.iter().enumerate() {
            let a = strip.mul(xlm).to_array();
            out.vals[s * 4..s * 4 + 4].copy_from_slice(&a);
        }
        let mut top = f32::NEG_INFINITY;
        for j in 0..vocab {
            top = top.max(out.vals[j]);
        }
        for j in n..MAX_LOGITS {
            out.vals[j] = 0.0;
        }
        out.top = top;
    }

    /// Sample the next token id from logits at temperature `1/inv_t`.
    /// Mutates `logits.vals` in place to exp values, as in Blood (lines
    /// 770-798): 4-wide fast_exp over the padded buffer, subtract the
    /// duplicated padding mass, then a cumulative walk over the vocab.
    pub fn sample(&mut self, logits: &mut Logits, inv_t: f32, rng: &mut Rng) -> u64 {
        let vocab = self.vocab as usize;
        let n = 4 * ((vocab + 3) / 4);
        let v_mx = logits.top * inv_t;
        let inv_v = V16::splat(inv_t);
        let neg_mx = V16::splat(-v_mx);
        let mut sum = 0.0f32;
        let mut i = 0;
        while i < n {
            let e = vfast_exp4(V16::load(&logits.vals[i..]).fma(inv_v, neg_mx));
            V16::store(&mut logits.vals[i..], e);
            sum += e.sum();
            i += 4;
        }
        let total = sum - (n - vocab) as f32 * logits.vals[0];
        let r = rng.uniform() as f32 * total;
        let mut cum = 0.0f32;
        for id in 0..vocab {
            cum += logits.vals[id];
            if r < cum {
                return id as u64;
            }
        }
        (vocab - 1) as u64
    }

    /// Generate up to BLOCK_SIZE bytes, stopping at BOS.
    pub fn generate(&mut self, tok: &Tokenizer, inv_t: f32, rng: &mut Rng) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        let mut logits = Logits::default();
        let mut id = tok.bos();
        for pos in 0..BLOCK_SIZE {
            self.forward(id, pos, &mut logits);
            id = self.sample(&mut logits, inv_t, rng);
            if id == tok.bos() {
                break;
            }
            out.push(tok.char(id));
        }
        out
    }

    /// Decode `n` tokens one at a time; returns tokens per second.
    pub fn throughput(&mut self, n: u64, inv_t: f32, rng: &mut Rng) -> f64 {
        let bos = self.vocab - 1;
        let mut logits = Logits::default();
        let mut id = bos;
        let mut pos = 0u64;
        let start = Instant::now();
        for _ in 0..n {
            if pos >= BLOCK_SIZE {
                pos = 0;
            }
            self.forward(id, pos, &mut logits);
            id = self.sample(&mut logits, inv_t, rng);
            pos = if id == bos { 0 } else { pos + 1 };
        }
        n as f64 / start.elapsed().as_secs_f64()
    }
}
