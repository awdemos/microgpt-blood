//! Inference pass: prefix table, fast exp, unnormalized sampling, and
//! 4-lane SIMD matmuls via `crate::simd` (NEON on aarch64, SSE2 on x86-64,
//! portable fallback elsewhere; no nightly, no dependencies).
//!
//! Blood packs weights into interleaved SIMD Tiles/Strips (microgpt.blood
//! lines 525-635): `Tile.pack` permutes rows by INTERLEAVED/IN_ORDER so one
//! 16-wide vector op covers all 4 heads at once (SIMD lane j of `score4` is
//! exactly head j's 4-dim dot product), and `Strip` stores lm_head rows in
//! 4-row groups with row 0 duplicated into padding slots (line 629), which is
//! what makes the sampler's padding-mass correction exact. This port keeps
//! row-major weights and gets its vectors from 4-row blocks and 4-lane
//! accumulators instead; the math is identical (summation order differs, the
//! parity test holds it within 2e-5 of the Trainer).

use std::time::Instant;

use crate::model::{Layout, ATTN_SCALE, BLOCK_SIZE, MLP_DIM, N_EMBD, N_LAYER};
use crate::rng::Rng;
use crate::simd::{fast_exp4 as vfast_exp4, matvec4, V16};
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
    x_in: [f32; 16],
    q: [f32; 16],
    k: [f32; 16],
    v: [f32; 16],
}

pub struct Decoder {
    vocab: u64,
    layout: Layout,
    w: Vec<f32>,
    /// wo with columns permuted INTERLEAVED, so matvec4 consumes the packed
    /// attention output directly (Blood line 607).
    wo_p: [f32; 256],
    prefixes: Vec<Prefix>,
    keys: Vec<[f32; 16]>,
    vals: Vec<[f32; 16]>,
}

/// Blood's INTERLEAVED row permutation (line 576): packed row r takes
/// original row INTERLEAVED[r], so lane group j of a packed q/k/v holds
/// head j at one dim -- one V16 op covers all heads.
const INTERLEAVED: [usize; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// 16x16 matvec with INTERLEAVED weight rows; init-time only, so scalar.
fn matvec4_rows(w: &[f32], x: &[f32], out: &mut [f32]) {
    for r in 0..16 {
        let row = &w[INTERLEAVED[r] * 16..];
        let mut s = 0.0f32;
        for c in 0..16 {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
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
        // Prefix table (Blood lines 637-644): for every (tok, pos),
        // x = embed + wpe, x_in = rmsnorm(x), then q/k/v from the
        // twice-rmsnorm'd vector -- the trainer normalizes the embedding
        // once (scale_init) and again as scale_attn, and Blood's decoder
        // mirrors that by rmsnorm'ing inside `prefix` on top of the
        // rmsnorm'd argument it receives.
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
                let mut q = [0.0f32; 16];
                let mut k = [0.0f32; 16];
                let mut v = [0.0f32; 16];
                matvec4_rows(&w[l0.wq as usize..], &xn, &mut q);
                matvec4_rows(&w[l0.wk as usize..], &xn, &mut k);
                matvec4_rows(&w[l0.wv as usize..], &xn, &mut v);
                prefixes.push(Prefix { x_in, q, k, v });
            }
        }
        let mut wo_p = [0.0f32; 256];
        for r in 0..16 {
            for c in 0..16 {
                wo_p[r * 16 + c] = w[l0.wo as usize + r * 16 + INTERLEAVED[c]];
            }
        }
        Decoder {
            vocab: layout.vocab,
            layout: *layout,
            w: w.to_vec(),
            wo_p,
            prefixes,
            keys: vec![[0.0; 16]; (N_LAYER * BLOCK_SIZE) as usize],
            vals: vec![[0.0; 16]; (N_LAYER * BLOCK_SIZE) as usize],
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

        let mut attn_out = [0.0f32; 16];
        // Per-head attention with 4-lane dots. Blood's decoder does this with
        // one 16-wide score vector whose lane j is head j (INTERLEAVED
        // packing); the per-head 4-dim dots are the same math.
        for h in 0..N_HEAD as usize {
            let hs = h * HEAD_DIM as usize;
            let qv = V16::load(&p.q[hs..]);
            let mut scores = [0.0f32; BLOCK_SIZE as usize];
            let mut mx = f32::NEG_INFINITY;
            for i in 0..=pos {
                let s = V16::load(&self.keys[i][hs..]).mul(qv).sum() * ATTN_SCALE;
                scores[i] = s;
                mx = mx.max(s);
            }
            let mut exps = [0.0f32; BLOCK_SIZE as usize];
            let mut sums = [0.0f32; 4];
            for j in 0..=pos {
                let e = fast_exp(scores[j] - mx);
                exps[j] = e;
                sums[j & 3] += e;
            }
            let inv = 1.0 / ((sums[0] + sums[1]) + (sums[2] + sums[3]));
            for i in 0..=pos {
                let cur = V16::load(&attn_out[hs..]);
                let vv = V16::load(&self.vals[i][hs..]);
                V16::store(&mut attn_out[hs..], cur.fma(vv, V16::splat(exps[i] * inv)));
            }
        }

        let l0 = self.layout.layer(0);
        let w = &self.w;
        // wo matvec + attention residual.
        let mut x = [0.0f32; 16];
        matvec4(&w[l0.wo as usize..], &attn_out, &mut x);
        for i in 0..16 {
            x[i] += p.x_in[i];
        }

        // MLP WITHOUT a second rmsnorm (Blood's trick, lines 734-750):
        // relu^2 is 2-homogeneous, so fc2(relu^2(x*s)) == s^2 * fc2(relu^2(x));
        // fc1 runs on the unnormalized x and the fc2 result is scaled by s*s.
        let mut ss = 0.0f32;
        for &v in &x {
            ss += v * v;
        }
        let s = 1.0 / (ss / 16.0 + 1e-5).sqrt();
        let mut post = [0.0f32; MLP_DIM as usize];
        matvec4(&w[l0.fc1 as usize..], &x, &mut post);
        for r in post.iter_mut() {
            *r = if *r > 0.0 { *r * *r } else { 0.0 };
        }
        let s2 = s * s;
        let mut y = [0.0f32; 16];
        matvec4(&w[l0.fc2 as usize..], &post, &mut y);
        for i in 0..16 {
            x[i] += y[i] * s2;
        }

        // lm_head (Blood lines 623-635, 752-767). Padded slots beyond vocab
        // duplicate row 0 (Blood's Strip maps out-of-range rows to 0, line
        // 629), which is what lets sample() subtract (n - vocab) * vals[0].
        let vocab = self.vocab as usize;
        let n = 4 * ((vocab + 3) / 4);
        matvec4(
            &w[self.layout.lm_head as usize..],
            &x,
            &mut out.vals[..vocab],
        );
        let mut top = f32::NEG_INFINITY;
        for j in 0..vocab {
            top = top.max(out.vals[j]);
        }
        for j in vocab..n {
            out.vals[j] = out.vals[0];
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
