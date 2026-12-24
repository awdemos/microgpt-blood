//! Inference pass: packed-weight decoder with a prefix table, fast exp, and
//! unnormalized sampling. Faithful port of microGPT-Blood's `Decoder`, scalar
//! f32 (LLVM vectorizes the inner loops; no nightly SIMD, no unsafe).
//!
//! Blood packs weights into interleaved SIMD Tiles/Strips (microgpt.blood
//! lines 525-635): `Tile.pack` permutes rows by INTERLEAVED/IN_ORDER so one
//! 16-wide vector op covers all 4 heads at once (SIMD lane j of `score4` is
//! exactly head j's 4-dim dot product), and `Strip` stores lm_head rows in
//! 4-lane groups. This port keeps plain row-major weights and scalar loops;
//! the math is identical and re-packing is a documented follow-up
//! optimization.

use std::time::Instant;

use crate::math::{fast_exp, fast_exp4};
use crate::model::{Layout, ATTN_SCALE, BLOCK_SIZE, HEAD_DIM, MLP_DIM, N_EMBD, N_HEAD, N_LAYER};
use crate::rng::Rng;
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
    prefixes: Vec<Prefix>,
    keys: Vec<[f32; 16]>,
    vals: Vec<[f32; 16]>,
}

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

/// Row-major matvec, identical op order to Trainer::matvec.
fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    let nin = x.len();
    for r in 0..out.len() {
        let mut s = 0.0f32;
        for i in 0..nin {
            s += w[r * nin + i] * x[i];
        }
        out[r] = s;
    }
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
                matvec(&w[l0.wq as usize..], &xn, &mut q);
                matvec(&w[l0.wk as usize..], &xn, &mut k);
                matvec(&w[l0.wv as usize..], &xn, &mut v);
                prefixes.push(Prefix { x_in, q, k, v });
            }
        }
        Decoder {
            vocab: layout.vocab,
            layout: *layout,
            w: w.to_vec(),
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
        // Per-head attention in Trainer::forward's exact op order. Blood's
        // decoder does this with one 16-wide score vector whose lane j is
        // head j (INTERLEAVED packing), so the two agree.
        for h in 0..N_HEAD as usize {
            let hs = h * HEAD_DIM as usize;
            let mut scores = [0.0f32; BLOCK_SIZE as usize];
            let mut mx = f32::NEG_INFINITY;
            for i in 0..=pos {
                let mut s = 0.0f32;
                for d in 0..HEAD_DIM as usize {
                    s += p.q[hs + d] * self.keys[i][hs + d];
                }
                s *= ATTN_SCALE;
                scores[i] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f32;
            let mut exps = [0.0f32; BLOCK_SIZE as usize];
            for i in 0..=pos {
                let e = fast_exp(scores[i] - mx);
                exps[i] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for i in 0..=pos {
                let a = exps[i] * inv;
                for d in 0..HEAD_DIM as usize {
                    attn_out[hs + d] += a * self.vals[i][hs + d];
                }
            }
        }

        let l0 = self.layout.layer(0);
        let w = &self.w;
        // wo matvec + attention residual.
        let mut x = [0.0f32; 16];
        matvec(&w[l0.wo as usize..], &attn_out, &mut x);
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
        for r in 0..MLP_DIM as usize {
            let mut acc = 0.0f32;
            for c in 0..N_EMBD as usize {
                acc += w[l0.fc1 as usize + r * N_EMBD as usize + c] * x[c];
            }
            post[r] = if acc > 0.0 { acc * acc } else { 0.0 };
        }
        let s2 = s * s;
        let mut y = [0.0f32; 16];
        matvec(&w[l0.fc2 as usize..], &post, &mut y);
        for i in 0..16 {
            x[i] += y[i] * s2;
        }

        // lm_head (Blood lines 623-635, 752-767). Padded slots beyond vocab
        // duplicate row 0 (Blood's Strip packs `else { 0 }` -> row 0), which
        // is what lets sample() subtract (n - vocab) * vals[0] for the
        // padding mass.
        let vocab = self.vocab as usize;
        let n = 4 * ((vocab + 3) / 4);
        let mut top = f32::NEG_INFINITY;
        for r in 0..vocab {
            let mut acc = 0.0f32;
            let row = self.layout.lm_head as usize + r * N_EMBD as usize;
            for c in 0..N_EMBD as usize {
                acc += w[row + c] * x[c];
            }
            out.vals[r] = acc;
            if acc > top {
                top = acc;
            }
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
        let mut sum = 0.0f32;
        let mut i = 0;
        while i < n {
            let e = fast_exp4([
                logits.vals[i] * inv_t - v_mx,
                logits.vals[i + 1] * inv_t - v_mx,
                logits.vals[i + 2] * inv_t - v_mx,
                logits.vals[i + 3] * inv_t - v_mx,
            ]);
            logits.vals[i] = e[0];
            logits.vals[i + 1] = e[1];
            logits.vals[i + 2] = e[2];
            logits.vals[i + 3] = e[3];
            sum += e[0] + e[1] + e[2] + e[3];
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
