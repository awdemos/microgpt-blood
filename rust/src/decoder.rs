//! Inference pass: packed-weight decoder with a prefix table, fast exp, and
//! unnormalized sampling. Faithful port of microGPT-Blood's `Decoder`, scalar
//! f32 (LLVM vectorizes the inner loops; no nightly SIMD, no unsafe).

use crate::model::Layout;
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

pub struct Decoder {
    vocab: u64,
}

impl Decoder {
    pub fn new(layout: &Layout, w: &[f32]) -> Self {
        todo!()
    }

    /// One token's forward pass; writes `vocab` logits into `out.vals` and the
    /// running max into `out.top`.
    pub fn forward(&mut self, token: u64, pos: u64, out: &mut Logits) {
        todo!()
    }

    /// Sample the next token id from logits at temperature `1/inv_t`.
    pub fn sample(&mut self, logits: &mut Logits, inv_t: f32, rng: &mut Rng) -> u64 {
        todo!()
    }

    /// Generate up to BLOCK_SIZE bytes, stopping at BOS.
    pub fn generate(&mut self, tok: &Tokenizer, inv_t: f32, rng: &mut Rng) -> Vec<u8> {
        todo!()
    }

    /// Decode `n` tokens one at a time; returns tokens per second.
    pub fn throughput(&mut self, n: u64, inv_t: f32, rng: &mut Rng) -> f64 {
        todo!()
    }
}
