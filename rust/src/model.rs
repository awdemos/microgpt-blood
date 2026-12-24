//! Training pass: flat parameter layout, forward with cached K/V, backprop,
//! gradient clipping, Adam with cosine-decayed LR. Faithful port of
//! microGPT-Blood's `Trainer`.

use crate::math::fast_exp;
use crate::rng::Rng;

pub const N_EMBD: u64 = 16;
pub const N_HEAD: u64 = 4;
pub const N_LAYER: u64 = 1;
pub const BLOCK_SIZE: u64 = 16;
pub const HEAD_DIM: u64 = N_EMBD / N_HEAD;
pub const MLP_DIM: u64 = 4 * N_EMBD;

pub const ATTN_SCALE: f32 = 0.5;

pub const NUM_STEPS: u64 = 20000;
pub const BENCH_TOKENS: u64 = 5000000;
pub const TEMPERATURE: f32 = 0.5;

pub const ATTN_SIZE: u64 = N_EMBD * N_EMBD;
pub const FC_SIZE: u64 = MLP_DIM * N_EMBD;
pub const LAYER_SIZE: u64 = 4 * ATTN_SIZE + 2 * FC_SIZE;

pub fn init_params(layout: &Layout, rng: &mut Rng) -> Vec<f32> {
    let mut w: Vec<f32> = Vec::with_capacity(layout.total as usize);
    for _ in 0..layout.layers {
        w.push(rng.gauss(0.02));
    }
    for _ in 0..N_LAYER {
        for _ in 0..3 * ATTN_SIZE {
            w.push(rng.gauss(0.02));
        }
        for _ in 0..ATTN_SIZE {
            w.push(rng.gauss(0.0));
        }
        for _ in 0..FC_SIZE {
            w.push(rng.gauss(0.02));
        }
        for _ in 0..FC_SIZE {
            w.push(rng.gauss(0.0));
        }
    }
    w
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub vocab: u64,
    pub wpe: u64,
    pub lm_head: u64,
    pub layers: u64,
    pub total: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct LayerLayout {
    pub wq: u64,
    pub wk: u64,
    pub wv: u64,
    pub wo: u64,
    pub fc1: u64,
    pub fc2: u64,
}

impl Layout {
    pub fn new(vocab: u64) -> Self {
        let embed = vocab * N_EMBD;
        let lm_head = embed + BLOCK_SIZE * N_EMBD;
        let layers = lm_head + embed;
        Layout {
            vocab,
            wpe: embed,
            lm_head,
            layers,
            total: layers + N_LAYER * LAYER_SIZE,
        }
    }

    pub fn layer(&self, li: u64) -> LayerLayout {
        let wq = self.layers + li * LAYER_SIZE;
        let fc1 = wq + 4 * ATTN_SIZE;
        LayerLayout {
            wq,
            wk: wq + ATTN_SIZE,
            wv: wq + 2 * ATTN_SIZE,
            wo: wq + 3 * ATTN_SIZE,
            fc1,
            fc2: fc1 + FC_SIZE,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PosActs {
    pub x_embed: [f32; 16],
    pub scale_init: f32,
    pub x_out: [f32; 16],
}

#[derive(Clone, Copy, Debug)]
pub struct LayerActs {
    pub x_in: [f32; 16],
    pub xn_attn: [f32; 16],
    pub scale_attn: f32,
    pub q: [f32; 16],
    pub aw: [f32; 64],
    pub attn_out: [f32; 16],
    pub x_mid: [f32; 16],
    pub xn_mlp: [f32; 16],
    pub scale_mlp: f32,
    pub mlp_pre: [f32; 64],
    pub mlp_post: [f32; 64],
}

impl Default for LayerActs {
    fn default() -> Self {
        Self {
            x_in: [0.0; 16],
            xn_attn: [0.0; 16],
            scale_attn: 0.0,
            q: [0.0; 16],
            aw: [0.0; 64],
            attn_out: [0.0; 16],
            x_mid: [0.0; 16],
            xn_mlp: [0.0; 16],
            scale_mlp: 0.0,
            mlp_pre: [0.0; 64],
            mlp_post: [0.0; 64],
        }
    }
}

pub struct Trainer {
    pub layout: Layout,
    pub weights: Vec<f32>,
    pub grads: Vec<f32>,
    adam_m: Vec<f32>,
    adam_v: Vec<f32>,
    keys: Vec<f32>,
    vals: Vec<f32>,
    d_keys: Vec<f32>,
    d_vals: Vec<f32>,
    pos_acts: Vec<PosActs>,
    layer_acts: Vec<LayerActs>,
    pub logits: Vec<f32>,
    probs: Vec<f32>,
    d_logits: Vec<f32>,
}

impl Trainer {
    pub fn new(vocab: u64, rng: &mut Rng) -> Self {
        let layout = Layout::new(vocab);
        let total = layout.total as usize;
        let kv = (N_LAYER * BLOCK_SIZE * N_EMBD) as usize;
        let logits_len = BLOCK_SIZE as usize * vocab as usize;
        Trainer {
            layout,
            weights: init_params(&layout, rng),
            grads: vec![0.0; total],
            adam_m: vec![0.0; total],
            adam_v: vec![0.0; total],
            keys: vec![0.0; kv],
            vals: vec![0.0; kv],
            d_keys: vec![0.0; kv],
            d_vals: vec![0.0; kv],
            pos_acts: vec![PosActs::default(); BLOCK_SIZE as usize],
            layer_acts: vec![LayerActs::default(); (BLOCK_SIZE * N_LAYER) as usize],
            logits: vec![0.0; logits_len],
            probs: vec![0.0; logits_len],
            d_logits: vec![0.0; vocab as usize],
        }
    }

    /// One position's forward pass, storing activations for backprop.
    pub fn forward(&mut self, token: u64, pos: u64) {
        let l = self.layout;
        let w = &self.weights;
        let (token, pos) = (token as usize, pos as usize);

        let mut x = [0.0f32; 16];
        for i in 0..16 {
            x[i] = w[token * 16 + i] + w[l.wpe as usize + pos * 16 + i];
        }
        let mut xn = [0.0f32; 16];
        {
            let pa = &mut self.pos_acts[pos];
            pa.x_embed = x;
            pa.scale_init = rmsnorm(&x, &mut xn);
        }
        x = xn;

        for li in 0..N_LAYER {
            let p = l.layer(li);
            let mut a = LayerActs::default();
            a.x_in = x;
            a.scale_attn = rmsnorm(&x, &mut a.xn_attn);

            let mut k = [0.0f32; 16];
            let mut v = [0.0f32; 16];
            matvec(&w[p.wq as usize..], &a.xn_attn, &mut a.q);
            matvec(&w[p.wk as usize..], &a.xn_attn, &mut k);
            matvec(&w[p.wv as usize..], &a.xn_attn, &mut v);
            let base = (li * BLOCK_SIZE) as usize;
            for i in 0..16 {
                self.keys[base + pos * 16 + i] = k[i];
                self.vals[base + pos * 16 + i] = v[i];
            }

            for h in 0..N_HEAD {
                let hs = (h * HEAD_DIM) as usize;
                let row = (h * BLOCK_SIZE) as usize;
                let mut mx = f32::NEG_INFINITY;
                for i in 0..=pos {
                    let s =
                        dot(&a.q[hs..hs + 4], &self.keys[base + i * 16 + hs..][..4]) * ATTN_SCALE;
                    a.aw[row + i] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for i in 0..=pos {
                    let e = fast_exp(a.aw[row + i] - mx);
                    a.aw[row + i] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for i in 0..=pos {
                    a.aw[row + i] *= inv;
                    axpy(
                        &mut a.attn_out[hs..hs + 4],
                        a.aw[row + i],
                        &self.vals[base + i * 16 + hs..][..4],
                    );
                }
            }

            matvec(&w[p.wo as usize..], &a.attn_out, &mut x);
            for i in 0..16 {
                x[i] += a.x_in[i];
            }
            a.x_mid = x;

            a.scale_mlp = rmsnorm(&x, &mut a.xn_mlp);
            matvec(&w[p.fc1 as usize..], &a.xn_mlp, &mut a.mlp_pre);
            for i in 0..MLP_DIM as usize {
                let h = a.mlp_pre[i];
                a.mlp_post[i] = if h > 0.0 { h * h } else { 0.0 };
            }
            matvec(&w[p.fc2 as usize..], &a.mlp_post, &mut x);
            for i in 0..16 {
                x[i] += a.x_mid[i];
            }
            self.layer_acts[pos * N_LAYER as usize + li as usize] = a;
        }

        self.pos_acts[pos].x_out = x;
        let vocab = l.vocab as usize;
        matvec(
            &w[l.lm_head as usize..],
            &x,
            &mut self.logits[pos * vocab..(pos + 1) * vocab],
        );
    }

    /// Mean cross-entropy loss over the document (last token predicted at each
    /// of the first n positions).
    pub fn loss(&mut self, tokens: &[u64]) -> f32 {
        let n = tokens.len() - 1;
        let vocab = self.layout.vocab as usize;
        let mut total = 0.0f32;
        for pos in 0..n {
            self.forward(tokens[pos], pos as u64);
            let from = pos * vocab;
            let mut mx = self.logits[from];
            for i in from..from + vocab {
                mx = mx.max(self.logits[i]);
            }
            let mut sum = 0.0f32;
            for i in from..from + vocab {
                self.probs[i] = (self.logits[i] - mx).exp();
                sum += self.probs[i];
            }
            let inv = 1.0 / sum;
            for i in from..from + vocab {
                self.probs[i] *= inv;
            }
            total -= (self.probs[from + tokens[pos + 1] as usize] + 1e-30).ln();
        }
        total / n as f32
    }

    pub fn backward(&mut self, tokens: &[u64]) {
        let l = self.layout;
        let n = tokens.len() - 1;
        let inv_n = 1.0 / n as f32;
        let vocab = l.vocab as usize;
        for x in self.d_keys.iter_mut() {
            *x = 0.0;
        }
        for x in self.d_vals.iter_mut() {
            *x = 0.0;
        }

        for back in 0..n {
            let pos = n - 1 - back;
            for i in 0..vocab {
                let hit = if i as u64 == tokens[pos + 1] {
                    1.0
                } else {
                    0.0
                };
                self.d_logits[i] = (self.probs[pos * vocab + i] - hit) * inv_n;
            }
            let (x_embed, scale_init, x_out) = {
                let at = &self.pos_acts[pos];
                (at.x_embed, at.scale_init, at.x_out)
            };
            let mut dx = [0.0f32; 16];
            matvec_bwd(
                &self.weights,
                &mut self.grads,
                l.lm_head as usize,
                &x_out,
                &self.d_logits,
                &mut dx,
            );

            for up in 0..N_LAYER {
                let li = N_LAYER - 1 - up;
                let p = l.layer(li);
                let a = self.layer_acts[pos * N_LAYER as usize + li as usize];

                let mut d_h = [0.0f32; 64];
                matvec_bwd(
                    &self.weights,
                    &mut self.grads,
                    p.fc2 as usize,
                    &a.mlp_post,
                    &dx,
                    &mut d_h,
                );
                for i in 0..MLP_DIM as usize {
                    let h = a.mlp_pre[i];
                    d_h[i] = if h > 0.0 { 2.0 * h * d_h[i] } else { 0.0 };
                }
                let mut d_xn = [0.0f32; 16];
                matvec_bwd(
                    &self.weights,
                    &mut self.grads,
                    p.fc1 as usize,
                    &a.xn_mlp,
                    &d_h,
                    &mut d_xn,
                );
                rmsnorm_bwd(&a.x_mid, a.scale_mlp, &d_xn, &mut dx);

                let mut d_ao = [0.0f32; 16];
                matvec_bwd(
                    &self.weights,
                    &mut self.grads,
                    p.wo as usize,
                    &a.attn_out,
                    &dx,
                    &mut d_ao,
                );

                let mut d_q = [0.0f32; 16];
                let base = (li * BLOCK_SIZE) as usize;
                for h in 0..N_HEAD {
                    let hs = (h * HEAD_DIM) as usize;
                    let row = (h * BLOCK_SIZE) as usize;
                    let mut d_aw = [0.0f32; 16];
                    let mut dot_sum = 0.0f32;
                    for i in 0..=pos {
                        let kv = base + i * 16 + hs;
                        d_aw[i] = dot(&d_ao[hs..hs + 4], &self.vals[kv..kv + 4]);
                        dot_sum += d_aw[i] * a.aw[row + i];
                        axpy(
                            &mut self.d_vals[kv..kv + 4],
                            a.aw[row + i],
                            &d_ao[hs..hs + 4],
                        );
                    }
                    for i in 0..=pos {
                        let kv = base + i * 16 + hs;
                        let d_score = a.aw[row + i] * (d_aw[i] - dot_sum) * ATTN_SCALE;
                        axpy(&mut d_q[hs..hs + 4], d_score, &self.keys[kv..kv + 4]);
                        axpy(&mut self.d_keys[kv..kv + 4], d_score, &a.q[hs..hs + 4]);
                    }
                }

                let here = base + pos * 16;
                let mut d_xa = [0.0f32; 16];
                matvec_bwd(
                    &self.weights,
                    &mut self.grads,
                    p.wq as usize,
                    &a.xn_attn,
                    &d_q,
                    &mut d_xa,
                );
                matvec_bwd(
                    &self.weights,
                    &mut self.grads,
                    p.wk as usize,
                    &a.xn_attn,
                    &self.d_keys[here..here + 16],
                    &mut d_xa,
                );
                matvec_bwd(
                    &self.weights,
                    &mut self.grads,
                    p.wv as usize,
                    &a.xn_attn,
                    &self.d_vals[here..here + 16],
                    &mut d_xa,
                );
                rmsnorm_bwd(&a.x_in, a.scale_attn, &d_xa, &mut dx);
            }

            let mut d_embed = [0.0f32; 16];
            rmsnorm_bwd(&x_embed, scale_init, &dx, &mut d_embed);
            axpy_scaled(&mut self.grads, tokens[pos] as usize * 16, 1.0, &d_embed);
            axpy_scaled(&mut self.grads, l.wpe as usize + pos * 16, 1.0, &d_embed);
        }
    }

    /// Global-norm clip to 1.0.
    pub fn clip_grads(&mut self) {
        let mut ss = 0.0f32;
        for &g in &self.grads {
            ss += g * g;
        }
        let norm = ss.sqrt();
        if norm > 1.0 {
            let scale = 1.0 / norm;
            for g in self.grads.iter_mut() {
                *g *= scale;
            }
        }
    }

    pub fn adam_step(&mut self, step: u64, lr: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let done = (step + 1) as f32;
        let fix1 = 1.0 - b1.powf(done);
        let fix2 = 1.0 - b2.powf(done);
        let eps = 1e-8f32;
        for i in 0..self.weights.len() {
            let g = self.grads[i];
            let m = b1 * self.adam_m[i] + (1.0 - b1) * g;
            let v = b2 * self.adam_v[i] + (1.0 - b2) * g * g;
            self.weights[i] -= lr * (m / fix1) / ((v / fix2).sqrt() + eps);
            self.adam_m[i] = m;
            self.adam_v[i] = v;
            self.grads[i] = 0.0;
        }
    }

    /// loss -> backward -> clip -> adam, with cosine LR decay.
    pub fn step(&mut self, tokens: &[u64], step: u64, num_steps: u64) -> f32 {
        let loss = self.loss(tokens);
        self.backward(tokens);
        self.clip_grads();
        let progress = step as f32 / num_steps as f32;
        let lr = 3e-3 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        self.adam_step(step, lr);
        loss
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn axpy(y: &mut [f32], s: f32, x: &[f32]) {
    for i in 0..y.len() {
        y[i] += s * x[i];
    }
}

fn axpy_scaled(y: &mut [f32], yi: usize, s: f32, x: &[f32]) {
    for i in 0..x.len() {
        y[yi + i] += s * x[i];
    }
}

fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    let nin = x.len();
    for r in 0..out.len() {
        out[r] = dot(&w[r * nin..(r + 1) * nin], x);
    }
}

fn matvec_bwd(w: &[f32], dw: &mut [f32], at: usize, x: &[f32], dout: &[f32], dx: &mut [f32]) {
    let nin = x.len();
    for r in 0..dout.len() {
        axpy_scaled(dx, 0, dout[r], &w[at + r * nin..at + (r + 1) * nin]);
        axpy_scaled(&mut dw[at + r * nin..at + (r + 1) * nin], 0, dout[r], x);
    }
}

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

fn rmsnorm_bwd(x: &[f32; 16], scale: f32, dout: &[f32; 16], dx: &mut [f32; 16]) {
    let d = dot(x, dout);
    let coeff = scale * scale * scale / 16.0 * d;
    for i in 0..16 {
        dx[i] += scale * dout[i] - coeff * x[i];
    }
}
