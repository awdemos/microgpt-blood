//! Port of microGPT-Blood's test suite (src/microgpt_tests.blood), one test
//! per Blood test, same fixtures and tolerances.

use microgpt::corpus::Corpus;
use microgpt::decoder::{Decoder, Logits};
use microgpt::math::{fast_exp, fast_exp4};
use microgpt::model::{
    init_params,
    {
        LayerActs, Layout, PosActs, Trainer, ATTN_SCALE, ATTN_SIZE, BLOCK_SIZE, FC_SIZE, HEAD_DIM,
        MLP_DIM, N_EMBD, N_HEAD, N_LAYER,
    },
};
use microgpt::rng::Rng;
use microgpt::tokenizer::Tokenizer;

const TINY: &str = "emma\nolivia\r\n\nava\nisabella\nsophia\nmia\ncharlotte\namelia\n";

struct Fixture {
    corpus: Corpus,
    tok: Tokenizer,
    t: Trainer,
    tokens: Vec<u64>,
}

fn fixture(steps: u64) -> Fixture {
    let mut rng = Rng::new(42);
    let corpus = Corpus::parse(TINY.as_bytes().to_vec());
    let tok = Tokenizer::from_text(&corpus);
    let mut t = Trainer::new(tok.vocab_size(), &mut rng);
    let mut tokens: Vec<u64> = Vec::new();
    for step in 0..steps {
        let d = corpus.docs[(step % corpus.docs.len() as u64) as usize];
        tok.encode(&corpus.text[d.from as usize..d.to as usize], &mut tokens);
        t.step(&tokens, step, steps);
    }
    let first = corpus.docs[0];
    tok.encode(
        &corpus.text[first.from as usize..first.to as usize],
        &mut tokens,
    );
    Fixture {
        corpus,
        tok,
        t,
        tokens,
    }
}

fn slope(f: &mut Fixture, at: u64, size: u64) -> f32 {
    let g = f.t.grads.clone();
    let mut ss = 0.0f32;
    for i in at..at + size {
        let i = i as usize;
        ss += g[i] * g[i];
    }
    let norm = ss.sqrt();
    let before = f.t.weights.clone();
    let h = 0.01f32;
    for i in at..at + size {
        let (i, ii) = (i as usize, i);
        f.t.weights[i] = before[i] + h * g[ii as usize] / norm;
    }
    let up = f.t.loss(&f.tokens);
    for i in at..at + size {
        let i = i as usize;
        f.t.weights[i] = before[i] - h * g[i] / norm;
    }
    let down = f.t.loss(&f.tokens);
    f.t.weights = before;
    (up - down) / (2.0 * h) / norm
}

#[test]
fn shape_constants_match_array_types() {
    let p = PosActs::default();
    assert_eq!(p.x_out.len() as u64, N_EMBD);
    let l = LayerActs::default();
    assert_eq!(l.aw.len() as u64, N_HEAD * BLOCK_SIZE);
    assert_eq!(l.mlp_pre.len() as u64, MLP_DIM);
    assert_eq!(ATTN_SCALE, 1.0 / (HEAD_DIM as f32).sqrt());
    assert_eq!(Layout::new(27).total, 4192);
    assert_eq!(init_params(&Layout::new(27), &mut Rng::new(1)).len(), 4192);
}

#[test]
fn generator_is_xorshift64() {
    let mut r = Rng::new(42);
    assert_eq!(r.next(), 45454805674);
    assert_eq!(r.next(), 11532217803599905471);
    assert_eq!(r.next(), 10021416941527320954);
}

#[test]
fn shuffle_keeps_every_item() {
    let mut r = Rng::new(7);
    let mut xs: Vec<u64> = (0..50).collect();
    r.shuffle(&mut xs);
    assert!(xs[0] != 0 || xs[1] != 1 || xs[2] != 2);
    xs.sort_unstable();
    for (i, x) in xs.iter().enumerate() {
        assert_eq!(*x, i as u64);
    }
}

#[test]
fn blank_lines_and_carriage_returns_are_dropped() {
    let c = Corpus::parse(b"ab\r\n\n\r\ncd".to_vec());
    assert_eq!(c.docs.len(), 2);
    assert_eq!(c.docs[0].from, 0);
    assert_eq!(c.docs[0].to, 2);
    assert_eq!(c.docs[1].from, 7);
    assert_eq!(c.docs[1].to, 9);
}

#[test]
fn encoding_wraps_a_document_in_bos_and_cuts_it_to_one_block() {
    let c = Corpus::parse(b"cab".to_vec());
    let tok = Tokenizer::from_text(&c);
    assert_eq!(tok.vocab_size(), 4);
    let mut out: Vec<u64> = Vec::new();
    tok.encode(b"cab", &mut out);
    assert_eq!(out, vec![3, 2, 0, 1, 3]);
    tok.encode(b"aaaaaaaaaaaaaaa", &mut out);
    assert_eq!(out.len() as u64, BLOCK_SIZE + 1);
    assert_eq!(out[BLOCK_SIZE as usize], 3);
    tok.encode(b"aaaaaaaaaaaaaaaabbbb", &mut out);
    assert_eq!(out.len() as u64, BLOCK_SIZE + 1);
    assert_eq!(out[BLOCK_SIZE as usize], 0);
}

#[test]
fn any_byte_can_be_a_character() {
    let mut bytes: Vec<u8> = Vec::new();
    for b in 0..256u16 {
        if b != 10 && b != 13 {
            bytes.push(b as u8);
        }
    }
    let c = Corpus::parse(bytes);
    let tok = Tokenizer::from_text(&c);
    assert_eq!(tok.vocab_size(), 255);
    let mut rng = Rng::new(1);
    let t = Trainer::new(tok.vocab_size(), &mut rng);
    let mut m = Decoder::new(&t.layout, &t.weights);
    assert!(m.generate(&tok, 1.0, &mut rng).len() as u64 <= BLOCK_SIZE);
}

#[test]
fn fast_exp_is_close_to_exp() {
    for i in 0..200u32 {
        let x = i as f32 * -0.1;
        let ratio = fast_exp(x) / x.exp();
        assert!(ratio > 0.99 && ratio < 1.07, "ratio {ratio} at x={x}");
        assert_eq!(fast_exp4([x; 4])[2], fast_exp(x));
    }
}

#[test]
fn gradients_match_finite_differences_for_every_matrix() {
    let mut f = fixture(60);
    f.t.loss(&f.tokens);
    f.t.backward(&f.tokens);
    let l = f.t.layout;
    let p = l.layer(0);
    assert!((slope(&mut f, 0, l.wpe) - 1.0).abs() < 0.05);
    assert!((slope(&mut f, l.wpe, l.lm_head - l.wpe) - 1.0).abs() < 0.05);
    assert!((slope(&mut f, l.lm_head, l.layers - l.lm_head) - 1.0).abs() < 0.03);
    assert!((slope(&mut f, p.wq, ATTN_SIZE) - 1.0).abs() < 0.1);
    assert!((slope(&mut f, p.wk, ATTN_SIZE) - 1.0).abs() < 0.1);
    assert!((slope(&mut f, p.wv, ATTN_SIZE) - 1.0).abs() < 0.03);
    assert!((slope(&mut f, p.wo, ATTN_SIZE) - 1.0).abs() < 0.03);
    assert!((slope(&mut f, p.fc1, FC_SIZE) - 1.0).abs() < 0.03);
    assert!((slope(&mut f, p.fc2, FC_SIZE) - 1.0).abs() < 0.03);
}

#[test]
fn decoder_logits_match_the_training_forward_pass() {
    let mut f = fixture(200);
    let m = Decoder::new(&f.t.layout, &f.t.weights);
    let vocab = f.tok.vocab_size();
    let mut logits = Logits::default();
    let mut largest = 0.0f32;
    // Decoder::new takes &Layout; forward needs &mut, so rebuild via split borrow.
    let mut m = m;
    for pos in 0..BLOCK_SIZE {
        let token = pos * 7 % vocab;
        f.t.forward(token, pos);
        m.forward(token, pos, &mut logits);
        for i in 0..vocab {
            let want = f.t.logits[pos as usize * vocab as usize + i as usize];
            assert!(
                (logits.vals[i as usize] - want).abs() < 2e-5,
                "pos {pos} i {i}"
            );
            largest = largest.max(want.abs());
        }
    }
    assert!(largest > 1.0);
}

#[test]
fn training_learns() {
    let fresh = fixture(0);
    let trained = fixture(300);
    let mut fresh = fresh;
    let mut trained = trained;
    assert!(fresh.t.loss(&fresh.tokens) > 2.0);
    assert!(trained.t.loss(&trained.tokens) < 1.5);
}

#[test]
fn a_run_prints_its_progress_and_ten_samples() {
    let mut out: Vec<u8> = Vec::new();
    microgpt::app::run(Corpus::parse(TINY.as_bytes().to_vec()), 100, 50, &mut out).unwrap();
    let s = String::from_utf8(out).unwrap();
    assert!(
        s.starts_with("num docs: 8\nvocab size: 15\n"),
        "got: {}",
        &s[..80.min(s.len())]
    );
    assert!(s.contains("step    1 / 100 | loss "));
    assert!(s.contains("step  100 / 100 | loss "));
    assert!(s.contains("\nsample 10: "));
    assert!(s.contains(" tok/sec\n"));
}

#[test]
fn a_missing_or_empty_file_is_an_error_not_a_trap() {
    assert_eq!(
        microgpt::app::main_with(&["/nonexistent/microgpt-test.txt".into()]),
        1
    );
    let path = std::env::temp_dir().join(format!("microgpt-test-{}.txt", std::process::id()));
    std::fs::write(&path, "\n\n").unwrap();
    assert_eq!(
        microgpt::app::main_with(&[path.to_string_lossy().into_owned()]),
        1
    );
    std::fs::remove_file(&path).ok();
}
