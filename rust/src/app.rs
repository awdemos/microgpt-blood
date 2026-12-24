//! Program: train, sample, benchmark. Output format matches microGPT-Blood.

use crate::corpus::Corpus;
use crate::decoder::Decoder;
use crate::model::{Trainer, BENCH_TOKENS, NUM_STEPS, TEMPERATURE};
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;
use std::io::Write;

pub fn run(
    mut corpus: Corpus,
    num_steps: u64,
    bench_tokens: u64,
    out: &mut impl std::io::Write,
) -> std::io::Result<()> {
    let mut rng = Rng::new(42);
    rng.shuffle(&mut corpus.docs);

    write!(out, "num docs: {}\n", corpus.docs.len())?;
    let tok = Tokenizer::from_text(&corpus);
    write!(out, "vocab size: {}\n", tok.vocab_size())?;
    let mut t = Trainer::new(tok.vocab_size(), &mut rng);
    write!(out, "num params: {}\n", t.weights.len())?;

    let mut tokens: Vec<u64> = Vec::new();
    let mut average: f32 = 3.3;
    for step in 0..num_steps {
        let d = corpus.docs[(step % corpus.docs.len() as u64) as usize];
        tok.encode(&corpus.text[d.from as usize..d.to as usize], &mut tokens);
        let loss = t.step(&tokens, step, num_steps);
        average = average * 0.99 + loss * 0.01;
        let done = step + 1;
        if done % 100 == 0 || step == 0 || done == num_steps {
            write!(
                out,
                "step {done:>4} / {num_steps} | loss {loss:.4}  (avg {average:.4})\n"
            )?;
        }
    }

    write!(out, "\ninference\n")?;
    let mut m = Decoder::new(&t.layout, &t.weights);
    let inv_t = 1.0 / TEMPERATURE;
    for i in 1..=10u64 {
        let bytes = m.generate(&tok, inv_t, &mut rng);
        let name = String::from_utf8_lossy(&bytes);
        write!(out, "sample {i:>2}: {name}\n")?;
    }
    let rate = m.throughput(bench_tokens, inv_t, &mut rng);
    let shown = format!("{:.0}", rate);
    write!(out, "  rust fp32 {shown:>14} tok/sec\n")?;
    Ok(())
}

/// CLI entry: `microgpt [corpus] [num_steps] [bench_tokens]`, defaults
/// data/names.txt, 20000, 5000000. Returns the process exit code.
pub fn main_with(args: &[String]) -> i32 {
    let path = args
        .first()
        .cloned()
        .unwrap_or_else(|| "data/names.txt".to_string());
    let num_steps = args
        .get(1)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(NUM_STEPS);
    let bench_tokens = args
        .get(2)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(BENCH_TOKENS);
    let text = match std::fs::read(&path) {
        Ok(text) => text,
        Err(_) => {
            eprintln!("Cannot use {path}");
            return 1;
        }
    };
    let corpus = Corpus::parse(text);
    if corpus.docs.is_empty() {
        eprintln!("No text in {path}");
        return 1;
    }
    let mut out = std::io::stdout();
    match run(corpus, num_steps, bench_tokens, &mut out) {
        Ok(()) => {
            out.flush().ok();
            0
        }
        Err(_) => {
            eprintln!("Cannot use {path}");
            1
        }
    }
}
