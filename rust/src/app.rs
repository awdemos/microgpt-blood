//! Program: train, sample, benchmark. Output format matches microGPT-Blood.

use crate::corpus::Corpus;

pub fn run(
    corpus: Corpus,
    num_steps: u64,
    bench_tokens: u64,
    out: &mut impl std::io::Write,
) -> std::io::Result<()> {
    todo!()
}

/// CLI entry: `microgpt [corpus] [num_steps] [bench_tokens]`, defaults
/// data/names.txt, 20000, 5000000. Returns the process exit code.
pub fn main_with(args: &[String]) -> i32 {
    todo!()
}
