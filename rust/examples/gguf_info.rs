//! Print a GGUF checkpoint's metadata: architecture, vocab, tensor table.
//! Usage: gguf_info <file.gguf>
use std::env;
use std::fs::File;
use std::io::BufReader;

use microgpt::gguf;

fn main() {
    let path = env::args().nth(1).expect("usage: gguf_info <file.gguf>");
    let f = File::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let g = gguf::parse(BufReader::new(f)).unwrap_or_else(|e| panic!("parse {path}: {e}"));

    println!("file:       {path}");
    println!("version:    {}", g.version);
    println!("arch:       {}", g.arch().unwrap_or("?"));
    println!("name:       {}", g.model_name().unwrap_or("?"));
    println!("vocab:      {:?}", g.vocab_size());
    println!("tensors:    {}", g.tensors.len());
    println!("data_start: {} (0x{:x})", g.data_start, g.data_start);

    println!("--- interesting kv ---");
    for k in [
        "general.alignment",
        "llama.context_length",
        "qwen3.context_length",
        "llama.rope.dim",
        "qwen3.rope.freq_base",
        "llama.attention.head_count",
        "qwen3.attention.head_count",
        "qwen3.attention.head_count_kv",
        "llama.expert_count",
        "qwen3.expert_count",
        "qwen3.expert_used_count",
    ] {
        if let Some(v) = g.kv.get(k) {
            println!("  {k} = {v}");
        }
    }

    println!("--- tensors (first 28) ---");
    for t in g.tensors.iter().take(28) {
        let dims: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
        println!(
            "{:<46} [{:<14}] {:<6} off={}",
            t.name,
            dims.join("x"),
            gguf::dtype_name(t.dtype),
            t.offset
        );
    }
    if g.tensors.len() > 28 {
        println!("... {} more tensors", g.tensors.len() - 28);
    }
}
