//! Corpus: newline-separated documents as spans into the raw text, as in Blood.

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub from: u64,
    pub to: u64,
}

pub struct Corpus {
    pub text: Vec<u8>,
    pub docs: Vec<Span>,
}

impl Corpus {
    /// Split into documents on '\n', strip trailing '\r', drop empty documents.
    pub fn parse(text: Vec<u8>) -> Self {
        let mut docs: Vec<Span> = Vec::new();
        let mut from = 0u64;
        for i in 0..=text.len() {
            if i == text.len() || text[i] == b'\n' {
                let mut to = i as u64;
                while to > from && text[(to - 1) as usize] == b'\r' {
                    to -= 1;
                }
                if to > from {
                    docs.push(Span { from, to });
                }
                from = i as u64 + 1;
            }
        }
        Corpus { text, docs }
    }
}
