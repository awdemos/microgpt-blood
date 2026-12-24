//! Byte-level tokenizer: every byte that appears is a character, plus a BOS id.

use crate::corpus::Corpus;
use crate::model::BLOCK_SIZE;

pub struct Tokenizer {
    ids: [u64; 256],
    chars: Vec<u8>,
}

impl Tokenizer {
    pub fn from_text(c: &Corpus) -> Self {
        let mut seen = [false; 256];
        for d in &c.docs {
            for &b in &c.text[d.from as usize..d.to as usize] {
                seen[b as usize] = true;
            }
        }
        let mut ids = [0u64; 256];
        let mut chars: Vec<u8> = Vec::new();
        for b in 0..256u64 {
            if seen[b as usize] {
                ids[b as usize] = chars.len() as u64;
                chars.push(b as u8);
            }
        }
        Tokenizer { ids, chars }
    }

    /// BOS token id: one past the last character id.
    pub fn bos(&self) -> u64 {
        self.chars.len() as u64
    }

    pub fn vocab_size(&self) -> u64 {
        self.chars.len() as u64 + 1
    }

    pub fn id(&self, b: u8) -> u64 {
        self.ids[b as usize]
    }

    pub fn char(&self, id: u64) -> u8 {
        self.chars[id as usize]
    }

    /// Encode one document: BOS, then bytes up to BLOCK_SIZE, then a closing
    /// BOS when the document fit. Truncated documents get no closing BOS.
    pub fn encode(&self, doc: &[u8], out: &mut Vec<u64>) {
        out.clear();
        out.push(self.bos());
        for &b in doc {
            if out.len() as u64 > BLOCK_SIZE {
                return;
            }
            out.push(self.id(b));
        }
        if out.len() as u64 <= BLOCK_SIZE {
            out.push(self.bos());
        }
    }
}
