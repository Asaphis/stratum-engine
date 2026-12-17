//! SentencePiece tokenizer read from GGUF metadata.
//!
//! Gemma models ship a SentencePiece vocabulary with byte-fallback pieces. The
//! vocabulary is small enough to hold in memory, so it is loaded once and never
//! streamed.

use crate::gguf::{Gguf, Value};
use std::collections::HashMap;
use std::io;
use std::path::Path;

pub struct Tokenizer {
    pieces: Vec<String>,
    scores: Vec<f32>,
    types: Vec<i32>,
    piece_to_id: HashMap<String, usize>,
    bos: Option<usize>,
    eos: Option<usize>,
    /// id -> raw bytes, used for byte-fallback pieces.
    byte_pieces: HashMap<usize, u8>,
}

impl Tokenizer {
    pub fn from_gguf(path: &Path) -> io::Result<Self> {
        let g = Gguf::open(path)?;

        let vocab = g
            .meta_array("tokenizer.ggml.tokens")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "no tokenizer.ggml.tokens"))?;
        let pieces: Vec<String> = vocab
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();

        let scores = g
            .meta_array("tokenizer.ggml.scores")
            .map(|a| a.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_else(|| vec![0.0; pieces.len()]);

        let types: Vec<i32> = g
            .meta_array("tokenizer.ggml.token_type")
            .map(|a| {
                a.iter()
                    .map(|v| match v {
                        Value::I32(i) => *i,
                        Value::U32(u) => *u as i32,
                        other => other.as_u64().unwrap_or(0) as i32,
                    })
                    .collect()
            })
            .unwrap_or_else(|| vec![0; pieces.len()]);

        let mut piece_to_id = HashMap::with_capacity(pieces.len());
        let mut byte_pieces = HashMap::new();
        for (i, p) in pieces.iter().enumerate() {
            // Type 6 marks a byte-fallback piece like "<0x41>".
            if types.get(i).copied() == Some(6) {
                if let Some(hex) = p.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        byte_pieces.insert(i, b);
                    }
                }
            }
            piece_to_id.entry(p.clone()).or_insert(i);
        }

        let bos = g.meta_u64("tokenizer.ggml.bos_token_id").map(|v| v as usize);
        let eos = g.meta_u64("tokenizer.ggml.eos_token_id").map(|v| v as usize);

        Ok(Self {
            pieces,
            scores,
            types,
            piece_to_id,
            bos,
            eos,
            byte_pieces,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn bos(&self) -> Option<usize> {
        self.bos
    }

    pub fn eos(&self) -> Option<usize> {
        self.eos
    }

    /// Longest-match encoding with byte fallback.
    ///
    /// SentencePiece scores would give better segmentation, but longest match
    /// is deterministic, dependency-free, and correct enough to exercise the
    /// engine. Scoring is a later refinement.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        if let Some(b) = self.bos {
            ids.push(b);
        }
        // SentencePiece replaces spaces with U+2581.
        let normalized = format!("\u{2581}{}", text.replace(' ', "\u{2581}"));
        let chars: Vec<char> = normalized.chars().collect();
        let mut i = 0usize;

        while i < chars.len() {
            let mut best: Option<(usize, usize)> = None; // (len_chars, id)
            let max_len = (chars.len() - i).min(32);
            for len in (1..=max_len).rev() {
                let cand: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self.piece_to_id.get(&cand) {
                    best = Some((len, id));
                    break;
                }
            }
            match best {
                Some((len, id)) => {
                    ids.push(id);
                    i += len;
                }
                None => {
                    // Byte fallback: one piece per UTF-8 byte of this character.
                    let mut buf = [0u8; 4];
                    for b in chars[i].encode_utf8(&mut buf).as_bytes() {
                        if let Some((&id, _)) = self.byte_pieces.iter().find(|(_, v)| *v == b) {
                            ids.push(id);
                        }
                    }
                    i += 1;
                }
            }
        }
        ids
    }

    /// Concatenate pieces back into text.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if Some(id) == self.bos || Some(id) == self.eos {
                continue;
            }
            if let Some(b) = self.byte_pieces.get(&id) {
                bytes.push(*b);
                continue;
            }
            if let Some(p) = self.pieces.get(id) {
                // Skip control and unknown pieces in output.
                if matches!(self.types.get(id).copied(), Some(2) | Some(3)) {
                    continue;
                }
                for ch in p.chars() {
                    if ch == '\u{2581}' {
                        bytes.push(b' ');
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn scores(&self) -> &[f32] {
        &self.scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Tokenizer {
        // ▁Hello, ▁world, <0x41>
        let pieces = vec!["▁Hello".to_string(), "▁world".to_string(), "<0x41>".to_string()];
        let mut piece_to_id = HashMap::new();
        piece_to_id.insert("▁Hello".to_string(), 0);
        piece_to_id.insert("▁world".to_string(), 1);
        let mut byte_pieces = HashMap::new();
        byte_pieces.insert(2usize, 0x41u8);
        Tokenizer {
            pieces,
            scores: vec![0.0; 3],
            types: vec![1, 1, 6],
            piece_to_id,
            bos: None,
            eos: None,
            byte_pieces,
        }
    }

    #[test]
    fn longest_match_wins() {
        let t = toy();
        assert_eq!(t.encode("Hello world"), vec![0, 1]);
    }

    #[test]
    fn unknown_char_uses_byte_fallback() {
        let t = toy();
        // "A" is not a piece; it must fall back to its byte id.
        assert_eq!(t.encode("A"), vec![2]);
    }

    #[test]
    fn decode_roundtrips_spaces() {
        let t = toy();
        assert_eq!(t.decode(&[0, 1]), " Hello world");
    }

    #[test]
    fn decode_handles_byte_pieces() {
        let t = toy();
        assert_eq!(t.decode(&[2]), "A");
    }

    #[test]
    fn vocab_size_matches() {
        assert_eq!(toy().vocab_size(), 3);
    }
}
