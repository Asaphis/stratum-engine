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
    /// Whether a fresh chunk of text gets SentencePiece's leading boundary
    /// marker (`▁`). The GGUF flag `tokenizer.ggml.add_space_prefix` says
    /// whether this model was trained with that marker. Gemma 4 sets it to
    /// false, so the marker must not be added.
    add_space_prefix: bool,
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
        // Absent means true: that is the SentencePiece default, and what every
        // model that predates the flag assumes.
        let add_space_prefix = g
            .meta("tokenizer.ggml.add_space_prefix")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        Ok(Self {
            pieces,
            scores,
            types,
            piece_to_id,
            bos,
            eos,
            add_space_prefix,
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
        // SentencePiece's `add_dummy_prefix`: a leading boundary marker records
        // the start of a fresh chunk of text. Whether this model expects it is
        // stated by `tokenizer.ggml.add_space_prefix` — Gemma 4 sets that to
        // false, so adding the marker there feeds the model a token it was
        // never trained on. Text that sits inside a template must not get one
        // either, which is what `encode_body` is for.
        let body = text.replace(' ', "\u{2581}");
        let normalized = if self.add_space_prefix {
            format!("\u{2581}{}", body)
        } else {
            body
        };
        ids.extend(self.encode_normalized(&normalized));
        ids
    }

    /// Whether this model wants a leading boundary marker on fresh text.
    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    /// Longest-match segmentation of already-normalised text, with no BOS.
    fn encode_normalized(&self, normalized: &str) -> Vec<usize> {
        let mut ids = Vec::new();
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

    /// Look up a special or control piece by its literal text.
    pub fn special(&self, piece: &str) -> Option<usize> {
        self.piece_to_id.get(piece).copied()
    }

    /// Encode text with no BOS and no forced leading space marker.
    ///
    /// Used for text that sits inside a template, where the surrounding
    /// markers already supply the separators. Spaces inside the text still
    /// become `\u{2581}`, which is how SentencePiece stores them.
    pub fn encode_body(&self, text: &str) -> Vec<usize> {
        let normalized = text.replace(' ', "\u{2581}");
        self.encode_normalized(&normalized)
    }

    /// Build the prompt an instruction-tuned Gemma 4 model expects.
    ///
    /// The template this model ships uses `<|turn>` / `<turn|>` markers (not
    /// the `<start_of_turn>` / `<end_of_turn>` of Gemma 2 and 3), and opens the
    /// model turn with an empty `thought` channel. Feeding a bare sentence to
    /// an instruction-tuned model degrades it badly, so the wrapper is part of
    /// correct inference, not decoration.
    pub fn chat_prompt(&self, user: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        if let Some(b) = self.bos {
            ids.push(b);
        }
        // Each marker is pushed as its own single special token.
        fn push(ids: &mut Vec<usize>, tok: &Tokenizer, piece: &str) {
            if let Some(id) = tok.special(piece) {
                ids.push(id);
            }
        }
        push(&mut ids, self, "<|turn>");
        ids.extend(self.encode_body("user\n"));
        ids.extend(self.encode_body(user));
        push(&mut ids, self, "<turn|>");
        ids.extend(self.encode_body("\n"));
        push(&mut ids, self, "<|turn>");
        ids.extend(self.encode_body("model\n"));
        push(&mut ids, self, "<|channel>");
        ids.extend(self.encode_body("thought\n"));
        push(&mut ids, self, "<channel|>");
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
        toy_with_prefix(true)
    }

    /// A tiny vocabulary with both the prefixed and unprefixed spellings of
    /// the same word, so the `add_space_prefix` flag decides which one is used.
    fn toy_with_prefix(add_space_prefix: bool) -> Tokenizer {
        // ▁Hello, ▁world, <0x41>, Hello
        let pieces = vec![
            "▁Hello".to_string(),
            "▁world".to_string(),
            "<0x41>".to_string(),
            "Hello".to_string(),
        ];
        let mut piece_to_id = HashMap::new();
        piece_to_id.insert("▁Hello".to_string(), 0);
        piece_to_id.insert("▁world".to_string(), 1);
        piece_to_id.insert("Hello".to_string(), 3);
        let mut byte_pieces = HashMap::new();
        byte_pieces.insert(2usize, 0x41u8);
        Tokenizer {
            pieces,
            scores: vec![0.0; 4],
            types: vec![1, 1, 6, 1],
            piece_to_id,
            bos: None,
            eos: None,
            add_space_prefix,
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
    fn encode_body_skips_dummy_prefix() {
        let t = toy();
        // A fresh chunk of text gets a leading boundary, so it matches ▁Hello.
        assert_eq!(t.encode("Hello"), vec![0]);
        // Text inside a template already has its boundary supplied by the
        // markers, so no prefix is added and it matches the plain spelling.
        assert_eq!(t.encode_body("Hello"), vec![3]);
    }

    #[test]
    fn chat_prompt_uses_gemma4_turn_markers() {
        let mut t = toy();
        t.bos = Some(2);
        for (i, piece) in ["<|turn>", "<turn|>", "<|channel>", "<channel|>"]
            .iter()
            .enumerate()
        {
            t.pieces.push(piece.to_string());
            t.scores.push(0.0);
            t.types.push(3);
            t.piece_to_id.insert(piece.to_string(), 3 + i);
        }
        let ids = t.chat_prompt("Hello world");
        assert_eq!(ids[0], 2, "must open with bos");
        assert_eq!(ids[1], 3, "must open the turn with <|turn>");
        assert!(ids.contains(&4), "user turn must be closed with <turn|>");
        assert!(ids.contains(&5), "model turn must open a <|channel>");
        assert_eq!(*ids.last().unwrap(), 6, "must close with <channel|>");
    }

    #[test]
    fn vocab_size_matches() {
        assert_eq!(toy().vocab_size(), 4);
    }

    #[test]
    fn add_space_prefix_false_omits_the_leading_boundary() {
        // Gemma 4 sets tokenizer.ggml.add_space_prefix = false, so fresh text
        // must be tokenized without SentencePiece's leading boundary marker.
        // "Hello" is id 3, "▁Hello" is id 0.
        let t = toy_with_prefix(false);
        assert!(!t.add_space_prefix());
        assert_eq!(t.encode("Hello"), vec![3], "must not prepend the boundary");
    }

    #[test]
    fn add_space_prefix_true_keeps_the_leading_boundary() {
        // The SentencePiece default: a fresh chunk of text starts with the
        // boundary marker.
        let t = toy_with_prefix(true);
        assert!(t.add_space_prefix());
        assert_eq!(t.encode("Hello"), vec![0], "must prepend the boundary");
    }

    #[test]
    fn add_space_prefix_does_not_change_template_text() {
        // Text inside a template never gets the boundary, whatever the flag.
        // That is the case that produced id 26352 ('▁Hello') instead of 9259
        // ('Hello') in the chat prompt.
        let t = toy_with_prefix(false);
        assert_eq!(t.encode_body("Hello"), vec![3]);
    }
}
