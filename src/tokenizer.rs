//! Tokenizers read from GGUF metadata: SentencePiece and byte-level BPE.
//!
//! Gemma models ship a SentencePiece vocabulary with byte-fallback pieces.
//! Llama 3-family models ship a GPT-2-style byte-level BPE vocabulary with
//! merge rules instead — a different algorithm, selected by
//! `tokenizer.ggml.model`. Both are loaded once into memory and never
//! streamed.

use crate::gguf::{Gguf, Value};
use std::collections::HashMap;
use std::io;
use std::path::Path;

pub struct Tokenizer {
    pieces: Vec<String>,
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
    /// Byte-level BPE state, present when `tokenizer.ggml.model` is a
    /// GPT-2-family tokenizer.
    bpe: Option<Bpe>,
    /// Extra ids that end generation, beyond `eos` — Llama 3 instruct models
    /// emit `<|eot_id|>` to close a turn.
    stop_extra: Vec<usize>,
}

/// Byte-level BPE: merge rules plus the inverse of the GPT-2 byte alphabet.
struct Bpe {
    /// (left, right) -> merge rank; lower merges first.
    merges: HashMap<(String, String), u64>,
    /// Unicode char -> original byte, inverse of the byte alphabet.
    byte_decoder: HashMap<char, u8>,
}

/// GPT-2's byte-to-unicode alphabet: printable bytes map to themselves, the
/// rest to code points 256 and up, so any byte sequence is valid text.
fn byte_encoder() -> &'static [char; 256] {
    static TABLE: std::sync::OnceLock<[char; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = ['\0'; 256];
        let mut next = 256u32;
        for b in 0..=255u8 {
            let c = b as char;
            if ('!'..='~').contains(&c)
                || ('\u{a1}'..='\u{ac}').contains(&c)
                || ('\u{ae}'..='\u{ff}').contains(&c)
            {
                table[b as usize] = c;
            } else {
                table[b as usize] = char::from_u32(next).expect("code points 256..311 exist");
                next += 1;
            }
        }
        table
    })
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

        let family = g.meta_str("tokenizer.ggml.model").unwrap_or("").to_string();
        let bpe = if family == "gpt2" || family == "bpe" {
            Some(Self::build_bpe(&g)?)
        } else {
            None
        };
        // Llama 3 instruct models close a turn with <|eot_id|>, which is not
        // always the declared eos; both must stop generation.
        let stop_extra: Vec<usize> = pieces
            .iter()
            .enumerate()
            .filter(|(_, p)| p.as_str() == "<|eot_id|>")
            .map(|(i, _)| i)
            .collect();

        Ok(Self {
            pieces,
            types,
            piece_to_id,
            bos,
            eos,
            add_space_prefix,
            byte_pieces,
            bpe,
            stop_extra,
        })
    }

    /// Load the merge rules of a GPT-2-family tokenizer.
    fn build_bpe(g: &Gguf) -> io::Result<Bpe> {
        let arr = g
            .meta_array("tokenizer.ggml.merges")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "no tokenizer.ggml.merges"))?;
        let mut merges = HashMap::with_capacity(arr.len());
        for (rank, v) in arr.iter().enumerate() {
            let pair = match v {
                Value::String(s) => match s.split_once(' ') {
                    Some((a, b)) => (a.to_string(), b.to_string()),
                    None => continue,
                },
                Value::Array(parts) if parts.len() == 2 => {
                    let a = parts[0].as_str().unwrap_or_default().to_string();
                    let b = parts[1].as_str().unwrap_or_default().to_string();
                    (a, b)
                }
                _ => continue,
            };
            merges.insert(pair, rank as u64);
        }
        let encoder = byte_encoder();
        let byte_decoder: HashMap<char, u8> = (0..=255u8)
            .map(|b| (encoder[b as usize], b))
            .collect();
        Ok(Bpe {
            merges,
            byte_decoder,
        })
    }

    /// Whether generation should stop after this id.
    /// Number of vocabulary pieces; two llama-family models can only
    /// speculate for each other when they share it.
    pub fn pieces_len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_stop(&self, id: usize) -> bool {
        Some(id) == self.eos || self.stop_extra.contains(&id)
    }

    /// Whether this tokenizer is byte-level BPE (the Llama 3 family).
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
        if let Some(bpe) = &self.bpe {
            ids.extend(self.encode_bpe(bpe, text));
            return ids;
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

    /// Byte-level BPE encode: special tokens pass through whole, the rest is
    /// pre-tokenized the way GPT-2 does, byte-encoded, then merged by rank.
    fn encode_bpe(&self, bpe: &Bpe, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        for seg in split_specials(text, &self.piece_to_id) {
            match seg {
                Segment::Special(id) => ids.push(id),
                Segment::Text(t) => {
                    for tok in pretokenize(&t) {
                        self.bpe_push(bpe, &tok, &mut ids);
                    }
                }
            }
        }
        ids
    }

    /// BPE one pre-token: byte-encode it, merge by lowest rank until nothing
    /// merges, then map the parts to vocabulary ids.
    fn bpe_push(&self, bpe: &Bpe, tok: &str, ids: &mut Vec<usize>) {
        let encoder = byte_encoder();
        let mut parts: Vec<String> = tok
            .bytes()
            .map(|b| encoder[b as usize].to_string())
            .collect();
        loop {
            let mut best: Option<(u64, usize)> = None;
            for w in 0..parts.len().saturating_sub(1) {
                if let Some(&rank) = bpe.merges.get(&(parts[w].clone(), parts[w + 1].clone())) {
                    if best.map_or(true, |(b, _)| rank < b) {
                        best = Some((rank, w));
                    }
                }
            }
            let Some((_, w)) = best else { break };
            let merged = format!("{}{}", parts[w], parts[w + 1]);
            parts[w] = merged;
            parts.remove(w + 1);
        }
        for part in parts {
            match self.piece_to_id.get(&part) {
                Some(&id) => ids.push(id),
                None => {
                    // A merge chain that never happens in training data:
                    // degrade to single characters rather than dropping text.
                    for c in part.chars() {
                        if let Some(&id) = self.piece_to_id.get(&c.to_string()) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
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

    /// Build the prompt an instruction-tuned model expects.
    ///
    /// The wrapper is chosen by the turn markers present in the model's own
    /// vocabulary: Qwen's ChatML (`<|im_start|>`), Llama 3's header pairs
    /// (`<|start_header_id|>`), or the Gemma 4 `<|turn>` channels. Feeding a
    /// bare sentence to an instruction-tuned model makes it continue the text
    /// like a document instead of answering, so the wrapper is part of
    /// correct inference, not decoration.
    pub fn chat_prompt(&self, user: &str) -> Vec<usize> {
        // DeepSeek-R1 family (including the Llama distills): the model is
        // trained on `<｜User｜>…<｜Assistant｜>` even though its vocab also
        // carries the llama-3 header tokens, which would push it into a
        // degenerate pad/newline loop.
        if self.special("<｜User｜>").is_some() {
            return self.encode(&format!("<｜User｜>{user}<｜Assistant｜>"));
        }
        if self.special("<|im_start|>").is_some() {
            return self.encode(&format!(
                "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            ));
        }
        if self.special("<|start_header_id|>").is_some() {
            return self.encode(&format!(
                "<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\n"
            ));
        }
        if self.special("<|turn>").is_some() {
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
            return ids;
        }
        self.encode(user)
    }

    /// Concatenate pieces back into text.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if Some(id) == self.bos || Some(id) == self.eos || self.stop_extra.contains(&id) {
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
                    if let Some(bpe) = &self.bpe {
                        match bpe.byte_decoder.get(&ch) {
                            Some(b) => bytes.push(*b),
                            None => {
                                let mut buf = [0u8; 4];
                                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    } else if ch == '\u{2581}' {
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
}

/// One scanned piece of input text: a whole special token, or raw text.
enum Segment {
    Special(usize),
    Text(String),
}

/// Split on `<|...|>` and `<｜...｜>` markers that exist as vocabulary
/// pieces; everything else stays raw text. A `<` that does not close or
/// match a piece is kept as text so no input is ever lost.
fn split_specials(text: &str, piece_to_id: &HashMap<String, usize>) -> Vec<Segment> {
    let is_pipe = |c: char| c == '|' || c == '｜';
    let mut out = Vec::new();
    let mut plain = String::new();
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == '<' && bytes.get(i + 1).copied().map(is_pipe).unwrap_or(false) {
            if let Some(end) = (i + 2..bytes.len()).find(|j| {
                is_pipe(bytes[*j]) && bytes.get(j + 1) == Some(&'>')
            }) {
                let marker: String = bytes[i..=end + 1].iter().collect();
                if let Some(&id) = piece_to_id.get(&marker) {
                    if !plain.is_empty() {
                        out.push(Segment::Text(std::mem::take(&mut plain)));
                    }
                    out.push(Segment::Special(id));
                    i = end + 2;
                    continue;
                }
            }
        }
        plain.push(bytes[i]);
        i += 1;
    }
    if !plain.is_empty() {
        out.push(Segment::Text(plain));
    }
    out
}

/// GPT-2 pre-tokenization without a regex engine: contractions, then
/// optional-single-space + letter run, digit run, or other-symbol run,
/// with trailing whitespace runs split so their last space attaches to the
/// next token — the same boundaries the canonical pattern produces.
fn pretokenize(text: &str) -> Vec<String> {
    const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < chars.len() {
        // A whitespace run: all but its last char form their own token; the
        // last space (if a non-space follows) prefixes the next token.
        if chars[i].is_whitespace() {
            let mut j = i;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            let followed_by_word = j < chars.len();
            if followed_by_word && j - i > 1 {
                out.push(chars[i..j - 1].iter().collect());
                i = j - 1;
            } else if followed_by_word {
                i = j - 1; // single space: fall through, it prefixes the word
            } else {
                out.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
        }

        // Contractions starting with an apostrophe.
        if chars[i] == '\'' {
            let rest: String = chars[i..].iter().collect();
            if let Some(c) = CONTRACTIONS.iter().find(|c| rest.starts_with(**c)) {
                let len = c.chars().count();
                out.push(chars[i..i + len].iter().collect());
                i += len;
                continue;
            }
        }

        // Optional single leading space + a run of one class.
        let start = i;
        if chars[i] == ' ' && chars.get(i + 1).is_some() {
            i += 1;
        }
        if i < chars.len() && chars[i].is_alphabetic() {
            while i < chars.len() && chars[i].is_alphabetic() {
                i += 1;
            }
        } else if i < chars.len() && chars[i].is_numeric() {
            while i < chars.len() && chars[i].is_numeric() {
                i += 1;
            }
        } else if i < chars.len() && !chars[i].is_whitespace() {
            while i < chars.len() && !chars[i].is_whitespace() && !chars[i].is_alphabetic()
                && !chars[i].is_numeric()
            {
                i += 1;
            }
        }
        if i == start {
            // Nothing consumed (a lone space before whitespace or end).
            i += 1;
            out.push(chars[start].to_string());
        } else {
            out.push(chars[start..i].iter().collect());
        }
    }
    out.retain(|t| !t.is_empty());
    out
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
            types: vec![1, 1, 6, 1],
            piece_to_id,
            bos: None,
            eos: None,
            add_space_prefix,
            byte_pieces,
            bpe: None,
            stop_extra: Vec::new(),
        }
    }

    /// A tiny GPT-2-style BPE vocabulary: bytes b, y, t, e and the merges
    /// that build "byte" from them, plus one special marker.
    fn bpe_toy() -> Tokenizer {
        let pieces: Vec<String> = [
            "<|mark|>", "b", "y", "t", "e", "by", "byt", "byte", "\u{102}", "y\u{102}",
            "\u{103}", "e\u{103}", "\u{104}", "\u{105}",
        ]
        .iter()
        .map(|p| p.to_string())
        .collect();
        let mut piece_to_id = HashMap::new();
        for (i, p) in pieces.iter().enumerate() {
            piece_to_id.insert(p.clone(), i);
        }
        // Real GPT-2 merges are written against the byte alphabet; for the
        // test, single-byte chars b/y/t/e are themselves, and the bytes of
        // "\u{102}".. are the private-use slots byte_encoder hands out.
        // Simpler: encode "byte" as its literal ASCII and use merges over it.
        let mut merges = HashMap::new();
        merges.insert(("b".to_string(), "y".to_string()), 0u64);
        merges.insert(("by".to_string(), "t".to_string()), 1u64);
        merges.insert(("byt".to_string(), "e".to_string()), 2u64);
        let encoder = byte_encoder();
        let byte_decoder: HashMap<char, u8> = (0..=255u8).map(|b| (encoder[b as usize], b)).collect();
        Tokenizer {
            pieces,
            types: vec![3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            piece_to_id,
            bos: None,
            eos: None,
            add_space_prefix: false,
            byte_pieces: HashMap::new(),
            bpe: Some(Bpe { merges, byte_decoder }),
            stop_extra: vec![],
        }
    }

    #[test]
    fn bpe_encodes_and_decodes_round_trip() {
        let t = bpe_toy();
        assert!(t.bpe.is_some());
        let ids = t.encode("byte");
        // bos absent, merges build the single piece "byte"
        assert_eq!(ids, vec![7]);
        assert_eq!(t.decode(&ids), "byte");
    }

    #[test]
    fn bpe_splits_on_word_boundaries() {
        let t = bpe_toy();
        let ids = t.encode("a byte");
        // " a" has no pieces beyond 'a' -> byte-fallback single chars? 'a'
        // is not in the vocab; unknown chars degrade to nothing. Just check
        // the "byte" part survives as one id.
        assert!(ids.contains(&7), "{ids:?}");
        assert_eq!(t.decode(&ids), "byte");
    }

    #[test]
    fn bpe_passes_special_markers_whole() {
        let t = bpe_toy();
        let ids = t.encode("byte<|mark|>byte");
        assert!(ids.contains(&0), "{ids:?}");
        assert_eq!(t.decode(&ids), "bytebyte");
    }

    #[test]
    fn pretokenizer_matches_gpt2_boundaries() {
        assert_eq!(
            pretokenize("Hello world!!  x"),
            vec!["Hello", " world", "!!", " ", " x"]
        );
        // The space attaches to the digit run: GPT-2's ' ?\p{N}+' branch.
        assert_eq!(pretokenize("it's 2cats"), vec!["it", "'s", " 2", "cats"]);
        assert_eq!(pretokenize("a  "), vec!["a", "  "]);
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

    /// Extend a toy vocabulary with ChatML-style special tokens.
    fn with_specials(mut t: Tokenizer, pieces: &[&str]) -> (Tokenizer, HashMap<String, usize>) {
        let mut ids = HashMap::new();
        for piece in pieces {
            let id = t.pieces.len();
            t.pieces.push(piece.to_string());
            t.types.push(3);
            t.piece_to_id.insert(piece.to_string(), id);
            ids.insert(piece.to_string(), id);
        }
        (t, ids)
    }

    #[test]
    fn chat_prompt_wraps_in_chatml_when_the_model_ships_it() {
        let (t, ids) = with_specials(bpe_toy(), &["<|im_start|>", "<|im_end|>"]);
        let im_start = ids["<|im_start|>"];
        let im_end = ids["<|im_end|>"];
        let out = t.chat_prompt("Hello world");
        assert_eq!(out[0], im_start, "the user turn must open");
        assert_eq!(
            out.iter().filter(|&&i| i == im_start).count(),
            2,
            "one user turn and one assistant turn"
        );
        assert!(out.contains(&im_end), "the user turn must be closed");
    }

    #[test]
    fn chat_prompt_uses_the_deepseek_template_when_the_model_ships_it() {
        // DeepSeek-R1 distills carry the llama-3 header tokens in their vocab
        // but are trained on the <｜User｜>/<｜Assistant｜> format; the
        // header format drives them into a pad/newline loop.
        let (t, ids) = with_specials(bpe_toy(), &["<｜User｜>", "<｜Assistant｜>"]);
        let out = t.chat_prompt("Hello world");
        assert_eq!(out[0], ids["<｜User｜>"], "must open with <｜User｜>");
        assert_eq!(
            out.last(),
            Some(&ids["<｜Assistant｜>"]),
            "must close with <｜Assistant｜>"
        );
    }

    #[test]
    fn chat_prompt_wraps_in_llama3_headers_when_the_model_ships_them() {
        let (t, ids) = with_specials(
            bpe_toy(),
            &["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
        );
        let header = ids["<|start_header_id|>"];
        let _header_end = ids["<|end_header_id|>"];
        let eot = ids["<|eot_id|>"];
        let out = t.chat_prompt("Hello world");
        assert_eq!(out[0], header, "must open with the user header");
        assert_eq!(
            out.iter().filter(|&&i| i == header).count(),
            2,
            "one user header and one assistant header"
        );
        assert!(out.contains(&eot), "the user turn must close with eot");
    }

    #[test]
    fn chat_prompt_leaves_plain_models_alone() {
        let t = toy();
        let raw = t.encode("Hello world");
        assert_eq!(t.chat_prompt("Hello world"), raw, "no markers, no wrapper");
    }

    #[test]
    fn vocab_size_matches() {
        assert_eq!(toy().pieces.len(), 4);
    }

    #[test]
    fn add_space_prefix_false_omits_the_leading_boundary() {
        // Gemma 4 sets tokenizer.ggml.add_space_prefix = false, so fresh text
        // must be tokenized without SentencePiece's leading boundary marker.
        // "Hello" is id 3, "▁Hello" is id 0.
        let t = toy_with_prefix(false);
        assert!(!t.add_space_prefix);
        assert_eq!(t.encode("Hello"), vec![3], "must not prepend the boundary");
    }

    #[test]
    fn add_space_prefix_true_keeps_the_leading_boundary() {
        // The SentencePiece default: a fresh chunk of text starts with the
        // boundary marker.
        let t = toy_with_prefix(true);
        assert!(t.add_space_prefix);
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
