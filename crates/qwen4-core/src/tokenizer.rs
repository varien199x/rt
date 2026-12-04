use crate::chat::{ChatMessage, PromptSegment, ReasoningEffort, ToolSchema, render_qwen4_segments};
use crate::gguf::{GgufModel, MetadataValue};
use anyhow::{Context, Result, bail};
use fancy_regex::Regex;
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Ordering;

/// Exact Qwen4 pre-tokenization regex from `tokenizer_config.json` (Qwen/Qwen4-35B-A3B @ 849378c8).
pub const QWEN4_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Qwen4Tokenizer {
    pub id_to_token: Vec<String>,
    pub id_to_bytes: Vec<Vec<u8>>,
    pub token_to_id: HashMap<String, u32>,
    pub special_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub ignore_merges: bool,
    pub eos_token_id: u32,
    pub im_end_token_id: u32,
    pub im_start_token_id: u32,
    pub think_start_id: u32,
    pub think_end_id: u32,
    pub tool_call_start_id: u32,
    pub tool_call_end_id: u32,
    byte_encoder: [char; 256],
    pre_re: Regex,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

#[derive(Clone, Eq, PartialEq)]
struct MergeCandidate {
    rank: usize,
    left_idx: usize,
    right_idx: usize,
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on (rank, left_idx)
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left_idx.cmp(&self.left_idx))
    }
}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Symbol {
    text: String,
    prev: isize,
    next: isize,
    alive: bool,
}

impl Qwen4Tokenizer {
    pub fn from_gguf(model: &GgufModel) -> Result<Self> {
        let tokens_arr = model
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array)
            .context("missing tokenizer.ggml.tokens in GGUF")?;

        let token_types: Option<&[MetadataValue]> = model
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(MetadataValue::as_array);

        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();

        let mut id_to_token = Vec::with_capacity(tokens_arr.len());
        let mut id_to_bytes = Vec::with_capacity(tokens_arr.len());
        let mut token_to_id = HashMap::with_capacity(tokens_arr.len());
        let mut special_to_id = HashMap::new();

        for (id, val) in tokens_arr.iter().enumerate() {
            let s = val.as_str().unwrap_or("").to_string();
            let ttype = token_types
                .and_then(|arr| arr.get(id))
                .and_then(MetadataValue::as_u32)
                .unwrap_or(1); // 1 = NORMAL, 3 = CONTROL, 4 = USER_DEFINED

            let is_special = ttype == 3 || ttype == 4 || (id >= 248044 && s.starts_with('<'));
            if is_special && !s.is_empty() {
                special_to_id.insert(s.clone(), id as u32);
            }
            let bytes = if is_special {
                s.as_bytes().to_vec()
            } else {
                decode_gpt2_token_bytes(&s, &byte_decoder)
            };
            token_to_id.insert(s.clone(), id as u32);
            id_to_token.push(s);
            id_to_bytes.push(bytes);
        }

        let mut merges = HashMap::new();
        if let Some(merges_arr) = model
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(MetadataValue::as_array)
        {
            merges.reserve(merges_arr.len());
            for (rank, item) in merges_arr.iter().enumerate() {
                if let Some(line) = item.as_str() {
                    if let Some((a, b)) = line.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let pre_str = model
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(MetadataValue::as_str)
            .unwrap_or("qwen4");
        let ignore_merges = pre_str == "qwen4"
            || model
                .metadata
                .get("tokenizer.ggml.ignore_merges")
                .and_then(|v| match v {
                    MetadataValue::Bool(b) => Some(*b),
                    _ => None,
                })
                .unwrap_or(false);

        let lookup_special = |name: &str, fallback: u32| -> u32 {
            special_to_id
                .get(name)
                .or_else(|| token_to_id.get(name))
                .copied()
                .unwrap_or(fallback)
        };

        let eos_token_id = model
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(MetadataValue::as_u32)
            .unwrap_or_else(|| lookup_special("<|im_end|>", 248046));
        let im_end_token_id = lookup_special("<|im_end|>", 248046);
        let im_start_token_id = lookup_special("<|im_start|>", 248045);
        let think_start_id = lookup_special("<think>", 248068);
        let think_end_id = lookup_special("</think>", 248069);
        let tool_call_start_id = lookup_special("<tool_call>", 248058);
        let tool_call_end_id = lookup_special("</tool_call>", 248059);

        let pre_re = Regex::new(QWEN4_PRETOKENIZE_REGEX)
            .context("failed to compile Qwen4 pre-tokenization regex")?;

        Ok(Self {
            id_to_token,
            id_to_bytes,
            token_to_id,
            special_to_id,
            merges,
            ignore_merges,
            eos_token_id,
            im_end_token_id,
            im_start_token_id,
            think_start_id,
            think_end_id,
            tool_call_start_id,
            tool_call_end_id,
            byte_encoder,
            pre_re,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn special_id(&self, token: &str) -> Result<u32> {
        self.special_to_id
            .get(token)
            .or_else(|| self.token_to_id.get(token))
            .copied()
            .with_context(|| format!("unknown Qwen4 special token: {token}"))
    }

    /// Encodes raw text with `allow_special = false` (anti-injection: control token strings in
    /// user/tool data are encoded as ordinary BPE text, never as special control IDs).
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for m in self.pre_re.find_iter(text) {
            let m = m.context("pretokenize regex match error")?;
            self.encode_word(m.as_str(), &mut out)?;
        }
        Ok(out)
    }

    /// Encodes a pre-rendered chat segment stream with exact anti-injection semantics.
    pub fn encode_segments(&self, segments: &[PromptSegment]) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for seg in segments {
            match seg {
                PromptSegment::Special(tok) => {
                    out.push(self.special_id(tok)?);
                }
                PromptSegment::Text(text) => {
                    for m in self.pre_re.find_iter(text) {
                        let m = m.context("pretokenize regex match error")?;
                        self.encode_word(m.as_str(), &mut out)?;
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSchema],
        effort: ReasoningEffort,
        preserve_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        let segs = render_qwen4_segments(
            messages,
            tools,
            effort,
            preserve_thinking,
            add_generation_prompt,
        );
        self.encode_segments(&segs)
    }

    fn encode_word(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        if word.is_empty() {
            return Ok(());
        }
        let mapped: String = word
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize])
            .collect();

        // Qwen4 `ignore_merges`: exact whole-word match bypasses BPE merge table (matches llama-vocab.cpp:740)
        if self.ignore_merges {
            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
                return Ok(());
            }
        }

        let chars: Vec<char> = mapped.chars().collect();
        if chars.len() == 1 {
            let s = chars[0].to_string();
            let id = self
                .token_to_id
                .get(&s)
                .copied()
                .with_context(|| format!("missing single-byte token for {s:?}"))?;
            out.push(id);
            return Ok(());
        }

        let mut syms: Vec<Symbol> = chars
            .into_iter()
            .enumerate()
            .map(|(i, c)| Symbol {
                text: c.to_string(),
                prev: i as isize - 1,
                next: i as isize + 1,
                alive: true,
            })
            .collect();
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        }

        let mut heap = BinaryHeap::new();
        for i in 0..syms.len() - 1 {
            if let Some(&rank) = self
                .merges
                .get(&(syms[i].text.clone(), syms[i + 1].text.clone()))
            {
                heap.push(MergeCandidate {
                    rank,
                    left_idx: i,
                    right_idx: i + 1,
                });
            }
        }

        while let Some(cand) = heap.pop() {
            let l = cand.left_idx;
            let r = cand.right_idx;
            if !syms[l].alive || !syms[r].alive || syms[l].next != r as isize {
                continue;
            }
            let Some(&cur_rank) = self
                .merges
                .get(&(syms[l].text.clone(), syms[r].text.clone()))
            else {
                continue;
            };
            if cur_rank != cand.rank {
                continue;
            }

            let right_text = std::mem::take(&mut syms[r].text);
            syms[l].text.push_str(&right_text);
            syms[r].alive = false;
            let next_idx = syms[r].next;
            syms[l].next = next_idx;
            if next_idx >= 0 {
                syms[next_idx as usize].prev = l as isize;
            }

            let prev_idx = syms[l].prev;
            if prev_idx >= 0 {
                let p = prev_idx as usize;
                if let Some(&rank) = self
                    .merges
                    .get(&(syms[p].text.clone(), syms[l].text.clone()))
                {
                    heap.push(MergeCandidate {
                        rank,
                        left_idx: p,
                        right_idx: l,
                    });
                }
            }
            if next_idx >= 0 {
                let n = next_idx as usize;
                if let Some(&rank) = self
                    .merges
                    .get(&(syms[l].text.clone(), syms[n].text.clone()))
                {
                    heap.push(MergeCandidate {
                        rank,
                        left_idx: l,
                        right_idx: n,
                    });
                }
            }
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let sym = &syms[cur as usize];
            if sym.alive {
                if let Some(&id) = self.token_to_id.get(&sym.text) {
                    out.push(id);
                } else {
                    // Fallback byte-by-byte if a merged symbol isn't in vocab
                    for ch in sym.text.chars() {
                        let s = ch.to_string();
                        if let Some(&id) = self.token_to_id.get(&s) {
                            out.push(id);
                        } else {
                            bail!("unencodable token piece: {s:?}");
                        }
                    }
                }
            }
            cur = sym.next;
        }
        Ok(())
    }

    pub fn decode_token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.im_end_token_id || id == self.eos_token_id || id == 248044
    }
}

fn decode_gpt2_token_bytes(tok: &str, byte_decoder: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(tok.len());
    for ch in tok.chars() {
        if let Some(&b) = byte_decoder.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

/// Computes longest common token prefix length between two token slices.
pub fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}
