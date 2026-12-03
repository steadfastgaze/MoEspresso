//! Embedded GPT-2 BPE assets for the Qwen35 GGUF pre-tokenizer.

use super::*;

// Qwen35 includes combining marks in both word and punctuation classes.
const PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl Model {
    pub fn tokenizer_asset(&self, name: &str) -> Result<Vec<u8>> {
        let m = &self.files.metadata;
        match name {
            "chat_template.jinja" => Ok(m
                .get("tokenizer.chat_template")
                .and_then(Value::as_str)
                .context("missing GGUF chat template")?
                .as_bytes()
                .to_vec()),
            "generation_config.json" => {
                let tokens = m
                    .get("tokenizer.ggml.tokens")
                    .and_then(Value::as_array)
                    .context("missing GGUF vocabulary")?;
                let eos = number(m, "tokenizer.ggml.eos_token_id")?;
                ensure!(eos < tokens.len() as u64, "GGUF EOS exceeds vocabulary");
                let mut stops = vec![eos];
                for (id, token) in tokens.iter().enumerate() {
                    if matches!(token.as_str(), Some("<|im_end|>" | "<|endoftext|>")) {
                        stops.push(id as u64);
                    }
                }
                stops.sort_unstable();
                stops.dedup();
                serde_json::to_vec(&json!({
                    "eos_token_id": stops, "do_sample": true,
                    "temperature": m.get("general.sampling.temp").unwrap_or(&json!(1.0)),
                    "top_p": m.get("general.sampling.top_p").unwrap_or(&json!(1.0)),
                    "top_k": m.get("general.sampling.top_k").unwrap_or(&json!(0)),
                }))
                .map_err(Into::into)
            }
            "tokenizer.json" => tokenizer_json(m),
            _ => anyhow::bail!("unsupported embedded GGUF tokenizer asset {name}"),
        }
    }
}

fn tokenizer_json(m: &BTreeMap<String, Value>) -> Result<Vec<u8>> {
    expected(m, "tokenizer.ggml.model", json!("gpt2"))?;
    expected(m, "tokenizer.ggml.pre", json!("qwen35"))?;
    expected(m, "tokenizer.ggml.add_bos_token", json!(false))?;
    let array = |name: &str| {
        m.get(name)
            .and_then(Value::as_array)
            .with_context(|| format!("missing GGUF {name}"))
    };
    let tokens = array("tokenizer.ggml.tokens")?;
    let types = array("tokenizer.ggml.token_type")?;
    ensure!(tokens.len() == types.len(), "GGUF token/type count differs");
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for (id, (token, kind)) in tokens.iter().zip(types).enumerate() {
        let token = token.as_str().context("invalid GGUF vocabulary entry")?;
        let kind = kind.as_u64().context("invalid GGUF token type")?;
        ensure!(matches!(kind, 1..=6), "unsupported GGUF token type");
        ensure!(
            vocab.insert(token.into(), json!(id)).is_none(),
            "duplicate GGUF vocabulary entry"
        );
        if matches!(kind, 3 | 4) {
            added.push(json!({"id": id, "content": token, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true}));
        }
    }
    let mut merges = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for merge in array("tokenizer.ggml.merges")? {
        let merge = merge.as_str().context("invalid GGUF merge")?;
        let (left, right) = merge.split_once(' ').context("GGUF merge is not a pair")?;
        ensure!(
            !right.contains(' ')
                && vocab.contains_key(left)
                && vocab.contains_key(right)
                && vocab.contains_key(&format!("{left}{right}"))
                && seen.insert((left, right)),
            "GGUF merge is duplicated or names missing tokens"
        );
        merges.push(json!([left, right]));
    }
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false,
        "trim_offsets": false, "use_regex": false});
    // GGUF Qwen35 tokenizes the original UTF-8 without NFC normalization.
    Ok(serde_json::to_vec(&json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated", "invert": false},
            byte_level.clone()]},
        "post_processor": null, "decoder": byte_level,
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
            "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges}
    }))?)
}
