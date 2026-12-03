use super::*;

#[test]
fn absent_or_unsupported_architecture_fails_before_tensor_binding() {
    let mut m = BTreeMap::new();
    assert!(
        architecture(&m)
            .unwrap_err()
            .to_string()
            .contains("general.architecture")
    );
    m.insert("general.architecture".into(), json!("qwen4exp"));
    m.insert("qwen4exp.block_count".into(), json!(49));
    assert!(
        architecture(&m)
            .unwrap_err()
            .to_string()
            .contains("block_count")
    );
    m.insert("qwen4exp.block_count".into(), json!(48));
    m.insert("qwen4exp.embedding_length".into(), json!(4096));
    assert!(
        architecture(&m)
            .unwrap_err()
            .to_string()
            .contains("embedding_length")
    );
}

#[test]
fn hash_metadata_refuses_inexact_or_incomplete_integer_arrays() {
    let mut m = BTreeMap::from([("hash".into(), json!([1, 3, 5]))]);
    assert_eq!(integer_array(&m, "hash", 3).unwrap(), [1, 3, 5]);
    assert!(integer_array(&m, "hash", 2).is_err());
    m.insert("hash".into(), json!([1, -3, 5]));
    assert!(integer_array(&m, "hash", 3).is_err());
    m.insert("hash".into(), json!([1, 3.0, 5]));
    assert!(integer_array(&m, "hash", 3).is_err());
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE with the selected mixed Qwen4-exp model; CPU only"]
fn selected_model_binds_all_parameters_without_requantization() -> Result<()> {
    let path = std::env::var_os("MOESPRESSO_TEST_PACKAGE")
        .context("MOESPRESSO_TEST_PACKAGE is required")?;
    let model = Model::open(path)?;
    ensure!(
        model.files.tensors.len() == 1256
            && model.parameters.len() == 1067
            && model.experts.len() == 48,
        "selected model inventory differs"
    );
    let norm = &model.parameters["final_residual.hc_norm"];
    ensure!(
        norm.semantics == Semantics::Gamma && norm.codec == Codec::F32 && norm.shape == [10240],
        "selected norm representation differs"
    );
    let rate = &model.parameters["layers.0.mixer.module.A_log"];
    ensure!(
        rate.semantics == Semantics::NegativeExponential && rate.codec == Codec::F32,
        "selected GDN rate representation differs"
    );
    let mut rates = vec![0.0; 48];
    rate.codec.decode(&rate.read()?, &mut rates)?;
    ensure!(
        rates.iter().all(|v| *v < 0.0),
        "GGUF GDN rates must be negative"
    );
    let index = &model.parameters["layers.3.mixer.module.indexer.index_qk_proj"];
    ensure!(
        index.shape == [640, 2560] && index.sources.len() == 2,
        "GGUF indexer joint matrix differs"
    );
    let bytes = index.read()?;
    let first =
        (index.sources[0].tensor().range.end - index.sources[0].tensor().range.start) as usize;
    let mut q = vec![0; first];
    index.sources[0].read_into(0, &mut q)?;
    ensure!(bytes[..first] == q, "GGUF indexer q rows changed");
    let mut k = vec![0; bytes.len() - first];
    index.sources[1].read_into(0, &mut k)?;
    ensure!(bytes[first..] == k, "GGUF indexer k rows changed");
    let row = &model.experts[0];
    ensure!(
        model.architecture["config"]["num_hidden_layers"] == 48
            && model.architecture["config"]["max_position_embeddings"] == 262144
            && !model
                .parameters
                .keys()
                .any(|name| name.starts_with("layers.48.")),
        "GGUF optional prediction block entered the trunk"
    );
    // The Q2 file pads Q2_K down rows to 768 values; the Q4 file stores Q4_K
    // gate/up and unpadded MXFP4 down rows.
    let layouts = [
        (
            [Codec::Iq2Xxs, Codec::Iq2Xxs, Codec::Q2K],
            768,
            [422400, 422400, 645120],
        ),
        (
            [Codec::Q4K, Codec::Q4K, Codec::Mxfp4],
            640,
            [921600, 921600, 870400],
        ),
    ];
    ensure!(
        layouts
            .iter()
            .any(|(codecs, stored, bytes)| row.codecs == *codecs
                && row.projections[2].tensor().shape == [*stored, 2560, 512]
                && row.bytes_per_expert == *bytes),
        "selected expert storage or padded row stride differs"
    );
    ensure!(
        model.ple.tensor().shape == [160, 320001536]
            && model.ple.tensor().storage.id == Codec::Bf16 as u32
            && model.ple_provider["logical_rows"] == 320001446,
        "selected PLE geometry or original BF16 storage differs"
    );
    let mut packed = vec![0; Codec::Bf16.row_bytes(160)?];
    let mut decoded = [0.0; 160];
    for row in [0, 160000723, 320001445] {
        model
            .ple
            .read_into(row * packed.len() as u64, &mut packed)?;
        Codec::Bf16.decode(&packed, &mut decoded)?;
        ensure!(
            decoded
                .iter()
                .zip(packed.as_chunks::<2>().0)
                .all(|(&value, bits)| value
                    == half::bf16::from_bits(u16::from_le_bytes(*bits)).to_f32()),
            "GGUF BF16 PLE row changed"
        );
    }
    let parameter = &model.parameters["embedding"];
    ensure!(
        parameter.codec == Codec::Bf16,
        "GGUF embedding lost BF16 storage"
    );
    let assets = model.tokenizer_asset("tokenizer.json")?;
    let tokenizer = tokenizers::Tokenizer::from_bytes(assets)
        .map_err(|error| anyhow::anyhow!("load embedded GGUF tokenizer: {error}"))?;
    let encode = |text: &str| -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(|error| anyhow::anyhow!("encode embedded GGUF tokenizer: {error}"))?
            .get_ids()
            .to_vec())
    };
    ensure!(
        encode("<|im_start|>assistant\n")? == [248045, 74455, 198],
        "GGUF chat marker tokenization differs"
    );
    let text = "GPU scheduling e\u{301} and SSD rows\nRust → ROCr";
    // Captured from the independent Strata Qwen35 tokenizer at 9de04cd.
    ensure!(
        encode(text)?
            == [
                48213, 36602, 378, 52033, 321, 35160, 6761, 198, 49, 575, 11069, 94450, 81
            ],
        "GGUF Qwen35 BPE differs from the independent tokenizer"
    );
    ensure!(
        tokenizer
            .decode(&encode(text)?, false)
            .map_err(|error| anyhow::anyhow!("decode embedded GGUF tokenizer: {error}"))?
            == text,
        "GGUF tokenizer changed input text"
    );
    let generation: Value =
        serde_json::from_slice(&model.tokenizer_asset("generation_config.json")?)?;
    ensure!(
        generation["eos_token_id"] == json!([248044, 248046]),
        "GGUF stop token inventory differs"
    );
    ensure!(
        !model.tokenizer_asset("chat_template.jinja")?.is_empty(),
        "GGUF chat template is empty"
    );
    eprintln!(
        "GGUF_MODEL parameters={} experts={} tensors={} original packed bytes, gamma/rate semantics, tokenizer and BF16 SSD PLE bound; no GPU/model execution claim",
        model.parameters.len(),
        model.experts.len(),
        model.files.tensors.len()
    );
    Ok(())
}
