use super::*;
use crate::ggml::Codec;
use crate::package::gguf::qwen::Semantics;

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE with the selected Qwen4-exp file; CPU storage only"]
fn selected_gguf_package_preserves_storage_tokenizer_ple_and_accounting() -> Result<()> {
    let path = std::env::var_os("MOESPRESSO_TEST_PACKAGE")
        .context("MOESPRESSO_TEST_PACKAGE is required")?;
    let package = Package::open(path)?;
    let model = package
        .gguf_model()
        .context("package did not retain GGUF sources")?;
    ensure!(
        package.expert_hotlist()?.is_none(),
        "GGUF unexpectedly acquired a native hotlist"
    );
    let headers = package.direct_headers()?;
    ensure!(headers.len() == 1067, "GGUF direct parameter count differs");
    let norm = package.direct_weight("final_residual.hc_norm")?;
    ensure!(
        norm.format
            == WeightFormat::Gguf {
                codec: Codec::F32,
                semantics: Semantics::Gamma
            }
            && norm.bytes == model.parameters["final_residual.hc_norm"].read()?,
        "GGUF direct norm binding differs"
    );
    let tokenizer = crate::tokenizer::TextTokenizer::load(&package)?;
    crate::sampling::SamplingOptions::from_package(&package)?;
    ensure!(
        tokenizer.encode("<|im_start|>assistant\n")? == [248045, 74455, 198]
            && tokenizer.stop_ids() == [248044, 248046],
        "embedded tokenizer markers differ"
    );
    let identity = tokenizer.checkpoint_identity();
    ensure!(
        identity.0 == package.manifest_digest() && identity.1 != [0; 32],
        "GGUF tokenizer identity was not retained"
    );
    let text = "GPU scheduling e\u{301} and SSD rows\nRust → ROCr";
    // Captured from the independent Strata Qwen35 tokenizer at 9de04cd.
    ensure!(
        tokenizer.encode(text)?
            == [
                48213, 36602, 378, 52033, 321, 35160, 6761, 198, 49, 575, 11069, 94450, 81
            ],
        "embedded Qwen35 tokenizer differs from its independent reference"
    );

    // Only three selected embedding rows are read for this host storage check.
    let source = &model.parameters["embedding"].sources[0];
    let row_bytes = Codec::Bf16.row_bytes(2560)?;
    let mut bytes = vec![0; 3 * row_bytes];
    for (token, destination) in [0, 124160, 248319]
        .into_iter()
        .zip(bytes.chunks_exact_mut(row_bytes))
    {
        source.read_into(token * row_bytes as u64, destination)?;
    }
    let expected: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect();
    let embedding = crate::embedding::Embedding::new(DirectWeight {
        role: "embed_tokens".into(),
        format: WeightFormat::Gguf {
            codec: Codec::Bf16,
            semantics: Semantics::Plain,
        },
        shape: vec![3, 2560],
        bytes,
    })?;
    let mut output = vec![0; 4 * 2560];
    embedding.lookup_into(&[2, 0, 1, 2], &mut output)?;
    for (id, row) in [2, 0, 1, 2].into_iter().zip(output.as_chunks::<2560>().0) {
        ensure!(
            row == &expected[id * 2560..(id + 1) * 2560],
            "BF16 embedding selected-row bits changed"
        );
    }

    // Expert row bytes, down codec and stored down inputs of the Q2 file
    // (IQ2_XXS/Q2_K padded to 768) and the Q4 file (Q4_K/MXFP4). Every other
    // tensor is shared by the two files.
    let (row_bytes, down, stored) = match package
        .expert_layer(0)?
        .projection(Projection::Down)
        .ggml_codec
    {
        Some(Codec::Mxfp4) => (2713600, Codec::Mxfp4, 640),
        _ => (1489920, Codec::Q2K, 768),
    };
    let footprint = crate::memory::PackageFootprint::from_package(&package)?;
    ensure!(
        footprint.direct.embedding_cpu_bytes == 1271398400
            && footprint.direct.matrix_count == 773
            && footprint.direct.matrix_packed_bytes == 5389598720
            && footprint.direct.auxiliary_count == 293
            && footprint.direct.auxiliary_bytes == 10227200
            && footprint.direct.largest_direct_payload_bytes == 1271398400
            && footprint.packed_expert_bytes_per_uniform_slot == 48 * row_bytes as u64
            && footprint.full_expert_bundle_payload_bytes == 48 * 512 * row_bytes as u64,
        "GGUF header-only payload accounting differs from independent file inventory"
    );
    for layer in [0, 47] {
        let bundle = package.expert_layer(layer)?;
        ensure!(
            bundle.row_bytes == row_bytes
                && bundle.projection(Projection::Down).ggml_codec == Some(down)
                && bundle.projection(Projection::Down).stored_in_features == stored
                && bundle.projection(Projection::Down).logical_in_features == 640,
            "GGUF expert codec or storage geometry differs"
        );
        let mut expected = Vec::with_capacity(bundle.row_bytes);
        let experts = &model.experts[layer];
        for (source, &length) in experts.projections.iter().zip(&experts.bytes_per_expert) {
            let mut projection = vec![0; length];
            source.read_into(511 * length as u64, &mut projection)?;
            expected.extend(projection);
        }
        let workspace = ExpertRowWorkspace::with_prefill_reader(bundle.row_bytes)?;
        let mut rows = workspace
            .prefill_rows(&bundle, vec![0, 511])?
            .context("prefill reader missing")?;
        ensure!(
            rows.next(0)? == bundle.read_row(0)?,
            "GGUF first expert assembly differs"
        );
        ensure!(
            rows.next(511)? == expected,
            "GGUF final expert assembly differs"
        );
        rows.finish()?;
        ensure!(
            package.expert_layer(layer)?.same_source(&bundle),
            "GGUF source identity differs across readers"
        );
    }
    ensure!(
        package.expert_layer(48).is_err(),
        "optional prediction block entered expert execution"
    );

    let mut rows = crate::ple::PleRows::new(&package)?;
    let ids = rows.row_ids(42, [248044, 248044])?;
    let single = rows.lookup(&ids)?;
    for (head, id) in ids.into_iter().enumerate() {
        let mut bytes = [0; 320];
        model.ple.read_into(id * 320, &mut bytes)?;
        ensure!(
            single[head * 160..(head + 1) * 160]
                .iter()
                .copied()
                .eq(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|word| u16::from_le_bytes(*word))),
            "original GGUF BF16 PLE row bits changed"
        );
    }
    let mut invalid = ids;
    invalid[15] = model.ple_provider["logical_rows"]
        .as_u64()
        .context("missing logical rows")?;
    ensure!(
        rows.lookup(&invalid).is_err(),
        "GGUF PLE accepted padded rows"
    );
    drop(package);
    ensure!(
        rows.lookup(&ids)? == single,
        "PLE source did not outlive package metadata"
    );
    println!(
        "GGUF_STORAGE parameters=1067 experts=48 original_bf16_ple=true packed_slot_bytes=71516160 header_only_accounting=true; CPU storage check, no GPU/model execution claim"
    );
    Ok(())
}
