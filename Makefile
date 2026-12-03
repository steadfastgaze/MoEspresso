.DEFAULT_GOAL := help
.PHONY: help build check lint dead-code test test-model test-gguf-host test-gguf-kernels test-gguf-speculation test-adaptive test-conversation test-oracles test-quality test-quality-long quality-record quality-record-long require-quality roadtest test-opencode dist-check require-metal
.NOTPARALLEL:

help:
	@printf '%s\n' \
	  'make build          Build the release executable with locked dependencies' \
	  'make check          Run formatting, strict Clippy and regular tests' \
	  'make lint           Check formatting and Clippy on every Cargo target' \
	  'make dead-code      Check compiler warnings on the library and executable' \
	  'make test           Run the regular suite, including synthetic Metal tests' \
	  'make test-model     Run selected real-package storage and recovery checks' \
	  'make test-gguf-host Check GGUF inventory, bindings, storage and budgets on CPU' \
	  'make test-gguf-kernels Compare GGUF kernels and pools with decoded real rows' \
	  'make test-gguf-speculation Check verified rows and rollback on real GGUF weights' \
	  'make test-adaptive  Check capacity changes, logits and cache ownership' \
	  'make test-conversation Check conversation reuse through resizing and interleaving' \
	  'make test-oracles   Compare sigmoid tables and GGUF rows with external oracles' \
	  'make test-quality   Compare short whole-model logits and check answers/tools locally' \
	  'make test-quality-long Compare optional 10K-token attention/cache boundary logits' \
	  'make quality-record Record a short baseline from an explicitly selected good build' \
	  'make quality-record-long Record the optional long-context baseline' \
	  'make roadtest       Exercise served memory cache, disk restore and disconnect recovery' \
	  'make test-opencode  Exercise OpenCode read, edit and read-back through the server' \
	  'make dist-check     Audit a source archive and rebuild all targets independently' \
	  'See docs/testing.md for prerequisites and GPU ownership.'

build:
	cargo build --locked --release

check: lint test

lint:
	cargo fmt --all -- --check
	cargo clippy --locked --all-targets -- -D warnings

dead-code:
	RUSTFLAGS="-D warnings" cargo check --locked --lib --bin moespresso

require-metal:
	@test "$$(uname -s)" = Darwin || { printf '%s\n' 'This gate requires a supported macOS Metal host.' >&2; exit 1; }

test: require-metal
	cargo test --locked --all-targets -- --test-threads=1

test-gguf-host:
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required.' >&2; exit 1; }
	sh scripts/test-ignored.sh lib package::gguf::tests::selected_external_gguf_has_bounded_valid_ranges
	sh scripts/test-ignored.sh lib package::gguf::qwen::tests::selected_model_binds_all_parameters_without_requantization
	sh scripts/test-ignored.sh lib package::gguf_storage_tests::selected_gguf_package_preserves_storage_tokenizer_ple_and_accounting
	sh scripts/test-ignored.sh lib memory::tests::gguf_tests::selected_gguf_runtime_inventory_preserves_header_only_accounting
	sh scripts/test-ignored.sh lib generation::tests::selected_gguf_controlled_growth_budget_preserves_capacity_ladder
	sh scripts/test-ignored.sh lib dense_batch::half_control_tests::selected_real_gguf_additional_q8_half_bindings_are_packed_sources

test-gguf-kernels: require-metal
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; reserve exclusive GPU ownership.' >&2; exit 1; }
	sh scripts/test-ignored.sh lib-release-live mlp_batch::gpu::gguf::tests::selected_gguf_prefill_matches_decoded_rows_across_residency
	sh scripts/test-ignored.sh lib-release-live mlp_batch::gpu::gguf::tests::selected_gguf_tiled_prefill_matches_staged_fp64_across_residency
	sh scripts/test-ignored.sh lib-release-live mlp_batch::gpu::gguf::tests::selected_gguf_tiled_union_fit_preserves_exact_residency
	sh scripts/test-ignored.sh lib-release-live experts::gpu::gguf_pool_tests::selected_real_gguf_decode_matches_decoded_rows
	sh scripts/test-ignored.sh lib-release-live experts::gpu::gguf_pool_tests::selected_real_gguf_pool_preserves_source_rows_and_residency_variants
	sh scripts/test-ignored.sh lib-release-live experts::gguf::tests::fusion_tests::selected_real_packed_fused_gate_up_matches_decoded_f64
	sh scripts/test-ignored.sh lib-release-live mlp::gpu::resident_router_tests::selected_gguf_joined_shared_expert_matches_separate_branch
	sh scripts/test-ignored.sh lib-release-live dense_batch::gpu::half_control_tests::selected_real_gguf_half_control_matches_source_coefficients_and_fp64
	sh scripts/test-ignored.sh lib-release-live dense_batch::gpu::hc_injection_tests::selected_real_gguf_hc_injection_matches_dense_shader_and_fp64
	sh scripts/test-ignored.sh lib-release-live dense_batch::gpu::vector_staging_tests::selected_real_gguf_dense_vector_staging_matches_scalar_and_fp64
	sh scripts/test-ignored.sh lib-release-live kquant::q8_row_tests::gpu::selected_real_gguf_q8_row_parallel_shared_and_index_match_plain_matvec_and_fp64
	sh scripts/test-ignored.sh lib-release-live hc::gpu::gguf_up_tests::selected_real_gguf_f16_up_mix_matches_complete_separate_hc_bits
	sh scripts/test-ignored.sh lib-release-live ple_batch::gpu::tests::selected_gguf_decode_batch_share_raw_ple_parameters
	sh scripts/test-ignored.sh lib-release-live qsa_batch_projection::gpu::tests::selected_gguf_decode_batch_share_gamma_parameters
	sh scripts/test-ignored.sh lib-release-live engine::failure_recovery_tests::gguf_failed_decode_clears_sticky_pool_status_before_retry_and_prefill

test-gguf-speculation: require-metal
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; reserve exclusive GPU ownership.' >&2; exit 1; }
	sh scripts/test-ignored.sh lib-release-live engine::failure_recovery_tests::gguf_verified_rows_match_serial_decode_choices
	sh scripts/test-ignored.sh lib-release-live engine::failure_recovery_tests::gguf_rejected_row_continues_like_serial_decode
	sh scripts/test-ignored.sh lib-release-live engine::failure_recovery_tests::gguf_three_verified_rows_keep_two_like_serial_decode
	sh scripts/test-ignored.sh lib-release-live engine::failure_recovery_tests::gguf_speculation_reserve_covers_its_allocations
	sh scripts/test-ignored.sh lib-release-live engine::failure_recovery_tests::gguf_bounded_verified_rows_match_full_residency
	sh scripts/test-ignored.sh lib-release-live engine::failure_recovery_tests::gguf_failed_bounded_verification_leaves_the_engine_usable
	sh scripts/test-ignored.sh lib-release-live server::quality::gguf_verified_rows_stay_as_close_to_decode_as_prefill
	sh scripts/test-ignored.sh lib-release-live server::quality::gguf_speculative_answers_and_tools

test-model: require-metal
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; reserve exclusive GPU ownership.' >&2; exit 1; }
	sh scripts/test-ignored.sh lib package::reader_tests::package_iq3_and_iq2_rows_match_allocating_reader
	sh scripts/test-ignored.sh lib experts::gpu::overlap_device_tests::prefetch_eof_preserves_publication_prefix_and_retries
	sh scripts/test-ignored.sh lib experts::gpu::overlap_device_tests::decode_prefetch_failure_preserves_sorted_publication_and_retry
	sh scripts/test-ignored.sh lib experts::gpu::overlap_device_tests::narrow_prefetch_failure_preserves_sorted_publication_and_retry
	sh scripts/test-ignored.sh lib experts::gpu::overlap_device_tests::retained_read_failure_and_workspace_conflict_preserve_pool
	sh scripts/test-ignored.sh lib experts::gpu::overlap_device_tests::package_overlap_preserves_policy_and_scope_cleanup
	sh scripts/test-ignored.sh lib engine::failure_recovery_tests::bounded_handoff_encoding_failure_allows_new_session_on_same_engine
	sh scripts/test-ignored.sh lib-release engine::failure_recovery_tests::windowed_handoff_failure_after_service_allows_same_engine_retry
	sh scripts/test-ignored.sh lib-release engine::failure_recovery_tests::bounded_backing_growth_uses_serial_decode
	sh scripts/test-ignored.sh lib engine::failure_recovery_tests::injected_metal_errors_allow_next_request_on_same_engine
	sh scripts/test-ignored.sh lib-release engine::failure_recovery_tests::explicit_4096_command_failure_preserves_prior_conversation
	sh scripts/test-ignored.sh lib engine::snapshot::disk::tests::wide_prefill_memory_disk_roundtrip_and_cross_width_reuse
	sh scripts/test-ignored.sh lib-release engine::snapshot::disk::tests::explicit_4096_prefill_memory_disk_roundtrip_and_cross_width_reuse
	sh scripts/test-ignored.sh lib-release-live mlp::gpu::resident_router_tests::selected_full_resident_mlp_matches_hint_path

test-adaptive: require-metal
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; reserve exclusive GPU ownership.' >&2; exit 1; }
	sh scripts/test-ignored.sh lib engine::expert_capacity::tests::whole_engine_resizing_preserves_sessions_and_cache_handles
	sh scripts/test-ignored.sh lib generation::tests::controlled_growth_exceeds_startup_and_preserves_prefill_and_decode_logits
	sh scripts/test-ignored.sh lib generation::tests::controlled_shrink_preserves_snapshots_and_unbiased_generation
	sh scripts/test-ignored.sh lib generation::tests::controlled_boundary_failure_releases_session_before_next_generation
	sh scripts/test-ignored.sh lib generation::tests::complete_cache_hit_checks_boundary_before_single_token_publication

test-conversation: require-metal
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; reserve exclusive GPU ownership.' >&2; exit 1; }
	sh scripts/test-ignored.sh lib-release generation::tests::default_gdn_inputs_preserve_resized_generated_conversation
	sh scripts/test-ignored.sh acceptance default_phased_prefill_preserves_interleaved_generated_conversation
	sh scripts/test-ignored.sh lib-release server::conversation_tests::conversation_state_survives_resizing_and_interleaving
	sh scripts/test-ignored.sh lib-release server::conversation_tests::short_generated_conversation_survives_restart_at_another_capacity
	sh scripts/test-ignored.sh lib-release server::conversation_tests::disk_retention_keeps_interleaved_conversations_while_one_chain_advances
	sh scripts/test-ignored.sh lib-release server::conversation_tests::followup_uses_generated_disk_state_when_ram_can_retain_only_the_prompt
	sh scripts/test-ignored.sh lib-release server::conversation_tests::prefix_disk_cache_keeps_shared_anchors_without_turn_writes
	sh scripts/test-ignored.sh lib-release generation::tests::wide_prefill_cancellation_preserves_prior_conversation
	sh scripts/test-ignored.sh lib-release generation::tests::wide_prefill_pressure_release_completes_and_reuses_conversation
	sh scripts/test-ignored.sh lib-release mlp_batch::gpu::device_mapping_tests::wider_grouped_packed_preserves_completed_real_weight_mlp
	sh scripts/test-ignored.sh lib-release generation::phase_tests::planned_phase_return_preserves_generated_cache_and_repairs_missing_scratch
	sh scripts/test-ignored.sh lib-release generation::phase_tests::provisional_growth_yields_workspace_and_preserves_generated_cache
	sh scripts/test-ignored.sh lib-release generation::phase_tests::interrupted_wide_phase_keeps_live_disk_anchor_for_narrow_restart

test-oracles: require-metal
	@test -n "$$MLP_SIGMOID_BF16_ORACLE" || { printf '%s\n' 'MLP_SIGMOID_BF16_ORACLE is required.' >&2; exit 1; }
	@test -n "$$IQK_SIGMOID_ORACLE" || { printf '%s\n' 'IQK_SIGMOID_ORACLE is required.' >&2; exit 1; }
	@test -n "$$MOESPRESSO_GGML_ORACLE" || { printf '%s\n' 'MOESPRESSO_GGML_ORACLE is required.' >&2; exit 1; }
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; select a GGUF file.' >&2; exit 1; }
	sh scripts/test-ignored.sh lib mlp::tests::stable_sigmoid_matches_external_bf16_table
	sh scripts/test-ignored.sh lib experts::tests::sigmoid_matches_external_fp16_oracle
	sh scripts/test-ignored.sh lib ggml::tests::selected_rows_match_external_gguf_oracle
	sh scripts/test-ignored.sh lib-release-live ggml::metal::tests::gpu::selected_real_packed_metal_matches_independent_ggml_f64

require-quality: require-metal
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; reserve exclusive GPU ownership.' >&2; exit 1; }
	@test -n "$$MOESPRESSO_QUALITY_BASELINE" || { printf '%s\n' 'MOESPRESSO_QUALITY_BASELINE is required; keep generated baselines outside the source tree.' >&2; exit 1; }

test-quality: require-quality
	MOESPRESSO_QUALITY_RECORD=0 sh scripts/test-ignored.sh lib-release-live server::quality::short

test-quality-long: require-quality
	MOESPRESSO_QUALITY_RECORD=0 sh scripts/test-ignored.sh lib-release-live server::quality::long

quality-record: require-quality
	MOESPRESSO_QUALITY_RECORD=1 sh scripts/test-ignored.sh lib-release-live server::quality::short

quality-record-long: require-quality
	MOESPRESSO_QUALITY_RECORD=1 sh scripts/test-ignored.sh lib-release-live server::quality::long

roadtest: require-metal
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; reserve exclusive GPU ownership.' >&2; exit 1; }
	sh scripts/test-ignored.sh acceptance cache_roadtest

test-opencode: require-metal
	@test -n "$$MOESPRESSO_TEST_PACKAGE" || { printf '%s\n' 'MOESPRESSO_TEST_PACKAGE is required; reserve exclusive GPU ownership.' >&2; exit 1; }
	sh scripts/test-ignored.sh acceptance opencode_read_edit_readback

dist-check:
	sh scripts/dist-check.sh
