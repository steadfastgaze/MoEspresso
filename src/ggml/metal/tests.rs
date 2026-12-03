use super::*;
use crate::metal::{Batch, Binding, Pipeline};

/// Standalone routed entry points over the shared `ggml_project` folds.
const ENTRY_POINTS: &str = r#"
#define GGML_PROJECTION(NAME, CODEC) \
kernel void NAME( \
    device const uchar* weights [[buffer(0)]], device const uint* ids [[buffer(1)]], \
    device const uchar* input [[buffer(2)]], device uchar* output [[buffer(3)]], \
    device atomic_uint* status [[buffer(4)]], device const uchar* tables [[buffer(5)]], \
    constant ggml_projection_dims& d [[buffer(6)]], \
    uint group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    ggml_project<CODEC>(weights, ids, input, output, status, tables, d, group, sg, lane); \
}

GGML_PROJECTION(ggml_iq2_xxs_bf16_f32, GGML_IQ2_XXS)
GGML_PROJECTION(ggml_q2_k_f32_f32, GGML_Q2_K)
"#;

/// Bits of the sticky device status word.
const NONFINITE: u32 = 1;
const INVALID_SLOT: u32 = 2;

impl PackedGeometry {
    pub(crate) fn codec(self) -> Codec {
        self.codec
    }
    pub(crate) fn stored_input(self) -> usize {
        self.stored_input
    }
    pub(crate) fn input(self) -> usize {
        self.input
    }
    pub(crate) fn output(self) -> usize {
        self.output
    }
    pub(crate) fn slots(self) -> usize {
        self.slots
    }
    pub(crate) fn row_bytes(self) -> usize {
        self.row_bytes
    }
    pub(crate) fn slot_stride(self) -> usize {
        self.slot_stride
    }
    pub(crate) fn packed_bytes(self) -> usize {
        self.packed_bytes
    }
}

/// Activation extents of the standalone projection entry points.
trait Activations {
    fn input_element_bytes(self) -> usize;
    fn input_bytes(self) -> usize;
    fn output_bytes(self) -> usize;
}

impl Activations for PackedGeometry {
    fn input_element_bytes(self) -> usize {
        if self.codec == Codec::Iq2Xxs { 2 } else { 4 }
    }
    fn input_bytes(self) -> usize {
        self.input * self.input_element_bytes()
    }
    fn output_bytes(self) -> usize {
        self.output * 4
    }
}

/// One slot ID per output row, where a zero input stride broadcasts a vector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ProjectionRows {
    geometry: PackedGeometry,
    routes: usize,
    input_stride: usize,
    output_stride: usize,
    input_bytes: usize,
    output_bytes: usize,
    grid_threads: usize,
}

impl ProjectionRows {
    fn new(
        geometry: PackedGeometry,
        routes: usize,
        input_stride: usize,
        output_stride: usize,
    ) -> Result<Self> {
        ensure!(
            routes > 0 && u32::try_from(routes).is_ok(),
            "packed projection route count is invalid"
        );
        ensure!(
            (input_stride == 0 || input_stride >= geometry.input_bytes())
                && input_stride.is_multiple_of(geometry.input_element_bytes()),
            "packed projection input stride is invalid"
        );
        ensure!(
            output_stride >= geometry.output_bytes() && output_stride.is_multiple_of(4),
            "packed projection output stride is invalid"
        );
        let extent = |stride: usize, width: usize| {
            (routes - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(width))
                .context("packed projection activation extent overflow")
        };
        let input_bytes = extent(input_stride, geometry.input_bytes())?;
        let output_bytes = extent(output_stride, geometry.output_bytes())?;
        let groups = geometry
            .output
            .div_ceil(8)
            .checked_mul(routes)
            .context("packed projection group count overflow")?;
        ensure!(
            u32::try_from(groups).is_ok(),
            "packed projection grid exceeds Metal uint indexing"
        );
        let grid_threads = groups
            .checked_mul(64)
            .context("packed projection grid overflow")?;
        Ok(Self {
            geometry,
            routes,
            input_stride,
            output_stride,
            input_bytes,
            output_bytes,
            grid_threads,
        })
    }

    fn input_bytes(self) -> usize {
        self.input_bytes
    }
    fn output_bytes(self) -> usize {
        self.output_bytes
    }
    fn slot_id_bytes(self) -> usize {
        self.routes * 4
    }
}

/// External packed allocations and activations retained by the encoded batch.
struct ProjectionBindings<'a> {
    pub weights: Binding<'a>,
    pub slot_ids: Binding<'a>,
    pub input: Binding<'a>,
    pub output: Binding<'a>,
    /// Sticky atomic uint: bit 0 is nonfinite output, bit 1 is invalid slot.
    pub status: Binding<'a>,
}

/// Reusable pipeline and the small immutable IQ2_XXS lookup tables.
struct PackedProjection {
    geometry: PackedGeometry,
    pipeline: Pipeline,
    tables: Buffer,
}

impl PackedProjection {
    fn new(metal: &Metal, geometry: PackedGeometry) -> Result<Self> {
        let name = match geometry.codec {
            Codec::Iq2Xxs => "ggml_iq2_xxs_bf16_f32",
            Codec::Q2K => "ggml_q2_k_f32_f32",
            _ => unreachable!("checked projection codec"),
        };
        let pipeline =
            metal.compile_msl_strict(&format!("{METAL_SOURCE}\n{ENTRY_POINTS}"), name)?;
        ensure!(
            pipeline.max_threads_per_threadgroup() >= 64,
            "packed projection requires a 64-thread Metal group"
        );
        let tables = lookup_tables(metal)?;
        Ok(Self {
            geometry,
            pipeline,
            tables,
        })
    }

    /// Encode selected resident slots without expanding their packed weights,
    /// and inspect the sticky status after completion before accepting outputs.
    ///
    /// # Safety
    ///
    /// Input elements are BF16 for IQ2_XXS and FP32 for Q2_K, and slot IDs are
    /// uint32; any out-of-range ID produces zeros and sets the status bit.
    /// Every input, slot ID and packed byte must remain stable through GPU
    /// completion, and the output and status spans must overlap neither each
    /// other nor any input span. Status may be reset only at a quiescent
    /// request boundary.
    unsafe fn encode(
        &self,
        batch: &mut Batch,
        bindings: ProjectionBindings<'_>,
        rows: ProjectionRows,
    ) -> Result<()> {
        ensure!(
            rows.geometry == self.geometry,
            "packed projection row geometry differs"
        );
        let check = |binding: &Binding<'_>, bytes: usize, align: usize| -> Result<()> {
            ensure!(
                binding.offset.is_multiple_of(align),
                "packed projection binding offset is misaligned"
            );
            ensure!(
                binding
                    .offset
                    .checked_add(bytes)
                    .is_some_and(|v| v <= binding.buffer.byte_len()),
                "packed projection binding extent exceeds allocation"
            );
            Ok(())
        };
        check(&bindings.weights, self.geometry.packed_bytes, 1)?;
        check(&bindings.slot_ids, rows.slot_id_bytes(), 4)?;
        check(
            &bindings.input,
            rows.input_bytes,
            self.geometry.input_element_bytes(),
        )?;
        check(&bindings.output, rows.output_bytes, 4)?;
        check(&bindings.status, 4, 4)?;
        let mut dims = Vec::with_capacity(48);
        for v in [
            self.geometry.input,
            self.geometry.output,
            self.geometry.slots,
            self.geometry.output.div_ceil(8),
        ] {
            dims.extend_from_slice(&(v as u32).to_le_bytes());
        }
        for v in [
            self.geometry.row_bytes,
            self.geometry.slot_stride,
            rows.input_stride,
            rows.output_stride,
        ] {
            dims.extend_from_slice(&(v as u64).to_le_bytes());
        }
        let buffers = [
            bindings.weights,
            bindings.slot_ids,
            bindings.input,
            bindings.output,
            bindings.status,
            Binding {
                buffer: &self.tables,
                offset: 0,
            },
        ];
        // SAFETY: The validated binding-relative extents cover each selected
        // matrix and activation, invalid IDs never form weight addresses, and
        // the batch retains every bound allocation through command completion.
        unsafe {
            batch.dispatch_1d_with_inline(&self.pipeline, &buffers, &[&dims], rows.grid_threads, 64)
        }
    }
}

#[test]
fn packed_geometry_keeps_physical_rows_and_logical_tail_separate() -> Result<()> {
    for (codec, stored, input, output, expected) in [
        (Codec::Iq2Xxs, 2560, 2560, 640, 422400),
        (Codec::Q2K, 768, 640, 2560, 645120),
    ] {
        let geometry = PackedGeometry::new(codec, stored, input, output, 512, expected)?;
        assert_eq!(geometry.matrix_bytes(), expected);
        assert_eq!(geometry.row_bytes(), expected / output);
        assert_eq!(geometry.packed_bytes(), expected * 512);
        assert_eq!(geometry.stored_input(), stored);
        assert_eq!(geometry.input(), input);
        assert_eq!(geometry.slots(), 512);
        let broadcast = ProjectionRows::new(geometry, 10, 0, output * 4)?;
        assert_eq!(broadcast.input_bytes(), geometry.input_bytes());
        assert_eq!(broadcast.output_bytes(), output * 4 * 10);
        assert_eq!(broadcast.slot_id_bytes(), 40);
        let strided =
            ProjectionRows::new(geometry, 10, geometry.input_bytes() + 8, output * 4 + 12)?;
        assert_eq!(strided.input_bytes(), 10 * geometry.input_bytes() + 9 * 8);
        assert_eq!(strided.output_bytes(), 10 * output * 4 + 9 * 12);
    }
    Ok(())
}

#[test]
fn packed_geometry_rejects_partial_blocks_bad_strides_and_overflow() -> Result<()> {
    let valid = PackedGeometry::new(Codec::Q2K, 768, 640, 13, 3, 13 * 252 + 17)?;
    for (codec, stored, input, output, slots, stride) in [
        (Codec::Q8_0, 768, 640, 13, 3, 4096),
        (Codec::Q2K, 767, 640, 13, 3, 4096),
        (Codec::Q2K, 768, 769, 13, 3, 4096),
        (Codec::Q2K, 768, 0, 13, 3, 4096),
        (Codec::Q2K, 768, 640, 0, 3, 4096),
        (Codec::Q2K, 768, 640, 13, 0, 4096),
        (Codec::Q2K, 768, 640, 13, 3, 13 * 252 - 1),
        (Codec::Q2K, 768, 640, 13, 3, usize::MAX),
        (Codec::Q2K, usize::MAX, 640, 13, 3, usize::MAX),
    ] {
        assert!(PackedGeometry::new(codec, stored, input, output, slots, stride).is_err());
    }
    assert!(ProjectionRows::new(valid, 0, 0, 52).is_err());
    assert!(ProjectionRows::new(valid, 1, 639 * 4, 52).is_err());
    assert!(ProjectionRows::new(valid, 1, 640 * 4 + 1, 52).is_err());
    assert!(ProjectionRows::new(valid, 1, 0, 51).is_err());
    assert!(ProjectionRows::new(valid, 1, 0, 54).is_err());
    assert!(ProjectionRows::new(valid, 2, usize::MAX - 3, 52).is_err());
    assert!(ProjectionRows::new(valid, 2, 0, usize::MAX - 3).is_err());
    Ok(())
}

#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use crate::metal::testing::{GUARD, Guarded, read, upload};
    use crate::metal::{Binding, Metal};
    use half::{bf16, f16};

    fn synthetic(geometry: PackedGeometry) -> Vec<u8> {
        let mut bytes = vec![0xa5; geometry.packed_bytes()];
        let mut random = 0x9e3779b9u32;
        for slot in 0..geometry.slots() {
            for row in 0..geometry.output() {
                let start = slot * geometry.slot_stride() + row * geometry.row_bytes();
                for (block_index, block) in bytes[start..start + geometry.row_bytes()]
                    .chunks_exact_mut(geometry.codec().block_bytes())
                    .enumerate()
                {
                    for byte in block.iter_mut() {
                        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                        *byte = (random >> 24) as u8;
                    }
                    let scale = ((slot * 7 + row * 3 + block_index) % 17) as f32 / 512.0 - 0.015625;
                    let offset = if geometry.codec() == Codec::Q2K {
                        80
                    } else {
                        0
                    };
                    block[offset..offset + 2]
                        .copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
                    if geometry.codec() == Codec::Q2K {
                        block[82..84]
                            .copy_from_slice(&f16::from_f32(scale * 0.5).to_bits().to_le_bytes());
                    }
                }
            }
        }
        bytes
    }

    fn activation(codec: Codec, input: usize, route: usize) -> Vec<u8> {
        (0..input)
            .flat_map(|col| {
                let value = ((col * 19 + route * 31) % 151) as f32 / 53.0 - 1.3;
                if codec == Codec::Iq2Xxs {
                    bf16::from_f32(value).to_bits().to_le_bytes().to_vec()
                } else {
                    value.to_le_bytes().to_vec()
                }
            })
            .collect()
    }

    fn decoded_rows(geometry: PackedGeometry, weights: &[u8]) -> Result<Vec<Vec<f32>>> {
        (0..geometry.slots())
            .flat_map(|slot| {
                (0..geometry.output()).map(move |row| {
                    let start = slot * geometry.slot_stride() + row * geometry.row_bytes();
                    let mut values = vec![0.0; geometry.stored_input()];
                    geometry
                        .codec()
                        .decode(&weights[start..start + geometry.row_bytes()], &mut values)?;
                    Ok(values)
                })
            })
            .collect()
    }

    fn compare_projection(
        geometry: PackedGeometry,
        decoded: &[Vec<f32>],
        ids: &[u32],
        inputs: &[u8],
        rows: ProjectionRows,
        output: &[u8],
    ) -> Result<()> {
        for (route, &slot) in ids.iter().enumerate() {
            for row in 0..geometry.output() {
                let weights = &decoded[slot as usize * geometry.output() + row];
                let mut expected = 0.0f64;
                let mut magnitude = 0.0f64;
                for (col, &weight) in weights.iter().take(geometry.input()).enumerate() {
                    let p = route * rows.input_stride + col * geometry.input_element_bytes();
                    let value = if geometry.codec() == Codec::Iq2Xxs {
                        bf16::from_bits(u16::from_le_bytes(inputs[p..p + 2].try_into()?)).to_f32()
                    } else {
                        f32::from_le_bytes(inputs[p..p + 4].try_into()?)
                    };
                    let product = f64::from(weight) * f64::from(value);
                    expected += product;
                    magnitude += product.abs();
                }
                let p = route * rows.output_stride + row * 4;
                let actual = f32::from_le_bytes(output[p..p + 4].try_into()?);
                // FP32 local sums and the SIMD reduction are compared to rows
                // decoded separately and accumulated in FP64, and the output has
                // no BF16 fold.
                let tolerance = 2e-6 * magnitude + 1e-6;
                ensure!(
                    actual.is_finite() && (f64::from(actual) - expected).abs() <= tolerance,
                    "packed projection mismatch {:?}: route {route} slot {slot} row {row}: {actual} != {expected}, tolerance {tolerance}",
                    geometry.codec()
                );
            }
        }
        Ok(())
    }

    fn check_guarded_projection(
        geometry: PackedGeometry,
        weights: &[u8],
        decoded: &[Vec<f32>],
        broadcast: bool,
        zero: bool,
    ) -> Result<()> {
        let metal = Metal::new()?;
        let projection = PackedProjection::new(&metal, geometry)?;
        let ids = [2u32, 0, 2, 1];
        let rows = ProjectionRows::new(
            geometry,
            ids.len(),
            if broadcast {
                0
            } else {
                geometry.input_bytes() + 8
            },
            geometry.output_bytes() + 12,
        )?;
        let mut inputs = vec![GUARD; rows.input_bytes()];
        for route in 0..if broadcast { 1 } else { ids.len() } {
            let start = route * rows.input_stride;
            let values = if zero {
                vec![0; geometry.input_bytes()]
            } else {
                activation(geometry.codec(), geometry.input(), route)
            };
            inputs[start..start + values.len()].copy_from_slice(&values);
        }
        let ids_bytes: Vec<_> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = Guarded::with(&metal, weights, 17)?;
        let i = Guarded::with(&metal, &ids_bytes, 4)?;
        let x = Guarded::with(&metal, &inputs, 8)?;
        let y = Guarded::with(&metal, &vec![GUARD; rows.output_bytes()], 12)?;
        let status = Guarded::with(&metal, &0u32.to_le_bytes(), 4)?;
        let mut batch = metal.batch()?;
        // SAFETY: The guarded allocations are distinct, correctly typed and held
        // stable, while the logical input has no allocation for the packed row
        // tail.
        unsafe {
            projection.encode(
                &mut batch,
                ProjectionBindings {
                    weights: w.binding(),
                    slot_ids: i.binding(),
                    input: x.binding(),
                    output: y.binding(),
                    status: status.binding(),
                },
                rows,
            )?;
        }
        assert!(w.binding().buffer.write_bytes(0, &weights[..1]).is_err());
        assert!(status.binding().buffer.read_bytes(0, &mut [0; 4]).is_err());
        batch.submit().wait()?;
        assert_eq!(w.read()?, weights);
        assert_eq!(i.read()?, ids_bytes);
        assert_eq!(x.read()?, inputs);
        assert_eq!(status.read()?, [0; 4]);
        let output = y.read()?;
        for route in 0..ids.len() - 1 {
            let start = route * rows.output_stride + geometry.output_bytes();
            assert!(output[start..start + 12].iter().all(|&v| v == GUARD));
        }
        compare_projection(geometry, decoded, &ids, &inputs, rows, &output)
    }

    #[test]
    fn packed_metal_matches_decoded_f64_with_slots_offsets_guards_and_tail() -> Result<()> {
        for (codec, stored, input) in [(Codec::Iq2Xxs, 512, 333), (Codec::Q2K, 768, 640)] {
            let matrix = codec.row_bytes(stored)? * 13;
            let geometry = PackedGeometry::new(codec, stored, input, 13, 3, matrix + 17)?;
            let weights = synthetic(geometry);
            let decoded = decoded_rows(geometry, &weights)?;
            for broadcast in [false, true] {
                check_guarded_projection(geometry, &weights, &decoded, broadcast, false)?;
                check_guarded_projection(geometry, &weights, &decoded, broadcast, true)?;
            }
        }
        Ok(())
    }

    #[test]
    fn packed_metal_flags_invalid_slots_and_nonfinite_outputs() -> Result<()> {
        for codec in [Codec::Iq2Xxs, Codec::Q2K] {
            let geometry = PackedGeometry::new(codec, 256, 256, 9, 1, codec.row_bytes(256)? * 9)?;
            let metal = Metal::new()?;
            let projection = PackedProjection::new(&metal, geometry)?;
            let w = upload(&metal, &synthetic(geometry))?;
            let ids = upload(&metal, &u32::MAX.to_le_bytes())?;
            let x = upload(&metal, &activation(codec, 256, 0))?;
            let y = upload(&metal, &vec![0; geometry.output_bytes()])?;
            let status = upload(&metal, &0u32.to_le_bytes())?;
            let rows = ProjectionRows::new(geometry, 1, 0, geometry.output_bytes())?;
            for invalid_slot in [true, false] {
                if !invalid_slot {
                    ids.write_bytes(0, &0u32.to_le_bytes())?;
                    let nan = if codec == Codec::Iq2Xxs {
                        0x7fc0u16.to_le_bytes().to_vec()
                    } else {
                        f32::NAN.to_le_bytes().to_vec()
                    };
                    x.write_bytes(0, &nan)?;
                }
                let mut batch = metal.batch()?;
                // SAFETY: Distinct typed allocations cover all declared spans.
                unsafe {
                    projection.encode(
                        &mut batch,
                        ProjectionBindings {
                            weights: Binding {
                                buffer: &w,
                                offset: 0,
                            },
                            slot_ids: Binding {
                                buffer: &ids,
                                offset: 0,
                            },
                            input: Binding {
                                buffer: &x,
                                offset: 0,
                            },
                            output: Binding {
                                buffer: &y,
                                offset: 0,
                            },
                            status: Binding {
                                buffer: &status,
                                offset: 0,
                            },
                        },
                        rows,
                    )?;
                }
                batch.submit().wait()?;
                let flags = u32::from_le_bytes(read(&status)?[..4].try_into()?);
                assert_eq!(
                    flags,
                    if invalid_slot {
                        INVALID_SLOT
                    } else {
                        INVALID_SLOT | NONFINITE
                    }
                );
                if invalid_slot {
                    assert_eq!(
                        &read(&y)?[..geometry.output_bytes()],
                        &vec![0; geometry.output_bytes()]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_metal_rejects_short_or_misaligned_binding_extents() -> Result<()> {
        let geometry = PackedGeometry::new(Codec::Q2K, 768, 640, 13, 3, 13 * 252)?;
        let rows = ProjectionRows::new(geometry, 2, 640 * 4, 52)?;
        let metal = Metal::new()?;
        let projection = PackedProjection::new(&metal, geometry)?;
        let buffers = [
            metal.shared_buffer(geometry.packed_bytes())?,
            metal.shared_buffer(rows.slot_id_bytes())?,
            metal.shared_buffer(rows.input_bytes())?,
            metal.shared_buffer(rows.output_bytes())?,
            metal.shared_buffer(4)?,
        ];
        for index in 0..5 {
            let mut bindings = ProjectionBindings {
                weights: Binding {
                    buffer: &buffers[0],
                    offset: 0,
                },
                slot_ids: Binding {
                    buffer: &buffers[1],
                    offset: 0,
                },
                input: Binding {
                    buffer: &buffers[2],
                    offset: 0,
                },
                output: Binding {
                    buffer: &buffers[3],
                    offset: 0,
                },
                status: Binding {
                    buffer: &buffers[4],
                    offset: 0,
                },
            };
            let selected = match index {
                0 => &mut bindings.weights,
                1 => &mut bindings.slot_ids,
                2 => &mut bindings.input,
                3 => &mut bindings.output,
                _ => &mut bindings.status,
            };
            selected.offset = 1;
            let mut batch = metal.batch()?;
            // SAFETY: Encoding must reject the invalid extent before dispatch.
            assert!(unsafe { projection.encode(&mut batch, bindings, rows) }.is_err());
        }
        Ok(())
    }

    fn external_decoded_rows(geometry: PackedGeometry, weights: &[u8]) -> Result<Vec<Vec<f32>>> {
        let mut input = Vec::new();
        for slot in 0..geometry.slots() {
            for row in 0..geometry.output() {
                let start = slot * geometry.slot_stride() + row * geometry.row_bytes();
                input.extend_from_slice(&(geometry.codec() as u32).to_le_bytes());
                input.extend_from_slice(&(geometry.stored_input() as u32).to_le_bytes());
                input.extend_from_slice(&(geometry.row_bytes() as u32).to_le_bytes());
                input.extend_from_slice(&weights[start..start + geometry.row_bytes()]);
            }
        }
        let output = crate::ggml::tests::run_oracle(
            input,
            geometry.slots() * geometry.output() * geometry.stored_input() * 4,
        )?;
        let rows: Vec<Vec<f32>> = output
            .chunks_exact(geometry.stored_input() * 4)
            .map(|row| {
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            })
            .collect();
        ensure!(
            rows.iter().flatten().all(|v| v.is_finite()),
            "external GGML decoder returned nonfinite weights"
        );
        Ok(rows)
    }

    #[test]
    #[ignore = "requires explicit Qwen GGUF, independent GGML decoder and exclusive GPU ownership"]
    fn selected_real_packed_metal_matches_independent_ggml_f64() -> Result<()> {
        use crate::package::gguf::FileSet;

        let path = std::env::var_os("MOESPRESSO_TEST_PACKAGE")
            .context("MOESPRESSO_TEST_PACKAGE is required")?;
        let files = FileSet::open(path)?;
        for (codec, stored, input, full_output, role) in [
            (Codec::Iq2Xxs, 2560, 2560, 640, "ffn_gate_exps"),
            (Codec::Iq2Xxs, 2560, 2560, 640, "ffn_up_exps"),
            (Codec::Q2K, 768, 640, 2560, "ffn_down_exps"),
        ] {
            let (name, source) = files
                .tensors
                .iter()
                .find(|(name, source)| {
                    name.contains(role)
                        && source.tensor().storage.id == codec as u32
                        && source.tensor().shape == [stored as u64, full_output as u64, 512]
                })
                .with_context(|| format!("missing compatible {role} tensor"))?;
            let selected_rows = [
                0,
                1,
                2,
                31,
                63,
                127,
                128,
                255,
                256,
                511,
                full_output / 2,
                full_output - 2,
                full_output - 1,
            ];
            let row_bytes = codec.row_bytes(stored)?;
            let matrix_bytes = selected_rows.len() * row_bytes;
            let geometry = PackedGeometry::new(
                codec,
                stored,
                input,
                selected_rows.len(),
                3,
                matrix_bytes + 17,
            )?;
            let mut weights = vec![0xa5; geometry.packed_bytes()];
            for (slot, expert) in [0, 256, 511].into_iter().enumerate() {
                for (row, &source_row) in selected_rows.iter().enumerate() {
                    let start = slot * geometry.slot_stride() + row * row_bytes;
                    source.read_into(
                        ((expert * full_output + source_row) * row_bytes) as u64,
                        &mut weights[start..start + row_bytes],
                    )?;
                }
            }
            let decoded = external_decoded_rows(geometry, &weights)?;
            check_guarded_projection(geometry, &weights, &decoded, false, false)?;
            check_guarded_projection(geometry, &weights, &decoded, true, false)?;
            println!(
                "GGML_METAL_SELECTED codec={codec:?} tensor={name} experts=3 rows={} stored_input={stored} logical_input={input}; independent CPU decoding and FP64 dot reference",
                selected_rows.len()
            );
        }
        Ok(())
    }
}
