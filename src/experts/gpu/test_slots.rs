use super::*;

impl BoundedExperts {
    /// Number of physical packed ranges, including a single full-resident range.
    pub(crate) fn gguf_chunk_count(&self) -> usize {
        match &self.storage {
            ExpertStorage::Gguf(chunks) => chunks.count(),
            _ => 0,
        }
    }

    pub(crate) fn gguf_chunk_range(&self, chunk: usize) -> Result<std::ops::Range<usize>> {
        match &self.storage {
            ExpertStorage::Gguf(chunks) => chunks.range(chunk),
            _ => anyhow::bail!("packed range requires GGUF expert storage"),
        }
    }

    pub(crate) fn gguf_projection(
        &self,
        chunk: usize,
        kind: Projection,
    ) -> Result<(Binding<'_>, crate::ggml::metal::PackedGeometry)> {
        match &self.storage {
            ExpertStorage::Gguf(chunks) => chunks.projection(chunk, kind),
            _ => anyhow::bail!("packed projection requires GGUF expert storage"),
        }
    }

    pub(crate) fn gguf_status(&self) -> Result<&Buffer> {
        match &self.storage {
            ExpertStorage::Gguf(chunks) => Ok(&chunks.status),
            _ => anyhow::bail!("packed status requires GGUF expert storage"),
        }
    }

    pub(crate) fn test_slot_projection_bindings(&self, slot: usize) -> Result<[Binding<'_>; 3]> {
        ensure!(slot < self.capacity, "test expert slot exceeds capacity");
        if let ExpertStorage::Gguf(chunks) = &self.storage {
            let chunk = (0..chunks.count())
                .find(|&index| chunks.range(index).is_ok_and(|range| range.contains(&slot)))
                .context("test GGUF slot is outside physical ranges")?;
            let local = slot - chunks.range(chunk)?.start;
            let binding = |kind| -> Result<Binding<'_>> {
                let (view, geometry) = chunks.projection(chunk, kind)?;
                Ok(Binding {
                    buffer: view.buffer,
                    offset: view.offset + local * geometry.slot_stride(),
                })
            };
            return Ok([
                binding(Projection::Gate)?,
                binding(Projection::Up)?,
                binding(Projection::Down)?,
            ]);
        }
        let (projections, local) = Self::projections_at(&self.storage, slot)?;
        let binding = |index: usize, kind| -> Result<Binding<'_>> {
            let view = projections[index].stream_bindings()[0];
            let bytes = IqkGemv::slot_stream_bytes(Geometry::from_projection(
                self.layer.projection(kind),
            )?)?[0];
            Ok(Binding {
                buffer: view.buffer,
                offset: view.offset + local * bytes,
            })
        };
        Ok([
            binding(0, Projection::Gate)?,
            binding(1, Projection::Up)?,
            binding(2, Projection::Down)?,
        ])
    }

    pub(super) fn test_slot_payload(&self, slot: usize) -> Result<Vec<u8>> {
        let mut row = Vec::new();
        if self.is_gguf() {
            for (binding, kind) in self
                .test_slot_projection_bindings(slot)?
                .into_iter()
                .zip(Projection::ALL)
            {
                let bytes = self.layer.projection(kind).nbytes;
                let start = row.len();
                row.resize(start + bytes, 0);
                binding
                    .buffer
                    .read_bytes(binding.offset, &mut row[start..])?;
            }
        } else {
            let (projections, local) = Self::projections_at(&self.storage, slot)?;
            for (projection, kind) in projections.into_iter().zip(Projection::ALL) {
                let geometry = Geometry::from_projection(self.layer.projection(kind))?;
                for (binding, bytes) in projection
                    .stream_bindings()
                    .into_iter()
                    .zip(IqkGemv::slot_stream_bytes(geometry)?)
                {
                    if bytes != 0 {
                        let start = row.len();
                        row.resize(start + bytes, 0);
                        binding
                            .buffer
                            .read_bytes(binding.offset + local * bytes, &mut row[start..])?;
                    }
                }
            }
        }
        Ok(row)
    }
}
