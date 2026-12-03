//! PLE projection loading and shader selection by parameter convention.

use crate::package::{DirectWeight, Package};
use anyhow::{Result, ensure};

pub(crate) fn projection(package: &Package, name: &str, shape: &[usize]) -> Result<DirectWeight> {
    let weight = package.direct_weight(name)?;
    ensure!(
        weight.shape == shape && weight.format.is_quantized_projection(),
        "PLE projection geometry or storage differs"
    );
    Ok(weight)
}

pub(crate) fn source(prefix: &str, gamma: bool, conv_f32: bool) -> String {
    format!(
        "{}{}{}",
        if gamma {
            "#define PLE_GGUF_NORMS 1\n"
        } else {
            ""
        },
        if conv_f32 {
            "#define PLE_F32_CONV 1\n"
        } else {
            ""
        },
        prefix
    )
}
