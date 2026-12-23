//! Scalar reference implementations of the sample kernels.

use super::{SampleFns, box_mean};

/// The scalar kernel table.
pub(crate) fn sample_fns() -> SampleFns {
    SampleFns { downscale_2x }
}

pub(crate) fn downscale_2x(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    w: usize,
    h: usize,
) {
    for y in 0..h {
        downscale_2x_row(
            &src[2 * y * src_stride..],
            &src[(2 * y + 1) * src_stride..],
            &mut dst[y * dst_stride..y * dst_stride + w],
        );
    }
}

/// One output row from two input rows. SIMD versions use it for the tail
/// columns that do not fill a register.
pub(crate) fn downscale_2x_row(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    for (x, o) in out.iter_mut().enumerate() {
        *o = box_mean(top[2 * x], top[2 * x + 1], bottom[2 * x], bottom[2 * x + 1]);
    }
}
