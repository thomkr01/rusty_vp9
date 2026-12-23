//! AVX2 residual and variance kernels: the generic kernels on 16 lanes (8
//! for 8-wide blocks, 4 for 4-wide ones).
//!
//! Kernel contract: see the `diff` module docs.

use super::generic;
use super::{DiffFns, Variance};
use crate::dsp::simd::avx2::{I16x4, I16x8, I16x16};

/// The residual table.
///
/// # Safety
///
/// The CPU must support AVX2 (`Isa::Avx2.is_supported()`).
pub(crate) unsafe fn diff_fns() -> DiffFns {
    DiffFns {
        residual: [
            residual_w4::<false>,
            residual_w8::<false>,
            residual_w16::<false>,
            residual_w32::<false>,
            residual_w64::<false>,
        ],
        sub_pixel_variance: [
            sub_pixel_variance_w4,
            sub_pixel_variance_w8,
            sub_pixel_variance_w16,
            sub_pixel_variance_w32,
            sub_pixel_variance_w64,
        ],
        plane_sse,
    }
}

/// Defines the four kernels of one width on one lane type.
macro_rules! width_kernels {
    ($lanes:ty, $width:literal, $residual:ident, $subpel:ident) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $residual<const SUM_ABS: bool>(
            src: &[u8],
            src_stride: usize,
            pred: &[u8],
            pred_stride: usize,
            out: &mut [i16],
            out_stride: usize,
            h: usize,
        ) -> u32 {
            // SAFETY: AVX2 is enabled and dispatch validated the buffers.
            unsafe {
                generic::residual::<$lanes, $width, SUM_ABS>(
                    src,
                    src_stride,
                    pred,
                    pred_stride,
                    out,
                    out_stride,
                    h,
                )
            }
        }

        #[target_feature(enable = "avx2")]
        unsafe fn $subpel(
            rf: &[u8],
            ref_stride: usize,
            x_offset: usize,
            y_offset: usize,
            src: &[u8],
            src_stride: usize,
            h: usize,
        ) -> Variance {
            // SAFETY: AVX2 is enabled for this function.
            unsafe {
                generic::sub_pixel_variance::<$lanes, $width>(
                    rf, ref_stride, x_offset, y_offset, src, src_stride, h,
                )
            }
        }
    };
}

width_kernels!(I16x4, 4, residual_w4, sub_pixel_variance_w4);
width_kernels!(I16x8, 8, residual_w8, sub_pixel_variance_w8);
width_kernels!(I16x16, 16, residual_w16, sub_pixel_variance_w16);
width_kernels!(I16x16, 32, residual_w32, sub_pixel_variance_w32);
width_kernels!(I16x16, 64, residual_w64, sub_pixel_variance_w64);

#[target_feature(enable = "avx2")]
unsafe fn plane_sse(a: &crate::common::PlaneView<'_>, b: &crate::common::PlaneView<'_>) -> u64 {
    // SAFETY: the dispatch verifies the ISA and that both planes match.
    unsafe {
        let w = a.width();
        if w < 8 {
            generic::plane_sse::<I16x4>(a, b)
        } else if w < 16 {
            generic::plane_sse::<I16x8>(a, b)
        } else {
            generic::plane_sse::<I16x16>(a, b)
        }
    }
}
