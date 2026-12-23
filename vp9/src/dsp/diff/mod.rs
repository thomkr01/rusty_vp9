//! Residual and distortion kernels between a source block and its
//! prediction.
//!
//! - **Residual:** `src - pred` as `i16`, row-major at a given stride.
//! - **Sub-pixel variance:** the sum and sum of squares ([`Variance`]) of
//!   `src` against a bilinear prediction at 1/8-sample offsets, as libaom's
//!   `aom_sub_pixel_variance` (two passes, each `(a * f0 + b * f1 + 64) >> 7`
//!   with `bilinear_filters_2t`), but `src - pred`, which flips the sign of
//!   `sum` only.
//! - **Plane SSE:** the total squared error of two planes.
//!
//! # Kernel contract
//!
//! Every kernel is an `unsafe fn`, called only from [`crate::dsp::Dsp`], which
//! guarantees the CPU supports the kernel's ISA and that every slice covers
//! its block at its stride: `h` rows of `w` samples (`w` fixed by the
//! kernel), and for the sub-pixel reference `h + 1` rows of `w + 1`.

#[allow(unsafe_code)]
pub(crate) mod generic;
pub(crate) mod scalar;

#[allow(unsafe_code)]
pub(crate) mod avx2;

/// Sum and sum of squares of the differences `src - pred` over a block.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Variance {
    /// Sum of squared differences (at most `4096 * 255^2` for 64x64).
    pub sse: u32,
    /// Sum of differences.
    pub sum: i32,
}

impl Variance {}

/// Positions of the bilinear sub-pixel filter (1/8 sample).
pub const SUBPEL_VARIANCE_POSITIONS: usize = 8;

/// libaom `bilinear_filters_2t`: taps `(128 - 16 k, 16 k)` at offset `k/8`.
pub(crate) fn bilinear_taps(offset: usize) -> (i16, i16) {
    let second = 16 * offset as i16;
    (128 - second, second)
}

/// `src - pred` into `out` (`w` wide), optionally returning its absolute sum.
pub(crate) type ResidualFn = unsafe fn(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
    out: &mut [i16],
    out_stride: usize,
    h: usize,
) -> u32;

/// Variance of `src` against a bilinear sub-pixel prediction from `rf`.
pub(crate) type SubpelVarianceFn = unsafe fn(
    rf: &[u8],
    ref_stride: usize,
    x_offset: usize,
    y_offset: usize,
    src: &[u8],
    src_stride: usize,
    h: usize,
) -> Variance;

/// Total squared error over two planes of the same size.
pub(crate) type PlaneSseFn =
    unsafe fn(&crate::common::PlaneView<'_>, &crate::common::PlaneView<'_>) -> u64;

/// One ISA's residual kernels, indexed by width class (4..64).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DiffFns {
    pub residual: [ResidualFn; 5],
    pub sub_pixel_variance: [SubpelVarianceFn; 5],
    pub plane_sse: PlaneSseFn,
}
