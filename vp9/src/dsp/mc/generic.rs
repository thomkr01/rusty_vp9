//! What the prediction kernels check.

/// Validate a rectangular footprint once before pointer-based lane accesses.
#[inline(always)]
pub(crate) fn check_plane<T>(data: &[T], stride: usize, w: usize, h: usize) {
    assert!(
        w > 0 && crate::dsp::bounds::covers_rect(data.len(), stride, w, h),
        "prediction plane footprint too small"
    );
}
