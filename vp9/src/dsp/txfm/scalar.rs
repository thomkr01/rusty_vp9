//! Scalar reference transform kernels: the generic 2-D drivers on one `i32`
//! lane, and the per-coefficient quantiser definitions.

use super::generic;
use super::{QuantStorage, QuantTerms, TxfmFns};

pub(crate) fn txfm_fns() -> TxfmFns {
    TxfmFns {
        quantize_from_widening: quantize_from::<i16, i32>,
        forward_dct_raster: [
            forward_4_raster,
            forward_8_raster,
            forward_16_raster,
            forward_32_raster,
        ],
    }
}

/// Raster-storing forward DCTs (VP9's layout).
macro_rules! scalar_raster {
    ($($name:ident, $layout:ident);*) => {$(
        unsafe fn $name(residual: &[i16], stride: usize, out: &mut [i16]) {
            // SAFETY: the scalar lane type needs no special CPU support.
            unsafe { generic::$layout::<i32>(residual, stride, out) }
        }
    )*};
}

scalar_raster!(forward_4_raster, forward_4_layout; forward_8_raster, forward_8_layout;
               forward_16_raster, forward_16_layout; forward_32_raster, forward_32_layout);

unsafe fn quantize_from<S: QuantStorage, D: QuantStorage>(
    coeffs: &[S],
    q: &QuantTerms,
    out: &mut [D],
) -> u32 {
    let mut nonzero = 0;
    for (i, (&c, level)) in coeffs.iter().zip(out.iter_mut()).enumerate() {
        let value = q.level(c.widen(), i);
        *level = D::narrow(value);
        nonzero += u32::from(value != 0);
    }
    nonzero
}

/// The reference quantiser on `src[i]` into `dst[i]` for `i` in
/// `first..len` (the SIMD kernels' ragged tails); returns the number of
/// non-zero levels.
///
/// # Safety
///
/// `src` and `dst` hold `len` values; they are either disjoint or equal
/// (in place).
#[inline]
pub(crate) unsafe fn quantize_tail<S: QuantStorage, D: QuantStorage>(
    src: *const S,
    dst: *mut D,
    first: usize,
    len: usize,
    q: &QuantTerms,
) -> u32 {
    let mut nonzero = 0;
    for i in first..len {
        // SAFETY: `i < len` (caller contract); read before written.
        unsafe {
            let level = q.level((*src.add(i)).widen(), i);
            *dst.add(i) = D::narrow(level);
            nonzero += u32::from(level != 0);
        }
    }
    nonzero
}

/// The SIMD kernels quantise whole vectors from coefficient 0, at the AC
/// step: their loads then match the forward transform's aligned vector
/// stores (store-to-load forwarding) and no AC vector straddles a ragged
/// start. This replaces level 0 by the DC step's level of `dc` (coefficient
/// 0, read before the vector pass, which may run in place) and returns the
/// vector pass's non-zero count `nonzero` corrected for it.
///
/// # Safety
///
/// `dst` holds at least one value, written by the vector pass.
#[inline]
pub(crate) unsafe fn fix_dc<D: QuantStorage>(
    dst: *mut D,
    dc: i32,
    nonzero: u32,
    q: &QuantTerms,
) -> u32 {
    // SAFETY: caller contract.
    let at_ac_step = unsafe { (*dst).widen() };
    let level = q.level(dc, 0);
    // SAFETY: caller contract.
    unsafe { *dst = D::narrow(level) };
    nonzero - u32::from(at_ac_step != 0) + u32::from(level != 0)
}
