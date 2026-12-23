//! AVX2 copy/average rows and sixteen-pixel byte-to-word preparation.

use super::rows::Ops;
use core::arch::x86_64::{
    _mm_avg_epu8, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_loadl_epi64, _mm_loadu_si128,
    _mm_storel_epi64, _mm_storeu_si128, _mm256_avg_epu8, _mm256_loadu_si256, _mm256_storeu_si256,
};

pub(super) struct Avx2;
impl Ops for Avx2 {
    const COPY_BYTES: usize = 32;
    const ROWS: usize = 1;
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn copy_width<const W: usize, const AVG: bool>(
        src: &[u8],
        ss: usize,
        dst: &mut [u8],
        ds: usize,
        w: usize,
        h: usize,
    ) {
        // SAFETY: forwarded rectangle and ISA contract. Only this width's
        // loop can contribute register saves to its frame.
        unsafe { super::rows::copy_width::<Self, W, AVG>(src, ss, dst, ds, w, h) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn copy<const N: usize, const AVG: bool>(src: *const u8, dst: *mut u8) {
        // SAFETY: the validated row contains exactly the selected span.
        unsafe {
            if N == 32 {
                let a = _mm256_loadu_si256(src.cast());
                let a = if AVG {
                    _mm256_avg_epu8(a, _mm256_loadu_si256(dst.cast()))
                } else {
                    a
                };
                _mm256_storeu_si256(dst.cast(), a);
            } else if N == 16 {
                let a = _mm_loadu_si128(src.cast());
                let a = if AVG {
                    _mm_avg_epu8(a, _mm_loadu_si128(dst.cast()))
                } else {
                    a
                };
                _mm_storeu_si128(dst.cast(), a);
            } else if N == 8 {
                let a = _mm_loadl_epi64(src.cast());
                let a = if AVG {
                    _mm_avg_epu8(a, _mm_loadl_epi64(dst.cast()))
                } else {
                    a
                };
                _mm_storel_epi64(dst.cast(), a);
            } else if N == 4 {
                let a = _mm_cvtsi32_si128(src.cast::<i32>().read_unaligned());
                let a = if AVG {
                    _mm_avg_epu8(a, _mm_cvtsi32_si128(dst.cast::<i32>().read_unaligned()))
                } else {
                    a
                };
                dst.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(a));
            } else {
                super::scalar::Scalar::copy::<N, AVG>(src, dst);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn copy<const AVG: bool>(
    src: &[u8],
    ss: usize,
    dst: &mut [u8],
    ds: usize,
    w: usize,
    h: usize,
) {
    // SAFETY: validated rectangle; dispatcher checked AVX2 support.
    unsafe { super::rows::copy::<Avx2, AVG>(src, ss, dst, ds, w, h) }
}
