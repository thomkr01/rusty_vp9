//! AVX2 sample kernels (x86-64).
//!
//! Moments: `vpsadbw` against zero gives row sums; squares come from widening
//! to 16 bits and `vpmaddwd` with itself. Downscale: `vpmaddubsw` with ones
//! sums horizontal pairs, the two rows are added, rounded and packed; 32
//! outputs per iteration, then one of 16 where the tail holds it, with the scalar
//! row function for the rest.
//!
//! Kernel contract: see the `sample` module docs.

use core::arch::x86_64::{
    __m256i, _mm_storeu_si128, _mm256_add_epi16, _mm256_castsi256_si128, _mm256_loadu_si256,
    _mm256_maddubs_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_srli_epi16, _mm256_storeu_si256,
};

use super::{SampleFns, scalar};

/// Outputs produced per iteration of the downscale loop.
const DOWNSCALE_STEP: usize = 32;
/// Outputs of the downscale's half step, for a tail of at least that many
/// (`box_means_16` once): the tail left to the scalar row is then under 16
/// outputs.
const DOWNSCALE_HALF_STEP: usize = DOWNSCALE_STEP / 2;

/// The AVX2 kernel table.
///
/// # Safety
///
/// The CPU must support AVX2.
pub(crate) unsafe fn sample_fns() -> SampleFns {
    SampleFns { downscale_2x }
}

/// # Safety
///
/// Kernel contract (`sample` module docs).
#[target_feature(enable = "avx2")]
unsafe fn downscale_2x(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    w: usize,
    h: usize,
) {
    let simd_width = w - w % DOWNSCALE_STEP;
    let half_step = w - simd_width >= DOWNSCALE_HALF_STEP;
    let tail = simd_width + if half_step { DOWNSCALE_HALF_STEP } else { 0 };
    for y in 0..h {
        let top = &src[2 * y * src_stride..];
        let bottom = &src[(2 * y + 1) * src_stride..];
        let out = &mut dst[y * dst_stride..y * dst_stride + w];
        for x in (0..simd_width).step_by(DOWNSCALE_STEP) {
            // SAFETY: input bytes 2x .. 2x + 64 lie within the 2w-wide
            // source rows, since x + 32 <= w (kernel contract).
            let (left, right) = unsafe {
                (
                    box_means_16(top.as_ptr().add(2 * x), bottom.as_ptr().add(2 * x)),
                    box_means_16(
                        top.as_ptr().add(2 * x + 32),
                        bottom.as_ptr().add(2 * x + 32),
                    ),
                )
            };
            // packus interleaves 128-bit lanes: [l0-7, r0-7, l8-15, r8-15];
            // the permute restores [l0-15, r0-15].
            let packed =
                _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(left, right));
            // SAFETY: outputs x..x + 32 are inside the w-wide output row.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(x).cast(), packed) };
        }
        if half_step {
            let x = simd_width;
            // SAFETY: input bytes 2x .. 2x + 32 lie within the 2w-wide
            // source rows, since x + 16 <= w (kernel contract).
            let means =
                unsafe { box_means_16(top.as_ptr().add(2 * x), bottom.as_ptr().add(2 * x)) };
            // packus of the means with themselves: [m0-7, m0-7, m8-15,
            // m8-15]; quadwords 0 and 2 are the 16 means in order.
            let packed = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b00_00_10_00>(
                _mm256_packus_epi16(means, means),
            ));
            // SAFETY: outputs x..x + 16 are inside the w-wide output row.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().add(x).cast(), packed) };
        }
        scalar::downscale_2x_row(&top[2 * tail..], &bottom[2 * tail..], &mut out[tail..]);
    }
}

/// Rounded 2x2 box means for 16 outputs, as 16-bit lanes, from 32 bytes of
/// each input row.
///
/// # Safety
///
/// 32 bytes must be readable at `top` and at `bottom`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn box_means_16(top: *const u8, bottom: *const u8) -> __m256i {
    // SAFETY: guaranteed by the caller.
    let (t, b) = unsafe {
        (
            _mm256_loadu_si256(top.cast()),
            _mm256_loadu_si256(bottom.cast()),
        )
    };
    let ones = _mm256_set1_epi8(1);
    let sum = _mm256_add_epi16(_mm256_maddubs_epi16(t, ones), _mm256_maddubs_epi16(b, ones));
    _mm256_srli_epi16::<2>(_mm256_add_epi16(sum, _mm256_set1_epi16(2)))
}
