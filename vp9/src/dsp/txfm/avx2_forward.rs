//! [`super::narrow_forward`] on sixteen 16-bit AVX2 lanes: sixteen columns,
//! then sixteen row lines, per graph run. Rotations multiply interleaved
//! pairs with `vpmaddwd` (exact in 32 bits) and round back to 16;
//! equal-weight ones add or subtract first and take the rounding Q15 multiply
//! (`vpmulhrsw`).
//!
//! Kernel contract: see the `txfm` module docs.

#![allow(clippy::inline_always)]

use core::arch::x86_64::{
    __m256i, _mm_cvtsi32_si128, _mm256_abs_epi16, _mm256_add_epi16, _mm256_add_epi32,
    _mm256_adds_epu16, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mulhrs_epi16,
    _mm256_packs_epi32, _mm256_permute2x128_si256, _mm256_set1_epi16, _mm256_set1_epi32,
    _mm256_setzero_si256, _mm256_slli_epi16, _mm256_sra_epi32, _mm256_storeu_si256,
    _mm256_sub_epi16, _mm256_subs_epu16, _mm256_testz_si256, _mm256_unpackhi_epi16,
    _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi16, _mm256_unpacklo_epi32,
    _mm256_unpacklo_epi64,
};
use core::mem::MaybeUninit;

use super::forward_lanes::ForwardLanes;
use super::narrow_forward::{self, ForwardWords};
use crate::dsp::simd::avx2::I32x8;

/// Lines per vector.
const LANES: usize = 16;
/// Bits of the Q15 multiplier of `vpmulhrsw`.
const Q15_BITS: u32 = 15;

/// Sixteen lines' samples or butterfly values in 16-bit lanes.
#[derive(Clone, Copy)]
pub(super) struct Column(pub(super) __m256i);

impl ForwardLanes for Column {
    #[inline(always)]
    fn splat(value: i32) -> Self {
        // SAFETY: this type exists only inside the AVX2 kernel below.
        unsafe { Self(_mm256_set1_epi16(value as i16)) }
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        // Staged-row stages fit i16 (module docs).
        // SAFETY: as `splat`.
        unsafe { Self(_mm256_add_epi16(self.0, other.0)) }
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        // SAFETY: as `splat`.
        unsafe { Self(_mm256_sub_epi16(self.0, other.0)) }
    }
    #[inline(always)]
    fn half_btf(w0: i32, a: Self, w1: i32, b: Self, bit: u32) -> Self {
        // SAFETY: as `splat`.
        unsafe {
            // Equal weights: the sum or difference fits i16, and
            // the rounding Q15 multiply by `w << (15 - bit)` is libaom's
            // `round_shift(x * w, bit)`.
            if (w0 == w1 || w0 == -w1) && w0.abs() < (1 << bit) {
                let sum = if w0 == w1 {
                    _mm256_add_epi16(a.0, b.0)
                } else {
                    _mm256_sub_epi16(a.0, b.0)
                };
                let weight = _mm256_set1_epi16((w0 << (Q15_BITS - bit)) as i16);
                return Self(_mm256_mulhrs_epi16(sum, weight));
            }
        }
        Self::half_btf_wide(w0, a, w1, b, bit)
    }
    #[inline(always)]
    fn half_btf_wide(w0: i32, a: Self, w1: i32, b: Self, bit: u32) -> Self {
        // SAFETY: as `splat`. Each rounded result fits a word. Packing the
        // interleaved product sums restores the original lane order.
        unsafe {
            let weights = _mm256_set1_epi32((w0 & 0xFFFF) | (w1 << 16));
            let round = _mm256_set1_epi32(1 << (bit - 1));
            let count = _mm_cvtsi32_si128(bit as i32);
            let low = _mm256_madd_epi16(_mm256_unpacklo_epi16(a.0, b.0), weights);
            let high = _mm256_madd_epi16(_mm256_unpackhi_epi16(a.0, b.0), weights);
            Self(_mm256_packs_epi32(
                _mm256_sra_epi32(_mm256_add_epi32(low, round), count),
                _mm256_sra_epi32(_mm256_add_epi32(high, round), count),
            ))
        }
    }
}

impl ForwardWords for Column {
    const LANES: usize = LANES;
    type Norm = __m256i;
    type Wide = I32x8;

    #[inline(always)]
    fn load(src: &[i16]) -> Self {
        let src = &src[..LANES];
        // SAFETY: AVX2 kernels only; a 32-byte load of sixteen values.
        unsafe { Self(_mm256_loadu_si256(src.as_ptr().cast())) }
    }

    #[inline(always)]
    fn store(self, dst: &mut [MaybeUninit<i16>]) {
        let dst = &mut dst[..LANES];
        // SAFETY: AVX2 kernels only; a 32-byte store of sixteen values.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), self.0) }
    }

    #[inline(always)]
    fn shift_left_2(self) -> Self {
        // SAFETY: AVX2 kernels only; register arithmetic.
        unsafe { Self(_mm256_slli_epi16::<2>(self.0)) }
    }

    #[inline(always)]
    fn round_shift<const SHIFT: u32>(self) -> Self {
        // `(x * 2^(15 - SHIFT) + 2^14) >> 15` is `(x + 2^(SHIFT - 1)) >>
        // SHIFT` exactly: the product is formed in 32 bits.
        // SAFETY: AVX2 kernels only; register arithmetic.
        unsafe {
            Self(_mm256_mulhrs_epi16(
                self.0,
                _mm256_set1_epi16(1 << (Q15_BITS - SHIFT)),
            ))
        }
    }

    #[inline(always)]
    fn transpose(tile: &mut [Self]) {
        // Plain loops, not `array::map`: its closure can be compiled as a
        // function of its own, outside the AVX2 context of the kernel.
        let tile: &mut [Self; LANES] = tile.try_into().unwrap();
        let mut rows = [Self::norm_zero(); LANES];
        for (row, column) in rows.iter_mut().zip(tile.iter()) {
            *row = column.0;
        }
        for (column, row) in tile.iter_mut().zip(transpose16(rows)) {
            *column = Self(row);
        }
    }

    #[inline(always)]
    fn norm_zero() -> __m256i {
        // SAFETY: AVX2 kernels only.
        unsafe { _mm256_setzero_si256() }
    }

    #[inline(always)]
    fn accumulate_l1(self, norm: __m256i) -> __m256i {
        // SAFETY: AVX2 kernels only; `|i16::MIN|` reads correctly as
        // unsigned, and the sum saturates.
        unsafe { _mm256_adds_epu16(norm, _mm256_abs_epi16(self.0)) }
    }

    #[inline(always)]
    fn within_limit(norm: __m256i, limit: u16) -> bool {
        // SAFETY: AVX2 kernels only; a lane above `limit` leaves a nonzero
        // saturating difference.
        unsafe {
            let excess = _mm256_subs_epu16(norm, _mm256_set1_epi16(limit as i16));
            _mm256_testz_si256(excess, excess) != 0
        }
    }

    #[inline(always)]
    fn wide_rows<const N: usize>(buf: &[i16], r0: usize, out: &mut [i16]) {
        // SAFETY: `Column` values exist only inside AVX2 kernels.
        unsafe { wide_rows::<N>(buf, r0, out) }
    }
}

/// [`ForwardWords::wide_rows`] compiled for AVX2: outside a function of its
/// ISA every intrinsic of the 32-bit graph would be an out-of-line call.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn wide_rows<const N: usize>(buf: &[i16], r0: usize, out: &mut [i16]) {
    narrow_forward::wide_row_batch::<I32x8, N>(buf, r0, LANES, out);
}

/// Defines AVX2 entry points of [`narrow_forward::forward`].
macro_rules! word_forward {
    ($($name:ident, $n:literal);* $(;)?) => {$(
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn $name(residual: &[i16], stride: usize, out: &mut [i16]) {
            // SAFETY: AVX2 is enabled; forwarded kernel contract.
            unsafe {
                narrow_forward::forward::<Column, $n>(residual, stride, out);
            }
        }
    )*};
}

word_forward!(
    forward_16_raster, 16;
    forward_32_raster, 32;
);

/// `vperm2i128` selectors: the low halves of both operands, or the high.
const LOW_HALVES: i32 = 0x20;
const HIGH_HALVES: i32 = 0x31;

/// Transpose a 16x16 tile of 16-bit values: `out[c]` lane `r` is `rows[r]`
/// lane `c`. Words, then dwords, then qwords are interleaved within each
/// 128-bit half, and the halves are finally exchanged across rows 0-7 and
/// 8-15.
#[inline(always)]
pub(crate) fn transpose16(rows: [__m256i; LANES]) -> [__m256i; LANES] {
    // SAFETY: called only from the AVX2 kernel below.
    unsafe {
        // `words[2p + h]`: rows 2p, 2p + 1 interleaved, columns 4h..4h + 4
        // of each half.
        let words: [__m256i; LANES] = core::array::from_fn(|k| {
            let (x, y) = (rows[k & !1], rows[k | 1]);
            if k % 2 == 0 {
                _mm256_unpacklo_epi16(x, y)
            } else {
                _mm256_unpackhi_epi16(x, y)
            }
        });
        // `dwords[4g + q]`: rows 4g..4g + 4, columns 2q, 2q + 1 of each half.
        let dwords: [__m256i; LANES] = core::array::from_fn(|k| {
            let (quad, pair) = (k / 4, k % 4);
            let half = pair / 2;
            let (first, second) = (words[4 * quad + half], words[4 * quad + 2 + half]);
            if pair % 2 == 1 {
                _mm256_unpackhi_epi32(first, second)
            } else {
                _mm256_unpacklo_epi32(first, second)
            }
        });
        // `qwords[8o + c]`: rows 8o..8o + 8, column c of each half.
        let qwords: [__m256i; LANES] = core::array::from_fn(|k| {
            let (o, c) = (k / 8, k % 8);
            let (x, y) = (dwords[8 * o + c / 2], dwords[8 * o + 4 + c / 2]);
            if c % 2 == 1 {
                _mm256_unpackhi_epi64(x, y)
            } else {
                _mm256_unpacklo_epi64(x, y)
            }
        });
        core::array::from_fn(|c| {
            let (x, y) = (qwords[c % 8], qwords[8 + c % 8]);
            if c < 8 {
                _mm256_permute2x128_si256::<LOW_HALVES>(x, y)
            } else {
                _mm256_permute2x128_si256::<HIGH_HALVES>(x, y)
            }
        })
    }
}
