//! The AVX2 / SSE4.1 16-bit filter, pair, shuffle and tile operations:
//! [`I16FilterLanes`], [`I16Pairs`], [`I16x8Shuffles`], the 8x8 tiles of
//! `I16x16` and the SAO word lanes.

use super::super::{I16FilterLanes, I16Pairs, I16x8Shuffles, packed_pair};
use super::{I16x8, I16x16, I32x4, I32x8};
use core::arch::x86_64::{
    _mm_loadu_si128, _mm_madd_epi16, _mm_packs_epi32, _mm_set1_epi32, _mm_shuffle_epi8,
    _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi16,
    _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm256_madd_epi16, _mm256_packs_epi32,
    _mm256_permute4x64_epi64, _mm256_set1_epi32, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32,
    _mm256_unpackhi_epi64, _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
};

impl I16FilterLanes for I16x16 {
    #[inline(always)]
    fn transpose_groups8(rows: [Self; 8]) -> [Self; 8] {
        // SAFETY: AVX2 kernels only; in-lane unpacks transpose both 128-bit 8x8 tiles.
        unsafe {
            let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
            let (p0, p1) = (
                _mm256_unpacklo_epi16(r0.0, r1.0),
                _mm256_unpackhi_epi16(r0.0, r1.0),
            );
            let (p2, p3) = (
                _mm256_unpacklo_epi16(r2.0, r3.0),
                _mm256_unpackhi_epi16(r2.0, r3.0),
            );
            let (p4, p5) = (
                _mm256_unpacklo_epi16(r4.0, r5.0),
                _mm256_unpackhi_epi16(r4.0, r5.0),
            );
            let (p6, p7) = (
                _mm256_unpacklo_epi16(r6.0, r7.0),
                _mm256_unpackhi_epi16(r6.0, r7.0),
            );
            let (q0, q1) = (_mm256_unpacklo_epi32(p0, p2), _mm256_unpackhi_epi32(p0, p2));
            let (q2, q3) = (_mm256_unpacklo_epi32(p1, p3), _mm256_unpackhi_epi32(p1, p3));
            let (q4, q5) = (_mm256_unpacklo_epi32(p4, p6), _mm256_unpackhi_epi32(p4, p6));
            let (q6, q7) = (_mm256_unpacklo_epi32(p5, p7), _mm256_unpackhi_epi32(p5, p7));
            [
                Self(_mm256_unpacklo_epi64(q0, q4)),
                Self(_mm256_unpackhi_epi64(q0, q4)),
                Self(_mm256_unpacklo_epi64(q1, q5)),
                Self(_mm256_unpackhi_epi64(q1, q5)),
                Self(_mm256_unpacklo_epi64(q2, q6)),
                Self(_mm256_unpackhi_epi64(q2, q6)),
                Self(_mm256_unpacklo_epi64(q3, q7)),
                Self(_mm256_unpackhi_epi64(q3, q7)),
            ]
        }
    }
}

impl I16FilterLanes for I16x8 {
    #[inline(always)]
    fn transpose_groups8(rows: [Self; 8]) -> [Self; 8] {
        // SAFETY: AVX2 kernels only; in-lane unpacks transpose the 8x8 tile.
        unsafe {
            let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
            let (p0, p1) = (
                _mm_unpacklo_epi16(r0.0, r1.0),
                _mm_unpackhi_epi16(r0.0, r1.0),
            );
            let (p2, p3) = (
                _mm_unpacklo_epi16(r2.0, r3.0),
                _mm_unpackhi_epi16(r2.0, r3.0),
            );
            let (p4, p5) = (
                _mm_unpacklo_epi16(r4.0, r5.0),
                _mm_unpackhi_epi16(r4.0, r5.0),
            );
            let (p6, p7) = (
                _mm_unpacklo_epi16(r6.0, r7.0),
                _mm_unpackhi_epi16(r6.0, r7.0),
            );
            let (q0, q1) = (_mm_unpacklo_epi32(p0, p2), _mm_unpackhi_epi32(p0, p2));
            let (q2, q3) = (_mm_unpacklo_epi32(p1, p3), _mm_unpackhi_epi32(p1, p3));
            let (q4, q5) = (_mm_unpacklo_epi32(p4, p6), _mm_unpackhi_epi32(p4, p6));
            let (q6, q7) = (_mm_unpacklo_epi32(p5, p7), _mm_unpackhi_epi32(p5, p7));
            [
                Self(_mm_unpacklo_epi64(q0, q4)),
                Self(_mm_unpackhi_epi64(q0, q4)),
                Self(_mm_unpacklo_epi64(q1, q5)),
                Self(_mm_unpackhi_epi64(q1, q5)),
                Self(_mm_unpacklo_epi64(q2, q6)),
                Self(_mm_unpackhi_epi64(q2, q6)),
                Self(_mm_unpacklo_epi64(q3, q7)),
                Self(_mm_unpackhi_epi64(q3, q7)),
            ]
        }
    }
}

impl I16Pairs for I16x16 {
    type Pairs = I32x8;

    #[inline(always)]
    fn splat_pair(first: i16, second: i16) -> Self {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { Self(_mm256_set1_epi32(packed_pair(first, second))) }
    }

    #[inline(always)]
    fn pair_dot(self, other: Self) -> I32x8 {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { I32x8(_mm256_madd_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn narrow_pairs(low: I32x8, high: I32x8) -> Self {
        // `packs` interleaves the 128-bit halves (low 0-3, high 0-3, low
        // 4-7, high 4-7); the permute restores lane order.
        // SAFETY: AVX2 kernels only (module docs).
        unsafe {
            Self(_mm256_permute4x64_epi64::<0b11_01_10_00>(
                _mm256_packs_epi32(low.0, high.0),
            ))
        }
    }
}

impl I16Pairs for I16x8 {
    type Pairs = I32x4;

    #[inline(always)]
    fn splat_pair(first: i16, second: i16) -> Self {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { Self(_mm_set1_epi32(packed_pair(first, second))) }
    }

    #[inline(always)]
    fn pair_dot(self, other: Self) -> I32x4 {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { I32x4(_mm_madd_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn narrow_pairs(low: I32x4, high: I32x4) -> Self {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { Self(_mm_packs_epi32(low.0, high.0)) }
    }
}

impl I16x8Shuffles for I16x8 {
    #[inline(always)]
    fn zip_pairs_lo(self, other: Self) -> Self {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { Self(core::arch::x86_64::_mm_unpacklo_epi32(self.0, other.0)) }
    }

    #[inline(always)]
    fn zip_pairs_hi(self, other: Self) -> Self {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { Self(core::arch::x86_64::_mm_unpackhi_epi32(self.0, other.0)) }
    }
    type Wide = I32x4;

    #[inline(always)]
    fn shuffle_bytes(self, pattern: &[u8; 16]) -> Self {
        // SAFETY: AVX2 kernels only (module docs); `pattern` holds 16 bytes.
        // `pshufb` zeroes the bytes whose pattern has bit 7 set.
        unsafe {
            Self(_mm_shuffle_epi8(
                self.0,
                _mm_loadu_si128(pattern.as_ptr().cast()),
            ))
        }
    }

    #[inline(always)]
    fn zip_lo(self, other: Self) -> Self {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { Self(_mm_unpacklo_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn zip_hi(self, other: Self) -> Self {
        // SAFETY: AVX2 kernels only (module docs).
        unsafe { Self(_mm_unpackhi_epi16(self.0, other.0)) }
    }
}
