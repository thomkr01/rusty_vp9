//! The AVX2 / SSE4.1 16-bit lane types' arithmetic: [`I16Lanes`] for `I16x16`,
//! `I16x8` and `I16x4`.

use super::super::I16Lanes;
use super::i32_lanes::{sum_i32x4, sum_i32x8};
use super::{I16x4, I16x8, I16x16};
use core::arch::x86_64::{
    __m128i, __m256i, _mm_abs_epi16, _mm_add_epi16, _mm_add_epi32, _mm_cvtepu8_epi16,
    _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_loadl_epi64, _mm_loadu_si128, _mm_madd_epi16,
    _mm_max_epi16, _mm_mulhrs_epi16, _mm_packus_epi16, _mm_set1_epi16, _mm_setzero_si128,
    _mm_storel_epi64, _mm_storeu_si128, _mm_sub_epi16, _mm_unpacklo_epi64, _mm256_abs_epi16,
    _mm256_add_epi16, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_max_epi16,
    _mm256_mulhrs_epi16, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_storeu_si256,
    _mm256_sub_epi16,
};

impl I16Lanes for I16x16 {
    const LANES: usize = 16;
    type Acc = [__m256i; 2];

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm256_max_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm256_abs_epi16(self.0)) }
    }

    #[inline(always)]
    fn splat(value: i16) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { Self(_mm256_set1_epi16(value)) }
    }

    #[inline(always)]
    fn load_u8(src: &[u8]) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let src = &src[..16];
            Self(_mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().cast())))
        }
    }

    #[inline(always)]
    fn load(src: &[i16]) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let src = &src[..16];
            Self(_mm256_loadu_si256(src.as_ptr().cast()))
        }
    }

    #[inline(always)]
    fn store(self, dst: &mut [i16]) {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let dst = &mut dst[..16];
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), self.0);
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { Self(_mm256_add_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { Self(_mm256_sub_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn mul_q15_round(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm256_mulhrs_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn store_u8_sat(self, dst: &mut [u8]) {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let dst = &mut dst[..16];
            let packed = _mm_packus_epi16(
                _mm256_castsi256_si128(self.0),
                _mm256_extracti128_si256::<1>(self.0),
            );
            _mm_storeu_si128(dst.as_mut_ptr().cast(), packed);
        }
    }

    #[inline(always)]
    fn acc_zero() -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { [_mm256_setzero_si256(); 2] }
    }

    #[inline(always)]
    fn acc_add(acc: Self::Acc, a: Self) -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            [
                _mm256_add_epi32(acc[0], _mm256_madd_epi16(a.0, _mm256_set1_epi16(1))),
                acc[1],
            ]
        }
    }

    #[inline(always)]
    fn acc_add_sq(acc: Self::Acc, a: Self) -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            [
                _mm256_add_epi32(acc[0], _mm256_madd_epi16(a.0, a.0)),
                acc[1],
            ]
        }
    }

    #[inline(always)]
    fn acc_sum(acc: Self::Acc) -> i64 {
        sum_i32x8(acc[0]) + sum_i32x8(acc[1])
    }
}

impl I16Lanes for I16x8 {
    const LANES: usize = 8;
    type Acc = [__m128i; 2];

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm_max_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm_abs_epi16(self.0)) }
    }

    #[inline(always)]
    fn splat(value: i16) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { Self(_mm_set1_epi16(value)) }
    }

    #[inline(always)]
    fn load_u8(src: &[u8]) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let src = &src[..8];
            Self(_mm_cvtepu8_epi16(_mm_loadl_epi64(src.as_ptr().cast())))
        }
    }

    #[inline(always)]
    fn load(src: &[i16]) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let src = &src[..8];
            Self(_mm_loadu_si128(src.as_ptr().cast()))
        }
    }

    #[inline(always)]
    fn store(self, dst: &mut [i16]) {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let dst = &mut dst[..8];
            _mm_storeu_si128(dst.as_mut_ptr().cast(), self.0);
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { Self(_mm_add_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { Self(_mm_sub_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn mul_q15_round(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm_mulhrs_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn store_u8_sat(self, dst: &mut [u8]) {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let dst = &mut dst[..8];
            let packed = _mm_packus_epi16(self.0, _mm_setzero_si128());
            _mm_storel_epi64(dst.as_mut_ptr().cast(), packed);
        }
    }

    #[inline(always)]
    fn acc_zero() -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { [_mm_setzero_si128(); 2] }
    }

    #[inline(always)]
    fn acc_add(acc: Self::Acc, a: Self) -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            [
                _mm_add_epi32(acc[0], _mm_madd_epi16(a.0, _mm_set1_epi16(1))),
                acc[1],
            ]
        }
    }

    #[inline(always)]
    fn acc_add_sq(acc: Self::Acc, a: Self) -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { [_mm_add_epi32(acc[0], _mm_madd_epi16(a.0, a.0)), acc[1]] }
    }

    #[inline(always)]
    fn acc_sum(acc: Self::Acc) -> i64 {
        sum_i32x4(acc[0]) + sum_i32x4(acc[1])
    }
}

impl I16Lanes for I16x4 {
    const LANES: usize = 4;
    type Acc = __m128i;

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm_max_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm_abs_epi16(self.0)) }
    }

    #[inline(always)]
    fn splat(value: i16) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            Self(_mm_unpacklo_epi64(
                _mm_set1_epi16(value),
                _mm_setzero_si128(),
            ))
        }
    }

    #[inline(always)]
    fn load_u8(src: &[u8]) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let bytes = i32::from_le_bytes(src[..4].try_into().expect("4 bytes"));
            Self(_mm_cvtepu8_epi16(_mm_cvtsi32_si128(bytes)))
        }
    }

    #[inline(always)]
    fn load(src: &[i16]) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let src = &src[..4];
            Self(_mm_loadl_epi64(src.as_ptr().cast()))
        }
    }

    #[inline(always)]
    fn store(self, dst: &mut [i16]) {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let dst = &mut dst[..4];
            _mm_storel_epi64(dst.as_mut_ptr().cast(), self.0);
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { Self(_mm_add_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { Self(_mm_sub_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn mul_q15_round(self, other: Self) -> Self {
        // SAFETY: these types run only inside AVX2 kernels (module docs).
        unsafe { Self(_mm_mulhrs_epi16(self.0, other.0)) }
    }

    #[inline(always)]
    fn store_u8_sat(self, dst: &mut [u8]) {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe {
            let packed = _mm_packus_epi16(self.0, _mm_setzero_si128());
            dst[..4].copy_from_slice(&_mm_cvtsi128_si32(packed).to_le_bytes());
        }
    }

    #[inline(always)]
    fn acc_zero() -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { _mm_setzero_si128() }
    }

    #[inline(always)]
    fn acc_add(acc: Self::Acc, a: Self) -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { _mm_add_epi32(acc, _mm_madd_epi16(a.0, _mm_set1_epi16(1))) }
    }

    #[inline(always)]
    fn acc_add_sq(acc: Self::Acc, a: Self) -> Self::Acc {
        // SAFETY: these types run only inside AVX2 kernels (module docs);
        // slices are indexed before every load and store.
        unsafe { _mm_add_epi32(acc, _mm_madd_epi16(a.0, a.0)) }
    }

    #[inline(always)]
    fn acc_sum(acc: Self::Acc) -> i64 {
        sum_i32x4(acc)
    }
}
