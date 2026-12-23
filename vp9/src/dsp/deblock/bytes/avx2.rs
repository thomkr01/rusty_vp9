//! AVX2 byte and word lanes of the packed loop filters (`deblock::bytes`):
//! eight lines in the low half of an SSE register.

use super::{Bytes, Words};
use crate::dsp::simd::avx2::U8x16;
use crate::dsp::simd::layout;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_cvtepi8_epi16, _mm_cvtepu8_epi16, _mm_cvtsi128_si32,
    _mm_loadl_epi64, _mm_movemask_epi8, _mm_packs_epi16, _mm_packus_epi16, _mm_set1_epi16,
    _mm_setzero_si128, _mm_srai_epi16, _mm_srli_si128, _mm_storel_epi64, _mm_sub_epi16,
    _mm_unpacklo_epi8,
};
/// Eight lines in the low half of an SSE register.
pub(crate) type B = U8x16<{ layout::HALVES }>;
#[derive(Clone, Copy)]
pub(crate) struct W(pub(crate) __m128i);
impl<const TIER: u8> Bytes for U8x16<{ layout::HALVES }, TIER> {
    type W = W;
    #[inline(always)]
    unsafe fn load8(p: *const u8) -> Self {
        // SAFETY: the caller provides eight readable bytes and enables the ISA.
        unsafe { Self(_mm_loadl_epi64(p.cast())) }
    }
    #[inline(always)]
    unsafe fn store8(self, p: *mut u8) {
        // SAFETY: the caller provides eight writable bytes and enables the ISA.
        unsafe {
            _mm_storel_epi64(p.cast(), self.0);
        }
    }
    #[inline(always)]
    unsafe fn load4(p: *const u8) -> Self {
        // SAFETY: caller supplies four readable bytes and enables this ISA.
        unsafe { Self(_mm_cvtsi32_si128(p.cast::<i32>().read_unaligned())) }
    }
    #[inline(always)]
    unsafe fn store4(self, p: *mut u8) {
        // SAFETY: caller supplies four writable bytes and enables this ISA.
        unsafe {
            p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(self.0));
        }
    }
    #[inline(always)]
    fn signed_shr<const N: i32>(self) -> Self {
        // SAFETY: the ISA entry point enables these instructions.
        unsafe {
            Self(_mm_packs_epi16(
                _mm_srai_epi16::<N>(_mm_cvtepi8_epi16(self.0)),
                _mm_setzero_si128(),
            ))
        }
    }
    #[inline(always)]
    fn zip_lo(self, b: Self) -> Self {
        // SAFETY: the ISA entry point enables these instructions.
        unsafe { Self(_mm_unpacklo_epi8(self.0, b.0)) }
    }
    #[inline(always)]
    fn zip_hi(self, b: Self) -> Self {
        // SAFETY: the ISA entry point enables these instructions.
        unsafe { Self(_mm_srli_si128::<8>(_mm_unpacklo_epi8(self.0, b.0))) }
    }
    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: the ISA entry point enables these instructions.
        unsafe { _mm_movemask_epi8(self.0) & 255 != 0 }
    }
    #[inline(always)]
    fn widen(self) -> W {
        // SAFETY: the ISA entry point enables these instructions.
        unsafe { W(_mm_cvtepu8_epi16(self.0)) }
    }
    #[inline(always)]
    fn narrow(v: W) -> Self {
        // SAFETY: the ISA entry point enables these instructions.
        unsafe { Self(_mm_packus_epi16(v.0, v.0)) }
    }
}
impl Words for W {
    #[inline(always)]
    fn splat(v: i16) -> Self {
        // SAFETY: only reached through the ISA entry point.
        unsafe { Self(_mm_set1_epi16(v)) }
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        // SAFETY: only reached through the ISA entry point.
        unsafe { Self(_mm_add_epi16(self.0, b.0)) }
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        // SAFETY: only reached through the ISA entry point.
        unsafe { Self(_mm_sub_epi16(self.0, b.0)) }
    }
    #[inline(always)]
    fn shr<const N: i32>(self) -> Self {
        // SAFETY: only reached through the ISA entry point.
        unsafe { Self(_mm_srai_epi16::<N>(self.0)) }
    }
}
