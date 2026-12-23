//! x86 byte lanes ([`U8Lanes`]): 128-bit [`U8x16`] (SSE4.1, implied by
//! AVX2) and 256-bit [`U8x32`], written once over each width's intrinsic
//! spellings ([`xmm`], [`ymm`]), since
//! the arithmetic is the same at every width and only the names differ.

use super::super::{U8Lanes, layout};
use core::arch::x86_64::{__m128i, __m256i};

/// The x86 tiers beyond AVX2 that a byte register's operations may use
/// (its `TIER` parameter): the kernel's `#[target_feature]` enables them.
pub(crate) mod tier {
    /// AVX2 alone.
    pub(crate) const AVX2: u8 = 0;
}

/// Sixteen byte lanes (SSE4.1), laid out as `LAYOUT` (`simd::layout`).
#[derive(Clone, Copy)]
pub(crate) struct U8x16<const LAYOUT: u8 = { layout::FULL }, const TIER: u8 = { tier::AVX2 }>(
    pub(crate) __m128i,
);

/// Thirty-two byte lanes (AVX2), laid out as `LAYOUT` (`simd::layout`).
#[derive(Clone, Copy)]
pub(crate) struct U8x32<const LAYOUT: u8 = { layout::FULL }, const TIER: u8 = { tier::AVX2 }>(
    pub(crate) __m256i,
);

/// The 128-bit intrinsics under width-independent names.
pub(crate) mod xmm {
    pub(crate) use core::arch::x86_64::{
        __m128i as Reg, _mm_adds_epi8 as adds_i8, _mm_adds_epu8 as adds, _mm_and_si128 as and,
        _mm_max_epu8 as maxu, _mm_or_si128 as or, _mm_set1_epi8 as splat, _mm_srli_epi16 as lshr,
        _mm_subs_epi8 as subs_i8, _mm_subs_epu8 as subs, _mm_xor_si128 as xor,
    };
    /// Mask of `a == b` per byte.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn eq(a: Reg, b: Reg) -> Reg {
        // SAFETY: SSE2, enabled by every kernel using these lanes.
        unsafe { core::arch::x86_64::_mm_cmpeq_epi8(a, b) }
    }
    /// Logical right shift of every byte by `N`, at the tier `TIER`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn shr<const N: i32, const TIER: u8>(a: Reg) -> Reg {
        // SAFETY: the kernel's tier enables these instructions.
        unsafe {
            // x86 has no byte shift: shift words, then clear the bits
            // that crossed in from the neighbouring byte.
            and(lshr::<N>(a), splat((u8::MAX >> N) as i8))
        }
    }
}

/// The 256-bit intrinsics under width-independent names.
pub(crate) mod ymm {
    pub(crate) use core::arch::x86_64::{
        __m256i as Reg, _mm256_adds_epi8 as adds_i8, _mm256_adds_epu8 as adds,
        _mm256_and_si256 as and, _mm256_max_epu8 as maxu, _mm256_or_si256 as or,
        _mm256_set1_epi8 as splat, _mm256_srli_epi16 as lshr, _mm256_subs_epi8 as subs_i8,
        _mm256_subs_epu8 as subs, _mm256_xor_si256 as xor,
    };
    /// Mask of `a == b` per byte.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn eq(a: Reg, b: Reg) -> Reg {
        // SAFETY: AVX2, enabled by every kernel using these lanes.
        unsafe { core::arch::x86_64::_mm256_cmpeq_epi8(a, b) }
    }
    /// Logical right shift of every byte by `N`, at the tier `TIER`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn shr<const N: i32, const TIER: u8>(a: Reg) -> Reg {
        // SAFETY: the kernel's tier enables these instructions.
        unsafe {
            // x86 has no byte shift: shift words, then clear the bits
            // that crossed in from the neighbouring byte.
            and(lshr::<N>(a), splat((u8::MAX >> N) as i8))
        }
    }
}

/// [`U8Lanes`] for an x86 register type over the intrinsic names of its
/// width (`$ops`), at the tier `$tier`.
macro_rules! x86_u8_lanes {
    ($ops:ident, [$($params:tt)*], $ty:ty, $tier:tt) => {
        // SAFETY (every intrinsic below): the instructions are those of the
        // register type's tier, which every kernel instantiating it enables
        // (the `simd` module's contract); register-only intrinsics have no
        // other precondition, and memory ones state theirs.
        #[allow(clippy::inline_always)] // lane operations inline into the kernels
        impl<$($params)*> U8Lanes for $ty {
            #[inline(always)]
            fn splat(v: u8) -> Self {
                // SAFETY: register-only (see above).
                unsafe { Self($ops::splat(v as i8)) }
            }
            #[inline(always)]
            fn and(self, b: Self) -> Self {
                // SAFETY: register-only.
                unsafe { Self($ops::and(self.0, b.0)) }
            }
            #[inline(always)]
            fn or(self, b: Self) -> Self {
                // SAFETY: register-only.
                unsafe { Self($ops::or(self.0, b.0)) }
            }
            #[inline(always)]
            fn xor(self, b: Self) -> Self {
                // SAFETY: register-only.
                unsafe { Self($ops::xor(self.0, b.0)) }
            }
            #[inline(always)]
            fn eq(self, b: Self) -> Self {
                Self($ops::eq(self.0, b.0))
            }
            #[inline(always)]
            fn max(self, b: Self) -> Self {
                // SAFETY: register-only.
                unsafe { Self($ops::maxu(self.0, b.0)) }
            }
            #[inline(always)]
            fn add_sat(self, b: Self) -> Self {
                // SAFETY: register-only.
                unsafe { Self($ops::adds(self.0, b.0)) }
            }
            #[inline(always)]
            fn sub_sat(self, b: Self) -> Self {
                // SAFETY: register-only.
                unsafe { Self($ops::subs(self.0, b.0)) }
            }
            #[inline(always)]
            fn signed_add(self, b: Self) -> Self {
                // SAFETY: register-only.
                unsafe { Self($ops::adds_i8(self.0, b.0)) }
            }
            #[inline(always)]
            fn signed_sub(self, b: Self) -> Self {
                // SAFETY: register-only.
                unsafe { Self($ops::subs_i8(self.0, b.0)) }
            }
            #[inline(always)]
            fn shr<const N: i32>(self) -> Self {
                Self($ops::shr::<N, $tier>(self.0))
            }
        }
    };
}

x86_u8_lanes!(
    xmm,
    [const LAYOUT: u8, const TIER: u8],
    U8x16<LAYOUT, TIER>,
    TIER
);
x86_u8_lanes!(
    ymm,
    [const LAYOUT: u8, const TIER: u8],
    U8x32<LAYOUT, TIER>,
    TIER
);
