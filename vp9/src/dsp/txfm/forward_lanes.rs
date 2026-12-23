//! Minimal forward-butterfly operations. Storage width may be narrower than
//! 32 bits when the caller bounds every stage (8-bit 64-point columns).

#![allow(clippy::inline_always)]

use crate::dsp::simd::I32Lanes;

/// Integer-overflow safety envelope for the guarded AV1 row graph, not an
/// RD control. The outward-rounded interval test in `range_probe` checks
/// every stage.
pub(super) const NARROW_ROW_L1_LIMIT: i32 = 32000;

pub(crate) trait ForwardLanes: Copy {
    fn splat(value: i32) -> Self;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn half_btf(w0: i32, a: Self, w1: i32, b: Self, bit: u32) -> Self;

    /// Combine the inputs in the widened products when using a word row
    /// adapter that supports a DC rotation beyond the signed pre-add range.
    #[inline(always)]
    fn half_btf_wide(w0: i32, a: Self, w1: i32, b: Self, bit: u32) -> Self {
        Self::half_btf(w0, a, w1, b, bit)
    }
}

impl<V: I32Lanes> ForwardLanes for V {
    #[inline(always)]
    fn splat(value: i32) -> Self {
        V::splat(value)
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        I32Lanes::add(self, other)
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        I32Lanes::sub(self, other)
    }
    #[inline(always)]
    fn half_btf(w0: i32, a: Self, w1: i32, b: Self, bit: u32) -> Self {
        V::half_btf(w0, a, w1, b, bit)
    }
}
