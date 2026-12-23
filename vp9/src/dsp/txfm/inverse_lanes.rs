//! Minimal inverse-butterfly operations: what the generated inverse DCT
//! graphs (`dct.rs`) need from a lane type. The graph topology is generated
//! once; the lane type supplies the arithmetic policy. VP9's lanes follow
//! libvpx's normative arithmetic, which wraps intermediates to 16 bits.

use crate::dsp::simd::I32Lanes;

pub(crate) trait InverseLanes: Copy {
    /// What a graph call carries for the stage clamp: `()` where the lane
    /// type fixes it (the 16-bit range of 8-bit depth, or a wrapping
    /// policy), the bounds where it is a runtime depth's
    /// (`txfm::av1_inverse::generic::RangeClamped`). One graph instantiation per
    /// lane type then serves every bit depth.
    type Range: Copy;
    fn splat(value: i32) -> Self;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    /// libaom `half_btf`: `round_shift(w0 * a + w1 * b, bit)`.
    fn half_btf(w0: i32, a: Self, w1: i32, b: Self, bit: u32) -> Self;
    /// `half_btf` whose second input is a structural zero:
    /// `round_shift(w * a, bit)`.
    fn mul_round(w: i32, a: Self, bit: u32) -> Self;
    /// The add/sub stage clamp (libaom `clamp_value(x, stage_range)`): 16
    /// bits at 8-bit depth.
    fn clamp_stage(self, range: Self::Range) -> Self;

    // The `*_live` forms are what the generated sparse graphs (`dct.rs`, the
    // `_low` graphs generic over `LIVE`) call where an input may be a
    // structural zero: a `false` flag says that input is zero and is not
    // read. The flags are constants after inlining, so each call folds to
    // one operation; the graphs never pass two `false` flags (that result
    // is itself zero and its statement is skipped).

    /// `a + b`, either input possibly zero.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn add_live(a: Self, live_a: bool, b: Self, live_b: bool) -> Self {
        match (live_a, live_b) {
            (true, true) => a.add(b),
            (true, false) => a,
            (false, _) => b,
        }
    }

    /// `a - b`, either input possibly zero.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn sub_live(a: Self, live_a: bool, b: Self, live_b: bool) -> Self {
        match (live_a, live_b) {
            (true, true) => a.sub(b),
            (true, false) => a,
            (false, _) => Self::splat(0).sub(b),
        }
    }

    /// `half_btf`, either input possibly zero: with one zero input it is
    /// [`Self::mul_round`] of the other, exactly (`w * 0` adds nothing
    /// before the rounding shift).
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    fn half_btf_live(
        w0: i32,
        a: Self,
        live_a: bool,
        w1: i32,
        b: Self,
        live_b: bool,
        bit: u32,
    ) -> Self {
        match (live_a, live_b) {
            (true, true) => Self::half_btf(w0, a, w1, b, bit),
            (true, false) => Self::mul_round(w0, a, bit),
            (false, _) => Self::mul_round(w1, b, bit),
        }
    }
}

// Plain `#[inline]`: in unoptimised builds every `inline(always)` wrapper
// level gets its own stack slots at each of the thousands of butterfly sites
// (the scalar 64-point inverse frame grew from 12 KiB to 45 KiB). Optimised
// builds inline these one-instruction forwards anyway.
impl<V: I32Lanes> InverseLanes for V {
    type Range = ();
    #[inline]
    fn splat(value: i32) -> Self {
        V::splat(value)
    }
    #[inline]
    fn add(self, other: Self) -> Self {
        I32Lanes::add(self, other)
    }
    #[inline]
    fn sub(self, other: Self) -> Self {
        I32Lanes::sub(self, other)
    }
    #[inline]
    fn half_btf(w0: i32, a: Self, w1: i32, b: Self, bit: u32) -> Self {
        V::half_btf(w0, a, w1, b, bit)
    }
    #[inline]
    fn mul_round(w: i32, a: Self, bit: u32) -> Self {
        a.mul_scalar(w).round_shift(bit)
    }
    #[inline]
    fn clamp_stage(self, (): ()) -> Self {
        I32Lanes::clamp16(self)
    }
}
