//! Byte lanes: the `u8` vector abstraction of the loop filters' packed bytes
//! (`deblock::bytes`). [`U8Lanes`] holds the lane-wise operations; the filters
//! add group loads and stores, widening and transposes in an extension trait.
//! The register types are `simd::avx2::{U8x16, U8x32}`.
//!
//! # Layouts
//!
//! A register type's `LAYOUT` parameter says which of its bytes are lanes:
//! [`layout::FULL`], every byte; [`layout::HALVES`], the low eight bytes of
//! each 128-bit lane (one eight-line loop-filter group per 128 bits, which
//! byte unpacks widen in place). Lane-wise operations do not depend on it.
//! Bytes outside the lanes hold unspecified values.
//!
//! # Soundness
//!
//! Unlike the other lane traits, the memory operations take raw pointers,
//! since the loop filters address both sides of an edge across a stride:
//! they are `unsafe fn`s whose callers guarantee the bytes. The ISA
//! precondition is the `simd` module's: these methods are only called from
//! kernels running under the register type's `#[target_feature]`.

/// The `LAYOUT` parameter of the byte register types (see the module docs).
pub(crate) mod layout {
    /// Every byte is a lane.
    pub(crate) const FULL: u8 = 0;
    /// The low eight bytes of each 128-bit lane are lanes.
    pub(crate) const HALVES: u8 = 1;
}

/// A vector of `LANES` unsigned bytes. Masks are all ones or zero per lane.
pub(crate) trait U8Lanes: Copy {
    /// Every lane `v`.
    fn splat(v: u8) -> Self;
    fn and(self, b: Self) -> Self;
    fn or(self, b: Self) -> Self;
    fn xor(self, b: Self) -> Self;
    /// Mask of `self == b`.
    fn eq(self, b: Self) -> Self;
    /// Unsigned maximum.
    fn max(self, b: Self) -> Self;
    /// Unsigned saturating `self + b`.
    fn add_sat(self, b: Self) -> Self;
    /// Unsigned saturating `self − b`.
    fn sub_sat(self, b: Self) -> Self;
    /// Signed (`i8`) saturating `self + b`.
    fn signed_add(self, b: Self) -> Self;
    /// Signed (`i8`) saturating `self − b`.
    fn signed_sub(self, b: Self) -> Self;
    /// `|self − b|`: of the two saturating differences one is zero.
    #[allow(clippy::inline_always)] // a kernel building block, as the impls
    #[inline(always)]
    fn abs_diff(self, b: Self) -> Self {
        self.sub_sat(b).or(b.sub_sat(self))
    }
    /// Logical right shift of every byte by `N` (0..=7).
    fn shr<const N: i32>(self) -> Self;
}
