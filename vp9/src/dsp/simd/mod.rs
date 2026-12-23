//! Lane abstractions: one vector type per ISA and width, so that kernels
//! whose arithmetic is the same in every lane are written once.
//!
//! Prediction, residual and transform kernels apply identical arithmetic to
//! every column (or row) of a block. Instead of writing each one four times,
//! the arithmetic is written once in a module's `generic.rs`, over these
//! traits, and each ISA module instantiates it with its vector types inside a
//! `#[target_feature]` function. The traits are deliberately small: loads and
//! stores, lane-wise integer operations and the few widening steps the
//! kernels need.
//!
//! # Soundness
//!
//! Loads and stores take slices and index them first (`&src[..LANES]`), so
//! they never read or write outside their arguments, whatever the caller
//! passes. The remaining precondition is the CPU: a vector type's methods
//! execute its ISA's instructions. They are `#[inline(always)]` and only
//! ever called from generic kernels, which are `unsafe fn`s that callers may
//! only use inside a `#[target_feature]` function of that ISA; those wrapper
//! functions are reachable only through a [`crate::dsp::Dsp`] table built after
//! [`crate::dsp::Isa::is_supported`]. Vector values cannot be created any other
//! way: the types are crate-private, with private fields.
//!
//! `i32` implements [`I32Lanes`] with one lane: the transform reference is the
//! same butterfly code on that type, computing in 64 bits where libaom does.
//! Prediction and residual kernels have separate, plainly written scalar
//! references instead.

use core::mem::MaybeUninit;

pub(crate) mod scalar;

#[allow(unsafe_code)]
pub(crate) mod avx2;

#[allow(unsafe_code)]
mod u8_lanes;
pub(crate) use u8_lanes::U8Lanes;
pub(crate) use u8_lanes::layout;

/// A vector of `LANES` signed 32-bit lanes (transform arithmetic).
pub(crate) trait I32Lanes: Copy {
    /// Lanes per vector.
    const LANES: usize;

    /// Every lane `value`.
    fn splat(value: i32) -> Self;
    /// Lane-wise wrapping add.
    fn add(self, other: Self) -> Self;
    /// Lane-wise wrapping subtract.
    fn sub(self, other: Self) -> Self;
    /// libaom `half_btf`: `round_shift(w0 * a + w1 * b, bit)` per lane, with
    /// `1 <= bit <= 13`. Implementations may compute in 32 bits: callers keep
    /// `|w0 * a| + |w1 * b| < 2^30` (see the `txfm` module's range notes).
    fn half_btf(w0: i32, a: Self, w1: i32, b: Self, bit: u32) -> Self;
    /// Clamp every lane to the signed 16-bit range (the 8-bit stage range).
    fn clamp16(self) -> Self;
    /// libaom `round_shift`: `(x + (1 << (bits - 1))) >> bits`; `bits == 0`
    /// is the identity. `bits <= 16`.
    fn round_shift(self, bits: u32) -> Self;
    /// Lane-wise left shift by `bits <= 10`.
    fn shl(self, bits: u32) -> Self;
    /// Lane-wise wrapping multiply by a constant.
    fn mul_scalar(self, c: i32) -> Self;
    /// Lane-wise signed arithmetic right shift by `bits < 32`.
    fn sra(self, bits: u32) -> Self;
    /// The first `LANES` values of `src`.
    fn load(src: &[i32]) -> Self;
    /// Store into the first `LANES` values of `dst`.
    fn store(self, dst: &mut [i32]);
    /// The first `LANES` values of `src`, sign-extended.
    fn load_i16(src: &[i16]) -> Self;
    /// Store the `LANES` x `LANES` tile formed by `rows` (`rows.len() ==
    /// LANES`), transposed: lane `c` of `rows[r]` goes to
    /// `dst[c * dst_stride + r]`. `dst` may be uninitialised; every element
    /// of the tile is written.
    fn store_transposed(rows: &[Self], dst: &mut [MaybeUninit<i32>], dst_stride: usize);
    /// [`I32Lanes::store_transposed`] into 16-bit storage, each lane
    /// saturated as by [`I32Lanes::store_sat16`]. ISAs override it to
    /// narrow the transposed registers directly.
    #[inline]
    #[allow(unsafe_code)]
    fn store_transposed_sat16(rows: &[Self], dst: &mut [MaybeUninit<i16>], dst_stride: usize) {
        const MAX_LANES: usize = 16;
        assert!(Self::LANES <= MAX_LANES);
        let mut tile = [MaybeUninit::<i32>::uninit(); MAX_LANES * MAX_LANES];
        Self::store_transposed(rows, &mut tile, Self::LANES);
        // SAFETY: store_transposed wrote every cell of this complete tile.
        let tile = unsafe {
            core::slice::from_raw_parts(tile.as_ptr().cast::<i32>(), Self::LANES * Self::LANES)
        };
        for row in 0..Self::LANES {
            let values = &tile[row * Self::LANES..][..Self::LANES];
            let dst = &mut dst[row * dst_stride..][..Self::LANES];
            for (narrow, &value) in dst.iter_mut().zip(values) {
                *narrow = MaybeUninit::new(saturate_i16(value));
            }
        }
    }
}

/// Lanes of the widest [`I16Lanes`] vector.
pub(crate) const MAX_I16_LANES: usize = 16;

pub(crate) trait I16Lanes: Copy {
    /// Lanes per vector.
    const LANES: usize;
    /// Signed 32-bit accumulators, one per lane (or per pair of lanes for
    /// the order-independent sums [`Self::acc_add`] / [`Self::acc_add_sq`]).
    type Acc: Copy;

    /// Every lane `value`.
    fn splat(value: i16) -> Self;
    /// The first `LANES` bytes of `src`, zero-extended.
    fn load_u8(src: &[u8]) -> Self;
    /// The first `LANES` values of `src`.
    fn load(src: &[i16]) -> Self;
    /// Store into the first `LANES` values of `dst`.
    fn store(self, dst: &mut [i16]);
    /// Lane-wise wrapping add.
    fn add(self, other: Self) -> Self;
    /// Lane-wise wrapping subtract.
    fn sub(self, other: Self) -> Self;
    /// Lane-wise rounding Q15 multiply-high: `(a * b + 2^14) >> 15` (`pmulhrsw`). Exact as long as not
    /// both lanes are `i16::MIN`.
    fn mul_q15_round(self, other: Self) -> Self;
    /// Store `clamp(lane, 0, 255)` into the first `LANES` bytes of `dst`.
    fn store_u8_sat(self, dst: &mut [u8]);
    /// [`Self::load_u8`] from a pointer, for kernels whose whole window was
    /// validated once at the API boundary.
    ///
    /// # Safety
    ///
    /// `src` must be valid for reading `LANES` bytes.
    #[allow(
        unsafe_code,
        clippy::inline_always,
        reason = "unchecked load for validated windows"
    )]
    #[inline(always)]
    unsafe fn load_u8_at(src: *const u8) -> Self {
        // SAFETY: the caller guarantees `LANES` readable bytes; the slice's
        // own bounds check then folds away.
        Self::load_u8(unsafe { core::slice::from_raw_parts(src, Self::LANES) })
    }
    /// Lane-wise signed maximum.
    fn max(self, other: Self) -> Self;
    /// Lane-wise absolute value (`i16::MIN` stays as is).
    fn abs(self) -> Self;

    /// All-zero accumulators.
    fn acc_zero() -> Self::Acc;
    /// `acc + widen(a)`; only the total ([`Self::acc_sum`]) is meaningful.
    fn acc_add(acc: Self::Acc, a: Self) -> Self::Acc;
    /// `acc + widen(a)^2`; only the total ([`Self::acc_sum`]) is meaningful.
    fn acc_add_sq(acc: Self::Acc, a: Self) -> Self::Acc;
    /// Sum of every accumulator.
    fn acc_sum(acc: Self::Acc) -> i64;
}

/// Further 16-bit operations of the loop-filter kernels, on the vector
/// types those kernels use: half-vector row access, so one vector can hold
/// two short block rows, and unsigned lane arithmetic.
pub(crate) trait I16FilterLanes: I16Lanes {
    /// Transpose each 8-lane (128-bit) group of `rows` independently (`LANES`
    /// must be a multiple of 8).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn transpose_groups8(rows: [Self; 8]) -> [Self; 8] {
        let mut src = [[0i16; MAX_I16_LANES]; 8];
        for (r, v) in rows.into_iter().enumerate() {
            v.store(&mut src[r]);
        }
        let mut dst = [[0i16; MAX_I16_LANES]; 8];
        let groups = Self::LANES / 8;
        for g in 0..groups {
            let base = 8 * g;
            for r in 0..8 {
                for c in 0..8 {
                    dst[c][base + r] = src[r][base + c];
                }
            }
        }
        [
            Self::load(&dst[0]),
            Self::load(&dst[1]),
            Self::load(&dst[2]),
            Self::load(&dst[3]),
            Self::load(&dst[4]),
            Self::load(&dst[5]),
            Self::load(&dst[6]),
            Self::load(&dst[7]),
        ]
    }
}

/// Lane rearrangements on eight 16-bit lanes, and a pairwise multiply-add
/// into four 32-bit lanes: what the CDEF direction search needs.
pub(crate) trait I16x8Shuffles: I16Lanes {
    /// Four 32-bit lanes.
    type Wide: I32Lanes;

    /// Signed rounding right shift, with `SHIFT` in 1..=15. Q15 rounding
    /// by the corresponding power of two is exact for every signed word.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn rounded_shr<const SHIFT: i32>(self) -> Self {
        self.mul_q15_round(Self::splat(1 << (15 - SHIFT)))
    }

    /// Byte `i` of the result is byte `pattern[i]` of `self`, or zero where
    /// `pattern[i]` is 0x80 (every entry is below 16 or 0x80).
    fn shuffle_bytes(self, pattern: &[u8; 16]) -> Self;
    /// Lanes `0..4` of `self` and `other`, interleaved: `s0 o0 s1 o1 ..`.
    fn zip_lo(self, other: Self) -> Self;
    /// Lanes `4..8` of `self` and `other`, interleaved.
    fn zip_hi(self, other: Self) -> Self;
    /// Interleave the low two pairs of adjacent words from each input.
    fn zip_pairs_lo(self, other: Self) -> Self;
    /// Interleave the high two pairs of adjacent words from each input.
    fn zip_pairs_hi(self, other: Self) -> Self;
}

/// Signed 16-bit lanes taken as pairs, with one 32-bit lane per pair: the
/// pairwise multiply-add of matrix products on 16-bit operands (`vvc_mts`).
pub(crate) trait I16Pairs: I16Lanes {
    /// One 32-bit lane per pair of 16-bit lanes.
    type Pairs: I32Lanes;

    /// Every pair `(first, second)`: even lanes `first`, odd lanes `second`.
    fn splat_pair(first: i16, second: i16) -> Self;
    /// `self[2k] * other[2k] + self[2k + 1] * other[2k + 1]` in 32-bit lane
    /// `k` (the sum of two 16-bit products cannot overflow unless both are
    /// `-32768 * -32768`).
    fn pair_dot(self, other: Self) -> Self::Pairs;
    /// The lanes of `low` then those of `high`, each saturated to 16 bits:
    /// the inverse of taking a vector as pairs.
    fn narrow_pairs(low: Self::Pairs, high: Self::Pairs) -> Self;
}

/// `value` saturated to the signed 16-bit range (one lane of
/// [`I32Lanes::store_sat16`]).
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn saturate_i16(value: i32) -> i16 {
    value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// The two 16-bit halves of a 32-bit lane holding `first` in its low half.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) const fn packed_pair(first: i16, second: i16) -> i32 {
    ((second as i32) << 16) | (first as u16 as i32)
}
