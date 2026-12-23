//! Transforms and quantisation.
//!
//! - **Forward DCT**: libaom's integer `fwd_txfm2d` for square `DCT_DCT`
//!   (`av1/encoder/av1_fwd_txfm2d.c`), 4x4 to 32x32: input shifted left by 2,
//!   column transform, rounding shift, row transform, stored row by row in 16
//!   bits.
//! - **Quantise**: a reciprocal dead-zone quantiser: `level = min(((|c| <<
//!   input_shift) + offset) / divisor, cap)`, signed like `c`, coefficient 0
//!   at the DC terms (`QuantTerms`). SIMD versions divide exactly by a multiply
//!   and a shift (`Reciprocal`), which needs numerators below `2^31`.
//! - `vp9`: VP9's inverse transforms, its ADST and its quantiser steps;
//!   `end_of_block`; [`reversible_wht4`], the lossless transform.
//!
//! The 1-D butterflies (`dct.rs`) are generated from libaom and generic over
//! small lane traits (`ForwardLanes`, `InverseLanes`); the scalar reference runs
//! the same code on one `i32` lane.
//!
//! # Ranges
//!
//! Forward inputs are residuals of 8-bit samples (`|r| <= 255`, a contract of
//! the forward kernel), so after the input shift and the growth of an `n`-point
//! transform the largest product sum is about `2^28.5` (32x32 rows: `32 * 2040 *
//! 4096`) and `half_btf` is exact in 32 bits. The largest output is the DC of a
//! flat ±255 block, at most 32640 plus a few units of rounding, so the
//! saturation of the 16-bit store never triggers.
//!
//! # Kernel contract
//!
//! Every kernel is an `unsafe fn`, called only from [`crate::dsp::Dsp`], which
//! guarantees the CPU supports the kernel's ISA and checks the slice lengths.

pub(crate) mod dct;
pub(crate) mod end_of_block;
pub(crate) mod forward_lanes;
#[allow(unsafe_code)]
pub(crate) mod generic;
pub(crate) mod inverse_lanes;
#[allow(unsafe_code)]
pub(crate) mod narrow_forward;
pub mod reversible_wht4;
#[allow(unsafe_code)]
pub(crate) mod scalar;
pub(crate) mod sparse_lanes;
pub(crate) mod vp9;

#[allow(unsafe_code)]
pub(crate) mod avx2;

#[allow(unsafe_code)]
pub(crate) mod avx2_forward;

/// Square DCT sizes the transform kernels support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DctSize {
    /// 8x8.
    N8 = 1,
    /// 16x16.
    N16 = 2,
    /// 32x32.
    N32 = 3,
}

impl DctSize {
    /// Side length in samples.
    #[must_use]
    pub const fn side(self) -> usize {
        4 << self as usize
    }
}

/// Parameters of AV1 quantisation and dequantisation for one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1Quantizer {
    /// Quantiser step of coefficient 0 (`dc_q`).
    pub dc_step: i32,
    /// Quantiser step of every other coefficient (`ac_q`).
    pub ac_step: i32,
    /// Encoder rounding offset in 1/128 of a step (64 rounds to nearest;
    /// smaller values form a deadzone). Ignored by dequantisation.
    pub rounding_q7: i32,
    /// Largest level magnitude to emit. Ignored by dequantisation.
    pub max_level: i32,
    /// `log2(dqDenom)`: 0 up to 16x16, 1 for 32x32.
    pub log_scale: u32,
}

impl Av1Quantizer {}

/// Forward DCT of an `n`x`n` residual at `stride` into `out` (`n^2`).
pub(crate) type ForwardDctFn = unsafe fn(residual: &[i16], stride: usize, out: &mut [i16]);
/// Quantise `coeffs` into `out` (at least as long), keeping `coeffs`;
/// returns the number of non-zero levels.
pub(crate) type QuantizeFromFn<S, D> =
    unsafe fn(coeffs: &[S], q: &QuantTerms, out: &mut [D]) -> u32;

/// One ISA's transform kernels, indexed by [`DctSize`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct TxfmFns {
    /// [`Self::quantize_from`] of 16-bit coefficients into 32-bit levels
    /// (VP9).
    pub quantize_from_widening: QuantizeFromFn<i16, i32>,
    /// Forward DCTs storing raster coefficients (VP9's layout), indexed by
    /// [`DctSize`].
    pub forward_dct_raster: [ForwardDctFn; 4],
}

/// libaom `av1_cospi_arr_data` for 10 to 13 bits:
/// `round(2^bits * cos(i * pi / 128))`.
pub(crate) const COSPI_10: [i32; 64] = [
    1024, 1024, 1023, 1021, 1019, 1016, 1013, 1009, 1004, 999, 993, 987, 980, 972, 964, 955, 946,
    936, 926, 915, 903, 891, 878, 865, 851, 837, 822, 807, 792, 775, 759, 742, 724, 706, 688, 669,
    650, 630, 610, 590, 569, 548, 526, 505, 483, 460, 438, 415, 392, 369, 345, 321, 297, 273, 249,
    224, 200, 175, 150, 125, 100, 75, 50, 25,
];
pub(crate) const COSPI_11: [i32; 64] = [
    2048, 2047, 2046, 2042, 2038, 2033, 2026, 2018, 2009, 1998, 1987, 1974, 1960, 1945, 1928, 1911,
    1892, 1872, 1851, 1829, 1806, 1782, 1757, 1730, 1703, 1674, 1645, 1615, 1583, 1551, 1517, 1483,
    1448, 1412, 1375, 1338, 1299, 1260, 1220, 1179, 1138, 1096, 1053, 1009, 965, 921, 876, 830,
    784, 737, 690, 642, 595, 546, 498, 449, 400, 350, 301, 251, 201, 151, 100, 50,
];
pub(crate) const COSPI_12: [i32; 64] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101,
];
pub(crate) const COSPI_13: [i32; 64] = [
    8192, 8190, 8182, 8170, 8153, 8130, 8103, 8071, 8035, 7993, 7946, 7895, 7839, 7779, 7713, 7643,
    7568, 7489, 7405, 7317, 7225, 7128, 7027, 6921, 6811, 6698, 6580, 6458, 6333, 6203, 6070, 5933,
    5793, 5649, 5501, 5351, 5197, 5040, 4880, 4717, 4551, 4383, 4212, 4038, 3862, 3683, 3503, 3320,
    3135, 2948, 2760, 2570, 2378, 2185, 1990, 1795, 1598, 1401, 1202, 1003, 803, 603, 402, 201,
];

/// The cosine table for `cos_bit` (10 to 13).
pub(crate) fn cospi(cos_bit: u32) -> &'static [i32; 64] {
    match cos_bit {
        10 => &COSPI_10,
        11 => &COSPI_11,
        12 => &COSPI_12,
        _ => &COSPI_13,
    }
}

/// Exact division by a constant `divisor` (at least 512) as a multiply and
/// a shift, for numerators below `2^31`
/// (Granlund–Montgomery): with `shift = 31 + ceil(log2 divisor)` and
/// `multiplier = floor(2^shift / divisor) + 1`, the error
/// `multiplier * divisor - 2^shift` lies in `(0, divisor]`, so
/// `n * error < 2^31 * divisor <= 2^shift` and
/// `(n * multiplier) >> shift == n / divisor` for every `n < 2^31`.
/// For divisors of at least 512 the multiplier is at most `2^31 + 1` and
/// fits 32 bits (a power of two `2^m` gives exactly `2^31 + 1`, error
/// `2^m`), so SIMD can use 32x32->64-bit multiplies. Quantiser
/// numerators stay below `2^31` under the coefficient contract `|c| < 2^22`
/// (`2^22 * 128 * 2 + 1828 * 127 < 2^31`).
/// Smallest divisor [`Reciprocal`] serves: its multiplier fits 32 bits.
const MIN_RECIPROCAL_DIVISOR: u32 = 512;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Reciprocal {
    pub multiplier: u32,
    pub shift: u32,
}

impl Reciprocal {
    /// The reciprocal of `divisor`, or `None` for divisors below 512
    /// (callers use the reference division there).
    pub(crate) fn new(divisor: u32) -> Option<Self> {
        if divisor < MIN_RECIPROCAL_DIVISOR {
            return None;
        }
        let shift = 31 + (32 - (divisor - 1).leading_zeros());
        let multiplier = (1u64 << shift) / u64::from(divisor) + 1;
        Some(Self {
            multiplier: u32::try_from(multiplier).ok()?,
            shift,
        })
    }
}

/// Exact 16-bit reciprocal for a bounded quantizer numerator.
#[derive(Clone, Copy)]
struct WordQuant {
    rounding: u16,
    reciprocal: u16,
    shift: u32,
}

impl WordQuant {
    fn new(len: usize, q: &QuantTerms) -> Option<Self> {
        if !(16..=1024).contains(&len) || !(0..=i32::from(i16::MAX)).contains(&q.ac.cap) {
            return None;
        }
        let divisor = q.ac.divisor;
        // Removing 2^input_shift from the integer division can drop the
        // same low bits from the rounding offset without changing the quotient.
        if q.input_shift > divisor.trailing_zeros() {
            return None;
        }
        let divisor = divisor.checked_shr(q.input_shift)?;
        let rounding = q.ac.offset.checked_shr(q.input_shift)?;
        let maximum = 32768u32.checked_add(rounding)?;
        if !(2..=65535).contains(&divisor) || rounding >= divisor || maximum > 65535 {
            return None;
        }
        let shift = divisor.ilog2();
        if divisor.is_power_of_two() {
            return Some(Self {
                rounding: rounding as u16,
                reciprocal: 32768,
                shift: shift - 1,
            });
        }
        let scale = 1u64 << (16 + shift);
        let divisor = u64::from(divisor);
        let reciprocal = scale / divisor + 1;
        let error = reciprocal * divisor - scale;
        // The upward error must remain below 1/divisor for every numerator.
        if u64::from(maximum) * error >= scale {
            return None;
        }
        Some(Self {
            rounding: rounding as u16,
            reciprocal: u16::try_from(reciprocal).ok()?,
            shift,
        })
    }
}

/// Storage of the quantiser's coefficients and levels (module docs): `i16`
/// for AV1, `i32` for AV2.
pub(crate) trait QuantStorage: Copy {
    /// The stored value as `i32`.
    fn widen(self) -> i32;
    /// `value` in storage; the caller guarantees it fits (levels are capped
    /// at `max_level`, at most `i16::MAX` for `i16`).
    fn narrow(value: i32) -> Self;
}

impl QuantStorage for i16 {
    #[inline]
    fn widen(self) -> i32 {
        i32::from(self)
    }
    #[inline]
    fn narrow(value: i32) -> Self {
        value as i16
    }
}

impl QuantStorage for i32 {
    #[inline]
    fn widen(self) -> i32 {
        self
    }
    #[inline]
    fn narrow(value: i32) -> Self {
        value
    }
}

/// AV1's quantiser offsets are in 1/128 of a step (`rounding_q7`).
const AV1_ROUNDING_BITS: u32 = 7;

/// One step's terms of the shared dead-zone quantiser (module docs):
/// `level = min(((|c| << input_shift) + offset) / divisor, cap)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepTerms {
    pub offset: u32,
    pub divisor: u32,
    pub cap: i32,
}

/// The shared dead-zone quantiser of one block (module docs): coefficient 0
/// at `dc`, the rest at `ac`, every magnitude shifted left by `input_shift`
/// first. Each codec states its quantiser in these terms (AV1 and AV2
/// through [`Av1Quantizer`], VP9 through `crate::dsp::Vp9QuantStep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QuantTerms {
    pub input_shift: u32,
    pub dc: StepTerms,
    pub ac: StepTerms,
}

impl QuantTerms {
    /// The terms of coefficient `index`.
    #[inline]
    pub(crate) fn step(&self, index: usize) -> &StepTerms {
        if index == 0 { &self.dc } else { &self.ac }
    }

    /// Quantise one coefficient: the reference every ISA matches.
    #[inline]
    pub(crate) fn level(&self, coeff: i32, index: usize) -> i32 {
        let terms = self.step(index);
        let numerator =
            (i64::from(coeff.unsigned_abs()) << self.input_shift) + i64::from(terms.offset);
        let level = (numerator / i64::from(terms.divisor)).min(i64::from(terms.cap)) as i32;
        if coeff < 0 { -level } else { level }
    }
}

impl From<&Av1Quantizer> for QuantTerms {
    fn from(q: &Av1Quantizer) -> Self {
        let step = |step: i32| StepTerms {
            offset: (step * q.rounding_q7) as u32,
            divisor: (step << AV1_ROUNDING_BITS) as u32,
            cap: q.max_level,
        };
        Self {
            input_shift: AV1_ROUNDING_BITS + q.log_scale,
            dc: step(q.dc_step),
            ac: step(q.ac_step),
        }
    }
}
