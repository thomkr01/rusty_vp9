//! Exact 16x16 and 32x32 forward DCTs on 16-bit lanes ([`ForwardWords`],
//! sixteen lanes in `avx2_forward`). The scalar reference is the 32-bit
//! `generic` driver (libaom `fwd_txfm2d_c` for square `DCT_DCT`); every
//! result here equals it.
//!
//! # Ranges, stage by stage (8-bit residuals, `|r| <= 255`)
//!
//! - **Column input.** libaom shifts left by 2: at most `1020`, an `i16`.
//! - **Column graph.** No guard: with inputs up to 1020 every node and every
//!   equal-weight pre-add of the 16-bit `half_btf` of the 16-point (Q13) and
//!   32-point (Q12) graphs fits `i16`. Rotations multiply 16-bit pairs into
//!   exact 32-bit sums (`|w| <= 2^13`, `|x| < 2^15`) before the rounding
//!   shift back to 16 bits.
//! - **Middle shift** (2 for 16, 4 for 32): a rounding right shift of an
//!   `i16`, exact in the lane type (no offset overflow).
//! - **Row graph.** The 16-point graph multiplies before adding in the
//!   final pair of DC rotations, as in SVT-AV1's low-depth word rows (see
//!   `THIRD_PARTY.md`), so it covers every legal middle-shifted column. The
//!   32-point rows use the [`NARROW_ROW_L1_LIMIT`] guard; larger batches take
//!   [`ForwardWords::wide_rows`] on the same input.
//! - **Outputs.** The word-row outputs are graph nodes, so they fit `i16`
//!   and equal libaom's (whose 16-bit store never saturates).
//!
//! The functions are `unsafe` only because the lane type's instructions need
//! its ISA: call them from a `#[target_feature]` function of that ISA (the
//! drivers are `inline(always)`).

#![allow(clippy::inline_always)]

use core::mem::MaybeUninit;

use super::forward_lanes::{ForwardLanes, NARROW_ROW_L1_LIMIT};
use super::generic::as_uninit;
use super::{cospi, dct};
use crate::dsp::simd::I32Lanes;

/// Most inputs of a forward graph.
const MAX_POINTS: usize = 32;
/// Capacity of the buffer between the passes.
const BUFFER_CAPACITY: usize = MAX_POINTS * MAX_POINTS;

/// What the drivers need of a 16-bit lane type beyond the butterflies.
pub(crate) trait ForwardWords: ForwardLanes {
    /// Lines per vector (8 or 16); also the side of the transposed tiles.
    const LANES: usize;
    /// Per-lane L1 norms, saturating.
    type Norm: Copy;
    /// libaom-exact 32-bit lanes of the fallback row graph.
    type Wide: I32Lanes;
    /// The first `LANES` values of `src`.
    fn load(src: &[i16]) -> Self;
    /// Store the lanes at the start of `dst`.
    fn store(self, dst: &mut [MaybeUninit<i16>]);
    /// Left shift by 2 (libaom's 16- and 32-point input shift; exact for
    /// 8-bit residuals).
    fn shift_left_2(self) -> Self;
    /// `round_shift(self, SHIFT)` exactly, with no intermediate overflow.
    fn round_shift<const SHIFT: u32>(self) -> Self;
    /// Transpose the `LANES`-square tile `tile` (`LANES` vectors) in place.
    fn transpose(tile: &mut [Self]);
    fn norm_zero() -> Self::Norm;
    /// Add `|self|` to each lane's norm (saturating, so an overflowing norm
    /// still exceeds every limit; `|i16::MIN|` reads correctly as unsigned).
    fn accumulate_l1(self, norm: Self::Norm) -> Self::Norm;
    /// Every lane's norm is at most `limit`.
    fn within_limit(norm: Self::Norm, limit: u16) -> bool;
    /// [`wide_row_batch`] of the `LANES` lines from `r0`, out of line: the
    /// rare fallback stays out of the hot graph's instruction cache.
    fn wide_rows<const N: usize>(buf: &[i16], r0: usize, out: &mut [i16]);
}

/// `(0..n).step_by(lanes)` as a counted loop (bounds-check friendly).
#[inline(always)]
fn groups(n: usize, lanes: usize) -> impl Iterator<Item = usize> {
    (0..n / lanes).map(move |group| group * lanes)
}

/// The column graph of an `N`-point forward (`av1_fwd_cos_bit_col`: 13, 12).
#[inline(always)]
fn column_dct<V: ForwardLanes, const N: usize>(x: &[V; MAX_POINTS], y: &mut [V; MAX_POINTS]) {
    if N == 16 {
        dct::fdct16(
            x[..16].try_into().unwrap(),
            (&mut y[..16]).try_into().unwrap(),
            cospi(13),
            13,
        );
    } else {
        dct::fdct32(x, y, cospi(12), 12);
    }
}

/// The rounding shift between the passes (libaom `fwd_shift_NxN[1]`).
#[inline(always)]
fn mid_shift<V: ForwardWords, const N: usize>(column: V) -> V {
    if N == 32 {
        column.round_shift::<4>()
    } else {
        column.round_shift::<2>()
    }
}

/// The row graph of an `N`-point forward, on either lane type
/// (`av1_fwd_cos_bit_row`: 12, 12).
#[inline(always)]
fn row_dct<V: ForwardLanes, const N: usize>(x: &[V; MAX_POINTS], y: &mut [V; MAX_POINTS]) {
    if N == 16 {
        dct::fdct16_wide_dc(
            x[..16].try_into().unwrap(),
            (&mut y[..16]).try_into().unwrap(),
            cospi(12),
            12,
        );
    } else {
        dct::fdct32(x, y, cospi(12), 12);
    }
}

/// Exact forward `N`x`N` DCT (16 or 32) into row-major `out`.
///
/// # Safety
///
/// The lane type's ISA must be available (module docs); `residual` holds
/// `N` rows of `N` 8-bit differences at `stride`.
#[inline(always)]
pub(crate) unsafe fn forward<V: ForwardWords, const N: usize>(
    residual: &[i16],
    stride: usize,
    out: &mut [i16],
) {
    let out = &mut out[..N * N];
    let mut buf = [MaybeUninit::<i16>::uninit(); BUFFER_CAPACITY];
    // SAFETY: forwarded contract.
    let columns = unsafe { column_pass::<V, N>(residual, stride, &mut buf) };
    row_pass::<V, N>(columns, out);
}

/// The column pass: column `c`'s outputs, middle-shifted, at `c * N` of the
/// returned buffer.
///
/// # Safety
///
/// As [`forward`].
#[inline(always)]
unsafe fn column_pass<'buf, V: ForwardWords, const N: usize>(
    residual: &[i16],
    stride: usize,
    buf: &'buf mut [MaybeUninit<i16>; BUFFER_CAPACITY],
) -> &'buf [i16] {
    assert!(matches!(N, 16 | 32) && N.is_multiple_of(V::LANES));
    let mut input = [V::splat(0); MAX_POINTS];
    let mut output = input;
    for x in groups(N, V::LANES) {
        for (r, column) in input[..N].iter_mut().enumerate() {
            let start = r * stride + x;
            let row = if N == 16 {
                // The unchecked load saves repeated tests in the 16-point
                // graph. The 32-point variant made more AVX2
                // stack accesses with the same change.
                // SAFETY: the caller established all N rows, and each
                // complete lane group fits in the current row.
                unsafe { residual.get_unchecked(start..start + V::LANES) }
            } else {
                &residual[start..]
            };
            *column = V::load(row).shift_left_2();
        }
        column_dct::<V, N>(&input, &mut output);
        for k in groups(N, V::LANES) {
            let tile = &mut output[k..k + V::LANES];
            for value in tile.iter_mut() {
                *value = mid_shift::<V, N>(*value);
            }
            // Row i of the tile: column x + i's outputs k..k + LANES.
            V::transpose(tile);
            for (i, row) in tile.iter().enumerate() {
                row.store(&mut buf[(x + i) * N + k..]);
            }
        }
    }
    // SAFETY: the loop wrote, for every column 0..N, all `N` outputs, and
    // `MaybeUninit<i16>` has the layout of `i16`.
    unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<i16>(), N * N) }
}

/// The row pass over [`column_pass`]'s buffer, each batch of `LANES` lines
/// on 16-bit lanes, with an L1 guard and fallback above 16 points.
#[inline(always)]
fn row_pass<V: ForwardWords, const N: usize>(buf: &[i16], out: &mut [i16]) {
    let check_word_range = N != 16;
    let mut input = [V::splat(0); MAX_POINTS];
    let mut output = input;
    for r0 in groups(N, V::LANES) {
        let mut l1 = V::norm_zero();
        for (c, column) in input[..N].iter_mut().enumerate() {
            let value = V::load(&buf[c * N + r0..]);
            *column = value;
            if check_word_range {
                l1 = value.accumulate_l1(l1);
            }
        }
        if check_word_range && !V::within_limit(l1, NARROW_ROW_L1_LIMIT as u16) {
            V::wide_rows::<N>(buf, r0, out);
            continue;
        }
        row_dct::<V, N>(&input, &mut output);
        let out = as_uninit(out);
        // Lane i of output[k] is coefficient (r0 + i, k): transposed
        // tiles give whole coefficient rows.
        for k0 in groups(N, V::LANES) {
            let tile = &mut output[k0..k0 + V::LANES];
            V::transpose(tile);
            for (i, row) in tile.iter().enumerate() {
                row.store(&mut out[(r0 + i) * N + k0..]);
            }
        }
    }
}

/// The `lines` row-pass lines from `r0` on libaom's 32-bit graph (`W`
/// lanes at a time), from the same 16-bit row inputs: the fallback above
/// the L1 guard.
#[inline(always)]
pub(super) fn wide_row_batch<W: I32Lanes, const N: usize>(
    buf: &[i16],
    r0: usize,
    lines: usize,
    out: &mut [i16],
) {
    let mut x = [W::splat(0); MAX_POINTS];
    let mut y = x;
    for first in groups(lines, W::LANES).map(|offset| r0 + offset) {
        for (c, column) in x[..N].iter_mut().enumerate() {
            *column = W::load_i16(&buf[c * N + first..]);
        }
        row_dct::<W, N>(&x, &mut y);
        // Lane j of y[k] is coefficient (first + j, k).
        let view = as_uninit(&mut out[..N * N]);
        for k0 in groups(N, W::LANES) {
            W::store_transposed_sat16(&y[k0..k0 + W::LANES], &mut view[first * N + k0..], N);
        }
    }
}
