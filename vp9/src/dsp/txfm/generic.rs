//! 2-D drivers of the AV1 DCTs, generic over [`I32Lanes`]: each 1-D pass
//! transforms `V::LANES` columns (or rows) at once, with a tile transpose
//! between the passes.
//!
//! Forward (libaom `fwd_txfm2d`): columns, then rows. With lanes running
//! along a row, the column pass is lane-parallel as loaded; it stores its
//! output transposed (in registers, `V::LANES`-square tiles at a time) so
//! the row pass is lane-parallel too, and the row pass then stores
//! coefficients straight into libaom's column-major layout.
//!
//! Inverse (libaom `inv_txfm2d_add_c`): rows, then columns, the mirror image:
//! column-major coefficients load lane-parallel for the row pass, which
//! stores its output transposed for the column pass, which writes whole
//! output rows.
//!
//! The one buffer between the passes is left uninitialised: zeroing it
//! (`memset` of up to 4 KiB per call) cost more than the 32x32 butterflies'
//! own stores. Every element is written by the first pass before the second
//! pass reads it.
//!
//! The functions are `unsafe` only because `V`'s instructions need its ISA
//! (see the `simd` module docs): call them from a `#[target_feature]`
//! function of that ISA, or with the scalar `i32` lane type.

#![allow(clippy::inline_always)]

use super::cospi;
use super::dct;
use core::mem::MaybeUninit;

use crate::dsp::simd::I32Lanes;

/// An initialised output slice viewed as possibly-uninitialised storage, so
/// that a store of whole vectors can write into it.
#[inline(always)]
pub(crate) fn as_uninit<T: Copy>(out: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T`, the view borrows
    // `out` mutably for its lifetime, and nothing de-initialises elements.
    unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len()) }
}

/// Per-size forward configuration (libaom `fwd_shift_NxN`,
/// `av1_fwd_cos_bit_col/row` for square sizes).
struct ForwardConfig {
    input_shift: u32,
    mid_shift: u32,
    cos_bit_col: u32,
    cos_bit_row: u32,
}

const FORWARD_4: ForwardConfig = ForwardConfig {
    input_shift: 2,
    mid_shift: 0,
    cos_bit_col: 13,
    cos_bit_row: 13,
};
const FORWARD_8: ForwardConfig = ForwardConfig {
    input_shift: 2,
    mid_shift: 1,
    cos_bit_col: 13,
    cos_bit_row: 13,
};
const FORWARD_16: ForwardConfig = ForwardConfig {
    input_shift: 2,
    mid_shift: 2,
    cos_bit_col: 13,
    cos_bit_row: 12,
};
const FORWARD_32: ForwardConfig = ForwardConfig {
    input_shift: 2,
    mid_shift: 4,
    cos_bit_col: 12,
    cos_bit_row: 12,
};

/// `(0..n).step_by(V::LANES)` as a counted loop: the compiler then knows
/// each group's bound and drops the slice checks of its loads and stores.
#[inline(always)]
fn lane_groups<V: I32Lanes>(n: usize) -> impl Iterator<Item = usize> {
    (0..n.div_ceil(V::LANES)).map(|group| group * V::LANES)
}

/// Store one pass's `n` output vectors (`lanes[k]`: element `k` of the
/// `V::LANES` transforms at `first..first + LANES`) transposed into `buf`:
/// `buf[(first + i) * n + k] = lane i of lanes[k]`.
#[inline(always)]
pub(crate) fn store_pass<V: I32Lanes>(
    lanes: &[V],
    first: usize,
    n: usize,
    buf: &mut [MaybeUninit<i32>],
) {
    for k0 in lane_groups::<V>(n) {
        V::store_transposed(&lanes[k0..k0 + V::LANES], &mut buf[first * n + k0..], n);
    }
}

/// [`store_pass`] into 16-bit storage, each lane saturated to `i16`
/// ([`I32Lanes::store_transposed_sat16`]).
#[inline(always)]
pub(crate) fn store_pass_sat16<V: I32Lanes>(
    lanes: &[V],
    first: usize,
    n: usize,
    buf: &mut [MaybeUninit<i16>],
) {
    for k0 in lane_groups::<V>(n) {
        V::store_transposed_sat16(&lanes[k0..k0 + V::LANES], &mut buf[first * n + k0..], n);
    }
}

/// Defines the forward and inverse 2-D DCT of one size.
macro_rules! dct_2d {
    ($layout:ident, $columns:ident, $rows:ident, $n:literal, $fdct:ident, $cfg:ident) => {
        /// The forward DCT storing column-major coefficients, or raster
        /// (row-major, VP9's) ones when `RASTER`: the row pass's outputs
        /// are then stored as transposed tiles.
        ///
        /// # Safety
        ///
        /// As the column-major form.
        #[inline(always)]
        pub(crate) unsafe fn $layout<V: I32Lanes>(
            residual: &[i16],
            stride: usize,
            out: &mut [i16],
        ) {
            const N: usize = $n;
            let mut buf = [MaybeUninit::<i32>::uninit(); N * N];
            // SAFETY: forwarded contract.
            let transposed = unsafe { $columns::<V>(residual, stride, &mut buf) };
            // SAFETY: forwarded contract.
            unsafe { $rows::<V>(transposed, out) };
        }

        /// The column pass: column `c`'s outputs at `transposed[c * N..]`.
        ///
        /// # Safety
        ///
        /// As the column-major form.
        #[inline(always)]
        pub(crate) unsafe fn $columns<'buf, V: I32Lanes>(
            residual: &[i16],
            stride: usize,
            buf: &'buf mut [MaybeUninit<i32>; $n * $n],
        ) -> &'buf [i32] {
            const N: usize = $n;
            let cfg = &$cfg;
            let mut x = [V::splat(0); N];
            let mut y = [V::splat(0); N];
            for c0 in lane_groups::<V>(N) {
                for (r, lane) in x.iter_mut().enumerate() {
                    *lane = V::load_i16(&residual[r * stride + c0..]).shl(cfg.input_shift);
                }
                dct::$fdct(&x, &mut y, cospi(cfg.cos_bit_col), cfg.cos_bit_col);
                for lane in &mut y {
                    *lane = lane.round_shift(cfg.mid_shift);
                }
                // Column c0 + i's outputs become row c0 + i of the buffer.
                store_pass::<V>(&y, c0, N, buf);
            }
            // SAFETY: the loop above wrote every element (for each c0, rows
            // c0..c0 + LANES of the buffer, all N columns), and
            // `MaybeUninit<i32>` has the layout of `i32`. A view, not a
            // `transmute` by value, which would copy the buffer.
            let elements = buf.as_ptr().cast::<i32>();
            // SAFETY: as stated above.
            unsafe { core::slice::from_raw_parts(elements, N * N) }
        }

        /// The row pass over the column pass's output, into column-major or
        /// (`RASTER`) raster `out`.
        ///
        /// # Safety
        ///
        /// As the column-major form.
        #[inline(always)]
        pub(crate) unsafe fn $rows<V: I32Lanes>(transposed: &[i32], out: &mut [i16]) {
            const N: usize = $n;
            let cfg = &$cfg;
            let mut x = [V::splat(0); N];
            let mut y = [V::splat(0); N];
            for r0 in lane_groups::<V>(N) {
                for (c, lane) in x.iter_mut().enumerate() {
                    *lane = V::load(&transposed[c * N + r0..]);
                }
                dct::$fdct(&x, &mut y, cospi(cfg.cos_bit_row), cfg.cos_bit_row);
                // Lane i of y[k] is coefficient (r0 + i, k).
                store_pass_sat16::<V>(&y, r0, N, as_uninit(&mut out[..N * N]));
            }
        }
    };
}

dct_2d!(
    forward_4_layout,
    forward_4_column_pass,
    forward_4_row_pass,
    4,
    fdct4,
    FORWARD_4
);
dct_2d!(
    forward_8_layout,
    forward_8_column_pass,
    forward_8_row_pass,
    8,
    fdct8,
    FORWARD_8
);
dct_2d!(
    forward_16_layout,
    forward_16_column_pass,
    forward_16_row_pass,
    16,
    fdct16,
    FORWARD_16
);
dct_2d!(
    forward_32_layout,
    forward_32_column_pass,
    forward_32_row_pass,
    32,
    fdct32,
    FORWARD_32
);
