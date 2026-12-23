//! Single-plane sample kernels: 8x8 block moments and 2x downscaling
//! (pre-analysis and the motion-search pyramid).
//!
//! - **Moments:** the sum and sum of squares of each 8x8 block along a row
//!   of blocks, from which callers derive mean and variance. Exact
//!   integers, so every ISA agrees. A whole row per call keeps the per-block
//!   cost to the arithmetic.
//! - **Downscale 2x:** each output sample is the rounded mean of a 2x2 input
//!   box, `(a + b + c + d + 2) >> 2`.
//!
//! # Kernel contract
//!
//! As for the pixel kernels (`pixel` module docs): every kernel is an
//! `unsafe fn`, called only from [`crate::dsp::Dsp`], which guarantees
//!
//! 1. `moments_8x8_row`: `src` covers 8 rows of `8 * out.len()` samples at
//!    `src_stride`;
//! 2. `downscale_2x`: `src` covers `2 * h` rows of `2 * w` samples and `dst`
//!    covers `h` rows of `w` samples, at their strides, with `w, h >= 1`;
//! 3. the CPU supports the kernel's ISA.

pub(crate) mod scalar;

#[allow(unsafe_code)]
pub(crate) mod avx2;

/// 2x downscale of a `2w` x `2h` source into a `w` x `h` destination.
pub(crate) type Downscale2xFn =
    unsafe fn(src: &[u8], src_stride: usize, dst: &mut [u8], dst_stride: usize, w: usize, h: usize);

/// One ISA's implementations of every sample kernel.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SampleFns {
    pub downscale_2x: Downscale2xFn,
}

/// The rounded mean of a 2x2 box: the reference definition every ISA matches.
#[inline]
pub(crate) const fn box_mean(a: u8, b: u8, c: u8, d: u8) -> u8 {
    ((a as u16 + b as u16 + c as u16 + d as u16 + 2) >> 2) as u8
}
