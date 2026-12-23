//! VP9 byte-clipped separable interpolation, with ISA-specific row kernels.
//! The unchanged `mc::vp9::vp9_convolve` is the numerical oracle. Unlike AV1,
//! every pass rounds by seven bits and clips to bytes, including intermediates.

#![allow(
    clippy::inline_always,
    reason = "row operations must inline into ISA entry points"
)]

use crate::dsp::Isa;
use crate::dsp::mc::vp9::Vp9Filter;

mod avx2;

pub(crate) const MAX_SIDE: usize = 64;

pub(crate) type ConvolveFn =
    unsafe fn(Vp9Filter, &[u8], usize, (usize, usize), (usize, usize), &mut [u8], usize, bool);

pub(crate) fn kernel(isa: Isa) -> ConvolveFn {
    match isa {
        Isa::Avx2 => avx2::convolve,
        _ => crate::dsp::mc::vp9::vp9_convolve_into,
    }
}

mod driver;
