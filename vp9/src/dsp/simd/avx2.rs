//! x86-64 vector types: 256-bit AVX2 for wide rows, 128-bit SSE4.1 (implied
//! by AVX2) for narrow ones.
//!
//! See the `simd` module docs for why the methods are safe functions: they
//! are only ever called from kernels running under
//! `#[target_feature(enable = "avx2")]`.

#![allow(clippy::inline_always)]

use core::arch::x86_64::{__m128i, __m256i, _mm_cvtsi32_si128};

mod i16_filter;
mod i16_lanes;
mod i32_lanes;
mod u8_lanes;
pub(crate) use u8_lanes::{U8x16, U8x32};

/// Eight `i32` lanes (AVX2).
#[derive(Debug, Clone, Copy)]
pub(crate) struct I32x8(pub(crate) __m256i);

/// Four `i32` lanes (SSE4.1).
#[derive(Debug, Clone, Copy)]
pub(crate) struct I32x4(pub(crate) __m128i);

impl I32x8 {}

/// Sixteen `i16` lanes (AVX2).
#[derive(Debug, Clone, Copy)]
pub(crate) struct I16x16(pub(crate) __m256i);

/// Eight `i16` lanes (SSE4.1).
#[derive(Debug, Clone, Copy)]
pub(crate) struct I16x8(pub(crate) __m128i);

/// Four `i16` lanes in the low half of an SSE register; the high half
/// stays zero.
#[derive(Debug, Clone, Copy)]
pub(crate) struct I16x4(pub(crate) __m128i);

/// Shift counts for the variable-shift intrinsics.
#[inline(always)]
fn count(bits: u32) -> __m128i {
    // SAFETY: these types run only inside AVX2 kernels (module docs);
    // slices are indexed before every load and store.
    unsafe { _mm_cvtsi32_si128(bits as i32) }
}

// ---------------------------------------------------------------- I32x8 ----

// ---------------------------------------------------------------- I32x4 ----

// --------------------------------------------------------------- I16x16 ----

// ---------------------------------------------------------------- I16x8 ----

// ---------------------------------------------------------------- I16x4 ----

// ------------------------------------------------------- filter lanes ----
