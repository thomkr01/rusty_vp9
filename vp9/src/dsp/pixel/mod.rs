//! Pixel-difference kernels: SAD, 4-candidate SAD and SATD, the cost functions
//! of motion search and mode decision.
//!
//! - **SAD:** sum of absolute differences.
//! - **SAD x4:** the SAD of one source block against four candidate positions
//!   in the same reference plane, loading the source once.
//! - **SATD:** sum of absolute Hadamard-transformed differences, a cheap
//!   estimate of coded residual cost. Computed on 8x8 tiles when both block
//!   edges are at least 8, otherwise on 4x4 tiles. Tile sums are normalised
//!   (`(sum + 1) >> 1` for 4x4 and `(sum + 2) >> 2` for 8x8), so costs are
//!   comparable across tile sizes.
//!
//! # Kernel contract
//!
//! Every kernel is an `unsafe fn`. Callers (only [`crate::dsp::Dsp`]) guarantee:
//!
//! 1. each slice holds at least `(h - 1) * stride + w` bytes, i.e. it covers
//!    the whole block (`PlaneView` guarantees this);
//! 2. `w` and `h` are supported block edges (4..=64, powers of two);
//! 3. the CPU supports the kernel's ISA.
//!
//! The Hadamard butterflies may be ordered differently per ISA: any ordering
//! yields the same coefficients up to sign and position, so the absolute sum
//! is identical.

pub(crate) mod scalar;

#[allow(unsafe_code)]
pub(crate) mod avx2;
pub(crate) mod satd_x86;

/// SAD of a block whose width is fixed by the kernel; `h` rows.
pub(crate) type SadFn =
    unsafe fn(src: &[u8], src_stride: usize, rf: &[u8], ref_stride: usize, h: usize) -> u32;

/// SAD of one source block against four references sharing one stride.
pub(crate) type SadX4Fn = unsafe fn(
    src: &[u8],
    src_stride: usize,
    refs: [&[u8]; 4],
    ref_stride: usize,
    h: usize,
) -> [u32; 4];

/// One plane of a [`SadMacroblockFn`] call: source and reference with their
/// strides.
pub(crate) type BlockPair<'a> = (&'a [u8], usize, &'a [u8], usize);

/// The sum of `tile` over the `N`x`N` tiles of a `w` x `h` block in raster
/// order, given each tile's source and reference pointers: the SIMD SATD
/// kernels' walk around their Hadamard kernels.
///
/// # Safety
///
/// Both blocks cover `w` x `h` samples at their strides, `w` and `h` are
/// multiples of `N`, and `tile` is sound for any tile inside them.
#[allow(unsafe_code, clippy::inline_always)] // must inline into the ISA's wrapper
#[inline(always)]
pub(crate) unsafe fn tile_sum<const N: usize>(
    (src, src_stride, rf, ref_stride): BlockPair<'_>,
    (w, h): (usize, usize),
    tile: impl Fn(*const u8, *const u8) -> u32,
) -> u32 {
    let mut total = 0;
    for ty in (0..h).step_by(N) {
        for tx in (0..w).step_by(N) {
            // SAFETY: the tile at (tx, ty) is inside both blocks (caller).
            let (s, r) = unsafe {
                (
                    src.as_ptr().add(ty * src_stride + tx),
                    rf.as_ptr().add(ty * ref_stride + tx),
                )
            };
            total += tile(s, r);
        }
    }
    total
}

/// SATD over a `w` x `h` block, tiled by the kernel's transform size.
pub(crate) type SatdFn = unsafe fn(
    src: &[u8],
    src_stride: usize,
    rf: &[u8],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32;

/// One ISA's implementations of every pixel kernel.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PixelFns {
    /// Indexed by width class (4, 8, 16, 32, 64).
    pub sad: [SadFn; 5],
    /// Indexed by width class (4, 8, 16, 32, 64).
    pub sad_x4: [SadX4Fn; 5],
    pub satd_4x4: SatdFn,
    pub satd_8x8: SatdFn,
}

/// Normalisation of a 4x4 Hadamard absolute sum.
#[inline]
pub(crate) const fn normalise_satd_4x4(sum: u32) -> u32 {
    (sum + 1) >> 1
}

/// Normalisation of an 8x8 Hadamard absolute sum.
#[inline]
pub(crate) const fn normalise_satd_8x8(sum: u32) -> u32 {
    (sum + 2) >> 2
}
