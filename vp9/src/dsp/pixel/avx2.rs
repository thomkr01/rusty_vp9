//! AVX2 pixel kernels (x86-64).
//!
//! SAD packs rows into 256-bit registers and uses `vpsadbw`. Widths 4 and 8
//! gather several rows per register, and width 64 is two width-32 columns.
//! SATD packs independent 8x8 tiles into 128-bit groups and reduces the
//! last Hadamard butterflies by their exact absolute maxima.
//!
//! Kernel contract: see the `pixel` module docs. Arithmetic intrinsics are
//! safe inside `#[target_feature(enable = "avx2")]` functions; only the
//! loads need `unsafe`.

use core::arch::x86_64::{
    __m128i, __m256i, _mm_abs_epi16, _mm_add_epi16, _mm_add_epi32, _mm_cvtepu8_epi16,
    _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_loadl_epi64, _mm_loadu_si128, _mm_madd_epi16,
    _mm_maddubs_epi16, _mm_max_epi16, _mm_set1_epi16, _mm_setr_epi32, _mm_setzero_si128,
    _mm_shuffle_epi32, _mm_sub_epi16, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64,
    _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_loadu2_m128i, _mm256_madd_epi16, _mm256_sad_epu8, _mm256_set1_epi16,
    _mm256_setr_epi64x, _mm256_setzero_si256, _mm256_sub_epi16, _mm256_zextsi128_si256,
};

use crate::dsp::simd::avx2::{I16x8, I16x16};

use super::{PixelFns, normalise_satd_8x8};

/// The AVX2 kernel table.
///
/// # Safety
///
/// The CPU must support AVX2 (`Isa::Avx2.is_supported()`).
pub(crate) unsafe fn pixel_fns() -> PixelFns {
    PixelFns {
        sad: [sad::<4>, sad::<8>, sad::<16>, sad::<32>, sad_w64],
        sad_x4: [
            sad_x4::<4>,
            sad_x4::<8>,
            sad_x4::<16>,
            sad_x4::<32>,
            sad_x4_w64,
        ],
        satd_4x4: satd_4x4_tiles,
        satd_8x8: satd_8x8_tiles,
    }
}

// ---------------------------------------------------------------- loads ----

/// Rows of a `W`-wide block that fill one register (`W` = 4, 8, 16 or 32).
const fn rows_per_group(width: usize) -> usize {
    match width {
        4 | 8 => 4,
        16 => 2,
        _ => 1,
    }
}

/// Load one row group of a `W`-wide block starting at `p` (width 4 fills
/// only the low 128 bits; the rest is zero).
///
/// # Safety
///
/// `rows_per_group(W)` rows of `W` bytes, `stride` apart, must be readable at `p`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_group<const W: usize>(p: *const u8, stride: usize) -> __m256i {
    // SAFETY: the caller guarantees every row read here is in bounds; all
    // loads are unaligned-tolerant.
    unsafe {
        match W {
            4 => _mm256_zextsi128_si256(_mm_setr_epi32(
                read_i32(p),
                read_i32(p.add(stride)),
                read_i32(p.add(2 * stride)),
                read_i32(p.add(3 * stride)),
            )),
            8 => _mm256_setr_epi64x(
                read_i64(p),
                read_i64(p.add(stride)),
                read_i64(p.add(2 * stride)),
                read_i64(p.add(3 * stride)),
            ),
            16 => _mm256_loadu2_m128i(p.add(stride).cast(), p.cast()),
            _ => _mm256_loadu_si256(p.cast()),
        }
    }
}

/// # Safety
///
/// Four bytes must be readable at `p`.
#[inline]
unsafe fn read_i32(p: *const u8) -> i32 {
    // SAFETY: guaranteed by the caller.
    unsafe { p.cast::<i32>().read_unaligned() }
}

/// # Safety
///
/// Eight bytes must be readable at `p`.
#[inline]
unsafe fn read_i64(p: *const u8) -> i64 {
    // SAFETY: guaranteed by the caller.
    unsafe { p.cast::<i64>().read_unaligned() }
}

// ------------------------------------------------------------------ SAD ----

/// SAD for widths 4, 8, 16 and 32.
#[target_feature(enable = "avx2")]
unsafe fn sad<const W: usize>(
    src: &[u8],
    src_stride: usize,
    rf: &[u8],
    ref_stride: usize,
    h: usize,
) -> u32 {
    let mut acc = _mm256_setzero_si256();
    for y in (0..h).step_by(rows_per_group(W)) {
        // SAFETY: rows y..y + rows_per_group(W) are inside the block, which
        // the kernel contract guarantees both slices cover.
        let (a, b) = unsafe {
            (
                load_group::<W>(src.as_ptr().add(y * src_stride), src_stride),
                load_group::<W>(rf.as_ptr().add(y * ref_stride), ref_stride),
            )
        };
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(a, b));
    }
    sum_u64_lanes(acc)
}

/// SAD for width 64: both 32-byte halves of each row per iteration, into
/// two accumulators (one pass over the rows instead of two; measured 30%
/// faster than two width-32 calls against SVT-AV1's `sad64x64` on the 5950X).
#[target_feature(enable = "avx2")]
unsafe fn sad_w64(src: &[u8], src_stride: usize, rf: &[u8], ref_stride: usize, h: usize) -> u32 {
    let (mut left, mut right) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    for y in 0..h {
        // SAFETY: row y holds 64 bytes in both slices (kernel contract).
        let (s, r) = unsafe {
            (
                src.as_ptr().add(y * src_stride),
                rf.as_ptr().add(y * ref_stride),
            )
        };
        // SAFETY: as above; unaligned 32-byte loads within the row.
        let (s0, s1, r0, r1) = unsafe {
            (
                _mm256_loadu_si256(s.cast()),
                _mm256_loadu_si256(s.add(32).cast()),
                _mm256_loadu_si256(r.cast()),
                _mm256_loadu_si256(r.add(32).cast()),
            )
        };
        left = _mm256_add_epi64(left, _mm256_sad_epu8(s0, r0));
        right = _mm256_add_epi64(right, _mm256_sad_epu8(s1, r1));
    }
    sum_u64_lanes(_mm256_add_epi64(left, right))
}

/// Four-candidate SAD for widths 4, 8, 16 and 32.
#[target_feature(enable = "avx2")]
unsafe fn sad_x4<const W: usize>(
    src: &[u8],
    src_stride: usize,
    refs: [&[u8]; 4],
    ref_stride: usize,
    h: usize,
) -> [u32; 4] {
    let mut acc = [_mm256_setzero_si256(); 4];
    for y in (0..h).step_by(rows_per_group(W)) {
        // SAFETY: rows y..y + rows_per_group(W) are inside the block.
        let a = unsafe { load_group::<W>(src.as_ptr().add(y * src_stride), src_stride) };
        for (sum, rf) in acc.iter_mut().zip(refs) {
            // SAFETY: as above, for each candidate.
            let b = unsafe { load_group::<W>(rf.as_ptr().add(y * ref_stride), ref_stride) };
            *sum = _mm256_add_epi64(*sum, _mm256_sad_epu8(a, b));
        }
    }
    // Closures do not inherit target features, so no `map` here.
    [
        sum_u64_lanes(acc[0]),
        sum_u64_lanes(acc[1]),
        sum_u64_lanes(acc[2]),
        sum_u64_lanes(acc[3]),
    ]
}

/// Four-candidate SAD for width 64: two width-32 columns.
#[target_feature(enable = "avx2")]
unsafe fn sad_x4_w64(
    src: &[u8],
    src_stride: usize,
    refs: [&[u8]; 4],
    ref_stride: usize,
    h: usize,
) -> [u32; 4] {
    // SAFETY: each 32-wide column lies inside the 64-wide block.
    let (left, right) = unsafe {
        (
            sad_x4::<32>(src, src_stride, refs, ref_stride, h),
            sad_x4::<32>(
                &src[32..],
                src_stride,
                refs.map(|r| &r[32..]),
                ref_stride,
                h,
            ),
        )
    };
    [0, 1, 2, 3].map(|i| left[i] + right[i])
}

#[target_feature(enable = "avx2")]
#[inline]
fn sum_u64_lanes(v: __m256i) -> u32 {
    let sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    // Each 64-bit lane holds a value < 2^32; add the two lanes' low words.
    let high = _mm_shuffle_epi32::<0b10_10_10_10>(sum);
    _mm_cvtsi128_si32(_mm_add_epi32(sum, high)) as u32
}

// ----------------------------------------------------------------- SATD ----

#[target_feature(enable = "avx2")]
unsafe fn satd_4x4_tiles(
    src: &[u8],
    src_stride: usize,
    rf: &[u8],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    if w == 4 && h == 4 {
        // SAFETY: the checked source and reference cover one full tile.
        return unsafe { satd_4x4_tile(src.as_ptr(), src_stride, rf.as_ptr(), ref_stride) };
    }
    // SAFETY: the checked source and reference cover the tiled block.
    unsafe { satd_4x4_multi_tiles(src, src_stride, rf, ref_stride, w, h) }
}

// Keep the tile-loop register saves off the single-tile path.
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn satd_4x4_multi_tiles(
    src: &[u8],
    src_stride: usize,
    rf: &[u8],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    // SAFETY: the kernel contract covers every 4x4 tile in both slices.
    unsafe {
        super::tile_sum::<4>((src, src_stride, rf, ref_stride), (w, h), |s, r| {
            satd_4x4_tile(s, src_stride, r, ref_stride)
        })
    }
}

/// SATD on 8x8 tiles. Blocks at least 16 wide transform two horizontally
/// adjacent tiles at once, one per 128-bit lane of a 256-bit register
/// (`vphaddw` and friends work per lane, so the two tiles never mix).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn satd_8x8_tiles(
    src: &[u8],
    src_stride: usize,
    rf: &[u8],
    ref_stride: usize,
    w: usize,
    h: usize,
) -> u32 {
    if w == 8 && h == 8 {
        // SAFETY: the checked source and reference cover one full tile.
        let sum =
            unsafe { hadamard_8x8_abs_sum(src.as_ptr(), src_stride, rf.as_ptr(), ref_stride) };
        return normalise_satd_8x8(sum);
    }
    let mut total = 0;
    if w == 8 && h >= 16 {
        for ty in (0..h).step_by(16) {
            // SAFETY: both 8x8 tiles lie within the vertically paired rows.
            let [top, bottom] = unsafe {
                hadamard_8x8_pair_abs_sums::<true>(
                    src.as_ptr().add(ty * src_stride),
                    src_stride,
                    rf.as_ptr().add(ty * ref_stride),
                    ref_stride,
                )
            };
            total += normalise_satd_8x8(top) + normalise_satd_8x8(bottom);
        }
        return total;
    }
    for ty in (0..h).step_by(8) {
        for tx in (0..w).step_by(16) {
            // SAFETY: the 16x8 region at (tx, ty) is inside the block
            // (w is a multiple of 16 here).
            let [left, right] = unsafe {
                hadamard_8x8_pair_abs_sums::<false>(
                    src.as_ptr().add(ty * src_stride + tx),
                    src_stride,
                    rf.as_ptr().add(ty * ref_stride + tx),
                    ref_stride,
                )
            };
            total += normalise_satd_8x8(left) + normalise_satd_8x8(right);
        }
    }
    total
}

/// Normalised Hadamard absolute sum of one 4x4 difference tile.
///
/// # Safety
///
/// Four rows of four bytes must be readable at `src` and `rf`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn satd_4x4_tile(
    src: *const u8,
    src_stride: usize,
    rf: *const u8,
    ref_stride: usize,
) -> u32 {
    let packed_rows = |first, second| {
        // SAFETY: each row of the tile has four readable bytes.
        unsafe {
            let a = _mm_unpacklo_epi32(
                _mm_cvtsi32_si128(read_i32(src.add(first * src_stride))),
                _mm_cvtsi32_si128(read_i32(src.add(second * src_stride))),
            );
            let b = _mm_unpacklo_epi32(
                _mm_cvtsi32_si128(read_i32(rf.add(first * ref_stride))),
                _mm_cvtsi32_si128(read_i32(rf.add(second * ref_stride))),
            );
            _mm_sub_epi16(_mm_cvtepu8_epi16(a), _mm_cvtepu8_epi16(b))
        }
    };
    let even = packed_rows(0, 2);
    let odd = packed_rows(1, 3);
    let sum = _mm_add_epi16(even, odd);
    let diff = _mm_sub_epi16(even, odd);
    let lo = _mm_unpacklo_epi16(sum, diff);
    let hi = _mm_unpackhi_epi16(sum, diff);
    let sum = _mm_add_epi16(lo, hi);
    let diff = _mm_sub_epi16(lo, hi);
    let lo = _mm_unpacklo_epi32(sum, diff);
    let hi = _mm_unpackhi_epi32(sum, diff);
    let sum = _mm_add_epi16(lo, hi);
    let diff = _mm_sub_epi16(lo, hi);
    let even = _mm_unpacklo_epi64(sum, diff);
    let odd = _mm_unpackhi_epi64(sum, diff);
    // Each last-stage pair contributes |a+b| + |a-b| = 2*max(|a|, |b|).
    // The 4x4 normalisation divides that even sum by two.
    let half = _mm_max_epi16(_mm_abs_epi16(even), _mm_abs_epi16(odd));
    sum_i32_lanes(_mm_madd_epi16(half, _mm_set1_epi16(1)))
}

/// Unnormalised Hadamard absolute sum of one 8x8 difference tile.
///
/// # Safety
///
/// Eight rows of eight bytes must be readable at `src` and `rf`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hadamard_8x8_abs_sum(
    src: *const u8,
    src_stride: usize,
    rf: *const u8,
    ref_stride: usize,
) -> u32 {
    let mut d = [_mm_setzero_si128(); 8];
    for (y, row) in d.iter_mut().enumerate() {
        // SAFETY: row y of the tile is readable (caller contract).
        let (a, b) = unsafe {
            (
                _mm_loadl_epi64(src.add(y * src_stride).cast()),
                _mm_loadl_epi64(rf.add(y * ref_stride).cast()),
            )
        };
        *row = _mm_maddubs_epi16(_mm_unpacklo_epi8(a, b), _mm_set1_epi16(-255));
    }
    let half = super::satd_x86::satd_half(d.map(I16x8)).0;
    sum_i32_lanes(_mm_madd_epi16(half, _mm_set1_epi16(2)))
}

/// Unnormalised Hadamard absolute sums of two adjacent 8x8 difference tiles: the same algorithm as [`hadamard_8x8_abs_sum`], with
/// the left tile in the low 128-bit lane and the right tile in the high lane.
///
/// # Safety
///
/// Each input must contain both adjacent tiles in the specified direction.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hadamard_8x8_pair_abs_sums<const VERTICAL: bool>(
    src: *const u8,
    src_stride: usize,
    rf: *const u8,
    ref_stride: usize,
) -> [u32; 2] {
    let gather = |source: *const u8, stride| {
        // SAFETY: the caller supplies both complete tiles.
        unsafe {
            if VERTICAL {
                _mm_unpacklo_epi64(
                    _mm_loadl_epi64(source.cast()),
                    _mm_loadl_epi64(source.add(8 * stride).cast()),
                )
            } else {
                _mm_loadu_si128(source.cast())
            }
        }
    };
    let mut d = [_mm256_setzero_si256(); 8];
    for (y, row) in d.iter_mut().enumerate() {
        // SAFETY: both tiles are readable (caller contract).
        let (a, b) = unsafe {
            (
                gather(src.add(y * src_stride), src_stride),
                gather(rf.add(y * ref_stride), ref_stride),
            )
        };
        *row = _mm256_sub_epi16(_mm256_cvtepu8_epi16(a), _mm256_cvtepu8_epi16(b));
    }
    let half = super::satd_x86::satd_half(d.map(I16x16)).0;
    let sum = _mm256_madd_epi16(half, _mm256_set1_epi16(2));
    [
        sum_i32_lanes(_mm256_castsi256_si128(sum)),
        sum_i32_lanes(_mm256_extracti128_si256::<1>(sum)),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
fn sum_i32_lanes(v: __m128i) -> u32 {
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0b10_11_00_01>(v));
    _mm_cvtsi128_si32(v) as u32
}
