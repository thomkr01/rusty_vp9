//! AV1 edge filters (AV1 §7.14.6) on the packed-byte lanes of
//! [`crate::dsp::deblock::bytes`]: eight lines per vector, byte masks and the narrow
//! filter in bytes (AV1's 4-tap filter is libvpx's), and the 6/8/14-tap
//! smoothing in widened words, computed only when some lane is flat. Same
//! results as [`super::av1::filter_edge`] (the scalar kernel).
//! Four-line memory operations follow dav1d 1.5.4 `loopfilter_avx2.asm`
//! (VideoLAN/dav1d authors and Two Orioles, BSD-2) as a design reference;
//! the shared filter arithmetic is unchanged, with no assembly copied.
//!
//! Every smoothing filter is a clamped box sum plus a short centre box:
//! output `k` of the line `x` is `(Σ_{|j−k|≤R} x[clamp(j)] + Σ_{|j−k|≤c}
//! x[j] + round) >> shift`, with (`R`, `c`, `shift`) = (2, 1, 3) for the
//! 6-tap [1, 2, 2, 2, 1] on p2..q2 (the end sample repeats: 3·p2), (3, 0, 3)
//! for the 8-tap on p3..q3, and (6, 1, 4) for the 14-tap
//! [1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1] on p6..q6. Sums of at most 16
//! samples plus rounding stay below 4096, well inside `i16`.

#![allow(clippy::inline_always)]

use crate::dsp::deblock::bytes::{Bytes, LANES, load, store};

/// Tile memory layout, separate from the shared AV1 filter arithmetic. The
/// ordinary implementation addresses one eight-line tile; wide backends may
/// keep independent tiles together in a wider register.
pub(crate) trait Tile<B: Bytes> {
    /// Caller validates every sample and enables B's ISA.
    unsafe fn load<const LINES: usize>(
        data: *const u8,
        edge: usize,
        across: usize,
        along: usize,
        before: usize,
    ) -> [B; LANES];
    /// Caller validates every sample and enables B's ISA.
    unsafe fn store<const LINES: usize>(
        data: *mut u8,
        edge: usize,
        across: usize,
        along: usize,
        before: usize,
        values: [B; LANES],
        changed: core::ops::Range<usize>,
    );
}

pub(crate) struct BasicTile;
impl<B: Bytes> Tile<B> for BasicTile {
    #[inline(always)]
    unsafe fn load<const LINES: usize>(
        data: *const u8,
        edge: usize,
        across: usize,
        along: usize,
        before: usize,
    ) -> [B; LANES] {
        // SAFETY: forwarded validated tile and ISA contract.
        unsafe { load_lines::<B, LINES>(data, edge, across, along, before) }
    }
    #[inline(always)]
    unsafe fn store<const LINES: usize>(
        data: *mut u8,
        edge: usize,
        across: usize,
        along: usize,
        before: usize,
        values: [B; LANES],
        changed: core::ops::Range<usize>,
    ) {
        // SAFETY: forwarded validated tile and ISA contract.
        unsafe {
            store_lines::<B, LINES>(data, edge, across, along, before, values, changed);
        }
    }
}

/// A four-line tile stays in registers; eight-line groups use the existing
/// shared tile path. In particular, horizontal loads never read line 5.
#[inline(always)]
unsafe fn load_lines<B: Bytes, const LINES: usize>(
    data: *const u8,
    edge: usize,
    across: usize,
    along: usize,
    before: usize,
) -> [B; LANES] {
    if LINES == LANES {
        // SAFETY: caller checked the complete eight-line tile.
        return unsafe { load::<B>(data, edge, across, along, before) };
    }
    // SAFETY: caller checked the four-line tile. Horizontal edges load four
    // samples per position; vertical edges load eight positions in four rows.
    unsafe {
        // A loop, not `array::from_fn`: that stayed out of line on x86,
        // outside the ISA entry's `#[target_feature]` context.
        let mut rows = [B::splat(0); LANES];
        for (i, row) in rows.iter_mut().enumerate() {
            if along == 1 {
                *row = B::load4(data.add(edge - before * across + i * across));
            } else if i < LINES {
                *row = B::load8(data.add(edge - before + i * along));
            }
        }
        if along == 1 { rows } else { B::transpose(rows) }
    }
}

#[inline(always)]
unsafe fn store_lines<B: Bytes, const LINES: usize>(
    data: *mut u8,
    edge: usize,
    across: usize,
    along: usize,
    before: usize,
    values: [B; LANES],
    changed: core::ops::Range<usize>,
) {
    if LINES == LANES {
        // SAFETY: caller checked the complete eight-line tile.
        unsafe {
            store::<B>(data, edge, across, along, before, values, changed);
        }
        return;
    }
    // SAFETY: same checked four-line tile as the loads. Do not store padding lanes.
    unsafe {
        if along == 1 {
            for i in changed {
                values[i].store4(data.add(edge - before * across + i * across));
            }
        } else {
            for (i, value) in B::transpose(values).into_iter().take(LINES).enumerate() {
                value.store8(data.add(edge - before + i * along));
            }
        }
    }
}
