//! End of block: one past the scan index of the last nonzero level. The codec
//! supplies its scan as an end-of-block table ([`eob_table`]: for each raster
//! position, its scan index plus one); the kernel is then the maximum of that
//! table over the nonzero levels, with no walk along the scan (libaom's and
//! SVT-AV1's quantisers compute it the same way, from their `iscan` tables).

#[allow(unsafe_code)]
mod avx2;

use crate::dsp::Isa;

/// The end-of-block table of `scan` (raster positions in scan order): entry
/// `scan[i]` is `i + 1`. Scans of up to `u16::MAX` positions.
#[must_use]
pub const fn eob_table<const N: usize>(scan: &[u16; N]) -> [u16; N] {
    assert!(N < u16::MAX as usize);
    let mut table = [0u16; N];
    let mut i = 0;
    while i < N {
        table[scan[i] as usize] = (i + 1) as u16;
        i += 1;
    }
    table
}

/// End of block of 32-bit `levels` and the OR of their magnitudes, or zero
/// in the second element for a scan specialized to just the end position.
pub(crate) type WideEobFn = unsafe fn(levels: &[i32], table: &[u16]) -> (usize, u32);

/// The scalar reference of [`WideEobFn`].
pub(crate) fn scalar_wide<const MAGNITUDES: bool>(levels: &[i32], table: &[u16]) -> (usize, u32) {
    levels
        .iter()
        .zip(table)
        .fold((0, 0), |(end, bits), (&level, &position)| {
            let coded = if level == 0 { 0 } else { usize::from(position) };
            let bits = if MAGNITUDES {
                bits | level.unsigned_abs()
            } else {
                0
            };
            (end.max(coded), bits)
        })
}

/// The 32-bit-level kernel of `isa`.
pub(crate) fn wide_kernel<const MAGNITUDES: bool>(isa: Isa) -> WideEobFn {
    match isa {
        Isa::Avx2 => avx2::end_of_block_wide::<MAGNITUDES>,
        _ => scalar_wide::<MAGNITUDES>,
    }
}
