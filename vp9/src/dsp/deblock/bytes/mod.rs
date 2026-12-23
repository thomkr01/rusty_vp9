//! Packed-byte lanes for loop filters (VP9 `vp9_loop_filter`, AV1
//! `deblock::av1_packed`): one byte vector per edge position holds eight
//! independent lines, with libvpx/libaom's byte masks and narrow filter
//! (BSD-3-Clause / BSD-2-Clause; attribution in `THIRD_PARTY.md`) and a
//! widening to 16-bit words for the smoothing filters. Vertical edges
//! transpose 8x8 byte tiles in registers. The lanes are the shared
//! [`U8Lanes`] register types; [`Bytes`] adds the operations that depend on
//! how a register's bytes are grouped into edge lines.
#![allow(clippy::inline_always)]
use crate::dsp::simd::U8Lanes;
pub(crate) mod avx2;
pub(crate) mod avx2_wide;

/// Lines per basic group; paired adapters contain two independent groups.
pub(crate) const LANES: usize = 8;
/// Taps per side of the 4/8-tap filters (p3..q3).
pub(crate) const INNER: usize = 4;
/// Offset between unsigned samples and the narrow filter's signed bytes.
const SIGN: u8 = 128;

/// Widened byte lanes, with one or two independent eight-line groups.
pub(crate) trait Words: Copy {
    fn splat(v: i16) -> Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn shr<const N: i32>(self) -> Self;
}

/// Byte lanes, one per edge line, over the shared [`U8Lanes`]: the
/// layout-dependent operations of the packed loop filters. Ordinary
/// adapters hold eight lines; paired and grouped adapters hold two or four
/// independent groups. These memory methods access one eight-byte group;
/// [`PairedBytes`] and [`GroupedBytes`] provide the group accesses.
pub(crate) trait Bytes: U8Lanes {
    type W: Words;
    /// Eight readable bytes, in every group. ISA must be enabled.
    unsafe fn load8(p: *const u8) -> Self;
    /// Store the first group's eight bytes to writable memory. ISA must be
    /// enabled.
    unsafe fn store8(self, p: *mut u8);
    /// Four readable bytes, with unused lanes zeroed. ISA must be enabled.
    unsafe fn load4(p: *const u8) -> Self;
    /// Store only the low four bytes to writable memory. ISA must be enabled.
    unsafe fn store4(self, p: *mut u8);
    /// All-one lanes where the unsigned sample does not exceed `limit`.
    #[inline(always)]
    fn within(self, limit: u8) -> Self {
        self.sub_sat(Self::splat(limit)).eq(Self::splat(0))
    }
    /// Arithmetic (`i8`) right shift of every line.
    fn signed_shr<const N: i32>(self) -> Self;
    fn zip_lo(self, b: Self) -> Self;
    fn zip_hi(self, b: Self) -> Self;
    /// Whether any line is nonzero.
    fn any(self) -> bool;
    fn widen(self) -> Self::W;
    fn narrow(v: Self::W) -> Self;
    /// The 8x8 byte transpose of each independent group in `rows` (vector
    /// `i`'s byte `j` becomes vector `j`'s byte `i` within each group).
    /// The default interleaves with [`Bytes::zip_lo`]/[`Bytes::zip_hi`];
    /// an ISA overrides it where wider interleaves are cheaper.
    #[inline(always)]
    fn transpose(rows: [Self; LANES]) -> [Self; LANES] {
        let mut rows = rows;
        for _ in 0..3 {
            let mut next = rows;
            for i in 0..LANES / 2 {
                next[2 * i] = rows[i].zip_lo(rows[i + LANES / 2]);
                next[2 * i + 1] = rows[i].zip_hi(rows[i + LANES / 2]);
            }
            rows = next;
        }
        rows
    }
}

/// Two independent eight-byte groups sharing SIMD arithmetic. Ordinary
/// narrow memory methods retain their eight-byte contract; wide tile IO uses
/// these explicit paired loads/stores instead.
pub(crate) trait PairedBytes: Bytes {
    /// Caller supplies two readable eight-byte spans and enables the ISA.
    unsafe fn load_pair(first: *const u8, second: *const u8) -> Self;
    /// Caller supplies two writable eight-byte spans and enables the ISA.
    unsafe fn store_pair(self, first: *mut u8, second: *mut u8);
}

/// Independent eight-byte groups, each in the low half of a 128-bit lane.
/// This keeps the same transpose and widening for paired and four-group ISAs.
pub(crate) trait GroupedBytes: Bytes {
    const GROUPS: usize;
    /// Each group starts `distance` bytes after the preceding one; all spans
    /// contain eight readable/writable bytes and the ISA must be enabled.
    unsafe fn load_groups(first: *const u8, distance: usize) -> Self;
    unsafe fn store_groups(self, first: *mut u8, distance: usize);
}
impl<B: PairedBytes> GroupedBytes for B {
    const GROUPS: usize = 2;
    #[inline(always)]
    unsafe fn load_groups(first: *const u8, distance: usize) -> Self {
        // SAFETY: caller validates both eight-byte groups and the ISA.
        unsafe { Self::load_pair(first, first.add(distance)) }
    }
    #[inline(always)]
    unsafe fn store_groups(self, first: *mut u8, distance: usize) {
        // SAFETY: caller validates both eight-byte groups and the ISA.
        unsafe {
            self.store_pair(first, first.add(distance));
        }
    }
}

#[inline(always)]
pub(crate) fn difference<B: Bytes>(a: B, b: B) -> B {
    a.abs_diff(b)
}
#[inline(always)]
pub(crate) fn select<B: Bytes>(old: B, new: B, mask: B) -> B {
    old.xor(old.xor(new).and(mask))
}
#[inline(always)]
pub(crate) fn within<B: Bytes>(v: B, limit: u8) -> B {
    v.within(limit)
}

#[inline(always)]
pub(crate) fn transpose<B: Bytes>(rows: [B; LANES]) -> [B; LANES] {
    B::transpose(rows)
}

/// Load a tile as positions (each vector holds the independent edge lines).
#[inline(always)]
pub(crate) unsafe fn load<B: Bytes>(
    data: *const u8,
    edge: usize,
    step: usize,
    along: usize,
    before: usize,
) -> [B; LANES] {
    // SAFETY: dispatch validated the complete edge footprint and eight lines.
    unsafe {
        let values = core::array::from_fn(|i| {
            if along == 1 {
                B::load8(data.add(edge - before * step + i * step))
            } else {
                B::load8(data.add(edge - before + i * along))
            }
        });
        if along == 1 {
            values
        } else {
            transpose(values)
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn store<B: Bytes>(
    data: *mut u8,
    edge: usize,
    step: usize,
    along: usize,
    before: usize,
    values: [B; LANES],
    changed: core::ops::Range<usize>,
) {
    let rows = if along == 1 {
        values
    } else {
        transpose(values)
    };
    // SAFETY: dispatch validated every byte in this eight-line tile.
    unsafe {
        for (i, value) in rows.into_iter().enumerate() {
            if along == 1 && !changed.contains(&i) {
                continue;
            }
            let at = if along == 1 {
                edge - before * step + i * step
            } else {
                edge - before + i * along
            };
            value.store8(data.add(at));
        }
    }
}

#[inline(always)]
pub(crate) fn narrow<B: Bytes>(p: &mut [B; LANES], q: &mut [B; LANES], mask: B, hev: B) {
    let sign = B::splat(SIGN);
    let (p1, p0, q0, q1) = (
        p[1].xor(sign),
        p[0].xor(sign),
        q[0].xor(sign),
        q[1].xor(sign),
    );
    let delta = q0.signed_sub(p0);
    // Three equal-sign saturated additions equal one clamp after 3*delta.
    let f = p1
        .signed_sub(q1)
        .and(hev)
        .signed_add(delta)
        .signed_add(delta)
        .signed_add(delta)
        .and(mask);
    let f1 = f.signed_add(B::splat(4)).signed_shr::<3>();
    let f2 = f.signed_add(B::splat(3)).signed_shr::<3>();
    q[0] = q0.signed_sub(f1).xor(sign);
    p[0] = p0.signed_add(f2).xor(sign);
    let outer = f1
        .signed_add(B::splat(1))
        .signed_shr::<1>()
        .and(hev.xor(B::splat(255)));
    q[1] = q1.signed_sub(outer).xor(sign);
    p[1] = p1.signed_add(outer).xor(sign);
}
