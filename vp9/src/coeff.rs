//! VP9 coefficient tokens for every transform size: scan orders, band and
//! neighbour contexts, default probability models and the Pareto tail
//! (VP9 §9.3; libvpx `vp9_detokenize.c` / `vp9_tokenize.c`, BSD-3-Clause,
//! see `THIRD_PARTY.md`).
//!
//! Levels are passed in raster order; the caller supplies the entropy
//! context (0..=2 nonzero neighbours). The encoder dequantizes; the
//! decoder's [`read`] dequantizes as it reads, as libvpx does.

use crate::dsp::Av1Coefficient;

use crate::bool_coder::BoolReader;
use crate::probs::{BandCounts, Counts, EOB_MODEL_TOKEN, FrameContext};
use crate::tables::{self, BandProbs};
use crate::transform::{TxSize, TxType};

// Leaves represent 2, 3, 4, and categories 1..6, respectively.
const TAIL_TREE: [[i8; 2]; 8] = [
    [1, 3],
    [-1, 2],
    [-2, -3],
    [4, 5],
    [-4, -5],
    [6, 7],
    [-6, -7],
    [-8, -9],
];
const TAIL_CODES: [(u8, u32); 9] = [
    (0, 2),
    (2, 3),
    (3, 3),
    (4, 3),
    (5, 3),
    (12, 4),
    (13, 4),
    (14, 4),
    (15, 4),
];
const BASE: [i32; 9] = [2, 3, 4, 5, 7, 11, 19, 35, 67];
const EXTRA: [&[u8]; 9] = [
    &[],
    &[],
    &[],
    &[159],
    &[165, 145],
    &[173, 148, 140],
    &[176, 155, 140, 135],
    &[180, 157, 141, 134, 130],
    &tables::CATEGORY6,
];

/// The extra-bit probabilities of each token category at one bit depth.
pub(crate) type Categories = [&'static [u8]; 9];

/// [`EXTRA`] with category 6 as 10-bit streams code it: 16 extra bits.
const EXTRA_10: Categories = {
    let mut extra = EXTRA;
    extra[8] = tables::CATEGORY6_HIGH12.split_at(2).1;
    extra
};

/// [`EXTRA`] with category 6 as 12-bit streams code it: 18 extra bits.
const EXTRA_12: Categories = {
    let mut extra = EXTRA;
    extra[8] = &tables::CATEGORY6_HIGH12;
    extra
};

/// The token categories of `depth` (`cat6_prob` and `cat6_bits` of
/// `decode_coefs`: category 6 carries `14 + BitDepth − 8` extra bits).
pub(crate) fn categories(depth: crate::common::BitDepth) -> &'static Categories {
    match depth.bits() {
        10 => &EXTRA_10,
        12 => &EXTRA_12,
        _ => &EXTRA,
    }
}

/// Plane type of the probability model (`PLANE_TYPES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaneType {
    Y = 0,
    Uv = 1,
}

/// One transform block's scan and neighbour lists, and its end-of-block
/// table ([`crate::dsp::eob_table`]: each raster position's scan index plus one).
pub(crate) struct ScanOrder {
    pub(crate) scan: &'static [u16],
    pub(crate) neighbors: &'static [u16],
    pub(crate) eob: &'static [u16],
}

const DEFAULT_SCAN_4X4_EOB: [u16; 16] = crate::dsp::eob_table(&tables::DEFAULT_SCAN_4X4);
const ROW_SCAN_4X4_EOB: [u16; 16] = crate::dsp::eob_table(&tables::ROW_SCAN_4X4);
const COL_SCAN_4X4_EOB: [u16; 16] = crate::dsp::eob_table(&tables::COL_SCAN_4X4);
const DEFAULT_SCAN_8X8_EOB: [u16; 64] = crate::dsp::eob_table(&tables::DEFAULT_SCAN_8X8);
const ROW_SCAN_8X8_EOB: [u16; 64] = crate::dsp::eob_table(&tables::ROW_SCAN_8X8);
const COL_SCAN_8X8_EOB: [u16; 64] = crate::dsp::eob_table(&tables::COL_SCAN_8X8);
const DEFAULT_SCAN_16X16_EOB: [u16; 256] = crate::dsp::eob_table(&tables::DEFAULT_SCAN_16X16);
const ROW_SCAN_16X16_EOB: [u16; 256] = crate::dsp::eob_table(&tables::ROW_SCAN_16X16);
const COL_SCAN_16X16_EOB: [u16; 256] = crate::dsp::eob_table(&tables::COL_SCAN_16X16);
const DEFAULT_SCAN_32X32_EOB: [u16; 1024] = crate::dsp::eob_table(&tables::DEFAULT_SCAN_32X32);

impl ScanOrder {}

/// `vp9_scan_orders[tx][tx_type]`: row scan for vertical ADST, column scan
/// for horizontal ADST, otherwise (and always at 32x32) the default scan.
pub(crate) fn scan_order(tx: TxSize, ty: TxType) -> ScanOrder {
    use tables::{
        COL_SCAN_4X4, COL_SCAN_4X4_NEIGHBORS, COL_SCAN_8X8, COL_SCAN_8X8_NEIGHBORS, COL_SCAN_16X16,
        COL_SCAN_16X16_NEIGHBORS, DEFAULT_SCAN_4X4, DEFAULT_SCAN_4X4_NEIGHBORS, DEFAULT_SCAN_8X8,
        DEFAULT_SCAN_8X8_NEIGHBORS, DEFAULT_SCAN_16X16, DEFAULT_SCAN_16X16_NEIGHBORS,
        DEFAULT_SCAN_32X32, DEFAULT_SCAN_32X32_NEIGHBORS, ROW_SCAN_4X4, ROW_SCAN_4X4_NEIGHBORS,
        ROW_SCAN_8X8, ROW_SCAN_8X8_NEIGHBORS, ROW_SCAN_16X16, ROW_SCAN_16X16_NEIGHBORS,
    };
    let (scan, neighbors, eob): (&'static [u16], &'static [u16], &'static [u16]) = match (tx, ty) {
        (TxSize::Tx4, TxType::AdstDct) => {
            (&ROW_SCAN_4X4, &ROW_SCAN_4X4_NEIGHBORS, &ROW_SCAN_4X4_EOB)
        }
        (TxSize::Tx4, TxType::DctAdst) => {
            (&COL_SCAN_4X4, &COL_SCAN_4X4_NEIGHBORS, &COL_SCAN_4X4_EOB)
        }
        (TxSize::Tx4, _) => (
            &DEFAULT_SCAN_4X4,
            &DEFAULT_SCAN_4X4_NEIGHBORS,
            &DEFAULT_SCAN_4X4_EOB,
        ),
        (TxSize::Tx8, TxType::AdstDct) => {
            (&ROW_SCAN_8X8, &ROW_SCAN_8X8_NEIGHBORS, &ROW_SCAN_8X8_EOB)
        }
        (TxSize::Tx8, TxType::DctAdst) => {
            (&COL_SCAN_8X8, &COL_SCAN_8X8_NEIGHBORS, &COL_SCAN_8X8_EOB)
        }
        (TxSize::Tx8, _) => (
            &DEFAULT_SCAN_8X8,
            &DEFAULT_SCAN_8X8_NEIGHBORS,
            &DEFAULT_SCAN_8X8_EOB,
        ),
        (TxSize::Tx16, TxType::AdstDct) => (
            &ROW_SCAN_16X16,
            &ROW_SCAN_16X16_NEIGHBORS,
            &ROW_SCAN_16X16_EOB,
        ),
        (TxSize::Tx16, TxType::DctAdst) => (
            &COL_SCAN_16X16,
            &COL_SCAN_16X16_NEIGHBORS,
            &COL_SCAN_16X16_EOB,
        ),
        (TxSize::Tx16, _) => (
            &DEFAULT_SCAN_16X16,
            &DEFAULT_SCAN_16X16_NEIGHBORS,
            &DEFAULT_SCAN_16X16_EOB,
        ),
        (TxSize::Tx32, _) => (
            &DEFAULT_SCAN_32X32,
            &DEFAULT_SCAN_32X32_NEIGHBORS,
            &DEFAULT_SCAN_32X32_EOB,
        ),
    };
    ScanOrder {
        scan,
        neighbors,
        eob,
    }
}

/// `vp9_pt_energy_class` of a token magnitude.
#[inline]
pub(crate) fn energy(magnitude: i32) -> u8 {
    match magnitude {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=10 => 4,
        _ => 5,
    }
}

/// The probability model of one transform block.
#[derive(Clone, Copy)]
pub(crate) struct Model {
    pub tx: TxSize,
    pub ty: TxType,
    pub plane: PlaneType,
    pub inter: bool,
}

impl Model {
    /// The model of a `tx` / `ty` transform block of `plane`.
    pub(crate) fn of(
        plane: crate::common::PlaneIndex,
        tx: TxSize,
        ty: TxType,
        inter: bool,
    ) -> Self {
        let plane = if plane == crate::common::PlaneIndex::Y {
            PlaneType::Y
        } else {
            PlaneType::Uv
        };
        Self {
            tx,
            ty,
            plane,
            inter,
        }
    }
}

/// The frame's band/context probabilities for one model, and its counts.
pub(crate) struct Coder<'a> {
    pub probs: &'a BandProbs,
    pub counts: &'a mut BandCounts,
}

impl<'a> Coder<'a> {
    /// The model's probabilities and counts within the frame's.
    pub(crate) fn new(model: Model, context: &'a FrameContext, counts: &'a mut Counts) -> Self {
        let (t, p, r) = (
            model.tx as usize,
            model.plane as usize,
            usize::from(model.inter),
        );
        Self {
            probs: &context.coef[t][p][r],
            counts: &mut counts.coef[t][p][r],
        }
    }
}

/// Emit a magnitude above one: its Pareto tail bits (each with the tail
/// node it codes, `Some(0..PARETO_NODES)`; their probabilities follow the
/// pivot) and its category's extra bits (`None`: fixed probabilities).
#[inline]
pub(crate) fn write_magnitude(
    emit: &mut impl FnMut(bool, u8, Option<usize>),
    value: i32,
    pivot: u8,
) {
    let token = if value <= 4 {
        (value - 2) as usize
    } else if value < 11 {
        if value < 7 { 3 } else { 4 }
    } else if value < 35 {
        if value < 19 { 5 } else { 6 }
    } else if value < 67 {
        7
    } else {
        8
    };
    let (code, length) = TAIL_CODES[token];
    let probs = &tables::PARETO[usize::from(pivot) - 1];
    let mut node = 0;
    for shift in (0..length).rev() {
        let bit = (code >> shift) & 1 != 0;
        emit(bit, probs[node], Some(node));
        let child = TAIL_TREE[node][usize::from(bit)];
        if child < 0 {
            break;
        }
        node = child as usize;
    }
    let offset = value - BASE[token];
    for (i, &probability) in EXTRA[token].iter().enumerate() {
        emit(
            (offset >> (EXTRA[token].len() - 1 - i)) & 1 != 0,
            probability,
            None,
        );
    }
}

/// Read the Pareto tail and its energy class with libvpx's direct
/// branches. The same branch that picks a magnitude range gives the class
/// for the next coefficients, including for high-depth category 6.
#[inline]
fn read_magnitude(reader: &mut BoolReader<'_>, pivot: u8, categories: &Categories) -> (i32, u8) {
    let probs = &tables::PARETO[usize::from(pivot) - 1];
    if !reader.read(probs[0]) {
        return if reader.read(probs[1]) {
            (3 + i32::from(reader.read(probs[2])), 3)
        } else {
            (2, 2)
        };
    }

    let (category, energy) = if !reader.read(probs[3]) {
        (3 + usize::from(reader.read(probs[4])), 4)
    } else if !reader.read(probs[5]) {
        (5 + usize::from(reader.read(probs[6])), 5)
    } else {
        (7 + usize::from(reader.read(probs[7])), 5)
    };
    let mut offset = 0;
    for &probability in categories[category] {
        offset = (offset << 1) | i32::from(reader.read(probability));
    }
    (BASE[category] + offset, energy)
}

/// Node 2 of a model: "one" or more; it also selects the Pareto tail.
pub(crate) const PIVOT_NODE: usize = 2;

/// Scratch of [`read`]: the energy class of each coded position
/// (`token_cache`). Every position a context reads was coded earlier in
/// the scan, so it is never cleared.
pub(crate) struct TokenCache([u8; 32 * 32]);

impl TokenCache {
    pub(crate) fn new() -> Self {
        Self([0; 32 * 32])
    }
}

/// The decoder's dequantizer of one transform block (`dqv`, `dq_shift`):
/// a coefficient is `(|level| * step) >> shift` with the level's sign;
/// the levels' token categories are those of the stream's depth.
#[derive(Clone, Copy)]
pub(crate) struct Dequantizer {
    pub dc: i32,
    pub ac: i32,
    pub shift: u32,
    pub categories: &'static Categories,
}

/// A dequantized coefficient (`i16` at 8 bits, `i32` deeper): the product
/// is taken in 64 bits (a 12-bit level has 18 extra bits) and stored
/// truncated, as libvpx's `(int)` and `tran_low_t` do; a valid stream's
/// value fits (§8.6.2).
#[inline]
fn dequantize<C: Av1Coefficient>(magnitude: i32, step: i32, shift: u32, negative: bool) -> C {
    let value = ((i64::from(magnitude) * i64::from(step)) >> shift) as i32;
    C::from_i32(if negative {
        value.wrapping_neg()
    } else {
        value
    })
}

/// Where a block's coded coefficients lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Extent {
    /// End of block: scan positions coded.
    pub eob: usize,
    /// Raster rows up to the last one holding a nonzero coefficient.
    pub rows: usize,
    /// Raster columns up to the last one holding a nonzero coefficient.
    pub columns: usize,
}

/// Scan and dequantization invariants shared by an inter block-plane.
/// Intra callers still prepare these per transform because their type can vary.
pub(crate) struct ReadSetup {
    order: ScanOrder,
    bands: &'static [u8],
    row_shift: u8,
    column_mask: usize,
    dequantizer: Dequantizer,
}

impl ReadSetup {
    pub(crate) fn new(model: Model, dequantizer: Dequantizer) -> Self {
        let row_shift = model.tx.log2();
        Self {
            order: scan_order(model.tx, model.ty),
            bands: if model.tx == TxSize::Tx4 {
                &tables::BANDS_4X4
            } else {
                &tables::BANDS_8X8_PLUS
            },
            row_shift,
            column_mask: (1 << row_shift) - 1,
            dequantizer,
        }
    }

    /// Clear only scan positions visited by the preceding transform block.
    pub(crate) fn clear<C: Av1Coefficient>(&self, coefficients: &mut [C], eob: usize) {
        for &position in &self.order.scan[..eob] {
            coefficients[usize::from(position)] = C::default();
        }
    }
}

/// Read a block's levels and store them dequantized, in raster order,
/// into `coefficients`, which must be zero on entry (the caller clears
/// what it read with [`clear`]); returns where they lie.
pub(crate) fn read<C: Av1Coefficient>(
    reader: &mut BoolReader<'_>,
    coefficients: &mut [C],
    cache: &mut TokenCache,
    model: Model,
    coder: &mut Coder<'_>,
    context: (usize, Dequantizer),
) -> Extent {
    let (initial, dequantizer) = context;
    let setup = ReadSetup::new(model, dequantizer);
    read_prepared(reader, coefficients, cache, &setup, coder, initial)
}

/// Read one transform with block-plane invariants already resolved.
/// Reader state is still committed once per transform, exactly as in `read`.
#[allow(
    clippy::inline_always,
    reason = "keep the token loop with its caller so prepared plane invariants can stay in registers"
)]
#[inline(always)]
pub(crate) fn read_prepared<C: Av1Coefficient>(
    reader: &mut BoolReader<'_>,
    coefficients: &mut [C],
    cache: &mut TokenCache,
    setup: &ReadSetup,
    coder: &mut Coder<'_>,
    initial: usize,
) -> Extent {
    // The token loop works on a local copy of the reader, written back once
    // (libvpx `decode_coefs` keeps `value`, `count` and `range` in locals):
    // through the reference, every read reloaded and stored its state.
    let mut local = *reader;
    let extent = read_tokens(&mut local, coefficients, cache, setup, coder, initial);
    *reader = local;
    extent
}

#[allow(
    clippy::inline_always,
    reason = "inlined into `read`, the local reader copy stays in registers"
)]
#[inline(always)]
fn read_tokens<C: Av1Coefficient>(
    reader: &mut BoolReader<'_>,
    coefficients: &mut [C],
    cache: &mut TokenCache,
    setup: &ReadSetup,
    coder: &mut Coder<'_>,
    initial: usize,
) -> Extent {
    // Most non-skip inter transform blocks have eob == 0 (`BANDS_*[0] == 0`):
    // check the DC EOB branch before materialising scan/cache state.
    let first_prob = coder.probs[0][initial][0];
    let first_counts = &mut coder.counts[0][initial];
    first_counts.eob_branch += 1;
    if !reader.read(first_prob) {
        first_counts.tokens[EOB_MODEL_TOKEN] += 1;
        return Extent {
            eob: 0,
            rows: 0,
            columns: 0,
        };
    }
    let ReadSetup {
        order,
        bands,
        row_shift,
        column_mask,
        dequantizer,
    } = setup;
    let (mut rows, mut columns) = (0, 0);
    let cache = &mut cache.0;
    let mut needs_eob = false;
    let mut step = dequantizer.dc;
    let mut ctx = initial;
    let positions = order
        .scan
        .iter()
        .zip(*bands)
        .zip(order.neighbors.as_chunks::<2>().0);
    for (c, ((&position, &band), neighbors)) in positions.enumerate() {
        if c > 0 {
            // `get_coef_context`: the two already-coded neighbours.
            let a = cache[usize::from(neighbors[0])];
            let b = cache[usize::from(neighbors[1])];
            ctx = usize::from((1 + a + b) >> 1);
        }
        let band = usize::from(band);
        let probs = &coder.probs[band][ctx];
        let counts = &mut coder.counts[band][ctx];
        if needs_eob {
            counts.eob_branch += 1;
            if !reader.read(probs[0]) {
                counts.tokens[EOB_MODEL_TOKEN] += 1;
                return Extent {
                    eob: c,
                    rows,
                    columns,
                };
            }
        }
        needs_eob = reader.read(probs[1]);
        let position = usize::from(position);
        if needs_eob {
            let more = reader.read(probs[2]);
            counts.tokens[1 + usize::from(more)] += 1;
            // At most the largest category's 14 (8-bit) to 18 (12-bit)
            // extra bits.
            let (magnitude, energy) = if more {
                read_magnitude(reader, probs[2], dequantizer.categories)
            } else {
                (1, 1)
            };
            // §8.6.2 makes a valid stream's dequantized value fit 8 +
            // `BitDepth` bits (libvpx's 8-bit `dqcoeff` is `int16_t`); a
            // corrupt one wraps, as every inverse treated it.
            let negative = reader.read_bit();
            coefficients[position] = dequantize(magnitude, step, dequantizer.shift, negative);
            cache[position] = energy;
            rows = rows.max((position >> *row_shift) + 1);
            columns = columns.max((position & *column_mask) + 1);
        } else {
            counts.tokens[0] += 1;
            cache[position] = 0;
        }
        step = dequantizer.ac;
    }
    Extent {
        eob: order.scan.len(),
        rows,
        columns,
    }
}

/// Zero the coefficients [`read`] may have set for an end of block `eob`.
pub(crate) fn clear<C: Av1Coefficient>(coefficients: &mut [C], model: Model, eob: usize) {
    for &position in &scan_order(model.tx, model.ty).scan[..eob] {
        coefficients[usize::from(position)] = C::default();
    }
}
