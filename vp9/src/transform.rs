//! VP9 transform sizes and types, forward transforms, quantization,
//! dequantization and the normative inverse (VP9 §8.7; libvpx
//! `vp9_idct.c`, `vp9_detokenize.c`; BSD-3-Clause, see `THIRD_PARTY.md`).
//!
//! Coefficients are at VP9's scale: 8x the orthonormal DCT up to 16x16 and
//! 4x for 32x32, whose dequantizer halves (`dq_shift`). Lossless frames use
//! the reversible 4x4 Walsh-Hadamard transform, whose forward output is
//! already in quantized units.

use crate::hybrid;
use crate::tables::{AC_QUANT, AC_QUANT_10, AC_QUANT_12, DC_QUANT, DC_QUANT_10, DC_QUANT_12};

pub(crate) use hybrid::Transform as TxType;

/// Square transform sizes (`TX_SIZE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum TxSize {
    Tx4 = 0,
    Tx8 = 1,
    Tx16 = 2,
    Tx32 = 3,
}

impl TxSize {
    /// log2 of the side in samples.
    pub(crate) const fn log2(self) -> u8 {
        self as u8 + 2
    }

    /// Side in samples.
    pub(crate) const fn side(self) -> usize {
        4 << self as usize
    }

    /// Samples (and coefficients) in one transform block.
    pub(crate) const fn area(self) -> usize {
        self.side() * self.side()
    }

    /// Side in 4x4 units (entropy-context entries it covers).
    pub(crate) const fn units(self) -> usize {
        1 << self as usize
    }

    pub(crate) fn from_log2(log2: u8) -> Self {
        [Self::Tx4, Self::Tx8, Self::Tx16, Self::Tx32][usize::from(log2 - 2)]
    }

    /// The dequantizer's right shift (`dq_shift`): 32x32 halves.
    pub(crate) const fn dequant_shift(self) -> u32 {
        (self as u32 == Self::Tx32 as u32) as u32
    }
}

/// Quantizer steps of one plane type at one qindex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Steps {
    pub dc: i32,
    pub ac: i32,
}

impl Steps {
    /// Steps at `qindex` with the frame's DC/AC deltas (VP9 §8.6.1:
    /// `dc_q(qindex + delta)`, clamped to the table).
    pub(crate) fn new(qindex: u8, dc_delta: i8, ac_delta: i8) -> Self {
        Self::at(qindex, (dc_delta, ac_delta), crate::common::BitDepth::EIGHT)
    }

    /// [`Self::new`] for samples of `depth` (`vp9_dc_quant`, `vp9_ac_quant`:
    /// 10- and 12-bit streams have their own tables).
    pub(crate) fn at(
        qindex: u8,
        (dc_delta, ac_delta): (i8, i8),
        depth: crate::common::BitDepth,
    ) -> Self {
        let at = |delta: i8| (i32::from(qindex) + i32::from(delta)).clamp(0, 255) as usize;
        let (dc, ac) = match depth.bits() {
            10 => (&DC_QUANT_10, &AC_QUANT_10),
            12 => (&DC_QUANT_12, &AC_QUANT_12),
            _ => (&DC_QUANT, &AC_QUANT),
        };
        Self {
            dc: dc[at(dc_delta)],
            ac: ac[at(ac_delta)],
        }
    }

    pub(crate) fn step(self, index: usize) -> i32 {
        if index == 0 { self.dc } else { self.ac }
    }
}

/// The column and row passes of an 8x8 or larger transform (32x32 is DCT
/// only: `get_tx_type` never gives it an ADST).
pub(crate) fn passes(ty: TxType) -> (crate::dsp::Vp9Pass, crate::dsp::Vp9Pass) {
    let pass = |adst: bool| {
        if adst {
            crate::dsp::Vp9Pass::Adst
        } else {
            crate::dsp::Vp9Pass::Dct
        }
    };
    (pass(ty.columns_adst()), pass(ty.rows_adst()))
}

/// Forward transform of a raster residual (`tx.area()` samples) into 16-bit
/// coefficients. The 8..32-point DCT runs on the shared AV1 kernels (SIMD
/// where available): libaom's forward DCT has VP9's coefficient scale at
/// every size (8x the orthonormal transform, 4x at 32x32), only its
/// rounding differs, which any encoder may choose; its raster form stores
/// VP9's layout.
pub(crate) fn forward(
    dsp: &crate::dsp::Dsp,
    tx: TxSize,
    ty: TxType,
    lossless: bool,
    residual: &[i16],
    out: &mut [i16],
) {
    let area = tx.area();
    if lossless || tx == TxSize::Tx4 {
        let input: [i32; 16] = std::array::from_fn(|i| i32::from(residual[i]));
        let coefficients = if lossless {
            crate::dsp::txfm::reversible_wht4::forward(&input)
        } else {
            hybrid::forward(&input, ty)
        };
        // 4x4 coefficients of 8-bit residuals fit 16 bits easily (at most
        // 8x the orthonormal scale, 8 * 255 * 4; the WHT's are smaller), so
        // the narrowing is exact.
        for (o, &c) in out[..16].iter_mut().zip(&coefficients) {
            debug_assert!(i16::try_from(c).is_ok(), "4x4 coefficient {c}");
            *o = c as i16;
        }
        return;
    }
    if ty == TxType::DctDct {
        let side = tx.side();
        let size = [
            crate::dsp::DctSize::N8,
            crate::dsp::DctSize::N16,
            crate::dsp::DctSize::N32,
        ][tx as usize - 1];
        dsp.av1_forward_dct_raster(size, &residual[..area], side, &mut out[..area]);
        return;
    }
    let (columns, rows) = passes(ty);
    crate::dsp::vp9_forward_transform(
        tx.log2(),
        columns,
        rows,
        &residual[..area],
        &mut out[..area],
    );
}

/// Dequantize one coefficient level as the reference decoder does
/// (`(|level| * step) >> dq_shift`, sign applied after).
pub(crate) fn dequantize_level(tx: TxSize, index: usize, level: i32, steps: Steps) -> i32 {
    let magnitude = (level.unsigned_abs() as i32 * steps.step(index)) >> tx.dequant_shift();
    if level < 0 { -magnitude } else { magnitude }
}
