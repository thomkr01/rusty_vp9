//! What the encoder and the decoder share of a transform block.

use crate::common::PlaneIndex;
use crate::transform::{TxSize, TxType};
use crate::types::IntraMode;

/// One transform block of a plane.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TxBlock {
    pub plane: PlaneIndex,
    /// Top-left in plane samples.
    pub x: usize,
    pub y: usize,
    pub tx: TxSize,
}

/// `get_tx_type` / `intra_mode_to_tx_type_lookup`: luma of intra blocks
/// follows the mode (32x32 has only the DCT);
/// chroma, inter blocks, 32x32 and lossless use the DCT (WHT).
pub(crate) fn tx_type(
    plane: PlaneIndex,
    intra_mode: Option<IntraMode>,
    tx: TxSize,
    lossless: bool,
) -> TxType {
    match intra_mode {
        Some(mode) if plane == PlaneIndex::Y && tx != TxSize::Tx32 && !lossless => match mode {
            IntraMode::V | IntraMode::D117 | IntraMode::D63 => TxType::AdstDct,
            IntraMode::H | IntraMode::D153 | IntraMode::D207 => TxType::DctAdst,
            IntraMode::Tm | IntraMode::D135 => TxType::AdstAdst,
            IntraMode::Dc | IntraMode::D45 => TxType::DctDct,
        },
        _ => TxType::DctDct,
    }
}
