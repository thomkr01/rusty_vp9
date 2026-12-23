//! VP9 block geometry, prediction modes, motion vectors and the per-8x8
//! mode-info grid shared by the encoder backend, the decoder and the loop
//! filter (VP9 §6.4 mode info, libvpx `vp9_blockd.h` / `vp9_enums.h`).
//!
//! Only square blocks of 8x8..64x64 are coded (no sub-8x8 or rectangular
//! partitions), so a block size is its log2 side in luma samples.

/// Luma samples per mode-info unit (VP9 `MI_SIZE`).
pub(crate) const MI_SIZE: usize = 8;

/// Intra prediction modes in VP9 order (`PREDICTION_MODE` 0..9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum IntraMode {
    #[default]
    Dc = 0,
    V = 1,
    H = 2,
    D45 = 3,
    D135 = 4,
    D117 = 5,
    D153 = 6,
    D207 = 7,
    D63 = 8,
    Tm = 9,
}

impl IntraMode {
    /// All modes by index.
    pub(crate) const ALL: [IntraMode; 10] = [
        Self::Dc,
        Self::V,
        Self::H,
        Self::D45,
        Self::D135,
        Self::D117,
        Self::D153,
        Self::D207,
        Self::D63,
        Self::Tm,
    ];

    pub(crate) fn from_index(index: usize) -> Self {
        Self::ALL[index]
    }
}

/// A VP9 motion vector in 1/8 luma samples (`MV`: row first).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Mv {
    pub row: i32,
    pub col: i32,
}

impl Mv {
    pub(crate) const ZERO: Mv = Mv { row: 0, col: 0 };
}
