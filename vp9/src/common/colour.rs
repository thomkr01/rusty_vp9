//! Colour signalling: what the samples mean, for displays and players.
//!
//! The code points are ISO/IEC 23091-2 (CICP). Signalling never changes how a
//! stream decodes; it only tells the receiver how to convert YUV to RGB.
//! [`ColourInfo::default`] signals nothing.

/// Colour primaries code points (CICP §8.1) used by the presets.
pub mod primaries {
    /// ITU-R BT.709 (also sRGB).
    pub const BT709: u8 = 1;
    /// ITU-R BT.601 625-line (PAL, BT.470 B/G).
    pub const BT601_625: u8 = 5;
    /// ITU-R BT.601 525-line (NTSC, SMPTE 170M).
    pub const BT601_525: u8 = 6;
}

/// Transfer characteristics code points (CICP §8.2) used by the presets
/// and the decoders.
pub mod transfer {
    /// ITU-R BT.709.
    pub const BT709: u8 = 1;
    /// ITU-R BT.601 (SMPTE 170M; the same curve as BT.709).
    pub const BT601: u8 = 6;
}

/// Matrix coefficients code points (CICP §8.3) used by the presets.
pub mod matrix {
    /// Identity (GBR): only valid for 4:4:4, so never for our 4:2:0 output.
    pub const IDENTITY: u8 = 0;
    /// ITU-R BT.709.
    pub const BT709: u8 = 1;
    /// ITU-R BT.601 (BT.470 B/G; identical to SMPTE 170M, code point 6).
    pub const BT601: u8 = 5;
    /// ITU-R BT.601 525-line (SMPTE 170M).
    pub const BT601_525: u8 = 6;
}

/// The three colour description code points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColourDescription {
    /// `colour_primaries`.
    pub primaries: u8,
    /// `transfer_characteristics`.
    pub transfer: u8,
    /// `matrix_coefficients`.
    pub matrix: u8,
}

impl ColourDescription {
    /// HD video: BT.709 primaries, transfer and matrix.
    pub const BT709: Self = Self {
        primaries: primaries::BT709,
        transfer: transfer::BT709,
        matrix: matrix::BT709,
    };
    /// SD video, 525-line (NTSC) primaries, BT.601 matrix.
    pub const BT601_525: Self = Self {
        primaries: primaries::BT601_525,
        transfer: transfer::BT601,
        matrix: matrix::BT601_525,
    };
    /// SD video, 625-line (PAL) primaries, BT.601 matrix.
    pub const BT601_625: Self = Self {
        primaries: primaries::BT601_625,
        transfer: transfer::BT601,
        matrix: matrix::BT601,
    };
}

/// Colour signalling of a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColourInfo {
    /// Primaries, transfer and matrix; `None` leaves them unsignalled
    /// (players then usually assume BT.601 for SD and BT.709 for HD).
    pub description: Option<ColourDescription>,
    /// Full-range samples (0–255, as JPEG and most webcams in MJPEG/NV12
    /// "full" mode), instead of limited (16–235 luma, 16–240 chroma).
    pub full_range: bool,
}

impl ColourInfo {
    /// Whether anything differs from "unsignalled, limited range", i.e.
    /// whether headers carry a colour description at all.
    #[must_use]
    pub fn is_signalled(&self) -> bool {
        self.description.is_some() || self.full_range
    }

    /// Whether 4:2:0 output can carry this description (the identity
    /// matrix needs 4:4:4).
    #[must_use]
    pub fn is_valid_for_420(&self) -> bool {
        self.description
            .is_none_or(|d| d.matrix != matrix::IDENTITY)
    }
}
