//! Bounded header reading and NAL framing shared by the subset decoders.

use std::fmt;

/// A decoder rejects incomplete, invalid or unsupported syntax without panicking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// The packet ended before a required field was available.
    Truncated,
    /// A syntax constraint was violated.
    Malformed(&'static str),
    /// Valid syntax outside the supported subset.
    Unsupported(&'static str),
    /// A detailed allocation or configuration error.
    InvalidData(String),
    /// The picture predicts from a reference picture the decoder does not
    /// hold: an earlier picture was lost. The stream itself may
    /// be intact; the picture is not decoded and the caller keeps showing
    /// the last good one until a picture it can decode arrives.
    MissingReference,
    /// Nothing is decodable yet: the key frame that starts the stream (and
    /// the parameter sets it carries) was lost. Decoding starts at the next
    /// key frame.
    MissingKey,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("truncated bitstream"),
            Self::Malformed(message) => write!(f, "malformed bitstream: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported bitstream: {message}"),
            Self::InvalidData(message) => f.write_str(message),
            Self::MissingReference => {
                f.write_str("reference picture missing (an earlier picture was lost)")
            }
            Self::MissingKey => f.write_str("no key frame yet (the first key frame was lost)"),
        }
    }
}

impl std::error::Error for DecodeError {}

impl From<crate::common::Error> for DecodeError {
    fn from(error: crate::common::Error) -> Self {
        Self::InvalidData(error.to_string())
    }
}

/// Result type for bounded bitstream parsing.
pub type Result<T> = std::result::Result<T, DecodeError>;

/// An MSB-first header reader. Entropy decoders use codec-specific readers.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    /// Read a packet from its first bit.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    /// Current position in bits from the start of the packet.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.bit
    }

    /// Unconsumed bits.
    #[must_use]
    pub fn remaining_bits(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.bit)
    }

    /// Read a single bit.
    /// # Errors
    /// Returns `Truncated` when no bit remains.
    pub fn read_bit(&mut self) -> Result<bool> {
        let byte = self.data.get(self.bit / 8).ok_or(DecodeError::Truncated)?;
        let value = byte & (1 << (7 - self.bit % 8)) != 0;
        self.bit += 1;
        Ok(value)
    }

    /// Read up to 32 bits, most significant first.
    /// # Errors
    /// Rejects oversized fields and truncated input before consuming any bits.
    pub fn read_bits(&mut self, count: u32) -> Result<u32> {
        if count > 32 {
            return Err(DecodeError::Malformed("fixed field exceeds 32 bits"));
        }
        if count as usize > self.remaining_bits() {
            return Err(DecodeError::Truncated);
        }
        let mut value = 0;
        for _ in 0..count {
            value = (value << 1) | u32::from(self.read_bit()?);
        }
        Ok(value)
    }
}
