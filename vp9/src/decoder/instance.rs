//! The public decoder: the decoding process ([`Core`]) of 8-bit streams.

use super::{Core, DecodedFrame};
use crate::common::decode::Result;

/// Stateful decoder of 8-bit VP9 (profiles 0 and 1).
#[derive(Debug, Default)]
pub struct Decoder {
    core: Box<Core<u8>>,
}

impl Decoder {
    /// A decoder awaiting a key frame.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decode one packet and return the picture it shows: the last frame of
    /// the packet when that frame is shown (as libvpx outputs).
    ///
    /// # Errors
    ///
    /// Truncated or malformed data, a deeper stream, or a frame whose
    /// references are missing.
    pub fn decode_packet(&mut self, packet: &[u8]) -> Result<Option<DecodedFrame>> {
        self.core.decode_packet(packet)
    }
}
