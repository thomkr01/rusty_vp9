//! MSB-first bit writer for the uncompressed frame header.

/// Accumulates bits MSB-first into a byte vector.
#[derive(Debug, Default, Clone)]
pub struct BitWriter {
    bytes: Vec<u8>,
    /// Bits of the partially filled final byte, left-aligned in `cur`.
    cur: u8,
    /// Number of valid bits in `cur` (0..8).
    used: u32,
}

impl BitWriter {
    /// An empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// True if the next bit starts a new byte.
    #[must_use]
    pub fn is_byte_aligned(&self) -> bool {
        self.used == 0
    }

    /// Write one bit.
    pub fn put_bit(&mut self, bit: bool) {
        self.cur |= u8::from(bit) << (7 - self.used);
        self.used += 1;
        if self.used == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.used = 0;
        }
    }

    /// Write the low `n` bits of `value`, most significant first (`n` ≤ 32).
    pub fn put_bits(&mut self, value: u32, n: u32) {
        debug_assert!(n <= 32);
        debug_assert!(
            n == 32 || value < (1u32 << n),
            "value {value} does not fit {n} bits"
        );
        let mut remaining = n;
        while remaining > 0 {
            let free = 8 - self.used;
            let take = free.min(remaining);
            remaining -= take;
            let chunk = (u64::from(value) >> remaining) & ((1u64 << take) - 1);
            self.cur |= (chunk as u8) << (free - take);
            self.used += take;
            if self.used == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.used = 0;
            }
        }
    }

    /// Pad with zero bits to the next byte boundary (AV1 `byte_alignment()`).
    pub fn byte_align_zero(&mut self) {
        while !self.is_byte_aligned() {
            self.put_bit(false);
        }
    }

    /// The written bytes. The writer must be byte aligned, so no bits are
    /// silently dropped.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        assert!(self.is_byte_aligned(), "into_bytes requires byte alignment");
        self.bytes
    }
}
