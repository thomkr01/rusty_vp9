//! Sample types: buffers and kernels are generic over [`Sample`]; this crate
//! codes 8-bit samples in `u8`. The depth that clips and shifts depend on is a
//! [`BitDepth`].

use std::fmt::Debug;

/// A stored sample: `u8` (8-bit) or `u16` (up to 16 bits). Sealed: kernels
/// rely on there being exactly these two instances.
pub trait Sample:
    Copy + Default + Debug + Eq + Ord + Send + Sync + Into<i32> + Into<u32> + sealed::Sealed + 'static
{
    /// The deepest samples the type stores.
    const MAX_BIT_DEPTH: u32;
    /// Bytes per sample, in memory and in raw (little-endian) YUV files.
    const BYTES: usize;

    /// `value` stored as a sample. The caller guarantees `0 <= value <=
    /// (1 << MAX_BIT_DEPTH) - 1` (a clipped value); the conversion
    /// truncates otherwise.
    fn from_i32(value: i32) -> Self;

    /// The sample as `i32`.
    #[inline]
    fn to_i32(self) -> i32 {
        self.into()
    }

    /// `samples` as raw little-endian bytes (`yuv420p` for `u8`,
    /// `yuv420p10le` and friends for `u16`): the samples themselves for
    /// `u8` (no copy), else converted into `scratch`.
    fn le_bytes<'a>(samples: &'a [Self], scratch: &'a mut Vec<u8>) -> &'a [u8];

    /// Borrow little-endian bytes when the sample representation needs no
    /// conversion. Wider samples use [`Self::le_bytes`] instead.
    fn borrowed_le_bytes(_samples: &[Self]) -> Option<&[u8]> {
        None
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
}

impl Sample for u8 {
    const MAX_BIT_DEPTH: u32 = 8;
    const BYTES: usize = 1;

    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "per-sample conversion inside kernels; must fold into the caller"
    )]
    fn from_i32(value: i32) -> Self {
        value as u8
    }

    fn le_bytes<'a>(samples: &'a [Self], _scratch: &'a mut Vec<u8>) -> &'a [u8] {
        samples
    }

    fn borrowed_le_bytes(samples: &[Self]) -> Option<&[u8]> {
        Some(samples)
    }
}

impl Sample for u16 {
    const MAX_BIT_DEPTH: u32 = 16;
    const BYTES: usize = 2;

    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "per-sample conversion inside kernels; must fold into the caller"
    )]
    fn from_i32(value: i32) -> Self {
        value as u16
    }

    fn le_bytes<'a>(samples: &'a [Self], scratch: &'a mut Vec<u8>) -> &'a [u8] {
        scratch.clear();
        scratch.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
        scratch
    }
}

/// The bit depth of one colour component of a stream: 8 to 16.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BitDepth(u8);

/// Shallowest supported depth.
const MIN_BITS: u32 = 8;
/// Deepest supported depth (the widest `u16` sample).
const MAX_BITS: u32 = 16;

impl BitDepth {
    /// This depth as code instantiated for samples `T` sees it: the
    /// constant [`Self::EIGHT`] for `u8` (so that depth arithmetic folds
    /// away in the 8-bit instance), `self` for `u16`.
    #[must_use]
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "must fold to a constant in the 8-bit instance"
    )]
    pub fn of<T: Sample>(self) -> Self {
        if T::MAX_BIT_DEPTH == u8::MAX_BIT_DEPTH {
            Self::EIGHT
        } else {
            self
        }
    }

    /// 8 bits: the only depth of the `u8` instance.
    pub const EIGHT: Self = Self(8);

    /// `bits` as a depth, or `None` outside 8..=16.
    #[must_use]
    pub const fn new(bits: u32) -> Option<Self> {
        if bits >= MIN_BITS && bits <= MAX_BITS {
            Some(Self(bits as u8))
        } else {
            None
        }
    }

    /// Bits per sample.
    #[must_use]
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0 as u32
    }

    /// The largest sample value, `(1 << bits) - 1`.
    #[must_use]
    #[inline]
    pub const fn max(self) -> i32 {
        (1 << self.0) - 1
    }

    /// Bits above 8: the shift that scales 8-bit thresholds and offsets to
    /// this depth.
    #[must_use]
    #[inline]
    pub const fn above_eight(self) -> u32 {
        self.0 as u32 - MIN_BITS
    }

    /// The mid-grey value `1 << (bits − 1)` (the intra reference when no
    /// neighbour is available).
    #[must_use]
    #[inline]
    pub const fn mid(self) -> i32 {
        1 << (self.0 - 1)
    }

    /// `Clip1`: `value` clamped to `0..=max`.
    #[must_use]
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "per-sample clip inside kernels; must fold into the caller"
    )]
    pub fn clip(self, value: i32) -> i32 {
        // `max(0)` then `min(max)`, not `clamp`: the same value (`max` is
        // positive), but vectorised loops compile it to saturating packs at
        // 8 bits (two instructions for eight samples on x86), while `clamp`
        // stays a compare-and-select sequence even at a constant depth.
        value.max(0).min(self.max())
    }

    /// `Clip1(value)` stored as a sample of type `T`.
    ///
    /// # Panics
    /// In debug builds, if this depth is deeper than `T` stores.
    #[must_use]
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "per-sample clip inside kernels; must fold into the caller"
    )]
    pub fn clip_to<T: Sample>(self, value: i32) -> T {
        debug_assert!(
            self.bits() <= T::MAX_BIT_DEPTH,
            "{self:?} in {}-bit samples",
            T::MAX_BIT_DEPTH
        );
        T::from_i32(self.clip(value))
    }
}
