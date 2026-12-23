//! One entry point for the decoder's code that is generic over the sample
//! type, [`Dsp::at`]. Only 8-bit samples have kernels here.

pub(crate) mod av1;
pub(crate) mod vp9;

use crate::common::{BitDepth, Sample};
use crate::dsp::Dsp;

/// A sample type with kernels.
pub trait Pixel: Sample + vp9::Vp9Pixel {}

impl Pixel for u8 {}

/// The kernels of a [`Dsp`] at one bit depth ([`Dsp::at`]).
#[derive(Debug, Clone, Copy)]
pub struct DepthKernels<'a> {
    dsp: &'a Dsp,
    depth: BitDepth,
}

impl Dsp {
    /// This table's kernels at `depth`, which is 8 for `u8` samples.
    #[must_use]
    #[inline]
    pub fn at(&self, depth: BitDepth) -> DepthKernels<'_> {
        DepthKernels { dsp: self, depth }
    }
}

impl DepthKernels<'_> {
    /// The depth these kernels clip to.
    #[must_use]
    pub fn depth(&self) -> BitDepth {
        self.depth
    }
}
