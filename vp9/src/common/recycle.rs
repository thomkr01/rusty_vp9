//! Reuse of picture buffers across frames.
//!
//! A decoder allocates a reconstruction and an output picture per frame and
//! drops pictures as references are replaced. [`Picture::new`] zeroes every
//! sample (borders included), which costs as much as a frame copy; keeping
//! released pictures for the next frame of the same geometry avoids both
//! the allocation and the zeroing. A reused picture holds stale samples, so
//! only code that writes every sample it later reads may take one.

use crate::common::error::Result;
use crate::common::picture::{ChromaFormat, Picture, PlaneIndex};
use crate::common::plane::ROW_ALIGNMENT;
use crate::common::sample::Sample;

/// Most pictures kept: up to a full 16-picture DPB/reorder window in flight
/// without re-zeroing frame allocations across GOP boundaries.
const MAX_SPARE_PICTURES: usize = 16;

/// Released pictures kept for reuse by later frames.
#[derive(Debug)]
pub struct PictureRecycler<T: Sample = u8> {
    spare: Vec<Picture<T>>,
}

impl<T: Sample> Default for PictureRecycler<T> {
    fn default() -> Self {
        Self { spare: Vec::new() }
    }
}

impl<T: Sample> PictureRecycler<T> {
    /// [`PictureRecycler::take`] of a picture in chroma `format` (as
    /// [`Picture::with_format`]).
    ///
    /// # Errors
    ///
    /// As [`Picture::with_format`].
    pub fn take_with_format(
        &mut self,
        width: usize,
        height: usize,
        format: ChromaFormat,
        luma_border: usize,
    ) -> Result<Picture<T>> {
        match self.spare.iter().position(|p| {
            p.chroma_format() == format && has_geometry(p, width, height, luma_border)
        }) {
            Some(index) => Ok(self.spare.swap_remove(index)),
            None => Picture::with_format(width, height, format, luma_border),
        }
    }

    /// Keep `picture` for a later [`PictureRecycler::take`] (dropped when
    /// enough are kept already).
    pub fn give(&mut self, picture: Picture<T>) {
        if self.spare.len() < MAX_SPARE_PICTURES {
            self.spare.push(picture);
        }
    }
}

/// Whether `picture` is what `Picture::new(width, height, luma_border)`
/// would allocate (same size and padding, so the same strides).
fn has_geometry<T: Sample>(
    picture: &Picture<T>,
    width: usize,
    height: usize,
    luma_border: usize,
) -> bool {
    let luma = picture.plane(PlaneIndex::Y);
    (picture.width(), picture.height()) == (width, height)
        && luma.border_y() == luma_border
        && luma.border_x() == luma_border.next_multiple_of(ROW_ALIGNMENT / T::BYTES)
}
