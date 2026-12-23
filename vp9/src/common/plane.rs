//! An owned plane of samples (`u8`, or `u16` for more than 8 bits; see
//! [`crate::common::sample`]) with aligned rows and a padded border.
//!
//! Motion compensation reads blocks that hang off the picture edge, and
//! sub-pixel filters read a few samples beyond every block. Rather than
//! clamping coordinates in inner loops, every plane keeps a border around the
//! visible area. [`Plane::extend_borders`] fills it with the nearest edge
//! sample, which is exactly the edge behaviour all three codecs specify for
//! out-of-picture references.
//!
//! Memory layout (one allocation, `stride` samples per row):
//!
//! ```text
//!   <- pad_x -> <------ width ------> <- pad_x (+ alignment slack) ->
//!   +---------+---------------------+---------------------------------+  ^
//!   |                     border rows (top)                          |  border
//!   +---------+---------------------+---------------------------------+  v
//!   |  left   |   visible samples   |  right                          |
//!   +---------+---------------------+---------------------------------+
//!   |                     border rows (bottom)                       |
//!   +----------------------------------------------------------------+
//! ```
//!
//! `pad_x` is the requested border rounded up to [`ROW_ALIGNMENT`] bytes, so
//! the first visible sample of every row is aligned.

use crate::common::aligned::AlignedBuf;
use crate::common::error::{Error, Result};
use crate::common::sample::Sample;
use crate::common::view::{PlaneView, PlaneViewMut, required_len};

/// Alignment of the first visible sample of every row, in bytes. One cache
/// line, and a multiple of every SIMD register width we use.
pub const ROW_ALIGNMENT: usize = 64;

/// Largest supported plane dimension: the largest VP9 and AV1 frame side.
const MAX_DIMENSION: usize = 1 << 16;
/// Largest plane area in samples, padding included; with
/// [`MAX_DIMENSION`] it keeps all offset arithmetic far from overflow.
const MAX_AREA: usize = 1 << 28;

/// An owned plane of samples. See the module documentation for layout.
#[derive(Debug, Clone)]
pub struct Plane<T: Sample = u8> {
    buf: AlignedBuf<T>,
    width: usize,
    height: usize,
    stride: usize,
    pad_x: usize,
    pad_y: usize,
    rows: usize,
}

impl<T: Sample> Plane<T> {
    /// A zeroed `width` x `height` plane with at least `border` samples of
    /// padding on every side.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidDimensions`] if a dimension is zero, or a dimension or
    /// the border exceeds the supported maximum.
    pub fn new(width: usize, height: usize, border: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "plane dimensions must be non-zero",
            });
        }
        if width > MAX_DIMENSION || height > MAX_DIMENSION || border > MAX_DIMENSION {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "plane dimension or border too large",
            });
        }
        let pad_x = border.next_multiple_of(ROW_ALIGNMENT / T::BYTES);
        let pad_y = border;
        let stride = conflict_free_stride::<T>(width + 2 * pad_x);
        let rows = height + 2 * pad_y;
        if stride.checked_mul(rows).is_none_or(|area| area > MAX_AREA) {
            return Err(Error::InvalidDimensions {
                width,
                height,
                reason: "plane area too large",
            });
        }
        Ok(Self {
            buf: AlignedBuf::zeroed(stride * rows, ROW_ALIGNMENT),
            width,
            height,
            stride,
            pad_x,
            pad_y,
            rows,
        })
    }

    /// Heap bytes this plane holds: its samples, borders and alignment
    /// slack.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.buf.allocated_bytes()
    }

    /// Visible samples per row.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Visible rows.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Samples between the starts of consecutive rows.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Padding available on both sides of each row.
    #[must_use]
    pub fn border_x(&self) -> usize {
        self.pad_x.min(self.stride - self.pad_x - self.width)
    }

    /// Padding rows available both above and below the visible area.
    #[must_use]
    pub fn border_y(&self) -> usize {
        self.pad_y.min(self.rows - self.pad_y - self.height)
    }

    /// The visible area.
    #[must_use]
    #[inline]
    pub fn view(&self) -> PlaneView<'_, T> {
        self.region(0, 0, self.width, self.height)
            .expect("the visible area is always inside the plane")
    }

    /// The visible area, writable.
    #[inline]
    pub fn view_mut(&mut self) -> PlaneViewMut<'_, T> {
        let (width, height) = (self.width, self.height);
        self.region_mut(0, 0, width, height)
            .expect("the visible area is always inside the plane")
    }

    /// The visible area, writable, with its slice running on to the end of
    /// the plane's buffer (through the border below and to the right):
    /// for kernels that read and write back whole groups of lines past the
    /// visible edge, unchanged.
    #[inline]
    pub fn view_mut_to_end(&mut self) -> PlaneViewMut<'_, T> {
        let (width, height, stride) = (self.width, self.height, self.stride);
        let samples = self
            .samples_at_mut(0, 0, width, height)
            .expect("the visible area is always inside the plane");
        PlaneViewMut::new(samples, stride, width, height).expect("the plane holds its visible area")
    }

    /// The whole padded area as one view: `width + 2 * border_x` by
    /// `height + 2 * border_y` samples, with visible sample (0, 0) at
    /// (`border_x`, `border_y`). Motion searches index candidate blocks in
    /// this view directly instead of creating one view per candidate.
    #[must_use]
    pub fn padded_view(&self) -> PlaneView<'_, T> {
        let (pad_x, pad_y) = (self.border_x(), self.border_y());
        let (width, height) = (self.width + 2 * pad_x, self.height + 2 * pad_y);
        self.region(-(pad_x as isize), -(pad_y as isize), width, height)
            .expect("the padded area is the whole plane")
    }

    /// The `width` x `height` window whose top-left sample is at (`x`, `y`)
    /// in visible coordinates. Negative and past-the-edge coordinates reach
    /// into the border. `None` if the window leaves the padded area.
    #[must_use]
    #[allow(clippy::inline_always, reason = "called per kernel invocation")]
    #[inline(always)]
    pub fn region(
        &self,
        x: isize,
        y: isize,
        width: usize,
        height: usize,
    ) -> Option<PlaneView<'_, T>> {
        let start = self.offset_of(x, y, width, height)?;
        let len = required_len(width, height, self.stride);
        // `offset_of` checked the window against the padded area, so
        // `stride >= width` and the slice covers every row.
        let data = self.buf.as_slice().get(start..start + len)?;
        Some(PlaneView::from_validated(data, self.stride, width, height))
    }

    /// Writable version of [`Plane::region`].
    #[allow(clippy::inline_always, reason = "called per kernel invocation")]
    #[inline(always)]
    pub fn region_mut(
        &mut self,
        x: isize,
        y: isize,
        width: usize,
        height: usize,
    ) -> Option<PlaneViewMut<'_, T>> {
        let start = self.offset_of(x, y, width, height)?;
        let len = required_len(width, height, self.stride);
        let stride = self.stride;
        // As in `region`.
        let data = self.buf.as_mut_slice().get_mut(start..start + len)?;
        Some(PlaneViewMut::from_validated(data, stride, width, height))
    }

    /// The samples from the top-left of the `width` x `height` window at
    /// (`x`, `y`) (as [`Plane::region`]) to the end of the plane, rows
    /// [`Plane::stride`] apart: for kernels that check their footprint
    /// themselves, without building a view per call. `None` if the window
    /// leaves the padded area.
    #[must_use]
    #[inline]
    pub fn samples_at(&self, x: isize, y: isize, width: usize, height: usize) -> Option<&[T]> {
        let start = self.offset_of(x, y, width, height)?;
        Some(&self.buf.as_slice()[start..])
    }

    /// Writable version of [`Plane::samples_at`].
    #[inline]
    pub fn samples_at_mut(
        &mut self,
        x: isize,
        y: isize,
        width: usize,
        height: usize,
    ) -> Option<&mut [T]> {
        let start = self.offset_of(x, y, width, height)?;
        Some(&mut self.buf.as_mut_slice()[start..])
    }

    /// Fill the border by replicating the nearest visible sample.
    ///
    /// Call after the visible area changes (e.g. after reconstructing a
    /// reference frame) and before motion compensation reads from it.
    pub fn extend_borders(&mut self) {
        self.extend_border_rows(0..self.height);
    }

    /// Replicate edge samples into the border beside the visible `rows`,
    /// and above or below them when they include the first or last row: a
    /// picture whose rows become final in bands extends each band once
    /// (every row of the picture, in any order, gives
    /// [`Self::extend_borders`]).
    ///
    /// # Panics
    ///
    /// If `rows` reaches past the plane's height.
    pub fn extend_border_rows(&mut self, rows: core::ops::Range<usize>) {
        assert!(rows.end <= self.height, "rows beyond the plane");
        if rows.is_empty() {
            return;
        }
        let (stride, pad_x, pad_y) = (self.stride, self.pad_x, self.pad_y);
        let (width, height) = (self.width, self.height);
        let data = self.buf.as_mut_slice();

        for y in pad_y + rows.start..pad_y + rows.end {
            let row = &mut data[y * stride..(y + 1) * stride];
            let (left_value, right_value) = (row[pad_x], row[pad_x + width - 1]);
            row[..pad_x].fill(left_value);
            row[pad_x + width..].fill(right_value);
        }

        if rows.start == 0 {
            let (above, rest) = data.split_at_mut(pad_y * stride);
            let first_row = &rest[..stride];
            for row in above.chunks_exact_mut(stride) {
                row.copy_from_slice(first_row);
            }
        }

        if rows.end == height {
            let last_visible = (pad_y + height - 1) * stride;
            let (upper, below) = data.split_at_mut(last_visible + stride);
            let last_row = &upper[last_visible..];
            for row in below.chunks_exact_mut(stride) {
                row.copy_from_slice(last_row);
            }
        }
    }

    /// Sample offset of visible coordinate (`x`, `y`), if a `width` x `height`
    /// window there stays inside the padded area.
    #[allow(clippy::inline_always, reason = "called per kernel invocation")]
    #[inline(always)]
    fn offset_of(&self, x: isize, y: isize, width: usize, height: usize) -> Option<usize> {
        let col = usize::try_from(x + self.pad_x as isize).ok()?;
        let row = usize::try_from(y + self.pad_y as isize).ok()?;
        let fits = col + width <= self.stride && row + height <= self.rows;
        fits.then_some(row * self.stride + col)
    }
}

/// The row stride (in samples of `T`) for rows of `row_samples`: a multiple
/// of [`ROW_ALIGNMENT`] bytes that is an odd number of alignment units. A stride that is a multiple of a large
/// power of two (1920 + 2 * 64 = 2048) maps the rows of a block column onto
/// a few L1 sets, so the 16-21 rows a motion-compensation window or a
/// deblocking edge touch evict each other. An odd multiple spreads consecutive rows
/// over every set, for at most one alignment unit more per row.
fn conflict_free_stride<T: Sample>(row_samples: usize) -> usize {
    let unit = ROW_ALIGNMENT / T::BYTES;
    let stride = row_samples.next_multiple_of(unit);
    if (stride / unit).is_multiple_of(2) {
        stride + unit
    } else {
        stride
    }
}
