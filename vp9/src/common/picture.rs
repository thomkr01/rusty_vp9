//! A picture: the three planes of one frame (4:2:0, [`Picture::new`]).

use crate::common::error::Result;
use crate::common::plane::Plane;
use crate::common::sample::Sample;

/// Chroma subsampling of a picture's two chroma planes. The encoder codes
/// 4:2:0 only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromaFormat {
    /// Chroma at half resolution horizontally and vertically.
    #[default]
    Yuv420,
    /// Chroma at half resolution horizontally, full vertically.
    Yuv422,
    /// Chroma at full resolution horizontally, half vertically (VP9 only).
    Yuv440,
    /// Chroma at full resolution.
    Yuv444,
}

impl ChromaFormat {
    /// Log2 of the horizontal and vertical chroma subsampling factors
    /// (`subsampling_x`, `subsampling_y`; `SubWidthC = 1 << x`).
    #[inline]
    #[must_use]
    pub const fn subsampling(self) -> (usize, usize) {
        match self {
            Self::Yuv420 => (1, 1),
            Self::Yuv422 => (1, 0),
            Self::Yuv440 => (0, 1),
            Self::Yuv444 => (0, 0),
        }
    }

    /// The format of a subsampling pair (each 0 or 1).
    #[inline]
    #[must_use]
    pub const fn from_subsampling(x: usize, y: usize) -> Option<Self> {
        match (x, y) {
            (1, 1) => Some(Self::Yuv420),
            (1, 0) => Some(Self::Yuv422),
            (0, 1) => Some(Self::Yuv440),
            (0, 0) => Some(Self::Yuv444),
            _ => None,
        }
    }

    /// Width and height of a chroma plane of a picture whose luma is
    /// `width` x `height` (odd luma sizes round chroma up).
    #[inline]
    #[must_use]
    pub const fn chroma_size(self, (width, height): (usize, usize)) -> (usize, usize) {
        let (x, y) = self.subsampling();
        ((width + x) >> x, (height + y) >> y)
    }

    /// Width and height of `plane` of a picture whose luma is `width` x
    /// `height`.
    #[inline]
    #[must_use]
    pub const fn plane_size(self, plane: PlaneIndex, size: (usize, usize)) -> (usize, usize) {
        if plane.is_subsampled() {
            self.chroma_size(size)
        } else {
            size
        }
    }

    /// The subsampling of `plane`: `(0, 0)` for luma.
    #[inline]
    #[must_use]
    pub const fn plane_subsampling(self, plane: PlaneIndex) -> (usize, usize) {
        if plane.is_subsampled() {
            self.subsampling()
        } else {
            (0, 0)
        }
    }
}

/// Which plane of a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneIndex {
    /// Luma.
    Y = 0,
    /// Blue-difference chroma.
    U = 1,
    /// Red-difference chroma.
    V = 2,
}

impl PlaneIndex {
    /// All planes in storage order.
    pub const ALL: [PlaneIndex; 3] = [PlaneIndex::Y, PlaneIndex::U, PlaneIndex::V];

    /// Whether the plane is chroma (subsampled 2:1 both ways in 4:2:0;
    /// `ChromaFormat::subsampling` in general).
    #[must_use]
    pub const fn is_subsampled(self) -> bool {
        !matches!(self, Self::Y)
    }

    /// Width and height of this plane of a 4:2:0 picture whose luma is
    /// `width` x `height` (odd luma sizes round chroma up; other formats:
    /// `ChromaFormat::plane_size`).
    #[must_use]
    pub const fn size_in(self, size: (usize, usize)) -> (usize, usize) {
        ChromaFormat::Yuv420.plane_size(self, size)
    }
}

/// One frame of samples `T` (`u8`, or `u16` for more than 8 bits; the
/// stream's depth travels beside it) in a chroma
/// format, 4:2:0 unless made by [`Picture::with_format`]. 4:2:0 chroma
/// planes get half the luma border, the other formats' the whole border.
#[derive(Debug, Clone)]
pub struct Picture<T: Sample = u8> {
    planes: [Plane<T>; 3],
    format: ChromaFormat,
}

impl<T: Sample> Picture<T> {
    /// A zeroed `width` x `height` I420 picture with at least `luma_border`
    /// samples of luma padding (and half that for chroma).
    ///
    /// # Errors
    ///
    /// `crate::common::Error::InvalidDimensions` if either dimension is zero or too large.
    /// Odd sizes are valid (decoded AV1 and VP9 frames may have any size):
    /// their chroma rounds up.
    pub fn new(width: usize, height: usize, luma_border: usize) -> Result<Self> {
        Self::with_borders(width, height, luma_border, luma_border.div_ceil(2))
    }

    /// [`Picture::new`] with its own chroma border, for pictures whose
    /// chroma is read much closer to the edge than luma (the border is
    /// rewritten every frame, so its size is per-frame work).
    ///
    /// # Errors
    ///
    /// As for [`Picture::new`].
    pub fn with_borders(
        width: usize,
        height: usize,
        luma_border: usize,
        chroma_border: usize,
    ) -> Result<Self> {
        Self::allocate(
            (width, height),
            ChromaFormat::Yuv420,
            luma_border,
            chroma_border,
        )
    }

    /// A zeroed `width` x `height` picture in chroma `format` with at least
    /// `luma_border` samples of luma padding; chroma planes get half of it
    /// in 4:2:0 and all of it otherwise (a full-resolution axis reads as far
    /// beyond the edge as luma does).
    ///
    /// # Errors
    ///
    /// `crate::common::Error::InvalidDimensions` if a dimension is zero or too large; an
    /// odd size along a subsampled axis rounds its chroma up.
    pub fn with_format(
        width: usize,
        height: usize,
        format: ChromaFormat,
        luma_border: usize,
    ) -> Result<Self> {
        let chroma_border = if format == ChromaFormat::Yuv420 {
            luma_border.div_ceil(2)
        } else {
            luma_border
        };
        Self::allocate((width, height), format, luma_border, chroma_border)
    }

    fn allocate(
        (width, height): (usize, usize),
        format: ChromaFormat,
        luma_border: usize,
        chroma_border: usize,
    ) -> Result<Self> {
        let (chroma_w, chroma_h) = format.chroma_size((width, height));
        Ok(Self {
            planes: [
                Plane::new(width, height, luma_border)?,
                Plane::new(chroma_w, chroma_h, chroma_border)?,
                Plane::new(chroma_w, chroma_h, chroma_border)?,
            ],
            format,
        })
    }

    /// Heap bytes this picture holds (`Plane::allocated_bytes` of its
    /// planes).
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.planes.iter().map(Plane::allocated_bytes).sum()
    }

    /// Luma width.
    #[must_use]
    pub fn width(&self) -> usize {
        self.planes[0].width()
    }

    /// Luma height.
    #[must_use]
    pub fn height(&self) -> usize {
        self.planes[0].height()
    }

    /// The chroma format.
    #[must_use]
    pub fn chroma_format(&self) -> ChromaFormat {
        self.format
    }

    /// One plane.
    #[must_use]
    pub fn plane(&self, index: PlaneIndex) -> &Plane<T> {
        &self.planes[index as usize]
    }

    /// One plane, writable.
    pub fn plane_mut(&mut self, index: PlaneIndex) -> &mut Plane<T> {
        &mut self.planes[index as usize]
    }

    /// All three planes in storage order (Y, U, V), writable at once.
    pub fn planes_mut(&mut self) -> &mut [Plane<T>; 3] {
        &mut self.planes
    }

    /// Samples of one tightly packed I420 frame of this size (bytes for
    /// `u8`; twice that in a 16-bit file).
    #[must_use]
    pub fn packed_frame_len(&self) -> usize {
        self.planes.iter().map(|p| p.width() * p.height()).sum()
    }

    /// Replicate edge samples into the border of every plane.
    pub fn extend_borders(&mut self) {
        for plane in &mut self.planes {
            plane.extend_borders();
        }
    }

    /// Replicate edge samples into the border beside the luma `rows` and
    /// the chroma rows they cover (`Plane::extend_border_rows`): a picture
    /// whose rows become final in bands extends each band once. A chroma
    /// row counts as covered only when every luma row it sits beside is in
    /// a band up to now, so consecutive bands extend each chroma row once.
    ///
    /// # Panics
    ///
    /// If `rows` reaches past the luma height.
    pub fn extend_border_rows(&mut self, rows: core::ops::Range<usize>) {
        let height = self.height();
        let (_, shift_y) = self.format.subsampling();
        let [luma, chroma @ ..] = &mut self.planes;
        luma.extend_border_rows(rows.clone());
        for plane in chroma {
            let chroma_height = plane.height();
            let chroma_row = |row: usize| {
                if row == height {
                    chroma_height
                } else {
                    row >> shift_y
                }
            };
            plane.extend_border_rows(chroma_row(rows.start)..chroma_row(rows.end));
        }
    }

    /// Overwrite everything right of and below the top-left `width` x
    /// `height` luma area (4:2:0: half that in chroma) with copies of its
    /// last column and row. Codecs whose motion compensation clamps to the
    /// frame size (AV1 §7.11.3.3) while coding a larger block-aligned area
    /// use this before the picture serves as a reference.
    ///
    /// # Panics
    ///
    /// If the area is empty or larger than the picture.
    pub fn replicate_beyond(&mut self, width: usize, height: usize) {
        let format = self.format;
        for (plane, index) in self.planes.iter_mut().zip(PlaneIndex::ALL) {
            // A subsampled plane of an odd luma size keeps its last,
            // half-covered sample (`(width + 1) >> 1`).
            let (x, y) = format.plane_subsampling(index);
            let (keep_w, keep_h) = ((width + x) >> x, (height + y) >> y);
            let mut view = plane.view_mut();
            assert!(keep_w > 0 && keep_h > 0 && keep_w <= view.width() && keep_h <= view.height());
            for y in 0..keep_h {
                let row = view.row_mut(y);
                let edge = row[keep_w - 1];
                row[keep_w..].fill(edge);
            }
            // Copied within the plane, without a copy of the last row.
            let (stride, row_width, rows) = (view.stride(), view.width(), view.height());
            let last = (keep_h - 1) * stride;
            let data = view.data_mut();
            for y in keep_h..rows {
                data.copy_within(last..last + row_width, y * stride);
            }
        }
    }
}
