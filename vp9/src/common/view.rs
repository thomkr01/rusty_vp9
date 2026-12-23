//! Borrowed rectangular windows into sample data.
//!
//! A view is `height` rows of `width` samples, `stride` samples apart, starting
//! at `data[0]`. The constructor checks once that the slice covers every row,
//! so code taking a view (including SIMD kernels) can rely on
//! `data.len() >= (height - 1) * stride + width` without re-checking.

use crate::common::sample::Sample;

/// Copy one block row: `dst.copy_from_slice(src)`, with the block widths
/// (4 to 64 samples) as fixed-size copies.
///
/// A slice copy of unknown length is a `memcpy` call, and block rows are a
/// few bytes, so the call costs more than the copy. A match on the length lets the
/// compiler inline each width as a few vector loads and stores.
///
/// # Panics
/// If the lengths differ, like `copy_from_slice`.
#[allow(
    clippy::inline_always,
    reason = "called per block row; the call would cost more than the copy"
)]
#[inline(always)]
pub fn copy_row<T: Copy>(dst: &mut [T], src: &[T]) {
    fn fixed<T: Copy, const N: usize>(dst: &mut [T], src: &[T]) {
        let src: &[T; N] = src.try_into().expect("copy_row: source length");
        let dst: &mut [T; N] = dst.try_into().expect("copy_row: lengths differ");
        *dst = *src;
    }
    match src.len() {
        2 => fixed::<T, 2>(dst, src),
        4 => fixed::<T, 4>(dst, src),
        8 => fixed::<T, 8>(dst, src),
        11 => fixed::<T, 11>(dst, src),
        12 => fixed::<T, 12>(dst, src),
        16 => fixed::<T, 16>(dst, src),
        20 => fixed::<T, 20>(dst, src),
        23 => fixed::<T, 23>(dst, src),
        24 => fixed::<T, 24>(dst, src),
        32 => fixed::<T, 32>(dst, src),
        48 => fixed::<T, 48>(dst, src),
        64 => fixed::<T, 64>(dst, src),
        _ => dst.copy_from_slice(src),
    }
}

/// Samples a `width` x `height` window with the given stride occupies.
#[allow(clippy::inline_always, reason = "called per kernel invocation")]
#[inline(always)]
pub(crate) const fn required_len(width: usize, height: usize, stride: usize) -> usize {
    if width == 0 || height == 0 {
        0
    } else {
        (height - 1) * stride + width
    }
}

/// Validate untrusted geometry before views expose it to DSP kernels.
/// Trusted, allocated planes retain the existing `required_len` fast path.
#[inline]
fn checked_required_len(width: usize, height: usize, stride: usize) -> Option<usize> {
    if width == 0 || height == 0 {
        Some(0)
    } else {
        (height - 1).checked_mul(stride)?.checked_add(width)
    }
}

/// An immutable window into sample data.
#[derive(Debug, Clone, Copy)]
pub struct PlaneView<'a, T: Sample = u8> {
    data: &'a [T],
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a, T: Sample> PlaneView<'a, T> {
    /// A view over `data`, or `None` if the geometry overflows, `data` is too
    /// short, or `stride < width`.
    #[must_use]
    #[allow(clippy::inline_always, reason = "called per kernel invocation")]
    #[inline(always)]
    pub fn new(data: &'a [T], stride: usize, width: usize, height: usize) -> Option<Self> {
        let valid = stride >= width && data.len() >= checked_required_len(width, height, stride)?;
        valid.then_some(Self {
            data,
            stride,
            width,
            height,
        })
    }

    /// A view over `data` whose geometry the caller has validated (a
    /// plane's window: `stride >= width` and `data` covers every row), so
    /// that a window costs no second check of what [`Self::new`] tests.
    #[inline]
    pub(crate) fn from_validated(
        data: &'a [T],
        stride: usize,
        width: usize,
        height: usize,
    ) -> Self {
        debug_assert!(Self::new(data, stride, width, height).is_some());
        Self {
            data,
            stride,
            width,
            height,
        }
    }

    /// Samples per row.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of rows.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Distance between the starts of consecutive rows, in samples.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The underlying data, starting at the view's top-left sample. It covers
    /// at least `(height - 1) * stride + width` samples.
    #[must_use]
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    /// Row `y` (exactly `width` samples).
    // Inlining lets the bounds check fold.
    #[must_use]
    #[inline]
    pub fn row(&self, y: usize) -> &'a [T] {
        assert!(
            y < self.height,
            "row {y} outside view of height {}",
            self.height
        );
        let start = y * self.stride;
        &self.data[start..start + self.width]
    }

    /// All rows, top to bottom.
    pub fn rows(&self) -> impl Iterator<Item = &'a [T]> + '_ {
        (0..self.height).map(|y| self.row(y))
    }

    /// The `width` x `height` window at (`x`, `y`) inside this view, or `None`
    /// if it does not fit.
    #[must_use]
    #[inline]
    pub fn sub_view(&self, x: usize, y: usize, width: usize, height: usize) -> Option<Self> {
        if x + width > self.width || y + height > self.height {
            return None;
        }
        let start = y * self.stride + x;
        // A window inside this view: its last row ends at or before this view's
        // (`(y + height - 1) * stride + x + width <= (self.height - 1) * stride +
        // self.width`), so `data` covers it and `stride >= width` still holds.
        Some(Self::from_validated(
            self.data.get(start..)?,
            self.stride,
            width,
            height,
        ))
    }

    /// Rows `first`, `first + 2`, `first + 4`, ... of this view as a view
    /// of their own (one field of an interlaced frame: `first` 0 the top
    /// field, 1 the bottom one).
    ///
    /// # Panics
    ///
    /// If `first` is not 0 or 1.
    #[must_use]
    pub fn every_other_row(self, first: usize) -> Self {
        assert!(first < 2, "a field starts at row 0 or 1");
        let height = (self.height + 1 - first.min(self.height)) / 2;
        let data = if height == 0 {
            &self.data[..0]
        } else {
            &self.data[first * self.stride..]
        };
        Self::new(data, 2 * self.stride, self.width, height)
            .expect("every other row lies inside the view")
    }
}

/// A mutable window into sample data.
#[derive(Debug)]
pub struct PlaneViewMut<'a, T: Sample = u8> {
    data: &'a mut [T],
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a, T: Sample> PlaneViewMut<'a, T> {
    /// A view over `data`, or `None` if the geometry overflows, `data` is too
    /// short, or `stride < width`.
    #[must_use]
    #[allow(clippy::inline_always, reason = "called per kernel invocation")]
    #[inline(always)]
    pub fn new(data: &'a mut [T], stride: usize, width: usize, height: usize) -> Option<Self> {
        let valid = stride >= width && data.len() >= checked_required_len(width, height, stride)?;
        valid.then_some(Self {
            data,
            stride,
            width,
            height,
        })
    }

    /// A view over `data` whose geometry the caller has validated (a
    /// plane's window: `stride >= width` and `data` covers every row), so
    /// that a window costs no second check of what [`Self::new`] tests.
    #[inline]
    pub(crate) fn from_validated(
        data: &'a mut [T],
        stride: usize,
        width: usize,
        height: usize,
    ) -> Self {
        debug_assert!(stride >= width && data.len() >= required_len(width, height, stride));
        Self {
            data,
            stride,
            width,
            height,
        }
    }

    /// Samples per row.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of rows.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Distance between the starts of consecutive rows, in samples.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The underlying data, starting at the view's top-left sample. It covers
    /// at least `(height - 1) * stride + width` samples; samples between rows
    /// belong to the view's owner and must not be changed.
    #[must_use]
    pub fn data_mut(&mut self) -> &mut [T] {
        self.data
    }

    /// A read-only view of the same window.
    #[must_use]
    pub fn as_view(&self) -> PlaneView<'_, T> {
        PlaneView {
            data: self.data,
            stride: self.stride,
            width: self.width,
            height: self.height,
        }
    }

    /// Row `y` (exactly `width` samples), writable.
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [T] {
        assert!(
            y < self.height,
            "row {y} outside view of height {}",
            self.height
        );
        let start = y * self.stride;
        &mut self.data[start..start + self.width]
    }

    /// Set every sample in the window to `value`.
    pub fn fill(&mut self, value: T) {
        // A constant row width compiles to inline stores; a run-time one
        // calls `memset` per row, which cost more than the stores on the
        // small blocks of intra DC prediction.
        match self.width {
            4 => self.fill_rows::<4>(value),
            8 => self.fill_rows::<8>(value),
            16 => self.fill_rows::<16>(value),
            32 => self.fill_rows::<32>(value),
            _ => {
                for y in 0..self.height {
                    self.row_mut(y).fill(value);
                }
            }
        }
    }

    /// Copy the window's rows from `src`, whose rows start `src_stride`
    /// apart from `src[0]`, as `fill` with constant widths inline.
    ///
    /// # Panics
    ///
    /// If `src` is shorter than the window's rows need.
    pub fn copy_from_rows(&mut self, src: &[T], src_stride: usize) {
        match self.width {
            4 => self.copy_rows::<4>(src, src_stride),
            8 => self.copy_rows::<8>(src, src_stride),
            16 => self.copy_rows::<16>(src, src_stride),
            32 => self.copy_rows::<32>(src, src_stride),
            width => {
                for y in 0..self.height {
                    self.row_mut(y)
                        .copy_from_slice(&src[y * src_stride..][..width]);
                }
            }
        }
    }

    /// [`Self::copy_from_rows`] of a window `N` samples wide.
    fn copy_rows<const N: usize>(&mut self, src: &[T], src_stride: usize) {
        for y in 0..self.height {
            self.row_mut(y)[..N].copy_from_slice(&src[y * src_stride..][..N]);
        }
    }

    /// [`Self::fill`] of a window `N` samples wide.
    fn fill_rows<const N: usize>(&mut self, value: T) {
        for y in 0..self.height {
            self.row_mut(y)[..N].fill(value);
        }
    }

    /// The `width` x `height` window at (`x`, `y`) inside this view,
    /// writable, or `None` if it does not fit.
    #[must_use]
    pub fn sub_view_mut(
        &mut self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> Option<PlaneViewMut<'_, T>> {
        if x + width > self.width || y + height > self.height {
            return None;
        }
        let start = y * self.stride + x;
        PlaneViewMut::new(self.data.get_mut(start..)?, self.stride, width, height)
    }

    /// Rows `first`, `first + 2`, ... of this view, writable (one field of
    /// an interlaced frame), as [`PlaneView::every_other_row`].
    ///
    /// # Panics
    ///
    /// If `first` is not 0 or 1.
    #[must_use]
    pub fn every_other_row(self, first: usize) -> Self {
        assert!(first < 2, "a field starts at row 0 or 1");
        let height = (self.height + 1 - first.min(self.height)) / 2;
        let (stride, width) = (self.stride, self.width);
        let data = if height == 0 {
            &mut self.data[..0]
        } else {
            &mut self.data[first * stride..]
        };
        Self::new(data, 2 * stride, width, height).expect("every other row lies inside the view")
    }

    /// Copy `src` into this window. Both must have the same size.
    pub fn copy_from(&mut self, src: &PlaneView<'_, T>) {
        assert_eq!(
            (self.width, self.height),
            (src.width(), src.height()),
            "copy between views of different sizes"
        );
        // Block rows of 4-64 samples: fixed-size copies, not a memcpy call
        // each (AV2 Default made 1.9M such calls in 60 frames of crowd 720p).
        for y in 0..self.height {
            copy_row(self.row_mut(y), src.row(y));
        }
    }
}
