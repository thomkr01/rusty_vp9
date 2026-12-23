//! Overflow-checked buffer footprints: the one bounds check every safe entry
//! point runs before handing a slice to a raw-pointer kernel.
//!
//! A kernel that walks a `w` x `h` rectangle at `stride` through raw
//! pointers is sound only if the rectangle's exclusive end,
//! `(h - 1) * stride + w`, fits its slice. Written out in plain arithmetic
//! that end wraps in release builds, so a huge stride or coordinate passes
//! a length test with a short slice and the kernel then reads or writes
//! outside it. Every such check in this crate goes through this module,
//! where overflow (and an empty rectangle's `h - 1`) counts as "does not
//! fit". `crate::common::PlaneView::new` validates its geometry the same way,
//! so a view's own width, height and stride are already safe; these
//! helpers cover the raw `(slice, stride)` pairs and the positions inside a
//! view.

/// The exclusive end `(h - 1) * stride + w` of a `w` x `h` rectangle at
/// `stride`, or `None` when `h` is zero or the end overflows `usize`.
#[inline]
pub(crate) fn rect_end(stride: usize, w: usize, h: usize) -> Option<usize> {
    h.checked_sub(1)?.checked_mul(stride)?.checked_add(w)
}

/// Whether `len` samples hold a `w` x `h` rectangle (`h > 0`) at `stride`.
/// Rows may overlap (`stride < w`); use [`covers_rect`] where they must not.
#[inline]
pub(crate) fn holds_rect(len: usize, stride: usize, w: usize, h: usize) -> bool {
    rect_end(stride, w, h).is_some_and(|end| end <= len)
}

/// Whether `len` samples hold a `w` x `h` rectangle (`h > 0`) of disjoint
/// rows (`stride >= w`) at `stride`.
#[inline]
pub(crate) fn covers_rect(len: usize, stride: usize, w: usize, h: usize) -> bool {
    stride >= w && holds_rect(len, stride, w, h)
}
