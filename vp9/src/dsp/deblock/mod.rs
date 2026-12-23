//! Deblocking: the scalar edge filters and the packed-byte schedule of them.

#[allow(unsafe_code)]
pub(crate) mod av1_packed;
#[allow(unsafe_code)]
pub(crate) mod av1_tile;
#[allow(unsafe_code)]
pub(crate) mod bytes;
pub(crate) mod vp9;
#[allow(unsafe_code)]
pub(crate) mod vp9_packed;
