//! Motion compensation.

#[allow(unsafe_code)]
pub(crate) mod avx2_byte_dot;
pub(crate) mod edge;
#[allow(unsafe_code)]
pub(crate) mod generic;
pub(crate) mod vp9;
