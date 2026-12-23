//! Plain and rounded-average block copies for prediction. One validated
//! rectangle feeds the same four-row schedule on scalar and AVX2.
//!
//! Kernels receive nonoverlapping complete rows and a supported ISA.
//! Partial vectors access exactly the remaining payload, including an
//! unpadded final row.

#![allow(unsafe_code)]

mod rows;
pub(crate) mod scalar;

pub(crate) mod avx2;
