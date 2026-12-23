//! Sample buffers and small helpers.
//!
//! - [`Plane`] / [`Picture`]: owned sample buffers with aligned rows and
//!   padded borders, the representation of every source and reference frame.
//! - [`PlaneView`] / [`PlaneViewMut`]: borrowed, bounds-checked windows into a
//!   plane.
//! - [`Sample`] / [`BitDepth`]: the sample types the buffers are generic over.
//! - [`BitWriter`]: MSB-first header bit writing.
//! - [`propagate_carry`]: the carry step of the bool encoder.
//! - [`ColourInfo`]: colour signalling (CICP code points, range).
//! - [`Error`]: the error type for everything above.

mod aligned;
mod bitwriter;
pub mod colour;
pub mod decode;
mod error;
mod picture;
mod plane;
mod range_carry;
mod recycle;
mod sample;
mod view;

pub use bitwriter::BitWriter;
pub use colour::ColourInfo;
pub use error::Error;
pub use picture::{ChromaFormat, Picture, PlaneIndex};
pub use plane::Plane;
pub use range_carry::propagate_carry;
pub use recycle::PictureRecycler;
pub use sample::{BitDepth, Sample};
pub use view::{PlaneView, PlaneViewMut};
