//! An offline VP9 encoder (profile 0, 8-bit 4:2:0) for finished recordings,
//! written for quality per byte: it looks ahead, codes groups of eight
//! pictures as a pyramid with hidden references and compound prediction, and
//! spreads the work over threads without changing the stream.
//!
//! Start at [`offline::Encoder`]. [`Decoder`] is the matching decoder; the
//! encoder shares its block types, contexts, prediction and loop filter, and
//! the tests check every stream with it.
//!
//! The crate began as the VP9 parts of nanocodec 0.14.0 (see `README.md`),
//! with the encoder in `offline/` new. It runs on x86-64: AVX2 where the
//! processor has it, else portable code that gives the same stream.

mod bool_coder;
mod common;
mod decoder;
mod dsp;
mod superframe;
pub use common::colour::ColourDescription;
pub use common::{ColourInfo, Picture, PlaneIndex};
pub use decoder::{DecodedFrame, Decoder, offline};

mod coeff;
mod hybrid;
mod motion;
mod probs;
mod recon;
mod recorder;
mod segmentation;
mod subexp;
mod tables;
mod transform;
mod tree;
mod types;
