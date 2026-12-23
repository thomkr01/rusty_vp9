//! The VP9 decoder for 8-bit streams (VP9 bitstream specification v0.6;
//! structure after libvpx `vp9_decoder.c`, `vp9_dx_iface.c` and
//! `vp9_decodeframe.c`, BSD-3-Clause, see `THIRD_PARTY.md`).
//!
//! A packet holds one frame or a superframe (several frames and an index).
//! The decoder keeps what frames share: eight reference slots, four
//! probability contexts, loop-filter deltas, segmentation features and
//! map, and the previous frame's vectors. Each frame commits its changes
//! only after it decoded completely, so a failed packet changes nothing.
//!
//! Modules: `header` (uncompressed and compressed headers), `frame` (tiles
//! and partitions), `modes` and `mvref` (mode info and candidate vectors),
//! `recon` (prediction and residuals), `loopfilter`, `instance` (the public
//! decoder).

mod block;
mod fill;
mod frame;
mod header;
mod instance;
mod loopfilter;
mod modes;
mod mvref;
mod recon;
// The encoder for finished recordings; it shares this decoder's block
// types, contexts and loop filter.
#[path = "../offline/mod.rs"]
pub mod offline;

use std::sync::Arc;

use crate::common::decode::{DecodeError, Result};
use crate::common::{BitDepth, ChromaFormat, Picture, PictureRecycler, PlaneIndex, Sample};
use crate::dsp::Pixel;

use self::block::{MvRef, REFS_PER_FRAME};
use self::frame::{BlockScratch, FrameDecoder, FrameInputs, FrameOutput};
use self::header::{
    ColorConfig, FRAME_CONTEXTS, FrameHeader, HeaderState, LoopFilter, SLOTS, Segmentation, TxMode,
    read_compressed, show_existing_bytes,
};
pub use self::instance::Decoder;
use self::recon::{Reference, extend_reference};
use crate::probs::{Adaptation, FrameContext};
use crate::superframe::split_superframe;
use crate::types::MI_SIZE;

/// `reset_frame_context` values (VP9 §7.2): reset the frame's context, or all.
const RESET_ONE_CONTEXT: u8 = 2;
const RESET_ALL_CONTEXTS: u8 = 3;

/// A decoded picture and its visible size.
/// The picture's planes cover the visible size rounded up to even along
/// subsampled axes (4:2:0 chroma covers `(w + 1) / 2`).
#[derive(Debug, Clone)]
pub struct DecodedFrame<T: Sample = u8> {
    /// The picture, `width` and `height` rounded up to even along
    /// subsampled axes.
    pub picture: Picture<T>,
    /// Visible luma width.
    pub width: usize,
    /// Visible luma height.
    pub height: usize,
}

/// A reference slot's picture (in its chroma format), visible size and
/// depth.
#[derive(Debug)]
struct StoredFrame<T: Sample> {
    picture: Picture<T>,
    width: usize,
    height: usize,
    depth: BitDepth,
}

/// What the next frame needs to know of the last decoded one.
#[derive(Debug, Clone, Copy)]
struct LastFrame {
    width: usize,
    height: usize,
    show_frame: bool,
    key: bool,
}

/// The decoding process of one sample type: everything a stream's frames
/// share (eight reference slots, four probability contexts, loop-filter
/// deltas, segmentation, the previous frame's vectors).
#[derive(Debug)]
pub(super) struct Core<T: Pixel> {
    slots: [Option<Arc<StoredFrame<T>>>; SLOTS],
    /// The stream's depth: that of the last key or intra-only frame (8 in
    /// the `u8` instance).
    depth: BitDepth,
    /// The stream's chroma format, also of the last key or intra-only frame.
    format: ChromaFormat,
    contexts: Box<[FrameContext; FRAME_CONTEXTS]>,
    loop_filter: LoopFilter,
    segmentation: Segmentation,
    /// `last_frame_seg_map` (empty before the first frame).
    last_segment_map: Vec<u8>,
    /// The last decoded frame's vectors (`prev_frame->mvs`).
    previous_mvs: Vec<MvRef>,
    last: Option<LastFrame>,
    /// `cm->intra_only`: kept through key frames, as libvpx does.
    intra_only: bool,
    /// Released pictures (references no slot holds any more,
    /// non-reference reconstructions, outputs the caller returns through
    /// [`Decoder::recycle`]), reused by later frames: a fresh zeroed picture
    /// per frame cost about 4% of decoding.
    pictures: PictureRecycler<T>,
    /// Block working memory between frames (taken by the frame being
    /// decoded; lost, and rebuilt, only when a frame fails).
    scratch: Option<Box<BlockScratch<T>>>,
    dsp: crate::dsp::Dsp,
}

impl<T: Pixel> Default for Core<T> {
    fn default() -> Self {
        Self {
            slots: Default::default(),
            depth: BitDepth::EIGHT,
            format: ChromaFormat::Yuv420,
            contexts: Box::new(std::array::from_fn(|_| FrameContext::default())),
            loop_filter: LoopFilter::default(),
            segmentation: Segmentation::default(),
            last_segment_map: Vec::new(),
            previous_mvs: Vec::new(),
            last: None,
            intra_only: false,
            pictures: PictureRecycler::default(),
            scratch: None,
            dsp: crate::dsp::Dsp::new(),
        }
    }
}

impl<T: Pixel> Core<T> {
    /// The stream's current depth.
    pub(super) fn depth(&self) -> BitDepth {
        self.depth.of::<T>()
    }

    /// Decode one packet and return the picture it shows: the last frame
    /// of the packet when that frame is shown (as libvpx outputs).
    ///
    /// # Errors
    ///
    /// Truncated or malformed data, a profile other than 0, or a frame
    /// whose references are missing.
    pub(super) fn decode_packet(&mut self, packet: &[u8]) -> Result<Option<DecodedFrame<T>>> {
        let Some(frame) = self.decode_frames(packet)? else {
            return Ok(None);
        };
        let decoded = visible(&frame, &mut self.pictures);
        self.release(frame);
        decoded.map(Some)
    }

    /// Decode the frames of one packet; returns the shown one.
    fn decode_frames(&mut self, packet: &[u8]) -> Result<Option<Arc<StoredFrame<T>>>> {
        let mut shown = None;
        let mut show = |decoder: &mut Self, frame: Option<Arc<StoredFrame<T>>>| {
            if let Some(previous) = std::mem::replace(&mut shown, frame) {
                decoder.release(previous);
            }
        };
        if let Some(frames) = split_superframe(packet) {
            for frame in frames {
                let (frame, _) = self.decode_frame(frame)?;
                show(self, frame);
            }
        } else {
            let mut rest = packet;
            while !rest.is_empty() {
                let (frame, consumed) = self.decode_frame(rest)?;
                show(self, frame);
                // Encoders may pad a frame with zero bytes.
                rest = &rest[consumed..];
                let padding = rest.iter().take_while(|&&b| b == 0).count();
                rest = &rest[padding..];
            }
        }
        Ok(shown)
    }

    /// Drop a hold on `frame`, keeping its picture for reuse when nothing
    /// else (a reference slot) holds it.
    fn release(&mut self, frame: Arc<StoredFrame<T>>) {
        if let Ok(frame) = Arc::try_unwrap(frame) {
            self.pictures.give(frame.picture);
        }
    }

    fn header_state(&self) -> HeaderState {
        HeaderState {
            slot_sizes: self
                .slots
                .each_ref()
                .map(|s| s.as_ref().map(|f| (f.width, f.height))),
            loop_filter: self.loop_filter,
            segmentation: self.segmentation,
        }
    }

    /// The probability contexts at the start of a frame
    /// (`vp9_setup_past_independence` resets them for intra and
    /// error-resilient frames).
    fn starting_contexts(&self, header: &FrameHeader) -> Box<[FrameContext; FRAME_CONTEXTS]> {
        let mut contexts = self.contexts.clone();
        if header.resets_past() {
            if header.key || header.error_resilient || header.reset_context == RESET_ALL_CONTEXTS {
                contexts
                    .iter_mut()
                    .for_each(|c| *c = FrameContext::default());
            } else if header.reset_context == RESET_ONE_CONTEXT {
                contexts[header.context_index] = FrameContext::default();
            }
        }
        contexts
    }

    /// Keep what a decoded frame leaves for later frames; returns the
    /// frame as stored in the slots it refreshes.
    fn commit(
        &mut self,
        header: &FrameHeader,
        contexts: Box<[FrameContext; FRAME_CONTEXTS]>,
        (recon, mvs, segment_map): (Picture<T>, Vec<MvRef>, Vec<u8>),
        size_changed: bool,
    ) -> Arc<StoredFrame<T>> {
        let (width, height) = (header.width, header.height);
        self.contexts = contexts;
        self.loop_filter = header.loop_filter;
        self.segmentation = header.segmentation;
        if header.segmentation.enabled {
            self.last_segment_map = segment_map;
        } else if header.resets_past() || size_changed {
            self.last_segment_map = vec![0; mvs.len()];
        }
        let released = std::mem::replace(&mut self.previous_mvs, mvs);
        if let Some(scratch) = &mut self.scratch {
            scratch.mvs = released;
        }
        if !header.key {
            self.intra_only = header.intra_only;
        }
        self.last = Some(LastFrame {
            width,
            height,
            show_frame: header.show_frame,
            key: header.key,
        });
        if let Some(color) = header.color {
            (self.depth, self.format) = (color.depth, color.format);
        }
        let stored = Arc::new(StoredFrame {
            picture: recon,
            width,
            height,
            depth: self.depth(),
        });
        for (slot, entry) in self.slots.iter_mut().enumerate() {
            if header.refresh & (1 << slot) != 0
                && let Some(released) = entry.replace(Arc::clone(&stored))
                && let Ok(frame) = Arc::try_unwrap(released)
            {
                self.pictures.give(frame.picture);
            }
        }
        stored
    }

    /// The block working memory of the last frame, or a new one.
    fn take_scratch(&mut self) -> Box<BlockScratch<T>> {
        self.scratch.take().unwrap_or_else(BlockScratch::new)
    }

    /// The depth and chroma format `header`'s frame decodes at: those it
    /// signals, else the stream's.
    fn frame_color(&self, header: &FrameHeader) -> Result<ColorConfig> {
        if header
            .color
            .is_some_and(|color| color.depth != BitDepth::EIGHT)
        {
            // The public decoder switches instances before such a frame.
            return Err(DecodeError::Unsupported(
                "VP9 bit depth of another decoder instance",
            ));
        }
        let color = header.color.unwrap_or(ColorConfig {
            depth: self.depth,
            format: self.format,
        });
        Ok(ColorConfig {
            depth: color.depth.of::<T>(),
            format: color.format,
        })
    }

    /// Decode one frame; returns it if shown, and the bytes used.
    fn decode_frame(&mut self, data: &[u8]) -> Result<(Option<Arc<StoredFrame<T>>>, usize)> {
        let header = FrameHeader::parse(data, &self.header_state())?;
        let color = self.frame_color(&header)?;
        if let Some(slot) = header.show_existing {
            let frame = self.slots[slot]
                .as_ref()
                .ok_or(DecodeError::MissingReference)?;
            return Ok((Some(Arc::clone(frame)), show_existing_bytes(data[0])));
        }
        if !header.is_intra() && self.last.is_none() {
            // The key frame was lost.
            return Err(DecodeError::MissingKey);
        }
        let (width, height) = (header.width, header.height);
        let mi_units = width.div_ceil(MI_SIZE) * height.div_ceil(MI_SIZE);
        let mut contexts = self.starting_contexts(&header);
        let context_index = header.frame_context();
        let mut fc = contexts[context_index].clone();
        let compressed_end = header.header_bytes + header.compressed_bytes;
        let compressed_data = data
            .get(header.header_bytes..compressed_end)
            .ok_or(DecodeError::Truncated)?;
        let compressed = read_compressed(compressed_data, &header, &mut fc)?;
        let size_changed = self
            .last
            .is_none_or(|l| (l.width, l.height) != (width, height));
        let scratch = self.take_scratch();
        // The last segment map clears with past independence and on a
        // size change (`vp9_init_context_buffers`).
        let cleared_map;
        let last_segment_map =
            if header.resets_past() || size_changed || self.last_segment_map.len() != mi_units {
                cleared_map = vec![0; mi_units];
                &cleared_map
            } else {
                &self.last_segment_map
            };
        let use_previous_mvs = !header.error_resilient
            && !size_changed
            && !self.intra_only
            && self.last.is_some_and(|l| l.show_frame && !l.key)
            && self.previous_mvs.len() == mi_units;
        let references = frame_references(&self.slots, &header, color)?;
        let inputs = FrameInputs {
            header: &header,
            compressed,
            context: &fc,
            references,
            previous_mvs: use_previous_mvs.then_some(self.previous_mvs.as_slice()),
            last_segment_map,
            dsp: &self.dsp,
            depth: color.depth,
            format: color.format,
        };
        let mut frame = FrameDecoder::new(inputs, &mut self.pictures, scratch)?;
        frame.decode_tiles(&data[compressed_end..])?;
        let (
            FrameOutput {
                mut recon,
                mvs,
                segment_map,
                counts,
            },
            scratch,
        ) = frame.finish();
        self.scratch = Some(scratch);
        if header.refresh != 0 {
            extend_reference(&mut recon, (width, height));
        }
        if !header.error_resilient && !header.parallel {
            let after_key = !header.is_intra() && self.last.is_some_and(|l| l.key);
            fc.adapt(
                &contexts[context_index],
                &counts,
                Adaptation {
                    after_key,
                    modes: !header.is_intra(),
                    tx_select: compressed.tx_mode == TxMode::Select,
                    switchable: header.filter.is_none(),
                    allow_hp: header.allow_hp,
                },
            );
        }
        if header.refresh_context {
            contexts[context_index] = fc;
        }
        let stored = self.commit(&header, contexts, (recon, mvs, segment_map), size_changed);
        if header.show_frame {
            return Ok((Some(stored), data.len()));
        }
        // A hidden frame refreshing no slot is not kept.
        self.release(stored);
        Ok((None, data.len()))
    }
}

/// The visible part of a stored frame, its planes rounded up to even along
/// subsampled axes, in a picture from `pictures` (every sample is copied,
/// so stale ones are fine).
fn visible<T: Sample>(
    frame: &StoredFrame<T>,
    pictures: &mut PictureRecycler<T>,
) -> Result<DecodedFrame<T>> {
    let format = frame.picture.chroma_format();
    let (x, y) = format.subsampling();
    let (width, height) = (
        frame.width.next_multiple_of(1 << x),
        frame.height.next_multiple_of(1 << y),
    );
    let mut picture = pictures
        .take_with_format(width, height, format, 0)
        .map_err(|_| DecodeError::Unsupported("VP9 frame size"))?;
    for plane in PlaneIndex::ALL {
        let source = frame.picture.plane(plane).view();
        let target = picture.plane_mut(plane);
        let (w, h) = (target.width(), target.height());
        let mut view = target.view_mut();
        for y in 0..h {
            view.row_mut(y)[..w].copy_from_slice(&source.row(y)[..w]);
        }
    }
    Ok(DecodedFrame {
        picture,
        width: frame.width,
        height: frame.height,
    })
}

/// The references of an inter `header`'s frame (none for intra frames),
/// each scaled to the frame's size (`vp9_setup_scale_factors_for_frame`).
fn frame_references<'a, T: Sample>(
    slots: &'a [Option<Arc<StoredFrame<T>>>; SLOTS],
    header: &FrameHeader,
    color: ColorConfig,
) -> Result<[Option<Reference<'a, T>>; REFS_PER_FRAME]> {
    let mut references = [None; REFS_PER_FRAME];
    if !header.is_intra() {
        for (reference, &slot) in references.iter_mut().zip(&header.ref_slots) {
            let stored = slots[slot].as_ref().ok_or(DecodeError::MissingReference)?;
            if stored.depth != color.depth || stored.picture.chroma_format() != color.format {
                // `vp9_setup_scale_factors_for_frame` callers reject a
                // reference of another colour format.
                return Err(DecodeError::Malformed(
                    "VP9 reference of another bit depth or chroma format",
                ));
            }
            *reference = Some(Reference::new(
                &stored.picture,
                (stored.width, stored.height),
                (header.width, header.height),
            ));
        }
    }
    Ok(references)
}
