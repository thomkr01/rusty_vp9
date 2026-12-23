//! VP9 Annex B superframes: packing and parsing (VP9 Bitstream & Decoding
//! Process Specification, Annex B; libvpx `vp9/vp9_cx_iface.c`
//! `write_superframe_index` and `vp9/decoder/vp9_decoder.c`
//! `vp9_parse_superframe_index`).
//!
//! A superframe holds up to eight coded frames in decoding order, then an
//! index: `marker`, the size of each frame (little-endian), `marker` again.
//! `marker` is `0b110_mm_fff` (`0xc0 | ((mag - 1) << 3) | (N - 1)`), `mag` the
//! bytes per size and `N` the number of frames, so a parser finds the index
//! from the end of the packet (`2 + mag * N` bytes).
//!
//! A packet of one frame has no index, but if its last byte looks like a
//! marker a decoder would take it for one. One zero byte after it prevents
//! that ([`escape_single_frame`]).

/// Maximum number of frames an Annex B superframe can hold (`VP9 Annex B §B.2`).
pub const MAX_SUPERFRAME_FRAMES: usize = 8;

/// Top 3-bit mask of an Annex B superframe marker byte (`0b1110_0000`).
pub const SUPERFRAME_MARKER_MASK: u8 = 0xe0;

/// Top 3-bit value of an Annex B superframe marker byte (`0b1100_0000`).
pub const SUPERFRAME_MARKER: u8 = 0xc0;
/// `frames_in_superframe_minus_1`: the marker's low 3 bits (Annex B §B.2).
const FRAMES_MINUS_1_MASK: u8 = 0x07;
/// `bytes_per_framesize_minus_1`: the marker's bits 3..4 (Annex B §B.2).
const SIZE_BYTES_SHIFT: u8 = 3;
const SIZE_BYTES_MINUS_1_MASK: u8 = 0x03;

/// VP9 2-bit `frame_marker` at the start of every uncompressed header (`VP9 §6.2`).
pub(crate) const FRAME_MARKER: u32 = 0b10;

/// VP9 24-bit `sync_code` on key and intra-only frames (`VP9 §6.2.2`).
pub(crate) const SYNC_CODE: u32 = 0x49_83_42;

/// Split an Annex B superframe packet into its constituent frame slices
/// (`VP9 Annex B §B.3`).
///
/// Returns `None` if `packet` does not end with a valid Annex B superframe
/// index (i.e. `packet` is a single-frame packet).
#[must_use]
pub fn split_superframe(packet: &[u8]) -> Option<Vec<&[u8]>> {
    let &marker = packet.last()?;
    if marker & SUPERFRAME_MARKER_MASK != SUPERFRAME_MARKER {
        return None;
    }
    let frames = usize::from(marker & FRAMES_MINUS_1_MASK) + 1;
    let size_bytes = usize::from((marker >> SIZE_BYTES_SHIFT) & SIZE_BYTES_MINUS_1_MASK) + 1;
    let index_bytes = 2 + size_bytes * frames;
    if packet.len() < index_bytes || packet[packet.len() - index_bytes] != marker {
        return None;
    }
    let index = &packet[packet.len() - index_bytes + 1..packet.len() - 1];
    let mut data = &packet[..packet.len() - index_bytes];
    let mut result = Vec::with_capacity(frames);
    for size in index.chunks_exact(size_bytes) {
        let size = size
            .iter()
            .rev()
            .fold(0usize, |acc, &b| (acc << 8) | usize::from(b));
        if size == 0 {
            return None;
        }
        let frame = data.get(..size)?;
        data = &data[size..];
        result.push(frame);
    }
    Some(result)
}

/// Escape a single-frame VP9 packet so its final byte cannot collide with an
/// Annex B superframe marker (`VP9 Annex B §B.3`; libvpx `vp9_parse_superframe_index`).
#[must_use]
pub fn escape_single_frame(frame: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame.len() + 1);
    out.extend_from_slice(frame);
    if frame.last().copied().is_some_and(looks_like_marker) {
        out.push(0x00);
    }
    out
}

/// Whether a frame's last byte could be read as a superframe marker, so a
/// lone frame ending in it is escaped ([`escape_single_frame`]).
const fn looks_like_marker(last: u8) -> bool {
    (last & SUPERFRAME_MARKER_MASK) == SUPERFRAME_MARKER
}

/// Pack `1..=8` coded VP9 frames into a single temporal unit (`VP9 Annex B §B.2`).
///
/// - For a single frame (`frames.len() == 1`), returns the frame with
///   [`escape_single_frame`] applied (no multi-frame index overhead).
/// - For `2..=8` frames, concatenates the frames and appends the Annex B
///   superframe index using the smallest magnitude (`1..=4` bytes per size)
///   that fits the largest frame in `frames`.
///
/// # Panics
///
/// Panics if `frames.len() > MAX_SUPERFRAME_FRAMES` or any frame exceeds `u32::MAX` bytes.
#[must_use]
pub fn pack_superframe(frames: &[&[u8]]) -> Vec<u8> {
    assert!(
        frames.len() <= MAX_SUPERFRAME_FRAMES,
        "VP9 Annex B superframes support at most {MAX_SUPERFRAME_FRAMES} frames"
    );
    match frames {
        [] => Vec::new(),
        [single] => escape_single_frame(single),
        many => {
            let payload_bytes: usize = many.iter().map(|f| f.len()).sum();
            let mut out = Vec::with_capacity(payload_bytes + 2 + 4 * many.len());
            for frame in many {
                out.extend_from_slice(frame);
            }
            let lengths: Vec<usize> = many.iter().map(|f| f.len()).collect();
            write_superframe_index(&mut out, &lengths);
            out
        }
    }
}

/// Append the superframe index of frames of `lengths` bytes (Annex B §B.2):
/// the marker, each size in the fewest little-endian bytes that hold the
/// largest, and the marker again.
fn write_superframe_index(out: &mut Vec<u8>, lengths: &[usize]) {
    assert!(
        (2..=MAX_SUPERFRAME_FRAMES).contains(&lengths.len()),
        "VP9 superframes hold 2 to {MAX_SUPERFRAME_FRAMES} frames"
    );
    let size_bytes = index_size_bytes(lengths);
    let marker = SUPERFRAME_MARKER
        | (((size_bytes - 1) as u8) << SIZE_BYTES_SHIFT)
        | ((lengths.len() - 1) as u8);
    out.reserve(2 + lengths.len() * size_bytes);
    out.push(marker);
    for &len in lengths {
        out.extend_from_slice(&(len as u32).to_le_bytes()[..size_bytes]);
    }
    out.push(marker);
}

/// Bytes per frame size in the superframe index of frames of `lengths`
/// bytes: the fewest that hold the largest (1 to 4, Annex B §B.2).
fn index_size_bytes(lengths: &[usize]) -> usize {
    let largest = lengths.iter().copied().max().unwrap_or(0);
    let largest = u32::try_from(largest).expect("VP9 superframe frame exceeds 4 GiB");
    (u32::BITS - largest.leading_zeros())
        .div_ceil(u8::BITS)
        .max(1) as usize
}
