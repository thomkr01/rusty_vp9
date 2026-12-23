//! A VP9 encoder for finished recordings: it looks ahead, codes frames out
//! of display order, and spends time where a live encoder cannot.
//!
//! - **Order.** Frames come in groups of up to eight. The last frame of a
//!   group is coded first, hidden, then the middle one, and so on. Frames
//!   between two coded ones predict from both (compound prediction). A
//!   hidden frame is shown in its turn by a one-byte `show_existing_frame`
//!   packet.
//! - **Blocks** (`block.rs`). Every partition shape from 64x64 to 8x8, every
//!   mode, three references, chosen by squared error and bits.
//! - **Threads.** Superblock rows run side by side: a superblock waits for
//!   the one above it only. VP9 fixes a frame's probabilities before its
//!   first block, so the result does not depend on the number of threads.
//!
//! Everything a decoder must agree on (contexts, candidate vectors,
//! prediction, filters) follows the decoder beside this module, whose types
//! and loop filter it uses.

mod bits;
mod block;
mod contexts;
mod motion;
mod quant;
mod scroll;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::common::{ChromaFormat, ColourInfo, Picture, PlaneIndex};
use crate::dsp::Dsp;

use super::block::{BlockInfo, MvRef, REFS_PER_FRAME};
use super::frame::BlockGrid;
use super::header::{LoopFilter, SLOTS, Segmentation};
use super::loopfilter::{Deblocker, Levels, Masks};
use super::recon::extend_reference;
use crate::probs::FrameContext;
use crate::tables::AC_QUANT;
use crate::transform::Steps;

use self::bits::{Header, ModeCosts, Recorder, show_existing, write_frame};
use self::block::{EMPTY_EDGE, Edge, FrameSetup, RowCoder};
use self::motion::{BORDER, Debt, Field, Pyramid, Reference, seen_again};
use self::quant::{CoefCosts, PlaneQuant};
use self::scroll::Lines;

/// Frames per group: the distance between the frames coded first.
const GROUP: usize = 8;
/// Pictures looked at before the first of them is coded.
const LOOKAHEAD: usize = 2 * GROUP + 1;
/// The same above [`LARGE`] samples, to spare memory.
const LARGE_LOOKAHEAD: usize = GROUP + 1;
/// More than two 4K screens.
const LARGE: usize = 20_000_000;
/// The largest picture in samples (as 8192x8192): it takes about 4 GB.
const LARGEST: usize = 1 << 26;
/// How much finer than the settings say a frame is quantised, by level:
/// others build on it. Key frames see [`Encoder::stillness`].
const FACTORS: [f32; 4] = [0.55, 0.75, 0.92, 1.05];
/// Superblocks of the widest tile.
const TILE_SUPERBLOCKS: usize = 64;
/// Pictures over which motion is followed.
const LONGEST_FOLLOWED: usize = 32;
/// Squared error per bit, in squared quantiser steps (samples).
const LAMBDA: f32 = 0.105;

/// What to encode, and how well.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Picture size in luma samples: each side at most 16384, and at most
    /// 8192x8192 samples in all.
    pub width: usize,
    /// Picture height in luma samples.
    pub height: usize,
    /// VP9 quantiser index (0..=255) of the most numerous frames.
    pub qindex: u8,
    /// Frames between key frames, at most.
    pub key_interval: usize,
    /// Threads to use (at least 1).
    pub threads: usize,
    /// Signalled in the stream.
    pub colour: ColourInfo,
}

/// One coded picture, in display order.
#[derive(Debug, Clone)]
pub struct Packet {
    /// The picture's number, from 0.
    pub index: u64,
    /// Decoding can start here.
    pub key: bool,
    /// One frame, or a superframe with hidden frames before the shown one.
    pub data: Vec<u8>,
}

/// Why pictures cannot be encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A side is zero or longer than 16384, or the picture is too large.
    Size,
    /// A picture has another size or chroma format than the settings say.
    Picture,
    /// It was told to stop.
    Stopped,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Size => "unsupported VP9 picture size",
            Self::Picture => "the picture does not match the settings",
            Self::Stopped => "stopped",
        })
    }
}

impl std::error::Error for Error {}

/// A picture waiting to be coded.
struct Waiting {
    picture: Picture,
    source: Arc<Source>,
}

/// What is known of a picture; kept as long as others may predict from it.
struct Source {
    pyramid: Pyramid,
    lines: Lines,
    /// It starts another scene.
    cut: bool,
    /// What it shows again of the picture before.
    debts: Vec<Debt>,
}

/// A coded frame other frames may predict from.
struct Stored {
    picture: Picture,
    source: Arc<Source>,
    /// Display number.
    index: u64,
    level: usize,
}

/// The encoder. Push pictures in display order, then finish.
pub struct Encoder {
    settings: Settings,
    dsp: Dsp,
    /// Pictures not coded yet; the first is number `next`.
    queue: VecDeque<Waiting>,
    /// Rough motion from each recent picture to the one before; the last is
    /// that of the queue's last.
    steps: VecDeque<Field>,
    next: u64,
    /// Coded frames since the last key frame, by display number.
    since_key: u64,
    slots: [Option<Arc<Stored>>; SLOTS],
    contexts: [FrameContext; 4],
    previous: Option<Previous>,
    /// Hidden frames waiting for a shown one.
    hidden: Vec<Vec<u8>>,
    packets: Vec<Packet>,
    stop: Arc<AtomicBool>,
    /// `stop` was seen set: a frame may be missing, so there is no way back.
    given_up: bool,
    /// What a decoder must show, by picture.
    #[cfg(test)]
    coded: Vec<(u64, Picture)>,
}

impl std::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

/// What the frame coded last leaves for the next.
struct Previous {
    vectors: Vec<MvRef>,
    shown: bool,
    key: bool,
}

/// One frame to code.
#[derive(Clone, Copy)]
struct Task {
    /// Position in the queue.
    at: usize,
    level: usize,
    shown: bool,
    key: bool,
}

impl Encoder {
    /// An encoder for pictures of the settings' size.
    ///
    /// # Errors
    ///
    /// [`Error::Size`] for a size outside what [`Settings`] allows.
    pub fn new(settings: Settings) -> Result<Self, Error> {
        let Settings { width, height, .. } = settings;
        let allowed = 1..=1 << 14;
        if !allowed.contains(&width) || !allowed.contains(&height) || width * height > LARGEST {
            return Err(Error::Size);
        }
        Ok(Self {
            settings,
            dsp: Dsp::new(),
            queue: VecDeque::new(),
            steps: VecDeque::new(),
            next: 0,
            since_key: 0,
            slots: [const { None }; SLOTS],
            contexts: std::array::from_fn(|_| FrameContext::default()),
            previous: None,
            hidden: Vec::new(),
            packets: Vec::new(),
            stop: Arc::default(),
            given_up: false,
            #[cfg(test)]
            coded: Vec::new(),
        })
    }

    /// Add the next picture (8-bit 4:2:0, an odd side rounded up to even);
    /// returns the packets now ready.
    ///
    /// # Errors
    ///
    /// [`Error::Picture`] if it does not match the settings,
    /// [`Error::Stopped`] once [`Encoder::stopper`] is set.
    pub fn push(&mut self, picture: &Picture) -> Result<Vec<Packet>, Error> {
        let Settings { width, height, .. } = self.settings;
        let even = (width.next_multiple_of(2), height.next_multiple_of(2));
        if (picture.width(), picture.height()) != even
            || picture.chroma_format() != ChromaFormat::Yuv420
        {
            return Err(Error::Picture);
        }
        let mut whole = whole_superblocks(width, height, 0);
        for index in PlaneIndex::ALL {
            let from = picture.plane(index).view();
            let mut to = whole.plane_mut(index).view_mut();
            for y in 0..from.height() {
                to.row_mut(y)[..from.width()].copy_from_slice(&from.row(y)[..from.width()]);
            }
        }
        extend_reference(&mut whole, (width, height));
        let pyramid = Pyramid::new(&self.dsp, &whole);
        let before = match self.queue.back() {
            Some(last) => Some(&last.source.pyramid),
            None => self.last_stored().map(|stored| &stored.source.pyramid),
        };
        let (step, cut) = pyramid.step(&self.dsp, before.unwrap_or(&pyramid));
        let debts = pyramid.debts(&self.dsp, before.unwrap_or(&pyramid), &step);
        self.steps.push_back(step);
        let lines = Lines::new(&whole);
        if self.steps.len() > LONGEST_FOLLOWED + self.queue.len() {
            self.steps.pop_front();
        }
        self.queue.push_back(Waiting {
            picture: whole,
            source: Arc::new(Source {
                pyramid,
                lines,
                cut,
                debts,
            }),
        });
        let lookahead = if width * height > LARGE {
            LARGE_LOOKAHEAD
        } else {
            LOOKAHEAD
        };
        while self.queue.len() > lookahead {
            self.group();
        }
        self.ready()
    }

    /// Code what is left; returns the last packets.
    ///
    /// # Errors
    ///
    /// [`Error::Stopped`] once [`Encoder::stopper`] is set.
    pub fn finish(&mut self) -> Result<Vec<Packet>, Error> {
        while !self.queue.is_empty() && !self.stopped() {
            self.group();
        }
        self.ready()
    }

    /// Set it from any thread to give up: the encoder stops within a row of
    /// blocks, and that call and every later one fail.
    #[must_use]
    pub fn stopper(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    fn stopped(&mut self) -> bool {
        self.given_up |= self.stop.load(Ordering::Relaxed);
        self.given_up
    }

    fn ready(&mut self) -> Result<Vec<Packet>, Error> {
        if self.stopped() {
            return Err(Error::Stopped);
        }
        Ok(std::mem::take(&mut self.packets))
    }

    /// Code the next key frame or group.
    fn group(&mut self) {
        let interval = self.settings.key_interval.max(1) as u64;
        let key = self.next == 0 || self.since_key >= interval || self.queue[0].source.cut;
        if key {
            self.code(Task {
                at: 0,
                level: 0,
                shown: true,
                key: true,
            });
            self.queue.pop_front();
            self.next += 1;
            self.since_key = 1;
            return;
        }
        let mut length = GROUP
            .min(self.queue.len())
            .min((interval - self.since_key) as usize);
        if let Some(cut) = (1..length).find(|&at| self.queue[at].source.cut) {
            length = cut;
        }
        // Frame -1 is the last one before the group.
        let last = length - 1;
        self.code(Task {
            at: last,
            level: 0,
            shown: last == 0,
            key: false,
        });
        self.inside(-1, last as isize, 1);
        if last > 0 {
            self.show(last);
        }
        self.queue.drain(..length);
        self.next += length as u64;
        self.since_key += length as u64;
    }

    /// The latest coded picture in display order.
    fn last_stored(&self) -> Option<&Stored> {
        self.slots
            .iter()
            .flatten()
            .max_by_key(|stored| stored.index)
            .map(|stored| &**stored)
    }

    /// Rough vectors from picture `from` to `to`, by the steps between.
    fn follow(&self, picture: &Pyramid, from: u64, to: u64) -> Field {
        let end = self.next + self.queue.len() as u64;
        let step = |index: u64| {
            let back = (end - index) as usize;
            self.steps.get(self.steps.len().checked_sub(back)?)
        };
        let (steps, back): (Vec<_>, _) = if to < from {
            ((to + 1..=from).rev().map_while(step).collect(), true)
        } else {
            ((from + 1..=to).map_while(step).collect(), false)
        };
        picture.follow(&steps, back)
    }

    /// Code the frames strictly between two coded ones.
    fn inside(&mut self, low: isize, high: isize, level: usize) {
        if high - low < 2 {
            return;
        }
        let middle = (low + high) / 2;
        let shown = middle - low == 1;
        self.code(Task {
            at: middle as usize,
            level: if shown { 3 } else { level.min(3) },
            shown,
            key: false,
        });
        self.inside(low, middle, level + 1);
        if !shown {
            self.show(middle as usize);
        }
        self.inside(middle, high, level + 1);
    }

    /// Emit the packet of the picture at `at`: hidden frames, then `data`.
    fn emit(&mut self, at: usize, key: bool, data: Vec<u8>) {
        let mut frames = std::mem::take(&mut self.hidden);
        frames.push(data);
        let frames: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        self.packets.push(Packet {
            index: self.next + at as u64,
            key,
            data: crate::superframe::pack_superframe(&frames),
        });
    }

    /// Show the hidden frame of the picture at `at`.
    fn show(&mut self, at: usize) {
        if self.stopped() {
            return;
        }
        let index = self.next + at as u64;
        let slot = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|s| s.index == index))
            .expect("a hidden frame keeps its slot until it is shown");
        self.emit(at, false, show_existing(slot as u8));
    }

    /// The three references of an inter frame showing picture `index`, as
    /// slots: the nearest earlier frame, a better earlier one, and the
    /// nearest later one or a third earlier one. Also whether the third is
    /// later.
    fn references(&self, index: u64) -> ([usize; REFS_PER_FRAME], bool) {
        let mut stored: Vec<(usize, &Stored)> = Vec::new();
        for (slot, frame) in self.slots.iter().enumerate() {
            if let Some(frame) = frame
                && !stored.iter().any(|(_, s)| s.index == frame.index)
            {
                stored.push((slot, frame));
            }
        }
        let mut past: Vec<_> = stored.iter().filter(|(_, s)| s.index < index).collect();
        past.sort_by_key(|(_, s)| std::cmp::Reverse(s.index));
        let last = past[0];
        let rest = &past[1..];
        let golden = rest
            .iter()
            .find(|(_, s)| s.level < last.1.level)
            .or(rest.first())
            .copied()
            .unwrap_or(last);
        let future = stored
            .iter()
            .filter(|(_, s)| s.index > index)
            .min_by_key(|(_, s)| s.index);
        let (third, later) = match future {
            Some(future) => (future, true),
            None => (
                rest.iter()
                    .copied()
                    .find(|(slot, _)| *slot != golden.0)
                    .unwrap_or(last),
                false,
            ),
        };
        ([last.0, golden.0, third.0], later)
    }

    /// The slot a new frame replaces: a repeated one, else the oldest frame
    /// but the three that last began or ended a group.
    fn victim(&self) -> usize {
        let index = |slot: usize| self.slots[slot].as_ref().map(|s| s.index);
        for slot in 0..SLOTS {
            if (0..slot).any(|other| index(other) == index(slot)) {
                return slot;
            }
        }
        let mut anchors: Vec<u64> = self
            .slots
            .iter()
            .flatten()
            .filter(|s| s.level == 0)
            .map(|s| s.index)
            .collect();
        anchors.sort_unstable_by_key(|&index| std::cmp::Reverse(index));
        // The group's end, its start and the one before.
        anchors.truncate(3);
        (0..SLOTS)
            .filter(|&slot| !anchors.contains(&index(slot).unwrap_or(0)))
            .min_by_key(|&slot| index(slot))
            .expect("more slots than anchors")
    }

    /// Code one frame and store it.
    #[allow(clippy::too_many_lines, reason = "one frame from start to end")]
    fn code(&mut self, task: Task) {
        if self.stopped() {
            return;
        }
        let Settings { width, height, .. } = self.settings;
        let Waiting { picture, source } = &self.queue[task.at];
        let index = self.next + task.at as u64;
        let qindex = self.quantiser(&task);
        if task.key {
            self.contexts = std::array::from_fn(|_| FrameContext::default());
        }
        let (ref_slots, later) = if task.key {
            ([0; 3], false)
        } else {
            self.references(index)
        };
        let slot = if task.key { 0 } else { self.victim() };
        let mut header = Header {
            key: task.key,
            show: task.shown,
            width,
            height,
            ref_slots: ref_slots.map(|slot| slot as u8),
            sign_bias: [false, false, later],
            refresh: if task.key { 0xff } else { 1 << slot },
            context: if task.key { 0 } else { task.level as u8 },
            qindex,
            chroma_delta_q: 0,
            filter_level: 0,
            sharpness: 0,
            allow_hp: !task.key && qindex < 200,
            colour: self.settings.colour,
        };
        let context = &self.contexts[usize::from(header.context)];
        let stored = ref_slots.map(|slot| self.slots[slot].clone());
        let steps = Steps::new(qindex, 0, 0);
        let step = steps.ac as f32 / 8.0;
        let lambda = LAMBDA * step * step;
        let references = std::array::from_fn(|i| {
            let repeated = ref_slots[..i].contains(&ref_slots[i]);
            stored[i]
                .as_ref()
                .filter(|_| !task.key && !repeated)
                .map(|s| Reference::new(&s.picture))
        });
        let previous = self
            .previous
            .as_ref()
            .filter(|p| p.shown && !p.key && !task.key);
        let motion = std::array::from_fn(|i| match (&references[i], &stored[i]) {
            (Some(_), Some(s)) => {
                let guesses = self.follow(&source.pyramid, index, s.index);
                source
                    .pyramid
                    .motion(&self.dsp, &s.source.pyramid, &guesses)
            }
            _ => Vec::new(),
        });
        let superblocks = (width.div_ceil(64), height.div_ceil(64));
        let scrolled = std::array::from_fn(|i| match (&references[i], &stored[i]) {
            (Some(_), Some(s)) => (0..superblocks.0 * superblocks.1)
                .map(|sb| {
                    let at = (sb % superblocks.0, sb / superblocks.0);
                    source.lines.moved(&s.source.lines, at)
                })
                .collect(),
            _ => Vec::new(),
        });
        let frame = FrameSetup {
            dsp: &self.dsp,
            source: picture,
            mi_rows: height.div_ceil(8),
            mi_cols: width.div_ceil(8),
            tile_starts: tile_starts(superblocks.0),
            key: task.key,
            compound: header.compound(),
            references,
            sign_bias: [false, false, false, later],
            allow_hp: header.allow_hp,
            previous: previous.map(|p| p.vectors.as_slice()),
            motion,
            scrolled,
            context,
            costs: ModeCosts::new(context, task.key),
            coef_costs: CoefCosts::new(context),
            quant: PlaneQuant::new(steps),
            lambda,
        };
        let mut picture = whole_superblocks(width, height, BORDER);
        let threads = self.settings.threads;
        let Some(rows) = code_rows(&frame, &mut picture, threads, &self.stop) else {
            self.given_up = true;
            return;
        };
        let level = deblock(&frame, &rows, &mut picture, qindex, threads);
        header.filter_level = level;
        let tiles: Vec<Vec<&Recorder>> = (0..frame.tile_starts.len())
            .map(|tile| rows.iter().map(|row| &row.recorders[tile]).collect())
            .collect();
        let after_key = self.previous.as_ref().is_some_and(|p| p.key);
        let coded = write_frame(&header, context, &tiles, after_key);
        let vectors = vectors(&rows, &frame);
        self.contexts[usize::from(header.context)] = coded.context;
        self.previous = Some(Previous {
            vectors,
            shown: task.shown,
            key: task.key,
        });
        extend_reference(&mut picture, (width, height));
        #[cfg(test)]
        self.coded.push((index, picture.clone()));
        let stored = Arc::new(Stored {
            picture,
            source: Arc::clone(source),
            index,
            level: task.level,
        });
        if task.key {
            self.slots = std::array::from_fn(|_| Some(Arc::clone(&stored)));
        } else {
            self.slots[slot] = Some(stored);
        }
        if task.shown {
            self.emit(task.at, task.key, coded.data);
        } else {
            self.hidden.push(coded.data);
        }
    }

    /// The quantiser index of a frame: finer for frames others build on.
    fn quantiser(&self, task: &Task) -> u8 {
        let qindex = self.settings.qindex;
        let factor = if task.key {
            1.05 * exp2(-0.45 * self.stillness(qindex))
        } else {
            FACTORS[task.level]
        };
        scaled_qindex(qindex, factor)
    }

    /// How long the blocks of the queue's first picture stay in view: the
    /// mean log2 of how many pictures show each.
    fn stillness(&self, qindex: u8) -> f32 {
        /// How long the last picture known is taken to stay.
        const BEYOND: f32 = 8.0;
        let Settings { width, height, .. } = self.settings;
        let later: Vec<&Vec<Debt>> = self
            .queue
            .iter()
            .skip(1)
            .take_while(|waiting| !waiting.source.cut)
            .map(|waiting| &waiting.source.debts)
            .collect();
        let blocks = (width.div_ceil(64) * 2, height.div_ceil(64) * 2);
        // A difference this far below the quantiser's step is not coded.
        let step = AC_QUANT[usize::from(qindex)] as f32 / 8.0;
        let taken = seen_again(blocks, &later, BEYOND, 64.0 * 0.3 * step);
        let most = later.len() as f32 + BEYOND;
        let inside = |i: usize| (i % blocks.0) * 32 < width && (i / blocks.0) * 32 < height;
        let (mut sum, mut count) = (0.0, 0.0);
        for (i, (taken, debt)) in taken.iter().zip(&self.queue[0].source.debts).enumerate() {
            if inside(i) {
                sum += log2(1.0 + (taken / debt.detail()).min(most));
                count += 1.0;
            }
        }
        sum / count
    }
}

/// `log2(x)` for a normal positive number. The system's own differs between
/// systems, and the stream must not.
fn log2(x: f32) -> f32 {
    let bits = f64::from(x).to_bits();
    let exponent = (bits >> 52) as i32 - 1023;
    let mantissa = f64::from_bits(bits & ((1 << 52) - 1) | 1023 << 52);
    // ln(m) = 2 atanh((m - 1) / (m + 1)), for m in 1..2.
    let part = (mantissa - 1.0) / (mantissa + 1.0);
    let mut sum = 0.0;
    for n in (0..16).rev() {
        sum = sum * part * part + 1.0 / f64::from(2 * n + 1);
    }
    (f64::from(exponent) + 2.0 * part * sum / std::f64::consts::LN_2) as f32
}

/// `2^x` for a small `x`, the same on every system.
fn exp2(x: f32) -> f32 {
    let whole = x.floor();
    let part = f64::from(x - whole) * std::f64::consts::LN_2;
    let mut sum = 1.0;
    for n in (1..16).rev() {
        sum = 1.0 + sum * part / f64::from(n);
    }
    (sum * f64::from_bits(((1023 + whole as i64) as u64) << 52)) as f32
}

/// Run `work` on up to `threads` threads, this one included, until all return.
/// It must share the work out itself: the system may refuse a thread.
fn on_threads(threads: usize, work: impl Fn() + Sync) {
    std::thread::scope(|scope| {
        for _ in 1..threads {
            if std::thread::Builder::new()
                .spawn_scoped(scope, &work)
                .is_err()
            {
                break;
            }
        }
        work();
    });
}

/// Choose the loop filter's level for a frame coded at `qindex` and apply
/// it; returns the level.
fn deblock(
    frame: &FrameSetup<'_>,
    rows: &[CodedRow],
    picture: &mut Picture,
    qindex: u8,
    threads: usize,
) -> u8 {
    let step = AC_QUANT[usize::from(qindex)];
    // libvpx's level for a quantiser step, as the starting point.
    let guess = ((step * 20723 + 1_015_158) >> 18).clamp(0, 63);
    // Each trial holds a copy of the picture.
    let large = picture.width() * picture.height() > LARGE;
    let threads = if large { 1 } else { threads };
    let source: &Picture = picture;
    let mut tried: Vec<u8> = Vec::new();
    // The least error, then the first tried; its level and picture.
    let best = Mutex::new(None::<((u64, usize), u8, Picture)>);
    let mut run = |levels: &[i32]| -> u8 {
        let first = tried.len();
        for level in levels {
            let level = (*level).clamp(0, 63) as u8;
            if !tried.contains(&level) {
                tried.push(level);
            }
        }
        let next = AtomicUsize::new(first);
        on_threads(threads.min(tried.len() - first), || {
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let Some(&level) = tried.get(at) else {
                    return;
                };
                let (error, picture) = filtered(frame, rows, source, level);
                let mut best = best.lock().expect("no worker panicked");
                if best.as_ref().is_none_or(|(least, ..)| (error, at) < *least) {
                    *best = Some(((error, at), level, picture));
                }
            }
        });
        let best = best.lock().expect("no worker panicked");
        best.as_ref().expect("a level was tried").1
    };
    let found = i32::from(run(&[0, guess / 2, guess, (guess * 3 / 2 + 1).min(63)]));
    let near = (guess / 4).max(1);
    run(&[found - near, found + near]);
    let best = best.into_inner().expect("no worker panicked");
    let (_, level, filtered) = best.expect("a level was tried");
    *picture = filtered;
    level
}

/// The superblock columns where tiles start: as few tiles as VP9 allows.
fn tile_starts(across: usize) -> Vec<usize> {
    let mut log2 = 0;
    while TILE_SUPERBLOCKS << log2 < across {
        log2 += 1;
    }
    (0..1 << log2).map(|tile| (tile * across) >> log2).collect()
}

/// The index whose AC step is nearest `factor` times that of `qindex`.
fn scaled_qindex(qindex: u8, factor: f32) -> u8 {
    let target = AC_QUANT[usize::from(qindex)] as f32 * factor;
    AC_QUANT
        .partition_point(|&step| (step as f32) < target)
        .clamp(1, 255) as u8
}

/// A picture padded to whole superblocks, with `border` luma samples around.
fn whole_superblocks(width: usize, height: usize, border: usize) -> Picture {
    Picture::with_format(
        width.next_multiple_of(64),
        height.next_multiple_of(64),
        ChromaFormat::Yuv420,
        border,
    )
    .expect("the size was checked")
}

/// What coding one superblock row gives.
struct CodedRow {
    /// One per tile column.
    recorders: Vec<Recorder>,
    blocks: Vec<(usize, usize, BlockInfo)>,
}

/// Code every superblock row of a frame on `threads` threads; nothing if
/// told to stop.
fn code_rows(
    frame: &FrameSetup<'_>,
    picture: &mut Picture,
    threads: usize,
    stop: &AtomicBool,
) -> Option<Vec<CodedRow>> {
    let sb_rows = frame.mi_rows.div_ceil(8);
    let sb_cols = frame.mi_cols.div_ceil(8);
    let edges: Vec<OnceLock<Edge>> = (0..sb_rows * sb_cols).map(|_| OnceLock::new()).collect();
    let results: Vec<OnceLock<CodedRow>> = (0..sb_rows).map(|_| OnceLock::new()).collect();
    // Each row writes its own samples.
    let [y, u, v] = picture.planes_mut();
    let split = |plane| -> Vec<(&mut [u8], usize)> { rows_of(plane, sb_rows) };
    let (y, u, v) = (split(y), split(u), split(v));
    let rows: Vec<_> = y
        .into_iter()
        .zip(u)
        .zip(v)
        .map(|((y, u), v)| Mutex::new(Some([y, u, v])))
        .collect();
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            // Rows are taken in order, so the row above is always being
            // coded or done.
            let row = next.fetch_add(1, Ordering::Relaxed);
            if row >= sb_rows {
                return;
            }
            let mut planes = rows[row]
                .lock()
                .expect("no worker panicked")
                .take()
                .expect("each row is coded once");
            let mut coder = RowCoder::new(frame, row);
            let mut recorders = Vec::new();
            let mut blocks = Vec::new();
            for col in 0..sb_cols {
                if stop.load(Ordering::Relaxed) {
                    // Nobody may wait for this row.
                    for edge in &edges[row * sb_cols + col..(row + 1) * sb_cols] {
                        let _ = edge.set(EMPTY_EDGE);
                    }
                    return;
                }
                let above = (row > 0).then(|| edges[(row - 1) * sb_cols + col].wait());
                if frame.tile_starts.contains(&col) {
                    recorders.push(Recorder::default());
                }
                let recorder = recorders.last_mut().expect("a tile starts at 0");
                let edge = coder.superblock(col, above, recorder, &mut blocks);
                coder.store(&mut planes);
                let _ = edges[row * sb_cols + col].set(edge);
            }
            let _ = results[row].set(CodedRow { recorders, blocks });
        }
    };
    on_threads(threads.min(sb_rows), work);
    results.into_iter().map(OnceLock::into_inner).collect()
}

/// Split a plane into superblock rows, each with its stride.
fn rows_of(plane: &mut crate::common::Plane, count: usize) -> Vec<(&mut [u8], usize)> {
    let (width, height, stride) = (plane.width(), plane.height(), plane.stride());
    let mut rest = plane
        .samples_at_mut(0, 0, width, height)
        .expect("the visible area is inside the plane");
    let mut rows = Vec::with_capacity(count);
    for row in 0..count {
        let size = if row + 1 == count {
            rest.len()
        } else {
            height / count * stride
        };
        let (now, later) = rest.split_at_mut(size);
        rows.push((now, stride));
        rest = later;
    }
    rows
}

/// `source` filtered at `level`, and its squared error against the
/// original luma.
fn filtered(
    frame: &FrameSetup<'_>,
    rows: &[CodedRow],
    source: &Picture,
    level: u8,
) -> (u64, Picture) {
    let mut picture = source.clone();
    if level > 0 {
        let filter = LoopFilter {
            level,
            sharpness: 0,
            deltas_enabled: false,
            ..LoopFilter::default()
        };
        let levels = Levels::new(&filter, &Segmentation::default());
        let mut masks = Masks::default().reuse(frame.mi_cols, frame.mi_rows);
        for (mi_row, mi_col, info) in rows.iter().flat_map(|row| &row.blocks) {
            masks.record((*mi_row, *mi_col), info, &levels);
        }
        let grid = BlockGrid {
            blocks: &[],
            grid: &[],
            mi_cols: frame.mi_cols,
        };
        let deblocker = Deblocker::new(&filter);
        for mi_row in (0..frame.mi_rows).step_by(8) {
            deblocker.filter_row(
                frame.dsp.at(crate::common::BitDepth::EIGHT),
                &mut picture,
                (&masks, &grid, &levels),
                mi_row,
            );
        }
    }
    let error = frame.dsp.sse(
        &picture.plane(PlaneIndex::Y).view(),
        &frame.source.plane(PlaneIndex::Y).view(),
    );
    (error, picture)
}

/// The vectors a frame leaves for the next, by 8x8 unit.
fn vectors(rows: &[CodedRow], frame: &FrameSetup<'_>) -> Vec<MvRef> {
    let mut out = vec![MvRef::default(); frame.mi_rows * frame.mi_cols];
    if frame.key {
        return out;
    }
    for &(mi_row, mi_col, ref info) in rows.iter().flat_map(|row| &row.blocks) {
        let mv = MvRef {
            ref_frame: info.ref_frame,
            mv: info.mv,
        };
        for row in mi_row..(mi_row + info.size.height_mi()).min(frame.mi_rows) {
            let end = (mi_col + info.size.width_mi()).min(frame.mi_cols);
            out[row * frame.mi_cols + mi_col..row * frame.mi_cols + end].fill(mv);
        }
    }
    out
}
