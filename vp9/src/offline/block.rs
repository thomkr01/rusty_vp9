//! Coding one superblock: which blocks it splits into, how each is
//! predicted and transformed, chosen by squared error plus the cost of the
//! bits (VP9 §6.4).
//!
//! A block is tried without changing the superblock's state ([`Choice`]);
//! committing a choice writes its reconstruction, contexts and symbols. A
//! square is tried whole, as two rectangles and split; the split commits
//! its parts as it goes, and what lost is cut off again.

use crate::common::PlaneView;
use crate::dsp::{Dsp, Vp9IntraEdges, Vp9IntraMode};

use super::super::block::{
    ALTREF_FRAME, BlockInfo, BlockSize, GOLDEN_FRAME, INTRA_FRAME, LAST_FRAME, MvRef, NO_REF,
    NO_SWITCHABLE_FILTER, Partition, PredMode, RefFrame,
};
use super::bits::{COMP_INTER_SLOT, COMP_REF_SLOT, ModeCosts, Recorder, record_partition};
use super::contexts::{MvSetup, Neighbours, Place, REACH, Window, mode_context, mv_candidates};
use super::motion::{Reference, Search};
use super::quant::{CoefCosts, PlaneQuant, Quantizer};
use super::scroll::OFFERED;
use crate::coeff::Model;
use crate::motion::uses_high_precision;
use crate::probs::FrameContext;
use crate::recon::tx_type;
use crate::recorder;
use crate::tables;
use crate::transform::{TxSize, TxType};
use crate::tree;
use crate::types::{IntraMode, Mv};

const PLANES: [crate::common::PlaneIndex; 3] = crate::common::PlaneIndex::ALL;
/// The reconstruction window: a row above, a column left, and the
/// superblock.
const STRIDE: usize = 80;
const ORIGIN: usize = STRIDE + 16;
/// Side of the prediction buffers.
const SIDE: usize = 64;
/// Candidates fully coded per block.
const FULL_CANDIDATES: usize = 2;
/// How far a candidate's estimate may lie from the best to be fully coded.
const CLOSE: f32 = 1.08;
/// Modes fully coded per block: intra luma in key frames and in others,
/// and per 4x4 block.
const KEY_MODES: usize = 4;
const INTRA_MODES: usize = 2;
const SMALL_MODES: usize = 2;
/// A square with no residual whose error is worth fewer bits than this is
/// not split.
const SKIP_BITS: f32 = 12.0;

/// Everything the blocks of one frame share.
pub(super) struct FrameSetup<'a> {
    pub dsp: &'a Dsp,
    pub source: &'a crate::common::Picture,
    pub mi_rows: usize,
    pub mi_cols: usize,
    /// The superblock columns where tiles start.
    pub tile_starts: Vec<usize>,
    pub key: bool,
    /// Compound prediction may be coded.
    pub compound: bool,
    /// LAST, GOLDEN, ALTREF; `None` where one repeats another.
    pub references: [Option<Reference<'a>>; 3],
    pub sign_bias: [bool; 4],
    pub allow_hp: bool,
    pub previous: Option<&'a [MvRef]>,
    /// A rough vector per superblock and reference.
    pub motion: [Vec<Mv>; 3],
    /// How far down each superblock's text stands in each reference.
    pub scrolled: [Vec<[i32; OFFERED]>; 3],
    pub context: &'a FrameContext,
    pub costs: ModeCosts,
    pub coef_costs: CoefCosts,
    pub quant: PlaneQuant,
    /// Squared error per bit.
    pub lambda: f32,
}

/// The mode-symbol contexts of one block.
#[derive(Debug, Clone, Copy, Default)]
struct Contexts {
    skip: usize,
    tx: usize,
    intra_inter: usize,
    filter: usize,
    compound: usize,
    compound_ref: usize,
    single_ref: [usize; 2],
    mode: usize,
    /// Nearest and near vectors by reference frame (LAST first).
    near: [[Mv; 2]; 3],
    /// Key frames: the luma modes above and left, by 4x4 block (the first
    /// for blocks of 8x8 or more).
    key_modes: [(usize, usize); 4],
}

/// The levels of one plane of a block: transform blocks in raster order,
/// each whole.
struct PlaneLevels {
    levels: Box<[i16; 4096]>,
    eobs: [u16; 256],
}

impl PlaneLevels {
    fn new() -> Self {
        Self {
            levels: Box::new([0; 4096]),
            eobs: [0; 256],
        }
    }
}

/// One way to code a block.
struct Choice {
    info: BlockInfo,
    contexts: Contexts,
    cost: f32,
    planes: [PlaneLevels; 3],
}

impl Choice {
    fn new() -> Self {
        Self {
            info: BlockInfo::default(),
            contexts: Contexts::default(),
            cost: f32::INFINITY,
            planes: std::array::from_fn(|_| PlaneLevels::new()),
        }
    }
}

/// Nonzero-coefficient contexts of the superblock, by plane and 4x4 unit.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct NonZero {
    pub above: [[u8; 16]; 3],
    pub left: [[u8; 16]; 3],
}

impl NonZero {
    fn context(&self, plane: usize, (x, y): (usize, usize), units: usize) -> usize {
        usize::from(self.above[plane][x..x + units].iter().any(|&v| v != 0))
            + usize::from(self.left[plane][y..y + units].iter().any(|&v| v != 0))
    }

    /// Note a transform block at (`x`, `y`); units beyond the frame
    /// (`inside`: how many are in it) stay zero.
    fn set(
        &mut self,
        plane: usize,
        (x, y): (usize, usize),
        units: usize,
        inside: (usize, usize),
        coded: bool,
    ) {
        for i in 0..units {
            self.above[plane][x + i] = u8::from(coded && i < inside.0);
            self.left[plane][y + i] = u8::from(coded && i < inside.1);
        }
    }

    fn clear(&mut self, place: &Place) {
        for plane in 0..3 {
            let shift = usize::from(plane > 0);
            let (x, y) = ((place.col * 2) >> shift, (place.row * 2) >> shift);
            let (w, h) = (
                (place.size.width_mi() * 2) >> shift,
                (place.size.height_mi() * 2) >> shift,
            );
            self.above[plane][x..x + w].fill(0);
            self.left[plane][y..y + h].fill(0);
        }
    }
}

/// A coded step of the superblock, in bitstream order.
#[derive(Clone, Copy)]
#[allow(clippy::large_enum_variant, reason = "nearly all steps are blocks")]
enum Event {
    Partition {
        ctx: usize,
        edges: (bool, bool),
        partition: Partition,
    },
    Block {
        place: Place,
        info: BlockInfo,
        contexts: Contexts,
        /// Where its end-of-block positions and levels start.
        eobs: usize,
        levels: usize,
    },
}

/// What a superblock leaves for the one below it.
pub(super) struct Edge {
    /// Its last sample row in each plane.
    pub samples: [[u8; 64]; 3],
    pub nonzero: [[u8; 16]; 3],
    pub partition: [u8; 8],
    /// Its last three rows of units.
    pub units: [[Option<BlockInfo>; 8]; REACH],
}

/// What a superblock leaves that was not coded.
pub(super) const EMPTY_EDGE: Edge = Edge {
    samples: [[0; 64]; 3],
    nonzero: [[0; 16]; 3],
    partition: [0; 8],
    units: [[None; 8]; REACH],
};

/// Contexts that trying a block changes and giving up restores.
#[derive(Clone, Copy)]
struct State {
    nonzero: NonZero,
    above_partition: [u8; 8],
    left_partition: [u8; 8],
    events: usize,
    eobs: usize,
    levels: usize,
}

/// One inter candidate after the first, cheap comparison.
#[derive(Clone, Copy)]
struct Candidate {
    refs: [RefFrame; 2],
    mode: PredMode,
    mv: [Mv; 2],
    /// Bits of the references, mode and vectors.
    bits: f32,
    /// Transformed difference plus the bits' weight.
    estimate: f32,
    /// Its luma prediction in the pool.
    buffer: usize,
}

/// A block of samples, [`SIDE`] apart.
type Buffer = Vec<u8>;

fn buffer() -> Buffer {
    vec![0; SIDE * SIDE]
}

const PRESENT: &str = "choices are only taken while one is committed";

fn swap(work: &mut Box<Choice>, slot: &mut Option<Box<Choice>>) {
    std::mem::swap(work, slot.as_mut().expect(PRESENT));
}

/// Codes the superblocks of one row, left to right.
pub(super) struct RowCoder<'a> {
    frame: &'a FrameSetup<'a>,
    quantizer: Quantizer,
    /// Reconstruction windows ([`STRIDE`], [`ORIGIN`]).
    recon: [Vec<u8>; 3],
    window: Window,
    state: State,
    /// Contexts at the superblock's start, which its symbols replay.
    start: NonZero,
    sb_mi_row: usize,
    sb_mi_col: usize,
    /// Where the tile starts.
    tile_mi_col: usize,
    events: Vec<Event>,
    eobs: Vec<u16>,
    levels: Vec<i16>,
    /// Best and tried choices of each square size, for up to two blocks.
    best: Vec<[Option<Box<Choice>>; 2]>,
    tried: Vec<[Option<Box<Choice>>; 2]>,
    /// The cheapest choice of the block being tried.
    work: Box<Choice>,
    /// Levels of the transform size being tried, and of the candidate's
    /// best size so far.
    trial: [PlaneLevels; 3],
    kept: [PlaneLevels; 3],
    pool: Vec<Buffer>,
    chroma: [Buffer; 2],
    scratch: Buffer,
    /// The vectors found for the enclosing blocks, by reference.
    found: [[Mv; 3]; 5],
    /// The references to try, and those among the last block's best.
    only: [bool; 3],
    narrowed: [bool; 3],
    /// The largest square tried whole.
    largest: u8,
    /// The square around the rectangle being tried is best intra.
    intra: bool,
}

impl<'a> RowCoder<'a> {
    pub(super) fn new(frame: &'a FrameSetup<'a>, sb_row: usize) -> Self {
        let choices = || {
            (0..4)
                .map(|_| [(); 2].map(|()| Some(Box::new(Choice::new()))))
                .collect::<Vec<_>>()
        };
        Self {
            frame,
            quantizer: Quantizer::new(),
            only: [true; 3],
            narrowed: [true; 3],
            intra: true,
            largest: 3,
            recon: std::array::from_fn(|_| vec![0; STRIDE * (SIDE + 1)]),
            window: Window::new(),
            state: State {
                nonzero: NonZero::default(),
                above_partition: [0; 8],
                left_partition: [0; 8],
                events: 0,
                eobs: 0,
                levels: 0,
            },
            start: NonZero::default(),
            sb_mi_row: sb_row * 8,
            sb_mi_col: 0,
            tile_mi_col: 0,
            events: Vec::new(),
            eobs: Vec::new(),
            levels: Vec::new(),
            best: choices(),
            tried: choices(),
            work: Box::new(Choice::new()),
            trial: std::array::from_fn(|_| PlaneLevels::new()),
            kept: std::array::from_fn(|_| PlaneLevels::new()),
            pool: (0..FULL_CANDIDATES + 1).map(|_| buffer()).collect(),
            chroma: [buffer(), buffer()],
            scratch: buffer(),
            found: [[Mv::ZERO; 3]; 5],
        }
    }

    /// Code superblock `sb_col`, given what the one above left, and record
    /// its symbols. Blocks go to `blocks` with their place, for the loop
    /// filter and later frames.
    pub(super) fn superblock(
        &mut self,
        sb_col: usize,
        above: Option<&Edge>,
        recorder: &mut Recorder,
        blocks: &mut Vec<(usize, usize, BlockInfo)>,
    ) -> Edge {
        self.enter(sb_col, above);
        self.largest = self.likely_level();
        self.search(3, (0, 0));
        self.record(recorder, blocks);
        self.edge()
    }

    /// The largest square worth trying whole: that of the blocks around the
    /// superblock.
    fn likely_level(&self) -> u8 {
        let around = (0..8).flat_map(|i| [(-1, i), (i, -1)]);
        let mut largest = 0;
        let mut known = 0;
        for info in around.filter_map(|(row, col)| self.window.at(row, col)) {
            let size = info.size;
            let level = size.width_mi().max(size.height_mi()).ilog2() as u8;
            largest = largest.max(level);
            known += 1;
        }
        if known < 16 {
            return 3;
        }
        largest
    }

    fn enter(&mut self, sb_col: usize, above: Option<&Edge>) {
        self.sb_mi_col = sb_col * 8;
        let tile_start = self.frame.tile_starts.contains(&sb_col);
        if tile_start {
            // Nothing left of a tile is known to it.
            self.tile_mi_col = self.sb_mi_col;
            self.window = Window::new();
            self.state.nonzero.left = [[0; 16]; 3];
            self.state.left_partition = [0; 8];
        } else {
            for (plane, recon) in self.recon.iter_mut().enumerate() {
                let side = SIDE >> usize::from(plane > 0);
                for row in 0..=side {
                    let left = row * STRIDE + 15;
                    recon[left] = recon[left + side];
                }
            }
            self.window.advance();
        }
        for (r, row) in (0..REACH).zip(-(REACH as isize)..) {
            for col in 0..8 {
                let unit = above.and_then(|edge| edge.units[r][col]);
                self.window.set(row, col as isize, unit);
            }
        }
        self.state.nonzero.above = above.map_or([[0; 16]; 3], |edge| edge.nonzero);
        self.state.above_partition = above.map_or([0; 8], |edge| edge.partition);
        if let Some(edge) = above {
            for (plane, recon) in self.recon.iter_mut().enumerate() {
                let side = SIDE >> usize::from(plane > 0);
                recon[16..16 + side].copy_from_slice(&edge.samples[plane][..side]);
            }
        }
        (self.state.events, self.state.eobs, self.state.levels) = (0, 0, 0);
        self.events.clear();
        self.eobs.clear();
        self.levels.clear();
        self.start = self.state.nonzero;
    }

    fn edge(&self) -> Edge {
        Edge {
            samples: std::array::from_fn(|plane| {
                let side = SIDE >> usize::from(plane > 0);
                let mut row = [0; 64];
                row[..side].copy_from_slice(&self.recon[plane][side * STRIDE + 16..][..side]);
                row
            }),
            nonzero: self.state.nonzero.above,
            partition: self.state.above_partition,
            units: std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    self.window
                        .at((8 - REACH + r) as isize, c as isize)
                        .copied()
                })
            }),
        }
    }

    /// Copy the superblock's reconstruction into its row of the picture
    /// (`planes`: the row's samples and stride).
    pub(super) fn store(&self, planes: &mut [(&mut [u8], usize); 3]) {
        for (plane, (samples, stride)) in planes.iter_mut().enumerate() {
            let shift = usize::from(plane > 0);
            let side = SIDE >> shift;
            let x = (self.sb_mi_col * 8) >> shift;
            for row in 0..side {
                samples[row * *stride + x..][..side]
                    .copy_from_slice(&self.recon[plane][ORIGIN + row * STRIDE..][..side]);
            }
        }
    }

    /// 8x8 units of the superblock inside the frame, down and across.
    fn limits(&self) -> (usize, usize) {
        (
            (self.frame.mi_rows - self.sb_mi_row).min(8),
            (self.frame.mi_cols - self.sb_mi_col).min(8),
        )
    }

    fn place(&self, at: (usize, usize), size: BlockSize) -> Place {
        Place::new(
            at,
            (self.sb_mi_row, self.sb_mi_col),
            size,
            (self.frame.mi_rows, self.frame.mi_cols),
        )
    }

    fn save(&mut self) -> State {
        self.state.events = self.events.len();
        self.state.eobs = self.eobs.len();
        self.state.levels = self.levels.len();
        self.state
    }

    fn restore(&mut self, state: &State) {
        self.state = *state;
        self.events.truncate(state.events);
        self.eobs.truncate(state.eobs);
        self.levels.truncate(state.levels);
    }

    /// Code the square of `8 << level` samples at unit (`row`, `col`) the
    /// cheapest way found; returns its cost.
    fn search(&mut self, level: u8, (row, col): (usize, usize)) -> f32 {
        let limits = self.limits();
        if row >= limits.0 || col >= limits.1 {
            return 0.0;
        }
        let size = BlockSize::square(level);
        let try_whole = level <= self.largest;
        let half = (1usize << level) >> 1;
        let has_rows = row + half < limits.0;
        let has_cols = col + half < limits.1;
        let above = (self.state.above_partition[col] >> level) & 1;
        let left = (self.state.left_partition[row] >> level) & 1;
        let ctx = usize::from(left * 2 + above) + usize::from(level) * 4;
        let lambda = self.frame.lambda;
        let costs = &self.frame.costs;
        let partition_cost = |partition: Partition| {
            let edge = &costs.partition_edge[ctx];
            let split = usize::from(partition == Partition::Split);
            lambda
                * match (has_rows, has_cols) {
                    (true, true) => costs.partition[ctx][partition as usize],
                    (false, true) => edge[0][split],
                    (true, false) => edge[1][split],
                    (false, false) => 0.0,
                }
        };
        let start = self.save();
        let index = usize::from(level);
        self.found[index] = self.found[index + 1];
        let mut best = (f32::INFINITY, Partition::Split);
        if has_rows && has_cols && try_whole {
            let place = self.place((row, col), size);
            let cost = self.evaluate(&place) + partition_cost(Partition::None);
            swap(&mut self.work, &mut self.best[index][0]);
            best = (cost, Partition::None);
            // A block that needs no residual gains nothing by splitting
            // when all of its error is worth only a few bits.
            let whole = self.best[index][0].as_ref().expect(PRESENT);
            if whole.info.skip && whole.cost < lambda * SKIP_BITS {
                self.settle(level, (row, col), (ctx, (has_rows, has_cols)), best.1);
                return cost;
            }
        }
        self.intra = true;
        if has_rows && has_cols && try_whole {
            let whole = self.best[index][0].as_ref().expect(PRESENT);
            self.intra = !whole.info.is_inter();
        }
        // Rectangles use the references that did well for the square.
        if has_rows && has_cols && self.narrowed.contains(&true) {
            self.only = self.narrowed;
        }
        let shapes = [
            (Partition::Horizontal, has_cols, has_rows, (half, 0)),
            (Partition::Vertical, has_rows, has_cols, (0, half)),
        ];
        for (partition, possible, second, (dr, dc)) in shapes {
            if !possible || level == 0 || !try_whole {
                continue;
            }
            let part = size.subsize(partition);
            let place = self.place((row, col), part);
            let mut cost = partition_cost(partition) + self.evaluate(&place);
            swap(&mut self.work, &mut self.tried[index][0]);
            if second && cost < best.0 {
                let first = self.tried[index][0].take().expect(PRESENT);
                self.commit(&place, &first);
                self.tried[index][0] = Some(first);
                let place = self.place((row + dr, col + dc), part);
                cost += self.evaluate(&place);
                swap(&mut self.work, &mut self.tried[index][1]);
                self.restore(&start);
            }
            if cost < best.0 {
                best = (cost, partition);
                let (best, tried) = (&mut self.best[index], &mut self.tried[index]);
                std::mem::swap(best, tried);
            }
        }
        self.only = [true; 3];
        if level == 0 {
            // Text: a mode for every 4x4, or for halves.
            let whole = self.best[0][0].as_ref().expect(PRESENT);
            if !(whole.info.is_inter() && whole.info.skip) {
                for partition in [Partition::Split, Partition::Horizontal, Partition::Vertical] {
                    // Halves help only where quarters did.
                    if partition != Partition::Split && best.1 == Partition::None {
                        break;
                    }
                    let place = self.place((row, col), size.subsize(partition));
                    let bits = partition_cost(partition);
                    let cost = bits + self.evaluate_small(&place, best.0 - bits);
                    if cost < best.0 {
                        best = (cost, partition);
                        swap(&mut self.work, &mut self.best[0][0]);
                    }
                }
            }
        }
        if level > 0 {
            let mut cost = partition_cost(Partition::Split);
            self.events.push(Event::Partition {
                ctx,
                edges: (has_rows, has_cols),
                partition: Partition::Split,
            });
            for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
                cost += self.search(level - 1, (row + dr, col + dc));
                if cost >= best.0 {
                    break;
                }
            }
            if cost < best.0 {
                return cost;
            }
            self.restore(&start);
        }
        self.settle(level, (row, col), (ctx, (has_rows, has_cols)), best.1);
        best.0
    }

    /// Commit the best unsplit choice of a square.
    fn settle(
        &mut self,
        level: u8,
        (row, col): (usize, usize),
        (ctx, edges): (usize, (bool, bool)),
        partition: Partition,
    ) {
        let half = (1usize << level) >> 1;
        self.events.push(Event::Partition {
            ctx,
            edges,
            partition,
        });
        let size = BlockSize::square(level).subsize(partition);
        let places: &[(usize, usize)] = match partition {
            Partition::Horizontal if edges.0 && level > 0 => &[(0, 0), (half, 0)],
            Partition::Vertical if edges.1 && level > 0 => &[(0, 0), (0, half)],
            _ => &[(0, 0)],
        };
        let index = usize::from(level);
        for (i, (dr, dc)) in places.iter().enumerate() {
            let place = self.place((row + dr, col + dc), size);
            let choice = self.best[index][i].take().expect(PRESENT);
            debug_assert_eq!(choice.info.size, size);
            self.commit(&place, &choice);
            self.best[index][i] = Some(choice);
        }
    }

    fn contexts(&self, place: &Place) -> (Contexts, MvSetup<'a>) {
        let frame = self.frame;
        let setup = MvSetup {
            sign_bias: frame.sign_bias,
            previous: frame
                .previous
                .map(|mvs| &mvs[place.mi_row * frame.mi_cols + place.mi_col]),
            allow_hp: frame.allow_hp,
        };
        let near = Neighbours::new(&self.window, place);
        let max = place.size.max_tx();
        let mut contexts = Contexts {
            skip: near.skip(),
            tx: near.tx_size(max),
            ..Contexts::default()
        };
        if frame.key {
            let (above, left) = near.key_modes(&BlockInfo::default(), 0);
            contexts.key_modes[0] = (above as usize, left as usize);
        } else {
            contexts.intra_inter = near.intra_inter();
            contexts.filter = near.filter();
            contexts.compound = near.compound();
            contexts.compound_ref = near.compound_ref();
            contexts.single_ref = [near.single_ref_first(), near.single_ref_second()];
            contexts.mode = mode_context(&self.window, place);
            for reference in LAST_FRAME..=ALTREF_FRAME {
                let index = reference as usize - 1;
                if frame.references[index].is_some() {
                    contexts.near[index] = mv_candidates(&self.window, place, &setup, reference);
                }
            }
        }
        (contexts, setup)
    }

    /// Find the best way to code the block at `place` into `self.work`.
    fn evaluate(&mut self, place: &Place) -> f32 {
        let (contexts, _) = self.contexts(place);
        self.work.contexts = contexts;
        self.work.cost = f32::INFINITY;
        let mut estimate = f32::INFINITY;
        if !self.frame.key {
            estimate = self.evaluate_inter(place, &contexts);
        }
        let rectangle = place.size.width_mi() != place.size.height_mi();
        let skip_intra = !self.frame.key && rectangle && !self.intra;
        if !skip_intra
            && !(self.work.info.skip && self.work.cost < f32::INFINITY && self.work.info.is_inter())
        {
            self.evaluate_intra(place, &contexts, estimate);
        }
        self.work.cost
    }

    fn source(&self, plane: usize, place: &Place, (w, h): (usize, usize)) -> PlaneView<'a> {
        let view = self.frame.source.plane(PLANES[plane]).view();
        let shift = usize::from(plane > 0);
        view.sub_view(
            (place.mi_col * 8) >> shift,
            (place.mi_row * 8) >> shift,
            w,
            h,
        )
        .expect("the source covers whole superblocks")
    }

    /// Bits of naming references `refs`.
    fn reference_bits(&self, contexts: &Contexts, refs: [RefFrame; 2]) -> f32 {
        let costs = &self.frame.costs;
        let compound = refs[1] > INTRA_FRAME;
        let select = if self.frame.compound {
            costs.comp_inter[contexts.compound][usize::from(compound)]
        } else {
            0.0
        };
        select
            + if compound {
                costs.comp_ref[contexts.compound_ref][usize::from(refs[0] == GOLDEN_FRAME)]
            } else {
                let [first, second] = contexts.single_ref;
                let not_last = usize::from(refs[0] != LAST_FRAME);
                costs.single_ref[first][0][not_last]
                    + if not_last == 1 {
                        costs.single_ref[second][1][usize::from(refs[0] == ALTREF_FRAME)]
                    } else {
                        0.0
                    }
            }
    }

    /// Predict luma of `refs` and `mv` into `out`.
    fn predict_luma(
        &self,
        place: &Place,
        refs: [RefFrame; 2],
        mv: [Mv; 2],
        filter: u8,
        out: &mut [u8],
    ) {
        self.predict_plane(0, place, refs, mv, filter, (out, SIDE));
    }

    fn predict_plane(
        &self,
        plane: usize,
        place: &Place,
        refs: [RefFrame; 2],
        mv: [Mv; 2],
        filter: u8,
        (out, stride): (&mut [u8], usize),
    ) {
        let shift = usize::from(plane > 0);
        let at = ((place.mi_col * 8) >> shift, (place.mi_row * 8) >> shift);
        let size = (
            (place.size.width_mi() * 8) >> shift,
            (place.size.height_mi() * 8) >> shift,
        );
        for (i, &reference) in refs.iter().filter(|&&r| r > INTRA_FRAME).enumerate() {
            self.frame.references[reference as usize - 1]
                .as_ref()
                .expect("only present references are tried")
                .predict(
                    self.frame.dsp,
                    plane,
                    at,
                    size,
                    (mv[i], filter),
                    (out, stride),
                    i == 1,
                );
        }
    }

    /// Try inter prediction; returns the best cheap estimate.
    #[allow(clippy::too_many_lines, reason = "one pass over the candidates")]
    fn evaluate_inter(&mut self, place: &Place, contexts: &Contexts) -> f32 {
        let frame = self.frame;
        let (width, height) = (place.size.width_mi() * 8, place.size.height_mi() * 8);
        let size = crate::dsp::BlockSize::new(width, height).expect("a block size");
        let source = self.source(0, place, (width, height));
        let lambda_sad = frame.lambda.sqrt();
        let mode_costs = &frame.costs.inter_mode[contexts.mode];
        let mut top: Vec<Candidate> = Vec::with_capacity(FULL_CANDIDATES + 1);
        let mut spare: Vec<usize> = (0..FULL_CANDIDATES + 1).collect();
        let mut pool = std::mem::take(&mut self.pool);
        let mut consider = |this: &Self,
                            pool: &mut Vec<Buffer>,
                            refs: [RefFrame; 2],
                            mode: PredMode,
                            mv: [Mv; 2],
                            bits: f32|
         -> f32 {
            let slot = spare.pop().expect("one buffer is always spare");
            this.predict_luma(place, refs, mv, 0, &mut pool[slot][..]);
            let view = PlaneView::new(&pool[slot][..], SIDE, width, height).expect("a block");
            let distance = frame.dsp.satd(size, &source, &view) as f32;
            let estimate = distance + lambda_sad * bits;
            let candidate = Candidate {
                refs,
                mode,
                mv,
                bits,
                estimate,
                buffer: slot,
            };
            // Kept in order, best first.
            let at = top.partition_point(|c| c.estimate <= estimate);
            top.insert(at, candidate);
            if top.len() > FULL_CANDIDATES {
                spare.push(top.pop().expect("just inserted").buffer);
            }
            estimate
        };
        let only = self.only;
        let present = |reference: RefFrame| {
            only[reference as usize - 1] && frame.references[reference as usize - 1].is_some()
        };
        let singles = [LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME];
        let mut news = [None; 3];
        let sb = (place.mi_row / 8) * frame.mi_cols.div_ceil(8) + place.mi_col / 8;
        let level = usize::from(place.size.width_log2().max(place.size.height_log2())) - 1;
        for reference in singles.into_iter().filter(|&r| present(r)) {
            let index = reference as usize - 1;
            let refs = [reference, NO_REF];
            let reference_bits = self.reference_bits(contexts, refs);
            let [nearest, near] = contexts.near[index];
            let modes = [
                (PredMode::ZeroMv, Mv::ZERO),
                (PredMode::NearestMv, nearest),
                (PredMode::NearMv, near),
            ];
            let mode_bits = |mode: PredMode| mode_costs[inter_index(mode)];
            let mut best = (f32::INFINITY, Mv::ZERO);
            for (i, &(mode, mv)) in modes.iter().enumerate() {
                // The same vector under a cheaper name says the same.
                let repeated = modes.iter().enumerate().any(|(j, &(other, other_mv))| {
                    j != i && other_mv == mv && (mode_bits(other), j) < (mode_bits(mode), i)
                });
                if repeated {
                    continue;
                }
                let bits = reference_bits + mode_bits(mode);
                let estimate = consider(self, &mut pool, refs, mode, [mv, Mv::ZERO], bits);
                if estimate < best.0 {
                    best = (estimate, mv);
                }
            }
            let reference_view = frame.references[index].as_ref().expect("present");
            let search = Search {
                dsp: frame.dsp,
                costs: &frame.costs,
                size,
                source,
                reference: reference_view,
                place,
                base: nearest,
                eighths: frame.allow_hp && uses_high_precision(nearest),
                lambda_sad,
                lambda: frame.lambda,
            };
            let scrolled = frame.scrolled[index][sb].map(|by| Mv {
                row: by * 8,
                col: 0,
            });
            let starts = [
                best.1,
                self.found[level][index],
                frame.motion[index][sb],
                near,
                scrolled[0],
                scrolled[1],
            ];
            let mv = search.run(&starts);
            self.found[level][index] = mv;
            news[index] = Some(mv);
            if ![Mv::ZERO, nearest, near].contains(&mv) {
                let bits = reference_bits + mode_bits(PredMode::NewMv) + search.bits(mv);
                consider(self, &mut pool, refs, PredMode::NewMv, [mv, Mv::ZERO], bits);
            }
        }
        if frame.compound {
            let future = ALTREF_FRAME as usize - 1;
            for reference in [LAST_FRAME, GOLDEN_FRAME] {
                if !(present(reference) && present(ALTREF_FRAME)) {
                    continue;
                }
                let index = reference as usize - 1;
                let refs = [reference, ALTREF_FRAME];
                let reference_bits = self.reference_bits(contexts, refs);
                let (a, b) = (contexts.near[index], contexts.near[future]);
                let mut tried: Vec<[Mv; 2]> = Vec::with_capacity(4);
                for (mode, mv) in [
                    (PredMode::NearestMv, [a[0], b[0]]),
                    (PredMode::NearMv, [a[1], b[1]]),
                    (PredMode::ZeroMv, [Mv::ZERO; 2]),
                ] {
                    if tried.contains(&mv) {
                        continue;
                    }
                    tried.push(mv);
                    let bits = reference_bits + mode_costs[inter_index(mode)];
                    consider(self, &mut pool, refs, mode, mv, bits);
                }
                if let (Some(first), Some(second)) = (news[index], news[future])
                    && !tried.contains(&[first, second])
                {
                    let vector_bits = |mv: Mv, base: Mv| {
                        frame.costs.mv.cost(
                            mv.row - base.row,
                            mv.col - base.col,
                            frame.allow_hp && uses_high_precision(base),
                        )
                    };
                    let bits = reference_bits
                        + mode_costs[inter_index(PredMode::NewMv)]
                        + vector_bits(first, a[0])
                        + vector_bits(second, b[0]);
                    let mv = [first, second];
                    consider(self, &mut pool, refs, PredMode::NewMv, mv, bits);
                }
            }
        }
        self.narrowed = [false; 3];
        let best = top.first().map_or(f32::INFINITY, |c| c.estimate);
        for (rank, candidate) in top.iter().enumerate() {
            if rank > 0 && candidate.estimate > best * CLOSE + lambda_sad * 2.0 {
                break;
            }
            for reference in candidate.refs {
                if reference > INTRA_FRAME {
                    self.narrowed[reference as usize - 1] = true;
                }
            }
            self.code_inter(place, contexts, candidate, &mut pool);
        }
        self.pool = pool;
        best
    }

    /// Choose the filter and transform size of an inter candidate and keep
    /// it in `self.work` if it is the cheapest so far.
    fn code_inter(
        &mut self,
        place: &Place,
        contexts: &Contexts,
        candidate: &Candidate,
        pool: &mut [Buffer],
    ) {
        let frame = self.frame;
        let costs = &frame.costs;
        let lambda = frame.lambda;
        let (width, height) = (place.size.width_mi() * 8, place.size.height_mi() * 8);
        let filter_costs = &costs.filter[contexts.filter];
        let refs = 1 + usize::from(candidate.refs[1] > INTRA_FRAME);
        let fraction = |mask: i32| {
            candidate.mv[..refs]
                .iter()
                .any(|mv| (mv.row | mv.col) & mask != 0)
        };
        let mut filter = 0u8;
        if fraction(7) {
            let size = crate::dsp::BlockSize::new(width, height).expect("a block size");
            let source = self.source(0, place, (width, height));
            let lambda_sad = lambda.sqrt();
            let mut best = candidate.estimate + lambda_sad * (filter_costs[0] - candidate.bits);
            for other in 1..3u8 {
                let mut scratch = std::mem::take(&mut self.scratch);
                self.predict_luma(place, candidate.refs, candidate.mv, other, &mut scratch[..]);
                let view = PlaneView::new(&scratch[..], SIDE, width, height).expect("a block");
                let estimate = frame.dsp.satd(size, &source, &view) as f32
                    + lambda_sad * filter_costs[usize::from(other)];
                if estimate < best {
                    (best, filter) = (estimate, other);
                    std::mem::swap(&mut scratch, &mut pool[candidate.buffer]);
                }
                self.scratch = scratch;
            }
        } else {
            // Whole luma samples: the cheapest name will do.
            for other in 1..3 {
                if filter_costs[usize::from(other)] < filter_costs[usize::from(filter)] {
                    filter = other;
                }
            }
        }
        let mode_bits = candidate.bits
            + filter_costs[usize::from(filter)]
            + costs.intra_inter[contexts.intra_inter][1];
        let max_tx = place.size.max_tx();
        let skip_bits = &costs.skip[contexts.skip];
        let tx_bits = |tx: TxSize| costs.tx[max_tx as usize - 1][contexts.tx][tx as usize];

        // Luma at each transform size.
        let mut best: Option<(TxSize, f32, f32, bool)> = None;
        let mut zero_sse;
        let mut tx = max_tx;
        let mut best_cost = f32::INFINITY;
        // Later candidates start at the size that was best before.
        let info = &self.work.info;
        if self.work.cost < f32::INFINITY && !info.skip {
            tx = info.tx_size;
        }
        loop {
            let (bits, sse, zero, coded) =
                self.code_plane(0, place, tx, &pool[candidate.buffer][..], best_cost);
            zero_sse = zero;
            let bits = bits + tx_bits(tx);
            let cost = sse + lambda * bits;
            if cost < best_cost {
                best_cost = cost;
                best = Some((tx, bits, sse, coded));
                std::mem::swap(&mut self.trial[0], &mut self.kept[0]);
            } else {
                break;
            }
            if !coded || tx == TxSize::Tx4 {
                break;
            }
            tx = TxSize::from_log2(tx.log2() - 1);
        }
        let (tx, luma_bits, luma_sse, luma_coded) = best.expect("one size is always tried");
        let uv_tx = place.size.uv_tx(tx, (1, 1));
        let mut chroma = std::mem::take(&mut self.chroma);
        let (mut bits, mut sse, mut coded) = (luma_bits, luma_sse, luma_coded);
        // Chroma cannot make up for luma that costs too much already.
        if (luma_sse + lambda * luma_bits).min(zero_sse) + lambda * mode_bits >= self.work.cost {
            self.chroma = chroma;
            return;
        }
        for plane in 1..3 {
            let out = &mut chroma[plane - 1][..];
            self.predict_plane(
                plane,
                place,
                candidate.refs,
                candidate.mv,
                filter,
                (out, SIDE),
            );
            let (b, s, z, c) =
                self.code_plane(plane, place, uv_tx, &chroma[plane - 1][..], f32::INFINITY);
            std::mem::swap(&mut self.trial[plane], &mut self.kept[plane]);
            bits += b;
            sse += s;
            zero_sse += z;
            coded |= c;
        }
        self.chroma = chroma;
        let whole = sse + lambda * (bits + mode_bits + skip_bits[0]);
        let skipped = zero_sse + lambda * (mode_bits + skip_bits[1]);
        let skip = !coded || skipped <= whole;
        let cost = if skip { skipped } else { whole };
        if cost < self.work.cost {
            self.work.cost = cost;
            self.work.info = BlockInfo {
                size: place.size,
                skip,
                tx_size: if skip { max_tx } else { tx },
                ref_frame: candidate.refs,
                mode: candidate.mode,
                filter,
                mv: candidate.mv,
                ..BlockInfo::default()
            };
            std::mem::swap(&mut self.kept, &mut self.work.planes);
        }
    }

    /// Transform and quantise the residual of an inter block's plane from
    /// its prediction into `self.trial`: bits, squared error, squared error
    /// without coefficients, and whether any was coded.
    fn code_plane(
        &mut self,
        plane: usize,
        place: &Place,
        tx: TxSize,
        prediction: &[u8],
        limit: f32,
    ) -> (f32, f32, f32, bool) {
        let frame = self.frame;
        let shift = usize::from(plane > 0);
        let (inside_w, inside_h) = place.units_inside(shift);
        let units = tx.units();
        let side = tx.side();
        let across = ((place.size.width_mi() * 2) >> shift) / units;
        let (x0, y0) = ((place.col * 2) >> shift, (place.row * 2) >> shift);
        let source = frame.source.plane(PLANES[plane]).view();
        let (sx, sy) = ((place.mi_col * 8) >> shift, (place.mi_row * 8) >> shift);
        let size = crate::dsp::BlockSize::new(side, side).expect("a block size");
        let model = Model::of(PLANES[plane], tx, TxType::DctDct, true);
        let mut nonzero = self.state.nonzero;
        let (mut bits, mut sse, mut zero_sse, mut coded) = (0.0, 0.0, 0.0, false);
        for row in (0..inside_h).step_by(units) {
            for col in (0..inside_w).step_by(units) {
                let index = row / units * across + col / units;
                let from = source
                    .sub_view(sx + col * 4, sy + row * 4, side, side)
                    .expect("the source covers whole superblocks");
                let view = PlaneView::new(&prediction[(row * SIDE + col) * 4..], SIDE, side, side)
                    .expect("the prediction covers the block");
                frame
                    .dsp
                    .residual(size, &from, &view, &mut self.quantizer.residual[..], side);
                let at = (x0 + col, y0 + row);
                let cost = self.quantizer.code(
                    frame.dsp,
                    (&frame.coef_costs, &frame.quant),
                    model,
                    nonzero.context(plane, at, units),
                    frame.lambda,
                    &mut self.trial[plane].levels[index * tx.area()..],
                );
                self.trial[plane].eobs[index] = cost.eob;
                let any = cost.eob > 0;
                nonzero.set(plane, at, units, (inside_w - col, inside_h - row), any);
                bits += cost.bits;
                sse += cost.sse;
                zero_sse += cost.zero_sse;
                coded |= any;
            }
            if sse + frame.lambda * bits > limit {
                return (bits, f32::INFINITY, f32::INFINITY, true);
            }
        }
        (bits, sse, zero_sse, coded)
    }

    /// Try the intra modes; `inter` is inter prediction's best estimate.
    fn evaluate_intra(&mut self, place: &Place, contexts: &Contexts, inter: f32) {
        let frame = self.frame;
        let costs = &frame.costs;
        let lambda = frame.lambda;
        let lambda_sad = lambda.sqrt();
        let y_costs = if frame.key {
            let (above, left) = contexts.key_modes[0];
            &costs.key_y_mode[above][left]
        } else {
            &costs.y_mode[place.size.size_group()]
        };
        let max_tx = place.size.max_tx();
        // Rank the luma modes on the source's own samples.
        self.show_source(0, place);
        let rank_tx = max_tx.min(TxSize::Tx16);
        let mut ranked = IntraMode::ALL.map(|mode| (f32::INFINITY, mode));
        // The commonest first: when they are far off, so are the others.
        ranked.sort_by_key(|&(_, mode)| {
            !matches!(
                mode,
                IntraMode::Dc | IntraMode::V | IntraMode::H | IntraMode::Tm
            )
        });
        let mut least = f32::INFINITY;
        for (tried, (estimate, mode)) in ranked.iter_mut().enumerate() {
            if tried == 4 && least > inter * 1.25 {
                return;
            }
            let distance = self.intra_distance(0, place, rank_tx, *mode);
            *estimate = distance + lambda_sad * y_costs[*mode as usize];
            least = least.min(*estimate);
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        if ranked[0].0 > inter * 1.2 {
            return;
        }
        let count = if frame.key { KEY_MODES } else { INTRA_MODES };
        let fixed_bits = if frame.key {
            0.0
        } else {
            costs.intra_inter[contexts.intra_inter][0]
        };
        let limit = ranked[0].0 * 1.3 + lambda_sad * 2.0;
        // (mode, size, cost, bits, squared error, any coefficient)
        let mut best: Option<(IntraMode, TxSize, f32)> = None;
        let mut any = false;
        for &(estimate, mode) in ranked.iter().take(count) {
            if estimate > limit {
                break;
            }
            let mut tx = max_tx;
            let mut mode_best = f32::INFINITY;
            loop {
                let limit = mode_best.min(best.map_or(self.work.cost, |b| b.2));
                let (bits, sse, coded) = self.code_intra_plane(0, place, tx, mode, limit);
                let bits = bits
                    + y_costs[mode as usize]
                    + costs.tx[max_tx as usize - 1][contexts.tx][tx as usize];
                let cost = sse + lambda * bits;
                if cost < best.map_or(f32::INFINITY, |b| b.2) {
                    best = Some((mode, tx, cost));
                    any = coded;
                    std::mem::swap(&mut self.trial[0], &mut self.kept[0]);
                }
                if cost >= mode_best || tx == TxSize::Tx4 {
                    break;
                }
                mode_best = cost;
                tx = TxSize::from_log2(tx.log2() - 1);
            }
        }
        let (mode, tx, luma_cost) = match best {
            Some(best) => best,
            None => return,
        };
        let mut cost = luma_cost + lambda * fixed_bits;
        if cost >= self.work.cost {
            return;
        }
        let (chroma_cost, uv_mode, chroma_any) =
            self.evaluate_chroma(place, mode, place.size.uv_tx(tx, (1, 1)));
        any |= chroma_any;
        cost += chroma_cost + lambda * costs.skip[contexts.skip][usize::from(!any)];
        if cost < self.work.cost {
            self.work.cost = cost;
            self.work.info = BlockInfo {
                size: place.size,
                skip: !any,
                tx_size: tx,
                ref_frame: [INTRA_FRAME, NO_REF],
                mode: PredMode::Intra(mode),
                sub_modes: [PredMode::Intra(mode); 4],
                uv_mode,
                filter: NO_SWITCHABLE_FILTER,
                ..BlockInfo::default()
            };
            std::mem::swap(&mut self.kept, &mut self.work.planes);
        }
    }

    /// Code the chroma of an intra block with luma `mode` into `self.kept`:
    /// cost, mode and whether any level was coded.
    fn evaluate_chroma(
        &mut self,
        place: &Place,
        mode: IntraMode,
        uv_tx: TxSize,
    ) -> (f32, IntraMode, bool) {
        let lambda = self.frame.lambda;
        let uv_costs = &self.frame.costs.uv_mode[mode as usize];
        self.show_source(1, place);
        self.show_source(2, place);
        let mut ranked = IntraMode::ALL.map(|uv| {
            let distance =
                self.intra_distance(1, place, uv_tx, uv) + self.intra_distance(2, place, uv_tx, uv);
            (distance + lambda.sqrt() * uv_costs[uv as usize], uv)
        });
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best = (f32::INFINITY, IntraMode::Dc, false);
        for &(_, uv) in ranked.iter().take(2) {
            let (bits1, sse1, coded1) = self.code_intra_plane(1, place, uv_tx, uv, best.0);
            let (bits2, sse2, coded2) = self.code_intra_plane(2, place, uv_tx, uv, best.0);
            let total = sse1 + sse2 + lambda * (bits1 + bits2 + uv_costs[uv as usize]);
            if total < best.0 {
                best = (total, uv, coded1 || coded2);
                for plane in 1..3 {
                    std::mem::swap(&mut self.trial[plane], &mut self.kept[plane]);
                }
            }
        }
        best
    }

    /// Try an intra block of less than 8x8 at `place` into `self.work`;
    /// returns its cost, or infinity once that exceeds `limit`.
    fn evaluate_small(&mut self, place: &Place, limit: f32) -> f32 {
        let frame = self.frame;
        let (costs, lambda) = (&frame.costs, frame.lambda);
        let (mut contexts, _) = self.contexts(place);
        let (across, down) = (place.size.width_4x4(), place.size.height_4x4());
        let mut info = BlockInfo {
            size: place.size,
            tx_size: TxSize::Tx4,
            ref_frame: [INTRA_FRAME, NO_REF],
            filter: NO_SWITCHABLE_FILTER,
            ..BlockInfo::default()
        };
        let mut cost = if frame.key {
            0.0
        } else {
            lambda * costs.intra_inter[contexts.intra_inter][0]
        };
        let mut nonzero = self.state.nonzero;
        let mut any = false;
        for part in (0..4).filter(|b| (b & 1) % across == 0 && (b >> 1) % down == 0) {
            let units: &[usize] = match (across, down) {
                (1, 1) => &[part],
                (2, _) => &[part, part + 1],
                _ => &[part, part + 2],
            };
            let mode_costs = if frame.key {
                let near = Neighbours::new(&self.window, place);
                let (above, left) = near.key_modes(&info, part);
                contexts.key_modes[part] = (above as usize, left as usize);
                &costs.key_y_mode[above as usize][left as usize]
            } else {
                &costs.y_mode[0]
            };
            // Rank on the source's samples inside the part.
            let mut ranked = [(0.0, IntraMode::Dc); 10];
            for (entry, mode) in ranked.iter_mut().zip(IntraMode::ALL) {
                let mut distance = 0;
                for &unit in units {
                    distance += self.small_distance(place, unit, mode);
                    if units.len() > 1 {
                        self.put_source(place, unit);
                    }
                }
                let bits = mode_costs[mode as usize];
                *entry = (distance as f32 + lambda.sqrt() * bits, mode);
            }
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut best = (f32::INFINITY, IntraMode::Dc, false, nonzero);
            let mut last = IntraMode::Dc;
            for &(_, mode) in &ranked[..SMALL_MODES] {
                let mut after = nonzero;
                let (bits, sse, coded) = self.code_small(place, units, mode, &mut after);
                last = mode;
                let total = sse + lambda * (bits + mode_costs[mode as usize]);
                if total < best.0 {
                    best = (total, mode, coded, after);
                }
            }
            if best.1 != last {
                let mut after = nonzero;
                self.code_small(place, units, best.1, &mut after);
            }
            cost += best.0;
            if cost >= limit {
                return f32::INFINITY;
            }
            any |= best.2;
            nonzero = best.3;
            for &unit in units {
                info.sub_modes[unit] = PredMode::Intra(best.1);
            }
        }
        std::mem::swap(&mut self.trial[0], &mut self.kept[0]);
        info.mode = info.sub_modes[3];
        let (chroma_cost, uv_mode, chroma_any) =
            self.evaluate_chroma(place, info.mode.intra(), TxSize::Tx4);
        any |= chroma_any;
        cost += chroma_cost + lambda * costs.skip[contexts.skip][usize::from(!any)];
        info.uv_mode = uv_mode;
        info.skip = !any;
        self.work.cost = cost;
        self.work.info = info;
        self.work.contexts = contexts;
        std::mem::swap(&mut self.kept, &mut self.work.planes);
        cost
    }

    /// The source of 4x4 block `unit` (0..4) of the 8x8 block at `place`.
    fn small_source(&self, place: &Place, unit: usize) -> PlaneView<'a> {
        let view = self.frame.source.plane(PLANES[0]).view();
        let (x, y) = ((unit & 1) * 4, (unit >> 1) * 4);
        view.sub_view(place.mi_col * 8 + x, place.mi_row * 8 + y, 4, 4)
            .expect("the source covers whole superblocks")
    }

    fn put_source(&mut self, place: &Place, unit: usize) {
        let source = self.small_source(place, unit);
        let at =
            ORIGIN + (place.row * STRIDE + place.col) * 8 + ((unit >> 1) * STRIDE + (unit & 1)) * 4;
        for (row, line) in source.rows().enumerate() {
            self.recon[0][at + row * STRIDE..][..4].copy_from_slice(&line[..4]);
        }
    }

    fn small_distance(&self, place: &Place, unit: usize, mode: IntraMode) -> u32 {
        let mut prediction = [0; 16];
        let at = (unit & 1, unit >> 1);
        self.predict_intra(0, place, at, TxSize::Tx4, mode, &mut prediction);
        let view = PlaneView::new(&prediction, 4, 4, 4).expect("packed");
        let size = crate::dsp::BlockSize::new(4, 4).expect("a block size");
        self.frame
            .dsp
            .satd(size, &self.small_source(place, unit), &view)
    }

    /// Code 4x4 blocks `units` with `mode` into `self.trial` and the
    /// reconstruction: bits, squared error and whether any was coded.
    fn code_small(
        &mut self,
        place: &Place,
        units: &[usize],
        mode: IntraMode,
        nonzero: &mut NonZero,
    ) -> (f32, f32, bool) {
        let frame = self.frame;
        let tx = TxSize::Tx4;
        let size = crate::dsp::BlockSize::new(4, 4).expect("a block size");
        let ty = tx_type(PLANES[0], Some(mode), tx, false);
        let model = Model::of(PLANES[0], tx, ty, false);
        let mut total = (0.0, 0.0, false);
        for &unit in units {
            let (col, row) = (unit & 1, unit >> 1);
            let mut prediction = [0; 16];
            self.predict_intra(0, place, (col, row), tx, mode, &mut prediction);
            let view = PlaneView::new(&prediction, 4, 4, 4).expect("packed");
            let from = self.small_source(place, unit);
            frame
                .dsp
                .residual(size, &from, &view, &mut self.quantizer.residual[..], 4);
            let at = (place.col * 2 + col, place.row * 2 + row);
            let levels = &mut self.trial[0].levels[unit * 16..][..16];
            let cost = self.quantizer.code(
                frame.dsp,
                (&frame.coef_costs, &frame.quant),
                model,
                nonzero.context(0, at, 1),
                frame.lambda,
                levels,
            );
            self.trial[0].eobs[unit] = cost.eob;
            nonzero.set(0, at, 1, (1, 1), cost.eob > 0);
            let dst = &mut self.recon[0][ORIGIN + (at.1 * STRIDE + at.0) * 4..];
            put(&prediction, 4, dst);
            if cost.eob > 0 {
                self.quantizer.reconstruct(
                    frame.dsp,
                    &frame.quant,
                    (tx, ty),
                    (levels, usize::from(cost.eob)),
                    (dst, STRIDE),
                );
            }
            total.0 += cost.bits;
            total.1 += cost.sse;
            total.2 |= cost.eob > 0;
        }
        total
    }

    /// Put the block's source samples where its reconstruction will be, so
    /// that modes can be ranked without coding.
    fn show_source(&mut self, plane: usize, place: &Place) {
        let shift = usize::from(plane > 0);
        let size = (
            (place.size.width_mi() * 8) >> shift,
            (place.size.height_mi() * 8) >> shift,
        );
        let source = self.source(plane, place, size);
        let origin = ORIGIN + (((place.row * STRIDE + place.col) * 8) >> shift);
        for (row, line) in source.rows().enumerate() {
            self.recon[plane][origin + row * STRIDE..][..size.0].copy_from_slice(&line[..size.0]);
        }
    }

    /// Transformed difference of intra `mode` over the block's plane.
    fn intra_distance(&mut self, plane: usize, place: &Place, tx: TxSize, mode: IntraMode) -> f32 {
        let shift = usize::from(plane > 0);
        let (inside_w, inside_h) = place.units_inside(shift);
        let side = tx.side();
        let size = crate::dsp::BlockSize::new(side, side).expect("a block size");
        let mut total = 0;
        let mut prediction = [0; 1024];
        for row in (0..inside_h).step_by(tx.units()) {
            for col in (0..inside_w).step_by(tx.units()) {
                self.predict_intra(plane, place, (col, row), tx, mode, &mut prediction);
                let from = self
                    .frame
                    .source
                    .plane(PLANES[plane])
                    .view()
                    .sub_view(
                        ((place.mi_col * 8) >> shift) + col * 4,
                        ((place.mi_row * 8) >> shift) + row * 4,
                        side,
                        side,
                    )
                    .expect("the source covers whole superblocks");
                let view = PlaneView::new(&prediction, side, side, side).expect("packed");
                total += self.frame.dsp.satd(size, &from, &view);
            }
        }
        total as f32
    }

    /// Predict the transform block at 4x4 unit (`col`, `row`) of the block
    /// from the reconstruction window (the decoder's `predict_intra`).
    fn predict_intra(
        &self,
        plane: usize,
        place: &Place,
        (col, row): (usize, usize),
        tx: TxSize,
        mode: IntraMode,
        out: &mut [u8],
    ) {
        let shift = usize::from(plane > 0);
        let side = tx.side();
        let (x, y) = (
            ((place.mi_col * 8) >> shift) + col * 4,
            ((place.mi_row * 8) >> shift) + row * 4,
        );
        let frame_w = (self.frame.mi_cols * 8) >> shift;
        let frame_h = (self.frame.mi_rows * 8) >> shift;
        let block_units = (place.size.width_mi() * 2) >> shift;
        let has_above = row > 0 || place.mi_row > 0;
        let has_left = col > 0 || place.mi_col > self.tile_mi_col;
        let recon = &self.recon[plane];
        let at =
            ORIGIN + (((place.row * STRIDE + place.col) * 8) >> shift) + (row * STRIDE + col) * 4;
        let mut edges = Vp9IntraEdges {
            above: [127; 65],
            left: [129; 32],
            has_above,
            has_left,
        };
        if has_above {
            let above = &recon[at - STRIDE..];
            let count = if side == 4 && col + 1 < block_units {
                8
            } else {
                side
            };
            let inside = (x + count).min(frame_w) - x;
            edges.above[1..=inside].copy_from_slice(&above[..inside]);
            edges.above[1 + inside..=count].fill(above[inside - 1]);
            let last = edges.above[side];
            edges.above[1 + count..=2 * side].fill(last);
            edges.above[0] = if has_left {
                recon[at - STRIDE - 1]
            } else {
                129
            };
        }
        if has_left {
            let last = frame_h - 1 - y;
            for (i, sample) in edges.left[..side].iter_mut().enumerate() {
                *sample = recon[at - 1 + i.min(last) * STRIDE];
            }
        }
        self.frame
            .dsp
            .vp9_intra_predict(Vp9IntraMode::ALL[mode as usize], side, &edges, out);
    }

    /// Code a plane of an intra block into `self.trial`, reconstructing as
    /// it goes: bits, squared error, and whether any level was coded.
    fn code_intra_plane(
        &mut self,
        plane: usize,
        place: &Place,
        tx: TxSize,
        mode: IntraMode,
        limit: f32,
    ) -> (f32, f32, bool) {
        let frame = self.frame;
        let shift = usize::from(plane > 0);
        let (inside_w, inside_h) = place.units_inside(shift);
        let (units, side) = (tx.units(), tx.side());
        let across = ((place.size.width_mi() * 2) >> shift) / units;
        let (x0, y0) = ((place.col * 2) >> shift, (place.row * 2) >> shift);
        let source = frame.source.plane(PLANES[plane]).view();
        let (sx, sy) = ((place.mi_col * 8) >> shift, (place.mi_row * 8) >> shift);
        let size = crate::dsp::BlockSize::new(side, side).expect("a block size");
        let ty = tx_type(PLANES[plane], Some(mode), tx, false);
        let model = Model::of(PLANES[plane], tx, ty, false);
        let mut nonzero = self.state.nonzero;
        let (mut bits, mut sse, mut coded) = (0.0, 0.0, false);
        let mut prediction = [0; 1024];
        for row in (0..inside_h).step_by(units) {
            for col in (0..inside_w).step_by(units) {
                let index = row / units * across + col / units;
                self.predict_intra(plane, place, (col, row), tx, mode, &mut prediction);
                let from = source
                    .sub_view(sx + col * 4, sy + row * 4, side, side)
                    .expect("the source covers whole superblocks");
                let view = PlaneView::new(&prediction, side, side, side).expect("packed");
                frame
                    .dsp
                    .residual(size, &from, &view, &mut self.quantizer.residual[..], side);
                let at = (x0 + col, y0 + row);
                let levels = &mut self.trial[plane].levels[index * tx.area()..][..tx.area()];
                let cost = self.quantizer.code(
                    frame.dsp,
                    (&frame.coef_costs, &frame.quant),
                    model,
                    nonzero.context(plane, at, units),
                    frame.lambda,
                    levels,
                );
                self.trial[plane].eobs[index] = cost.eob;
                let any = cost.eob > 0;
                nonzero.set(plane, at, units, (inside_w - col, inside_h - row), any);
                let dst = &mut self.recon[plane][ORIGIN + (at.1 * STRIDE + at.0) * 4..];
                put(&prediction, side, dst);
                if any {
                    self.quantizer.reconstruct(
                        frame.dsp,
                        &frame.quant,
                        (tx, ty),
                        (levels, usize::from(cost.eob)),
                        (dst, STRIDE),
                    );
                }
                bits += cost.bits;
                sse += cost.sse;
                coded |= any;
            }
            if sse + frame.lambda * bits > limit {
                return (bits, f32::INFINITY, true);
            }
        }
        (bits, sse, coded)
    }

    /// Make `choice` part of the superblock: its samples, contexts and
    /// symbols.
    fn commit(&mut self, place: &Place, choice: &Choice) {
        let frame = self.frame;
        let info = &choice.info;
        let event = Event::Block {
            place: *place,
            info: *info,
            contexts: choice.contexts,
            eobs: self.eobs.len(),
            levels: self.levels.len(),
        };
        self.events.push(event);
        let mut prediction = [0; 1024];
        #[allow(clippy::needless_range_loop)]
        for plane in 0..3 {
            let shift = usize::from(plane > 0);
            if info.is_inter() {
                let origin = ORIGIN + (((place.row * STRIDE + place.col) * 8) >> shift);
                let mut recon = std::mem::take(&mut self.recon[plane]);
                self.predict_plane(
                    plane,
                    place,
                    info.ref_frame,
                    info.mv,
                    info.filter,
                    (&mut recon[origin..], STRIDE),
                );
                self.recon[plane] = recon;
                if info.skip {
                    continue;
                }
            }
            let tx = if plane == 0 {
                info.tx_size
            } else {
                info.size.uv_tx(info.tx_size, (1, 1))
            };
            let (inside_w, inside_h) = place.units_inside(shift);
            let units = tx.units();
            let across = ((place.size.width_mi() * 2) >> shift) / units;
            let (x0, y0) = ((place.col * 2) >> shift, (place.row * 2) >> shift);
            let planes = &choice.planes[plane];
            for row in (0..inside_h).step_by(units) {
                for col in (0..inside_w).step_by(units) {
                    let at = (x0 + col, y0 + row);
                    let mode = intra_mode(info, plane, (col, row));
                    let ty = tx_type(PLANES[plane], mode, tx, false);
                    if let Some(mode) = mode {
                        self.predict_intra(plane, place, (col, row), tx, mode, &mut prediction);
                    }
                    let dst = &mut self.recon[plane][ORIGIN + (at.1 * STRIDE + at.0) * 4..];
                    if mode.is_some() {
                        put(&prediction, tx.side(), dst);
                    }
                    if info.skip {
                        continue;
                    }
                    let index = row / units * across + col / units;
                    let eob = planes.eobs[index];
                    self.eobs.push(eob);
                    if eob > 0 {
                        let levels = &planes.levels[index * tx.area()..][..tx.area()];
                        self.levels.extend_from_slice(levels);
                        self.quantizer.reconstruct(
                            frame.dsp,
                            &frame.quant,
                            (tx, ty),
                            (levels, usize::from(eob)),
                            (dst, STRIDE),
                        );
                    }
                    let inside = (inside_w - col, inside_h - row);
                    self.state.nonzero.set(plane, at, units, inside, eob > 0);
                }
            }
        }
        if info.skip {
            self.state.nonzero.clear(place);
        }
        self.window
            .fill((place.row, place.col), info, self.limits());
        let (above, left) = info.size.partition_context();
        let (w, h) = (info.size.width_mi(), info.size.height_mi());
        self.state.above_partition[place.col..place.col + w].fill(above);
        self.state.left_partition[place.row..place.row + h].fill(left);
    }

    /// Record the superblock's symbols in bitstream order.
    fn record(&mut self, recorder: &mut Recorder, blocks: &mut Vec<(usize, usize, BlockInfo)>) {
        let key = self.frame.key;
        let mut nonzero = self.start;
        for &event in &self.events {
            match event {
                Event::Partition {
                    ctx,
                    edges,
                    partition,
                } => record_partition(recorder, ctx, key, edges, partition),
                Event::Block {
                    place,
                    info,
                    contexts,
                    eobs,
                    levels,
                } => {
                    blocks.push((place.mi_row, place.mi_col, info));
                    self.record_modes(recorder, &info, &contexts);
                    if info.skip {
                        nonzero.clear(&place);
                        continue;
                    }
                    record_levels(
                        &mut self.quantizer,
                        recorder,
                        (&place, &info),
                        &mut nonzero,
                        &self.eobs[eobs..],
                        &self.levels[levels..],
                    );
                }
            }
        }
    }

    fn record_modes(&self, recorder: &mut Recorder, info: &BlockInfo, contexts: &Contexts) {
        let frame = self.frame;
        let skip = usize::from(info.skip);
        recorder.counts.skip[contexts.skip][skip] += 1;
        recorder.mode(recorder::skip_slot(contexts.skip), info.skip);
        let inter = info.is_inter();
        if !frame.key {
            let ctx = contexts.intra_inter;
            recorder.counts.intra_inter[ctx][usize::from(inter)] += 1;
            recorder.mode(recorder::intra_inter_slot(ctx), inter);
        }
        let max = info.size.max_tx();
        if !info.size.is_sub8x8() && !(info.skip && inter) {
            recorder.counts.count_tx(max, contexts.tx, info.tx_size);
            let slot = recorder::tx_slot(max, contexts.tx);
            for node in 0..=(info.tx_size as usize).min(max as usize - 1) {
                recorder.mode(slot + node, node < info.tx_size as usize);
            }
        }
        if !inter {
            let (across, down) = if info.size.is_sub8x8() {
                (info.size.width_4x4(), info.size.height_4x4())
            } else {
                (2, 2)
            };
            let group = info.size.size_group();
            for part in (0..4).filter(|b| (b & 1) % across == 0 && (b >> 1) % down == 0) {
                let y = info.sub_modes[part].intra() as usize;
                if frame.key {
                    let (above, left) = contexts.key_modes[part];
                    recorder.fixed_tree(tree::INTRA_MODE, &tables::KF_Y_MODE[above][left], y);
                } else {
                    recorder.counts.y_mode[group][y] += 1;
                    recorder.tree(tree::INTRA_MODE, recorder::y_mode_slot(group), y);
                }
            }
            let (y, uv) = (info.mode.intra() as usize, info.uv_mode as usize);
            if frame.key {
                recorder.fixed_tree(tree::INTRA_MODE, &tables::KF_UV_MODE[y], uv);
            } else {
                recorder.counts.uv_mode[y][uv] += 1;
                recorder.fixed_tree(tree::INTRA_MODE, &frame.context.uv_mode[y], uv);
            }
            return;
        }
        let compound = info.is_compound();
        if frame.compound {
            let ctx = contexts.compound;
            recorder.counts.comp_inter[ctx][usize::from(compound)] += 1;
            recorder.mode(COMP_INTER_SLOT + ctx, compound);
        }
        if compound {
            let golden = info.ref_frame[0] == GOLDEN_FRAME;
            let ctx = contexts.compound_ref;
            recorder.counts.comp_ref[ctx][usize::from(golden)] += 1;
            recorder.mode(COMP_REF_SLOT + ctx, golden);
        } else {
            let [first, second] = contexts.single_ref;
            let not_last = info.ref_frame[0] != LAST_FRAME;
            recorder.counts.single_ref[first][0][usize::from(not_last)] += 1;
            recorder.mode(recorder::single_ref_slot(first, 0), not_last);
            if not_last {
                let future = info.ref_frame[0] == ALTREF_FRAME;
                recorder.counts.single_ref[second][1][usize::from(future)] += 1;
                recorder.mode(recorder::single_ref_slot(second, 1), future);
            }
        }
        let mode = inter_index(info.mode);
        recorder.counts.inter_mode[contexts.mode][mode] += 1;
        let slot = recorder::inter_mode_slot(contexts.mode);
        recorder.tree(tree::INTER_MODE, slot, mode);
        let filter = usize::from(info.filter);
        recorder.counts.switchable_interp[contexts.filter][filter] += 1;
        let slot = recorder::switchable_interp_slot(contexts.filter);
        recorder.tree(tree::SWITCHABLE_INTERP, slot, filter);
        if info.mode == PredMode::NewMv {
            for r in 0..1 + usize::from(compound) {
                let base = contexts.near[info.ref_frame[r] as usize - 1][0];
                crate::motion::encode(
                    &mut recorder.symbols,
                    info.mv[r].row - base.row,
                    info.mv[r].col - base.col,
                    frame.context,
                    &mut recorder.counts,
                    frame.allow_hp && uses_high_precision(base),
                )
                .expect("searched vectors can be coded");
            }
        }
    }
}

/// Copy a packed prediction into the reconstruction window.
fn put(prediction: &[u8], side: usize, dst: &mut [u8]) {
    for (line, row) in prediction
        .chunks(side)
        .take(side)
        .zip(dst.chunks_mut(STRIDE))
    {
        row[..side].copy_from_slice(line);
    }
}

/// The intra mode of the transform block at 4x4 unit (`col`, `row`).
fn intra_mode(info: &BlockInfo, plane: usize, (col, row): (usize, usize)) -> Option<IntraMode> {
    if info.is_inter() {
        None
    } else if plane > 0 {
        Some(info.uv_mode)
    } else if info.size.is_sub8x8() {
        Some(info.sub_modes[row * 2 + col].intra())
    } else {
        Some(info.mode.intra())
    }
}

fn record_levels(
    quantizer: &mut Quantizer,
    recorder: &mut Recorder,
    (place, info): (&Place, &BlockInfo),
    nonzero: &mut NonZero,
    eobs: &[u16],
    mut levels: &[i16],
) {
    let mut eobs = eobs.iter();
    #[allow(clippy::needless_range_loop)]
    for plane in 0..3 {
        let shift = usize::from(plane > 0);
        let tx = if plane == 0 {
            info.tx_size
        } else {
            info.size.uv_tx(info.tx_size, (1, 1))
        };
        let units = tx.units();
        let (inside_w, inside_h) = place.units_inside(shift);
        let (x0, y0) = ((place.col * 2) >> shift, (place.row * 2) >> shift);
        for row in (0..inside_h).step_by(units) {
            for col in (0..inside_w).step_by(units) {
                let at = (x0 + col, y0 + row);
                let eob = usize::from(*eobs.next().expect("one per transform block"));
                let mode = intra_mode(info, plane, (col, row));
                let ty = tx_type(PLANES[plane], mode, tx, false);
                let model = Model::of(PLANES[plane], tx, ty, info.is_inter());
                let initial = nonzero.context(plane, at, units);
                quantizer.record(recorder, model, (levels, eob), initial);
                if eob > 0 {
                    levels = &levels[tx.area()..];
                }
                let inside = (inside_w - col, inside_h - row);
                nonzero.set(plane, at, units, inside, eob > 0);
            }
        }
    }
}

/// The leaf of `vp9_inter_mode_tree` for a mode (NEAREST, NEAR, ZERO, NEW).
fn inter_index(mode: PredMode) -> usize {
    match mode {
        PredMode::NearestMv | PredMode::Intra(_) => 0,
        PredMode::NearMv => 1,
        PredMode::ZeroMv => 2,
        PredMode::NewMv => 3,
    }
}
