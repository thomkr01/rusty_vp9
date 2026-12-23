//! What a frame codes, and how it is written: recorded symbols (written
//! once the frame's forward probability updates are known), their counts,
//! and the frame headers with hidden frames and compound prediction
//! (VP9 §6.2, §6.3).

use crate::common::{BitWriter, ColourInfo};

use super::super::block::{Partition, REFS_PER_FRAME};
use crate::bool_coder::{BitSink, BoolWriter};
use crate::coeff::PIVOT_NODE;
use crate::probs::{CoefUpdates, Counts, FrameContext, choose_mode_updates};
use crate::recorder::{
    self, COEF_MODELS, INTER_MODE_SLOT, INTRA_INTER_SLOT, MODE_SLOTS, MV_HP_BASE_SLOT,
    MV_JOINT_SLOT, MV_UPDATE_LITERAL_BITS, PIVOT_NODES, SKIP_SLOT, SWITCHABLE_INTERP_SLOT,
};
use crate::subexp::write_update;
use crate::tables::{self, BandProbs};
use crate::tree::{Tree, bit_cost};

/// Mode slots of the compressed header that `crate::recorder` has no
/// number for: compound prediction.
pub(super) const COMP_INTER_SLOT: usize = MODE_SLOTS;
pub(super) const COMP_REF_SLOT: usize = COMP_INTER_SLOT + 5;
/// Coefficient nodes: per model nodes 0 and 1, the pivot and its tail.
const COEF_SLOT: usize = COMP_REF_SLOT + 5;
const COEF_NODES: usize = 2 + PIVOT_NODES;
/// Bits of a fixed probability (the slot's offset is the probability).
const FIXED_SLOT: usize = COEF_SLOT + COEF_MODELS * COEF_NODES;
const SLOTS: usize = FIXED_SLOT + 256;
const _: () = assert!(SLOTS < 1 << 15);

/// The symbols of one superblock row, as `slot << 1 | bit`, and what they
/// add to the frame's counts.
#[derive(Default)]
pub(super) struct Recorder {
    pub symbols: Symbols,
    pub counts: Counts,
}

#[derive(Default)]
pub(super) struct Symbols(Vec<u16>);

impl Symbols {
    fn push(&mut self, slot: usize, bit: bool) {
        self.0.push((slot << 1) as u16 | u16::from(bit));
    }
}

impl Recorder {
    fn push(&mut self, slot: usize, bit: bool) {
        self.symbols.push(slot, bit);
    }

    pub(super) fn mode(&mut self, slot: usize, bit: bool) {
        self.push(slot, bit);
    }

    pub(super) fn tree(&mut self, tree: &Tree, slot: usize, value: usize) {
        for &(node, bit) in tree.path(value) {
            self.push(slot + usize::from(node), bit);
        }
    }

    /// A symbol whose probabilities are never updated.
    pub(super) fn fixed_tree(&mut self, tree: &Tree, probs: &[u8], value: usize) {
        for &(node, bit) in tree.path(value) {
            self.push(FIXED_SLOT + usize::from(probs[usize::from(node)]), bit);
        }
    }

    pub(super) fn fixed(&mut self, bit: bool, prob: u8) {
        self.push(FIXED_SLOT + usize::from(prob), bit);
    }

    /// Node `node` of coefficient model `model` (0 "more", 1 "nonzero",
    /// 2 the pivot, 3.. its Pareto tail).
    pub(super) fn coef(&mut self, model: usize, node: usize, bit: bool) {
        self.push(COEF_SLOT + model * COEF_NODES + node, bit);
    }
}

/// Lets `crate::motion::encode` write into the recording.
impl BitSink for Symbols {
    fn write(&mut self, bit: bool, prob: u8) {
        self.push(FIXED_SLOT + usize::from(prob), bit);
    }
    fn write_mode(&mut self, bit: bool, _prob: u8, slot: usize) {
        self.push(slot, bit);
    }
}

/// `into += from` for every count.
pub(super) fn add_counts(into: &mut Counts, from: &Counts) {
    fn add(into: &mut [u32], from: &[u32]) {
        for (a, b) in into.iter_mut().zip(from) {
            *a += b;
        }
    }
    let coef = into.coef.iter_mut().zip(from.coef.iter());
    for (a, b) in coef.flat_map(|(a, b)| a.iter_mut().zip(b)) {
        for (a, b) in a.iter_mut().zip(b) {
            for (a, b) in a.iter_mut().flatten().zip(b.iter().flatten()) {
                add(&mut a.tokens, &b.tokens);
                a.eob_branch += b.eob_branch;
            }
        }
    }
    add(into.skip.as_flattened_mut(), from.skip.as_flattened());
    add(
        into.intra_inter.as_flattened_mut(),
        from.intra_inter.as_flattened(),
    );
    add(
        into.single_ref.as_flattened_mut().as_flattened_mut(),
        from.single_ref.as_flattened().as_flattened(),
    );
    add(
        into.comp_inter.as_flattened_mut(),
        from.comp_inter.as_flattened(),
    );
    add(
        into.comp_ref.as_flattened_mut(),
        from.comp_ref.as_flattened(),
    );
    add(
        into.inter_mode.as_flattened_mut(),
        from.inter_mode.as_flattened(),
    );
    add(into.y_mode.as_flattened_mut(), from.y_mode.as_flattened());
    add(into.uv_mode.as_flattened_mut(), from.uv_mode.as_flattened());
    add(
        into.partition.as_flattened_mut(),
        from.partition.as_flattened(),
    );
    add(into.tx8.as_flattened_mut(), from.tx8.as_flattened());
    add(into.tx16.as_flattened_mut(), from.tx16.as_flattened());
    add(into.tx32.as_flattened_mut(), from.tx32.as_flattened());
    add(
        into.switchable_interp.as_flattened_mut(),
        from.switchable_interp.as_flattened(),
    );
    add(&mut into.mv_joints, &from.mv_joints);
    for (a, b) in into.mv.iter_mut().zip(&from.mv) {
        add(&mut a.sign, &b.sign);
        add(&mut a.classes, &b.classes);
        add(&mut a.class0, &b.class0);
        add(a.bits.as_flattened_mut(), b.bits.as_flattened());
        add(a.class0_fp.as_flattened_mut(), b.class0_fp.as_flattened());
        add(&mut a.fp, &b.fp);
        add(&mut a.class0_hp, &b.class0_hp);
        add(&mut a.hp, &b.hp);
    }
}

/// The uncompressed header's fields that differ from frame to frame.
#[derive(Debug, Clone, Copy)]
pub(super) struct Header {
    pub key: bool,
    pub show: bool,
    pub width: usize,
    pub height: usize,
    pub ref_slots: [u8; REFS_PER_FRAME],
    /// `ref_frame_sign_bias` of LAST, GOLDEN, ALTREF.
    pub sign_bias: [bool; REFS_PER_FRAME],
    pub refresh: u8,
    pub context: u8,
    pub qindex: u8,
    pub chroma_delta_q: i8,
    pub filter_level: u8,
    pub sharpness: u8,
    pub allow_hp: bool,
    pub colour: ColourInfo,
}

impl Header {
    /// Whether compound prediction may be coded: ALTREF lies on the other
    /// side in time.
    pub(super) fn compound(&self) -> bool {
        !self.key && self.sign_bias == [false, false, true]
    }

    fn write(&self, compressed: usize) -> Vec<u8> {
        let mut bits = BitWriter::new();
        bits.put_bits(crate::superframe::FRAME_MARKER, 2);
        bits.put_bits(0, 2); // profile 0
        bits.put_bit(false); // show_existing_frame
        bits.put_bit(!self.key);
        bits.put_bit(self.show);
        bits.put_bit(false); // error_resilient_mode
        if self.key {
            bits.put_bits(crate::superframe::SYNC_CODE, 24);
            bits.put_bits(colour_space(self.colour), 3);
            bits.put_bit(self.colour.full_range);
            bits.put_bits(self.width as u32 - 1, 16);
            bits.put_bits(self.height as u32 - 1, 16);
            bits.put_bit(false); // render size equals frame size
        } else {
            if !self.show {
                bits.put_bit(false); // intra_only
            }
            bits.put_bits(0, 2); // reset_frame_context: none
            bits.put_bits(u32::from(self.refresh), 8);
            for (&slot, &bias) in self.ref_slots.iter().zip(&self.sign_bias) {
                bits.put_bits(u32::from(slot), 3);
                bits.put_bit(bias);
            }
            bits.put_bit(true); // the size of LAST
            bits.put_bit(false); // render size equals frame size
            bits.put_bit(self.allow_hp);
            bits.put_bit(true); // is_filter_switchable
        }
        bits.put_bit(true); // refresh_frame_context
        bits.put_bit(false); // frame_parallel_decoding_mode
        bits.put_bits(u32::from(self.context), 2);
        bits.put_bits(u32::from(self.filter_level), 6);
        bits.put_bits(u32::from(self.sharpness), 3);
        bits.put_bit(false); // mode_ref_delta_enabled
        bits.put_bits(u32::from(self.qindex), 8);
        bits.put_bit(false); // delta_q_y_dc
        for _ in 0..2 {
            // delta_q_uv_dc, delta_q_uv_ac
            let delta = self.chroma_delta_q;
            bits.put_bit(delta != 0);
            if delta != 0 {
                bits.put_bits(u32::from(delta.unsigned_abs()), 4);
                bits.put_bit(delta < 0);
            }
        }
        bits.put_bit(false); // segmentation_enabled
        if self.width.div_ceil(64) >= 8 {
            bits.put_bit(false); // no more tile columns than needed
        }
        bits.put_bit(false); // one tile row
        bits.put_bits(compressed as u32, 16);
        bits.byte_align_zero();
        bits.into_bytes()
    }
}

/// `color_space` (VP9 §7.2): BT.709 where the caller says so, else BT.601.
fn colour_space(colour: ColourInfo) -> u32 {
    use crate::common::colour::matrix;
    match colour.description.map(|d| d.matrix) {
        Some(matrix::BT709) => 2,
        Some(matrix::BT601_525) => 3,
        Some(matrix::BT601) => 1,
        _ => 0,
    }
}

/// A frame's coded bytes, and the context it leaves.
pub(super) struct Coded {
    pub data: Vec<u8>,
    pub context: FrameContext,
}

/// Write a frame from the recorded rows of its tile columns: choose the forward updates that
/// pay, write both headers and the tile, and adapt the context.
/// `after_key`: the frame coded before this one was a key frame.
pub(super) fn write_frame(
    header: &Header,
    context: &FrameContext,
    tiles: &[Vec<&Recorder>],
    after_key: bool,
) -> Coded {
    let mut counts = Counts {
        high_precision: header.allow_hp,
        ..Counts::default()
    };
    let mut branches = vec![[0u32; 2]; SLOTS];
    for row in tiles.iter().flatten() {
        add_counts(&mut counts, &row.counts);
        for &coded in &row.symbols.0 {
            branches[usize::from(coded >> 1)][usize::from(coded & 1)] += 1;
        }
    }
    let mut pivots = vec![[[0u32; 2]; PIVOT_NODES]; COEF_MODELS].into_boxed_slice();
    for (model, pivot) in pivots.iter_mut().enumerate() {
        let first = COEF_SLOT + model * COEF_NODES + PIVOT_NODE;
        pivot.copy_from_slice(&branches[first..first + PIVOT_NODES]);
    }
    let updates = CoefUpdates::choose(context, &counts, 4, Some(&pivots));
    let mode_branches: &[[u32; 2]; MODE_SLOTS] =
        branches[..MODE_SLOTS].try_into().expect("mode slots");
    let old = recorder::mode_slot_probs(context);
    let mut new = choose_mode_updates(context, mode_branches);
    if header.key {
        // Key frames update transform sizes and skips only.
        new[INTER_MODE_SLOT..].copy_from_slice(&old[INTER_MODE_SLOT..]);
    } else if !header.allow_hp {
        new[MV_HP_BASE_SLOT..].copy_from_slice(&old[MV_HP_BASE_SLOT..]);
    }
    let choose = |old: &[u8; 5], slot: usize| -> [u8; 5] {
        std::array::from_fn(|i| crate::probs::best_update(branches[slot + i], old[i]).0)
    };
    let comp_inter = choose(&context.comp_inter, COMP_INTER_SLOT);
    let comp_ref = choose(&context.comp_ref, COMP_REF_SLOT);

    // Every slot's final probability.
    let mut probs = vec![128u8; SLOTS];
    probs[..MODE_SLOTS].copy_from_slice(&new);
    probs[COMP_INTER_SLOT..][..5].copy_from_slice(&comp_inter);
    probs[COMP_REF_SLOT..][..5].copy_from_slice(&comp_ref);
    for_each_model(&updates.coef, |model, nodes| {
        let slots = &mut probs[COEF_SLOT + model * COEF_NODES..][..COEF_NODES];
        slots[..3].copy_from_slice(nodes);
        // Band 0 has half the contexts of the others; the rest stay zero.
        if nodes[2] == 0 {
            return;
        }
        slots[3..].copy_from_slice(&tables::PARETO[usize::from(nodes[2]) - 1]);
    });
    for prob in 0..256 {
        probs[FIXED_SLOT + prob] = prob as u8;
    }

    let compressed = {
        let mut writer = BoolWriter::new();
        // tx_mode literal 3 (ALLOW_32X32) plus one: TX_MODE_SELECT.
        for _ in 0..3 {
            writer.write(true, 128);
        }
        let mode = |writer: &mut BoolWriter, slots: std::ops::Range<usize>| {
            for slot in slots {
                write_update(writer, old[slot], new[slot]);
            }
        };
        mode(&mut writer, 0..SKIP_SLOT);
        for ((old, new), sent) in context.coef.iter().zip(&updates.coef).zip(updates.sent) {
            writer.write(sent, 128);
            if sent {
                for (old, new) in models(old).zip(models(new)) {
                    for (&old, &new) in old.iter().zip(new) {
                        write_update(&mut writer, old, new);
                    }
                }
            }
        }
        mode(&mut writer, SKIP_SLOT..INTER_MODE_SLOT);
        if !header.key {
            mode(&mut writer, INTER_MODE_SLOT..INTRA_INTER_SLOT);
            const { assert!(SWITCHABLE_INTERP_SLOT < INTRA_INTER_SLOT) };
            let single_ref = INTRA_INTER_SLOT + 4;
            let y_mode = single_ref + 10;
            mode(&mut writer, INTRA_INTER_SLOT..single_ref);
            if header.compound() {
                // reference_select: compound chosen per block.
                writer.write(true, 128);
                writer.write(true, 128);
                for (&old, new) in context.comp_inter.iter().zip(comp_inter) {
                    write_update(&mut writer, old, new);
                }
            }
            mode(&mut writer, single_ref..y_mode);
            if header.compound() {
                for (&old, new) in context.comp_ref.iter().zip(comp_ref) {
                    write_update(&mut writer, old, new);
                }
            }
            mode(&mut writer, y_mode..MV_JOINT_SLOT);
            let end = if header.allow_hp {
                MODE_SLOTS
            } else {
                MV_HP_BASE_SLOT
            };
            for slot in MV_JOINT_SLOT..end {
                writer.write(old[slot] != new[slot], crate::subexp::DIFF_UPDATE_PROB);
                if old[slot] != new[slot] {
                    for bit in (0..MV_UPDATE_LITERAL_BITS).rev() {
                        writer.write((new[slot] >> 1 >> bit) & 1 != 0, 128);
                    }
                }
            }
        }
        writer.finish()
    };

    let mut data = header.write(compressed.len());
    data.extend_from_slice(&compressed);
    for (column, tile) in tiles.iter().enumerate() {
        let mut writer = BoolWriter::new();
        for recorder in tile {
            for &coded in &recorder.symbols.0 {
                writer.write(coded & 1 != 0, probs[usize::from(coded >> 1)]);
            }
        }
        let tile = writer.finish();
        if column + 1 < tiles.len() {
            data.extend_from_slice(&(tile.len() as u32).to_be_bytes());
        }
        data.extend_from_slice(&tile);
    }

    let mut coded = context.clone();
    coded.coef = updates.coef;
    recorder::set_mode_slot_probs(&mut coded, &new);
    coded.comp_inter = comp_inter;
    coded.comp_ref = comp_ref;
    let context =
        context.adapted_from_coded(&coded, &counts, !header.key, after_key && !header.key, true);
    Coded { data, context }
}

/// The coded models of one transform size, in the compressed header's order.
fn models(table: &[[BandProbs; 2]; 2]) -> impl Iterator<Item = &[u8; 3]> {
    table.iter().flatten().flat_map(|bands| {
        bands
            .iter()
            .enumerate()
            .flat_map(|(band, contexts)| contexts.iter().take(if band == 0 { 3 } else { 6 }))
    })
}

fn for_each_model(coef: &[[[BandProbs; 2]; 2]; 4], mut f: impl FnMut(usize, &[u8; 3])) {
    let all = coef.iter().flatten().flatten().flatten().flatten();
    for (model, nodes) in all.enumerate() {
        f(model, nodes);
    }
}

/// The header of a packet that shows reference slot `slot`.
pub(super) fn show_existing(slot: u8) -> Vec<u8> {
    vec![0b1000_1000 | slot]
}

/// Bits of every symbol of one tree, for each of its contexts.
fn tree_costs<const N: usize, const S: usize>(
    tree: &Tree,
    probs: &[impl AsRef<[u8]>; N],
) -> [[f32; S]; N] {
    std::array::from_fn(|ctx| {
        std::array::from_fn(|value| crate::tree::cost(tree, probs[ctx].as_ref(), value))
    })
}

fn bit_costs<const N: usize>(probs: &[u8; N]) -> [[f32; 2]; N] {
    probs.map(|p| [bit_cost(false, p), bit_cost(true, p)])
}

/// Bits of the mode symbols under one frame's starting probabilities.
pub(super) struct ModeCosts {
    pub skip: [[f32; 2]; 3],
    pub intra_inter: [[f32; 2]; 4],
    pub single_ref: [[[f32; 2]; 2]; 5],
    pub comp_inter: [[f32; 2]; 5],
    pub comp_ref: [[f32; 2]; 5],
    pub inter_mode: [[f32; 4]; 7],
    pub filter: [[f32; 3]; 4],
    pub y_mode: [[f32; 10]; 4],
    pub uv_mode: [[f32; 10]; 10],
    /// Key frames: by the modes above and left.
    pub key_y_mode: Box<[[[f32; 10]; 10]; 10]>,
    pub partition: [[f32; 4]; 16],
    /// Blocks that cross the bottom (0) or right (1) frame edge: rectangle
    /// or split.
    pub partition_edge: [[[f32; 2]; 2]; 16],
    /// By largest size (8, 16, 32), context and size.
    pub tx: [[[f32; 4]; 2]; 3],
    pub mv: crate::motion::MvCosts,
}

impl ModeCosts {
    pub(super) fn new(fc: &FrameContext, key: bool) -> Self {
        use crate::tree;
        let partition = if key {
            &tables::KF_PARTITION
        } else {
            &fc.partition
        };
        let uv = if key {
            &tables::KF_UV_MODE
        } else {
            &fc.uv_mode
        };
        let sizes = |probs: &[u8]| -> [f32; 4] {
            std::array::from_fn(|size| {
                (0..=size.min(probs.len() - 1))
                    .map(|node| bit_cost(node < size, probs[node]))
                    .sum()
            })
        };
        Self {
            skip: bit_costs(&fc.skip),
            intra_inter: bit_costs(&fc.intra_inter),
            single_ref: fc.single_ref.map(|p| bit_costs(&p)),
            comp_inter: bit_costs(&fc.comp_inter),
            comp_ref: bit_costs(&fc.comp_ref),
            inter_mode: tree_costs(tree::INTER_MODE, &fc.inter_mode),
            filter: tree_costs(tree::SWITCHABLE_INTERP, &fc.switchable_interp),
            y_mode: tree_costs(tree::INTRA_MODE, &fc.y_mode),
            uv_mode: tree_costs(tree::INTRA_MODE, uv),
            key_y_mode: Box::new(tables::KF_Y_MODE.map(|left| tree_costs(tree::INTRA_MODE, &left))),
            partition: tree_costs(tree::PARTITION, partition),
            partition_edge: partition.map(|p| bit_costs(&[p[1], p[2]])),
            tx: [
                fc.tx8.map(|p| sizes(&p)),
                fc.tx16.map(|p| sizes(&p)),
                fc.tx32.map(|p| sizes(&p)),
            ],
            mv: crate::motion::MvCosts::new(fc),
        }
    }
}

/// Record the partition of a square block at log2 size `level` (0: 8x8).
pub(super) fn record_partition(
    recorder: &mut Recorder,
    ctx: usize,
    key: bool,
    (has_rows, has_cols): (bool, bool),
    partition: Partition,
) {
    recorder.counts.partition[ctx][partition as usize] += 1;
    let slot = recorder::partition_slot(ctx);
    let probs = &tables::KF_PARTITION[ctx];
    let split = partition == Partition::Split;
    match (has_rows, has_cols, key) {
        (true, true, true) => {
            recorder.fixed_tree(crate::tree::PARTITION, probs, partition as usize);
        }
        (true, true, false) => recorder.tree(crate::tree::PARTITION, slot, partition as usize),
        (false, true, true) => recorder.fixed(split, probs[1]),
        (false, true, false) => recorder.mode(slot + 1, split),
        (true, false, true) => recorder.fixed(split, probs[2]),
        (true, false, false) => recorder.mode(slot + 2, split),
        (false, false, _) => debug_assert!(split),
    }
}
