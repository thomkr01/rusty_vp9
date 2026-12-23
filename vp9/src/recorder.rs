//! The tile's bits, recorded during encoding and written once the frame's
//! forward probability updates are known (libvpx tokenizes first and packs
//! the bitstream afterwards for the same reason).
//!
//! Coefficient "more coefficients" and "nonzero" decisions (nodes 0 and 1
//! of every band/context model) are recorded by model slot and written with
//! the frame's updated probability; so are the pivot decision (node 2) and
//! the Pareto tail bits, whose probabilities follow the model's final pivot
//! (`tables::PARETO`). Segment ids are written with the frame's own
//! segment-tree probabilities; every other bit keeps the probability it
//! was coded with.
//!
//! The RD partition search (`backend/node_trial.rs`) undoes a node's
//! coding by cutting the recording back to a [`RecorderMark`], puts a kept
//! coding back from a [`RecordedRun`], and prices what was recorded since
//! a mark ([`TileRecorder::estimated_bits_since`]).

use crate::probs::FrameContext;
use crate::segmentation::TREE_PROBS;
use crate::transform::TxSize;

/// Coefficient models: 4 sizes x 2 plane types x 2 references x 6 bands x
/// 6 contexts (band 0 uses 3 of them).
pub(crate) const COEF_MODELS: usize = 4 * 2 * 2 * 6 * 6;
/// Coefficient node slots: nodes 0 and 1 of every model.
pub(crate) const COEF_SLOTS: usize = COEF_MODELS * UPDATED_NODES;
/// Nodes 0 and 1, recorded by [`coef_slot`]; the pivot node and its tail
/// are recorded by model ([`TileRecorder::write_pivot`]).
pub(crate) const UPDATED_NODES: usize = 2;
/// The pivot and its Pareto tail nodes: one slot each per model.
pub(crate) const PIVOT_NODES: usize = 1 + PARETO_NODES;
/// Nodes of a Pareto tail (`tables::PARETO` columns).
pub(crate) const PARETO_NODES: usize = 8;
/// Marks a bit with a fixed probability.
const FIXED: u16 = u16::MAX;
/// Slot of segment-tree node 0; the nodes follow the coefficient slots.
const SEGMENT_TREE_SLOT: u16 = COEF_SLOTS as u16;
/// Slot of mode/transform/skip/partition probability 0; follows the segment tree.
const MODE_SLOT_BASE: u16 = SEGMENT_TREE_SLOT + TREE_PROBS as u16;
/// Slot of model 0's pivot node, then its tail nodes ([`PIVOT_NODES`] a model);
/// follows the mode slots.
const PIVOT_SLOT_BASE: u16 = MODE_SLOT_BASE + MODE_SLOTS as u16;
const _: () = assert!((PIVOT_SLOT_BASE as usize) + COEF_MODELS * PIVOT_NODES < FIXED as usize);

const TX8_SLOT: usize = 0;
const TX16_SLOT: usize = TX8_SLOT + 2;
const TX32_SLOT: usize = TX16_SLOT + 4;
pub(crate) const SKIP_SLOT: usize = TX32_SLOT + 6;
pub(crate) const INTER_MODE_SLOT: usize = SKIP_SLOT + 3;
pub(crate) const SWITCHABLE_INTERP_SLOT: usize = INTER_MODE_SLOT + 21;
pub(crate) const INTRA_INTER_SLOT: usize = SWITCHABLE_INTERP_SLOT + 8;
const SINGLE_REF_SLOT: usize = INTRA_INTER_SLOT + 4;
const Y_MODE_SLOT: usize = SINGLE_REF_SLOT + 10;
const PARTITION_SLOT: usize = Y_MODE_SLOT + 36;
pub(crate) const MV_JOINT_SLOT: usize = PARTITION_SLOT + 48;
const MV_COMP_SLOT: usize = MV_JOINT_SLOT + 3;
const MV_FP_BASE_SLOT: usize = MV_COMP_SLOT + 2 * 22;
pub(crate) const MV_HP_BASE_SLOT: usize = MV_FP_BASE_SLOT + 2 * 9;
/// Bits of an explicit motion-vector probability update: the new
/// probability's top 7 bits, its lowest bit implied 1 (`update_mv_prob`,
/// VP9 §6.3.17).
pub(crate) const MV_UPDATE_LITERAL_BITS: u32 = 7;
/// Updatable non-coefficient mode/skip/partition/tx/mv probability slots in
/// compressed-header order (`VP9 §6.3`).
pub(crate) const MODE_SLOTS: usize = MV_HP_BASE_SLOT + 2 * 2;

pub(crate) fn mv_sign_slot(axis: usize) -> usize {
    MV_COMP_SLOT + axis * 22
}

pub(crate) fn mv_classes_slot(axis: usize) -> usize {
    MV_COMP_SLOT + axis * 22 + 1
}

pub(crate) fn mv_class0_slot(axis: usize) -> usize {
    MV_COMP_SLOT + axis * 22 + 11
}

pub(crate) fn mv_bits_slot(axis: usize, bit: usize) -> usize {
    MV_COMP_SLOT + axis * 22 + 12 + bit
}

pub(crate) fn mv_class0_fp_slot(axis: usize, d: usize) -> usize {
    MV_FP_BASE_SLOT + axis * 9 + d * 3
}

pub(crate) fn mv_fp_slot(axis: usize) -> usize {
    MV_FP_BASE_SLOT + axis * 9 + 6
}

pub(crate) fn mv_class0_hp_slot(axis: usize) -> usize {
    MV_HP_BASE_SLOT + axis * 2
}

pub(crate) fn mv_hp_slot(axis: usize) -> usize {
    MV_HP_BASE_SLOT + axis * 2 + 1
}

pub(crate) fn tx_slot(max: TxSize, ctx: usize) -> usize {
    match max {
        TxSize::Tx8 => TX8_SLOT + ctx,
        TxSize::Tx16 => TX16_SLOT + ctx * 2,
        TxSize::Tx32 => TX32_SLOT + ctx * 3,
        TxSize::Tx4 => unreachable!("Tx4 codes no transform size"),
    }
}

pub(crate) fn skip_slot(ctx: usize) -> usize {
    SKIP_SLOT + ctx
}

pub(crate) fn inter_mode_slot(ctx: usize) -> usize {
    INTER_MODE_SLOT + ctx * 3
}

pub(crate) fn switchable_interp_slot(ctx: usize) -> usize {
    SWITCHABLE_INTERP_SLOT + ctx * 2
}

pub(crate) fn intra_inter_slot(ctx: usize) -> usize {
    INTRA_INTER_SLOT + ctx
}

pub(crate) fn single_ref_slot(ctx: usize, bit: usize) -> usize {
    SINGLE_REF_SLOT + ctx * 2 + bit
}

pub(crate) fn y_mode_slot(group: usize) -> usize {
    Y_MODE_SLOT + group * 9
}

pub(crate) fn partition_slot(ctx: usize) -> usize {
    PARTITION_SLOT + ctx * 3
}

/// The [`MODE_SLOTS`] probabilities of `fc` in compressed-header order.
pub(crate) fn mode_slot_probs(fc: &FrameContext) -> [u8; MODE_SLOTS] {
    let mut probs = [0u8; MODE_SLOTS];
    // One walk of the slots serves both directions (once per frame).
    visit_mode_slots(&mut fc.clone(), |slot, prob| probs[slot] = *prob);
    probs
}

/// Set the mode probabilities of `fc` from their slots.
pub(crate) fn set_mode_slot_probs(fc: &mut FrameContext, probs: &[u8; MODE_SLOTS]) {
    visit_mode_slots(fc, |slot, prob| *prob = probs[slot]);
}

/// Call `visit` with each mode slot and its probability in `fc`.
fn visit_mode_slots(fc: &mut FrameContext, mut visit: impl FnMut(usize, &mut u8)) {
    let mut run = |first: usize, probs: &mut [u8]| {
        for (offset, prob) in probs.iter_mut().enumerate() {
            visit(first + offset, prob);
        }
    };
    for ctx in 0..2 {
        run(tx_slot(TxSize::Tx8, ctx), &mut fc.tx8[ctx]);
        run(tx_slot(TxSize::Tx16, ctx), &mut fc.tx16[ctx]);
        run(tx_slot(TxSize::Tx32, ctx), &mut fc.tx32[ctx]);
    }
    run(SKIP_SLOT, &mut fc.skip);
    for (ctx, probs) in fc.inter_mode.iter_mut().enumerate() {
        run(inter_mode_slot(ctx), probs);
    }
    for (ctx, probs) in fc.switchable_interp.iter_mut().enumerate() {
        run(switchable_interp_slot(ctx), probs);
    }
    run(INTRA_INTER_SLOT, &mut fc.intra_inter);
    for (ctx, probs) in fc.single_ref.iter_mut().enumerate() {
        run(single_ref_slot(ctx, 0), &mut probs[..1]);
        run(single_ref_slot(ctx, 1), &mut probs[1..]);
    }
    for (group, probs) in fc.y_mode.iter_mut().enumerate() {
        run(y_mode_slot(group), probs);
    }
    for (ctx, probs) in fc.partition.iter_mut().enumerate() {
        run(partition_slot(ctx), probs);
    }
    run(MV_JOINT_SLOT, &mut fc.mv_joints);
    for (axis, comp) in fc.mv.iter_mut().enumerate() {
        run(mv_sign_slot(axis), std::slice::from_mut(&mut comp.sign));
        run(mv_classes_slot(axis), &mut comp.classes);
        run(mv_class0_slot(axis), &mut comp.class0);
        run(mv_bits_slot(axis, 0), &mut comp.bits);
        for (d, fp) in comp.class0_fp.iter_mut().enumerate() {
            run(mv_class0_fp_slot(axis, d), fp);
        }
        run(mv_fp_slot(axis), &mut comp.fp);
        run(
            mv_class0_hp_slot(axis),
            std::slice::from_mut(&mut comp.class0_hp),
        );
        run(mv_hp_slot(axis), std::slice::from_mut(&mut comp.hp));
    }
}

/// The index (`0..COEF_MODELS`) of a coefficient model.
pub(crate) fn coef_model(
    tx: TxSize,
    plane: usize,
    reference: usize,
    band: usize,
    ctx: usize,
) -> usize {
    ((((tx as usize * 2 + plane) * 2 + reference) * 6 + band) * 6) + ctx
}

/// Branch `[zeros, ones]` counts of each model's pivot (`[0]`) and Pareto
/// tail nodes (`[1 + k]`), by model.
pub(crate) type PivotCounts = [[[u32; 2]; PIVOT_NODES]];
