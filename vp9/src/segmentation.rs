//! The VP9 segment-id tree (VP9 §6.2.11 / §7.2.10; libvpx
//! `vp9_decodeframe.c` `setup_segmentation`, BSD-3-Clause, see
//! `THIRD_PARTY.md`).

/// `MAX_SEGMENTS`.
pub(crate) const MAX_SEGMENTS: usize = 8;
/// `SEG_TREE_PROBS`: node probabilities of the segment-id tree.
pub(crate) const TREE_PROBS: usize = MAX_SEGMENTS - 1;
/// `vp9_segment_tree`: a balanced tree over the eight ids.
pub(crate) const SEGMENT_TREE: &crate::tree::Tree =
    &crate::tree::Tree::new(&[2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7]);
/// `PREDICTION_PROBS`: probabilities of the "predicted" flag by context
/// (how many of the above and left blocks were predicted).
pub(crate) const PREDICTION_PROBS: usize = 3;
