//! What a block's neighbours predict about it: the contexts of its mode
//! symbols and its candidate vectors (VP9 §6.4.22, §9.3). The same rules as
//! the decoder's (`decoder/modes.rs`, `decoder/mvref.rs`), read from the
//! encoder's superblock window.

use super::super::block::{
    ALTREF_FRAME, BlockInfo, BlockSize, GOLDEN_FRAME, INTRA_FRAME, LAST_FRAME, MvRef,
    NO_SWITCHABLE_FILTER, RefFrame,
};
use super::super::modes::lower_precision;
use crate::tables::MV_REF_BLOCKS;
use crate::transform::TxSize;
use crate::types::{IntraMode, Mv};

/// Rows above and columns left of the superblock that candidates reach.
pub(super) const REACH: usize = 3;
const SIDE: usize = REACH + 8;
/// `MV_BORDER`: candidates may point 16 samples beyond the frame (1/8).
const MV_BORDER: i32 = 16 << 3;
/// `COMPOUND`'s fixed reference is ALTREF; these vary.
const VARIABLE: [RefFrame; 2] = [LAST_FRAME, GOLDEN_FRAME];
const COUNTER_TO_CONTEXT: [usize; 19] = [2, 3, 4, 1, 3, 0, 0, 0, 0, 5, 5, 0, 5, 0, 0, 0, 0, 0, 6];

/// The blocks coded so far in and around one superblock, by 8x8 unit.
/// Units outside the frame are `None`.
pub(super) struct Window {
    units: [Option<BlockInfo>; SIDE * SIDE],
}

impl Window {
    pub(super) fn new() -> Self {
        Self {
            units: [None; SIDE * SIDE],
        }
    }

    fn index(row: isize, col: isize) -> usize {
        ((row + REACH as isize) * SIDE as isize + col + REACH as isize) as usize
    }

    /// The unit at (`row`, `col`) of the superblock (from -3).
    pub(super) fn at(&self, row: isize, col: isize) -> Option<&BlockInfo> {
        self.units[Self::index(row, col)].as_ref()
    }

    pub(super) fn set(&mut self, row: isize, col: isize, info: Option<BlockInfo>) {
        self.units[Self::index(row, col)] = info;
    }

    /// Store a block over its units inside the frame (`limits`: the units
    /// of the superblock inside it).
    pub(super) fn fill(
        &mut self,
        (row, col): (usize, usize),
        info: &BlockInfo,
        limits: (usize, usize),
    ) {
        for r in row..(row + info.size.height_mi()).min(limits.0) {
            for c in col..(col + info.size.width_mi()).min(limits.1) {
                self.set(r as isize, c as isize, Some(*info));
            }
        }
    }

    /// Move on to the superblock on the right: its left columns are this
    /// one's last.
    pub(super) fn advance(&mut self) {
        for row in 0..SIDE {
            for col in 0..REACH {
                self.units[row * SIDE + col] = self.units[row * SIDE + col + 8];
            }
            self.units[row * SIDE + REACH..][..8].fill(None);
        }
    }
}

/// A block's place in the frame.
#[derive(Debug, Clone, Copy)]
pub(super) struct Place {
    /// In 8x8 units of the superblock and of the frame.
    pub row: usize,
    pub col: usize,
    pub mi_row: usize,
    pub mi_col: usize,
    pub size: BlockSize,
    /// Distances to the frame's edges, 1/8 samples.
    pub to_left: i32,
    pub to_right: i32,
    pub to_top: i32,
    pub to_bottom: i32,
}

impl Place {
    pub(super) fn new(
        (row, col): (usize, usize),
        (sb_mi_row, sb_mi_col): (usize, usize),
        size: BlockSize,
        (mi_rows, mi_cols): (usize, usize),
    ) -> Self {
        let (mi_row, mi_col) = (sb_mi_row + row, sb_mi_col + col);
        let eighths = |units: isize| units as i32 * 64;
        Self {
            row,
            col,
            mi_row,
            mi_col,
            size,
            to_left: -eighths(mi_col as isize),
            to_right: eighths(mi_cols as isize - size.width_mi() as isize - mi_col as isize),
            to_top: -eighths(mi_row as isize),
            to_bottom: eighths(mi_rows as isize - size.height_mi() as isize - mi_row as isize),
        }
    }

    /// 4x4 units of plane kind `chroma` (0 or 1) inside the frame, across
    /// and down.
    pub(super) fn units_inside(&self, chroma: usize) -> (usize, usize) {
        let cut = |edge: i32, mi: usize| {
            let size = ((mi * 2) >> chroma) as i32;
            if edge >= 0 {
                size as usize
            } else {
                (size + (edge >> (5 + chroma))) as usize
            }
        };
        (
            cut(self.to_right, self.size.width_mi()),
            cut(self.to_bottom, self.size.height_mi()),
        )
    }
}

/// The contexts of one block, from its above and left neighbours.
pub(super) struct Neighbours<'a> {
    pub above: Option<&'a BlockInfo>,
    pub left: Option<&'a BlockInfo>,
}

impl<'a> Neighbours<'a> {
    pub(super) fn new(window: &'a Window, place: &Place) -> Self {
        let (row, col) = (place.row as isize, place.col as isize);
        Self {
            above: window.at(row - 1, col),
            left: window.at(row, col - 1),
        }
    }

    pub(super) fn skip(&self) -> usize {
        usize::from(self.above.is_some_and(|b| b.skip))
            + usize::from(self.left.is_some_and(|b| b.skip))
    }

    /// `get_tx_size_context`.
    pub(super) fn tx_size(&self, max: TxSize) -> usize {
        let size = |b: &BlockInfo| {
            if b.skip {
                max as usize
            } else {
                b.tx_size as usize
            }
        };
        let (above, left) = (self.above.map(size), self.left.map(size));
        let above_or = above.or(left).unwrap_or(max as usize);
        let left_or = left.or(above).unwrap_or(max as usize);
        usize::from(above_or + left_or > max as usize)
    }

    pub(super) fn intra_inter(&self) -> usize {
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 3,
                (true, true) => 0,
                _ => 1,
            },
            (Some(e), None) | (None, Some(e)) => 2 * usize::from(!e.is_inter()),
            (None, None) => 0,
        }
    }

    /// The modes that select a key frame's luma mode probabilities for
    /// 4x4 block `b` of `info`.
    pub(super) fn key_modes(&self, info: &BlockInfo, b: usize) -> (IntraMode, IntraMode) {
        let outside = |block: Option<&BlockInfo>, b: usize| {
            block
                .filter(|n| !n.is_inter())
                .map_or(IntraMode::Dc, |n| n.y_mode(b).intra())
        };
        let above = if b < 2 {
            outside(self.above, b + 2)
        } else {
            info.sub_modes[b - 2].intra()
        };
        let left = if b.is_multiple_of(2) {
            outside(self.left, b + 1)
        } else {
            info.sub_modes[b - 1].intra()
        };
        (above, left)
    }

    /// `get_pred_context_switchable_interp`.
    pub(super) fn filter(&self) -> usize {
        let none = NO_SWITCHABLE_FILTER;
        let left = self.left.map_or(none, |b| b.filter);
        let above = self.above.map_or(none, |b| b.filter);
        usize::from(if left == above || above == none {
            left
        } else if left == none {
            above
        } else {
            none
        })
    }

    /// `vp9_get_reference_mode_context`.
    pub(super) fn compound(&self) -> usize {
        let fixed = ALTREF_FRAME;
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_compound(), l.is_compound()) {
                (false, false) => {
                    usize::from((a.ref_frame[0] == fixed) ^ (l.ref_frame[0] == fixed))
                }
                (false, true) => 2 + usize::from(a.ref_frame[0] == fixed || !a.is_inter()),
                (true, false) => 2 + usize::from(l.ref_frame[0] == fixed || !l.is_inter()),
                (true, true) => 4,
            },
            (Some(e), None) | (None, Some(e)) => {
                if e.is_compound() {
                    3
                } else {
                    usize::from(e.ref_frame[0] == fixed)
                }
            }
            (None, None) => 1,
        }
    }

    /// `vp9_get_pred_context_comp_ref_p`: LAST or GOLDEN beside ALTREF.
    pub(super) fn compound_ref(&self) -> usize {
        let fixed = ALTREF_FRAME;
        let [var0, var1] = VARIABLE;
        // The variable reference of a compound block comes first (ALTREF's
        // sign bias is 1).
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 2,
                (true, false) => 1 + 2 * usize::from(a.ref_frame[0] != var1),
                (false, true) => 1 + 2 * usize::from(l.ref_frame[0] != var1),
                (true, true) => {
                    let (a_single, l_single) = (!a.is_compound(), !l.is_compound());
                    let (va, vl) = (a.ref_frame[0], l.ref_frame[0]);
                    if va == vl && var1 == va {
                        0
                    } else if l_single && a_single {
                        if (va == fixed && vl == var0) || (vl == fixed && va == var0) {
                            4
                        } else if va == vl {
                            3
                        } else {
                            1
                        }
                    } else if l_single || a_single {
                        let (compound, single) = if l_single { (va, vl) } else { (vl, va) };
                        if compound == var1 && single != var1 {
                            1
                        } else if single == var1 && compound != var1 {
                            2
                        } else {
                            4
                        }
                    } else if va == vl {
                        4
                    } else {
                        2
                    }
                }
            },
            (Some(e), None) | (None, Some(e)) => {
                if !e.is_inter() {
                    2
                } else if e.is_compound() {
                    4 * usize::from(e.ref_frame[0] != var1)
                } else {
                    3 * usize::from(e.ref_frame[0] != var1)
                }
            }
            (None, None) => 2,
        }
    }

    /// `vp9_get_pred_context_single_ref_p1`: LAST or another.
    pub(super) fn single_ref_first(&self) -> usize {
        let has_last = |b: &BlockInfo| b.ref_frame.contains(&LAST_FRAME);
        let edge = |e: &BlockInfo| {
            if e.is_compound() {
                1 + usize::from(has_last(e))
            } else {
                4 * usize::from(e.ref_frame[0] == LAST_FRAME)
            }
        };
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 2,
                (true, false) => edge(a),
                (false, true) => edge(l),
                (true, true) => match (a.is_compound(), l.is_compound()) {
                    (true, true) => 1 + usize::from(has_last(a) || has_last(l)),
                    (false, false) => 2 * (usize::from(has_last(a)) + usize::from(has_last(l))),
                    (above_compound, _) => {
                        let (compound, single) = if above_compound { (a, l) } else { (l, a) };
                        3 * usize::from(single.ref_frame[0] == LAST_FRAME)
                            + usize::from(has_last(compound))
                    }
                },
            },
            (Some(e), None) | (None, Some(e)) => {
                if e.is_inter() {
                    edge(e)
                } else {
                    2
                }
            }
            (None, None) => 2,
        }
    }

    /// `vp9_get_pred_context_single_ref_p2`: GOLDEN or ALTREF.
    pub(super) fn single_ref_second(&self) -> usize {
        let has_golden = |b: &BlockInfo| b.ref_frame.contains(&GOLDEN_FRAME);
        let golden = |b: &BlockInfo| b.ref_frame[0] == GOLDEN_FRAME;
        let last = |b: &BlockInfo| b.ref_frame[0] == LAST_FRAME;
        let beside_intra = |e: &BlockInfo| {
            if e.is_compound() {
                1 + 2 * usize::from(has_golden(e))
            } else if last(e) {
                3
            } else {
                4 * usize::from(golden(e))
            }
        };
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 2,
                (true, false) => beside_intra(a),
                (false, true) => beside_intra(l),
                (true, true) => match (a.is_compound(), l.is_compound()) {
                    (true, true) => {
                        if a.ref_frame == l.ref_frame {
                            3 * usize::from(has_golden(a))
                        } else {
                            2
                        }
                    }
                    (false, false) => {
                        if last(a) && last(l) {
                            3
                        } else if last(a) || last(l) {
                            4 * usize::from(golden(if last(a) { l } else { a }))
                        } else {
                            2 * (usize::from(golden(a)) + usize::from(golden(l)))
                        }
                    }
                    (above_compound, _) => {
                        let (compound, single) = if above_compound { (a, l) } else { (l, a) };
                        let has = usize::from(has_golden(compound));
                        if golden(single) {
                            3 + has
                        } else if single.ref_frame[0] == ALTREF_FRAME {
                            has
                        } else {
                            1 + 2 * has
                        }
                    }
                },
            },
            (Some(e), None) | (None, Some(e)) => {
                if !e.is_inter() || (last(e) && !e.is_compound()) {
                    2
                } else if e.is_compound() {
                    3 * usize::from(has_golden(e))
                } else {
                    4 * usize::from(golden(e))
                }
            }
            (None, None) => 2,
        }
    }
}

/// `get_mode_context`: from the modes of the first two candidates.
pub(super) fn mode_context(window: &Window, place: &Place) -> usize {
    let counter: usize = MV_REF_BLOCKS[place.size as usize]
        .iter()
        .take(2)
        .filter_map(|offset| candidate(window, place, offset))
        .map(|b| b.mode.counter())
        .sum();
    COUNTER_TO_CONTEXT[counter]
}

fn candidate<'a>(window: &'a Window, place: &Place, &[dr, dc]: &[i8; 2]) -> Option<&'a BlockInfo> {
    window.at(
        place.row as isize + isize::from(dr),
        place.col as isize + isize::from(dc),
    )
}

/// What candidate vectors read beside the window.
#[derive(Clone, Copy)]
pub(super) struct MvSetup<'a> {
    /// `ref_frame_sign_bias` by reference frame.
    pub sign_bias: [bool; 4],
    /// The previous frame's vector at the block, where it may be used.
    pub previous: Option<&'a MvRef>,
    pub allow_hp: bool,
}

/// `find_mv_refs`: the nearest and near vectors for `reference`, as blocks
/// of 8x8 or more use them.
pub(super) fn mv_candidates(
    window: &Window,
    place: &Place,
    setup: &MvSetup<'_>,
    reference: RefFrame,
) -> [Mv; 2] {
    let mut list = [Mv::ZERO; 2];
    search(window, place, setup, reference, &mut list);
    list.map(|mv| {
        let row = mv
            .row
            .clamp(place.to_top - MV_BORDER, place.to_bottom + MV_BORDER);
        let col = mv
            .col
            .clamp(place.to_left - MV_BORDER, place.to_right + MV_BORDER);
        lower_precision(Mv { row, col }, setup.allow_hp)
    })
}

fn search(
    window: &Window,
    place: &Place,
    setup: &MvSetup<'_>,
    reference: RefFrame,
    list: &mut [Mv; 2],
) {
    let mut count = 0;
    // Returns whether the list is complete.
    let mut add = |mv: Mv| {
        if count == 0 {
            list[0] = mv;
            count = 1;
            false
        } else if mv != list[0] {
            list[1] = mv;
            true
        } else {
            false
        }
    };
    let scaled = |mv: Mv, from: RefFrame| {
        if setup.sign_bias[from as usize] == setup.sign_bias[reference as usize] {
            mv
        } else {
            Mv {
                row: -mv.row,
                col: -mv.col,
            }
        }
    };
    let offsets = &MV_REF_BLOCKS[place.size as usize];
    for offset in offsets {
        let Some(info) = candidate(window, place, offset) else {
            continue;
        };
        let Some(which) = info.ref_frame.iter().position(|&f| f == reference) else {
            continue;
        };
        if add(info.mv[which]) {
            return;
        }
    }
    if let Some(previous) = setup.previous
        && let Some(which) = previous.ref_frame.iter().position(|&f| f == reference)
        && add(previous.mv[which])
    {
        return;
    }
    // Vectors of other references, mirrored across the sign bias.
    let mut others = |frames: [RefFrame; 2], mv: [Mv; 2]| {
        (frames[0] > INTRA_FRAME && frames[0] != reference && add(scaled(mv[0], frames[0])))
            || (frames[1] > INTRA_FRAME
                && frames[1] != reference
                && mv[1] != mv[0]
                && add(scaled(mv[1], frames[1])))
    };
    for offset in offsets {
        if let Some(info) = candidate(window, place, offset)
            && others(info.ref_frame, info.mv)
        {
            return;
        }
    }
    if let Some(previous) = setup.previous {
        others(previous.ref_frame, previous.mv);
    }
}
