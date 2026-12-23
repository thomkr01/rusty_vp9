//! Reference pictures as the encoder reads them, inter prediction and
//! motion search.

use crate::common::{Picture, PlaneIndex, PlaneView, PlaneViewMut};
use crate::dsp::{BlockSize, Dsp, VP9_TAPS_BEFORE, Vp9Filter};

use super::bits::ModeCosts;
use super::contexts::Place;
use crate::types::Mv;

/// Luma samples kept around a reference: a 64-sample block wholly outside
/// the frame, its filter taps and the search's last steps.
pub(super) const BORDER: usize = 160;
/// How far beyond the frame's edge a searched block may start, less its own
/// size.
const OVERHANG: i32 = 8;

/// Longest searched vector component in whole samples: any difference of two
/// such vectors can be coded.
const FARTHEST: i32 = 1000;

/// Filters as the bitstream numbers them.
pub(super) const FILTERS: [Vp9Filter; 3] =
    [Vp9Filter::Regular, Vp9Filter::Smooth, Vp9Filter::Sharp];

/// One plane with its border.
#[derive(Clone, Copy)]
pub(super) struct RefPlane<'a> {
    view: PlaneView<'a>,
    border: (usize, usize),
}

/// A picture other frames predict from.
#[derive(Clone, Copy)]
pub(super) struct Reference<'a> {
    planes: [RefPlane<'a>; 3],
}

impl<'a> Reference<'a> {
    pub(super) fn new(picture: &'a Picture) -> Self {
        Self {
            planes: PlaneIndex::ALL.map(|index| {
                let plane = picture.plane(index);
                RefPlane {
                    view: plane.padded_view(),
                    border: (plane.border_x(), plane.border_y()),
                }
            }),
        }
    }

    /// Predict the `width` x `height` block at (`x`, `y`) of `plane` moved
    /// by `mv` (1/8 luma samples) into `dst`, or average with what is there.
    pub(super) fn predict(
        &self,
        dsp: &Dsp,
        plane: usize,
        (x, y): (usize, usize),
        (width, height): (usize, usize),
        (mv, filter): (Mv, u8),
        (dst, stride): (&mut [u8], usize),
        average: bool,
    ) {
        let RefPlane { view, border } = &self.planes[plane];
        // 1/16 samples of the plane.
        let unit = if plane == 0 { 2 } else { 1 };
        let (mx, my) = (mv.col * unit, mv.row * unit);
        let before = VP9_TAPS_BEFORE as i32;
        let col = (x + border.0) as i32 + (mx >> 4) - before;
        let row = (y + border.1) as i32 + (my >> 4) - before;
        let window = &view.data()[row as usize * view.stride() + col as usize..];
        let phase = ((mx & 15) as usize, (my & 15) as usize);
        let kind = FILTERS[usize::from(filter)];
        let size = (width, height);
        if average {
            dsp.vp9_convolve_avg_into(kind, window, view.stride(), phase, size, dst, stride);
        } else {
            dsp.vp9_convolve_into(kind, window, view.stride(), phase, size, dst, stride);
        }
    }
}

/// What a search for one block needs.
pub(super) struct Search<'a> {
    pub dsp: &'a Dsp,
    pub costs: &'a ModeCosts,
    pub size: BlockSize,
    pub source: PlaneView<'a>,
    pub reference: &'a Reference<'a>,
    pub place: &'a Place,
    /// The vector the difference is coded against.
    pub base: Mv,
    /// Whether 1/8 samples may be coded.
    pub eighths: bool,
    /// Absolute difference per bit, and squared error per bit.
    pub lambda_sad: f32,
    pub lambda: f32,
}

impl Search<'_> {
    pub(super) fn bits(&self, mv: Mv) -> f32 {
        self.costs
            .mv
            .cost(mv.row - self.base.row, mv.col - self.base.col, self.eighths)
    }

    /// The whole-sample position of `mv` in the padded reference.
    fn position(&self, (row, col): (i32, i32)) -> (usize, usize) {
        let border = self.reference.planes[0].border;
        (
            (self.place.mi_col as i32 * 8 + border.0 as i32 + col) as usize,
            (self.place.mi_row as i32 * 8 + border.1 as i32 + row) as usize,
        )
    }

    /// The nearest allowed whole-sample vector (row, column).
    fn clamp(&self, (row, col): (i32, i32)) -> (i32, i32) {
        let (width, height) = (self.size.width() as i32, self.size.height() as i32);
        let place = self.place;
        let row = row.clamp(
            (place.to_top >> 3) - height - OVERHANG,
            (place.to_bottom >> 3) + height + OVERHANG,
        );
        let col = col.clamp(
            (place.to_left >> 3) - width - OVERHANG,
            (place.to_right >> 3) + width + OVERHANG,
        );
        (
            row.clamp(-FARTHEST, FARTHEST),
            col.clamp(-FARTHEST, FARTHEST),
        )
    }

    fn whole_cost(&self, sad: u32, (row, col): (i32, i32)) -> f32 {
        // Whole samples are even in 1/8 units, but the base may be odd.
        sad as f32
            + self.lambda_sad
                * self.bits(Mv {
                    row: row * 8,
                    col: col * 8,
                })
    }

    /// Search around the best of `starts`: whole samples by absolute
    /// difference, then fractions by variance.
    pub(super) fn run(&self, starts: &[Mv]) -> Mv {
        let view = &self.reference.planes[0].view;
        let mut best = ((0, 0), f32::INFINITY);
        let mut tried: [(i32, i32); 12] = [(i32::MAX, 0); 12];
        for (i, mv) in starts.iter().take(tried.len()).enumerate() {
            let at = self.clamp(((mv.row + 4) >> 3, (mv.col + 4) >> 3));
            if tried[..i].contains(&at) {
                continue;
            }
            tried[i] = at;
            let sad = self
                .dsp
                .sad_at(self.size, &self.source, view, self.position(at));
            let cost = self.whole_cost(sad, at);
            if cost < best.1 {
                best = (at, cost);
            }
        }
        for step in [4, 2, 1] {
            for _ in 0..16 {
                let (row, col) = best.0;
                let around = [(-step, 0), (step, 0), (0, -step), (0, step)]
                    .map(|(dr, dc)| self.clamp((row + dr, col + dc)));
                if !self.try_four(around, &mut best) {
                    break;
                }
            }
            let (row, col) = best.0;
            let corners = [(-step, -step), (-step, step), (step, -step), (step, step)]
                .map(|(dr, dc)| self.clamp((row + dr, col + dc)));
            self.try_four(corners, &mut best);
        }
        self.refine(best.0)
    }

    fn try_four(&self, around: [(i32, i32); 4], best: &mut ((i32, i32), f32)) -> bool {
        let view = &self.reference.planes[0].view;
        let sads = self.dsp.sad_x4_at(
            self.size,
            &self.source,
            view,
            around.map(|at| self.position(at)),
        );
        let before = best.1;
        for (at, sad) in around.into_iter().zip(sads) {
            if (sad as f32) < best.1 {
                let cost = self.whole_cost(sad, at);
                if cost < best.1 {
                    *best = (at, cost);
                }
            }
        }
        best.1 < before
    }

    /// Variance plus vector cost at a fractional vector.
    fn fraction_cost(&self, mv: Mv) -> f32 {
        let (row, col) = (mv.row >> 3, mv.col >> 3);
        let (x, y) = self.position((row, col));
        let view = &self.reference.planes[0].view;
        let (width, height) = (self.size.width(), self.size.height());
        let window = PlaneView::new(
            &view.data()[y * view.stride() + x..],
            view.stride(),
            width + 1,
            height + 1,
        )
        .expect("the search stays inside the border");
        let variance = self.dsp.sub_pixel_variance(
            self.size,
            &window,
            (mv.col & 7) as usize,
            (mv.row & 7) as usize,
            &self.source,
        );
        let mean = f64::from(variance.sum) * f64::from(variance.sum) / (width * height) as f64;
        (f64::from(variance.sse) - mean) as f32 + self.lambda * self.bits(mv)
    }

    /// Halves, quarters and, where allowed, eighths around a whole vector.
    fn refine(&self, (row, col): (i32, i32)) -> Mv {
        let mut best = Mv {
            row: row * 8,
            col: col * 8,
        };
        let mut cost = self.fraction_cost(best);
        let last = if self.eighths { 1 } else { 2 };
        let mut step = 4;
        while step >= last {
            for _ in 0..2 {
                let center = best;
                let mut sides = [0.0f32; 4];
                let offsets = [(-step, 0), (step, 0), (0, -step), (0, step)];
                for (side, (dr, dc)) in sides.iter_mut().zip(offsets) {
                    let mv = Mv {
                        row: center.row + dr,
                        col: center.col + dc,
                    };
                    *side = self.fraction_cost(mv);
                    if *side < cost {
                        (best, cost) = (mv, *side);
                    }
                }
                let diagonal = Mv {
                    row: center.row + if sides[0] < sides[1] { -step } else { step },
                    col: center.col + if sides[2] < sides[3] { -step } else { step },
                };
                let corner = self.fraction_cost(diagonal);
                if corner < cost {
                    (best, cost) = (diagonal, corner);
                }
                if best == center {
                    break;
                }
            }
            step /= 2;
        }
        best
    }
}

/// Half the size of `view` in each direction, averaged.
pub(super) fn halved(dsp: &Dsp, view: &PlaneView<'_>) -> (Vec<u8>, usize, usize) {
    let (width, height) = (view.width() / 2, view.height() / 2);
    let mut data = vec![0; width * height];
    let mut out =
        PlaneViewMut::new(&mut data, width, width, height).expect("a packed plane is valid");
    dsp.downscale_2x(view, &mut out);
    (data, width, height)
}

/// A plane of luma, packed.
struct Small {
    data: Vec<u8>,
    width: usize,
    height: usize,
}

impl Small {
    fn view(&self) -> PlaneView<'_> {
        PlaneView::new(&self.data, self.width, self.width, self.height).expect("packed")
    }
}

/// A picture's luma at a half, a quarter and an eighth of its size.
pub(super) struct Pyramid {
    levels: [Small; 3],
}

/// Rough motion in eighth-size samples (across, down), one per superblock.
pub(super) type Field = Vec<(i32, i32)>;

impl Pyramid {
    pub(super) fn new(dsp: &Dsp, picture: &Picture) -> Self {
        let small = |view: &PlaneView<'_>| {
            let (data, width, height) = halved(dsp, view);
            Small {
                data,
                width,
                height,
            }
        };
        let half = small(&picture.plane(PlaneIndex::Y).view());
        let quarter = small(&half.view());
        let eighth = small(&quarter.view());
        Self {
            levels: [half, quarter, eighth],
        }
    }

    /// Superblocks across and down.
    fn superblocks(&self) -> (usize, usize) {
        (self.levels[2].width / 8, self.levels[2].height / 8)
    }

    /// Where every superblock's picture was in the frame before
    /// (`earlier`), by full search at an eighth of the size, and whether
    /// the picture shows another scene.
    pub(super) fn step(&self, dsp: &Dsp, earlier: &Self) -> (Field, bool) {
        let (across, down) = self.superblocks();
        let (mut detailed, mut new) = (0, 0);
        let field = (0..down * across)
            .map(|sb| {
                let search = Coarse::new(dsp, self, earlier, (sb % across, sb / across), 2);
                let still = search.sad((0, 0));
                if still < 64 {
                    return (0, 0);
                }
                let found = search.window((0, 0), (16, 24), ((0, 0), still.saturating_sub(64)));
                let detail = search.detail();
                if detail > 64 {
                    detailed += 1;
                    // Nothing like it there: as good as coding it afresh.
                    new += usize::from(found.1 * 10 > detail * 7);
                }
                found.0
            })
            .collect();
        (field, new * 10 > detailed * 7 && new * 5 > down * across)
    }

    /// Follow `steps` (the fields of the frames between, nearest first,
    /// whether they lead back or forward) from every superblock.
    pub(super) fn follow(&self, steps: &[&Field], back: bool) -> Field {
        let (across, down) = self.superblocks();
        (0..(down * across) as i32)
            .map(|sb| {
                let (col, row) = (sb % across as i32, sb / across as i32);
                let (mut x, mut y) = (0i32, 0i32);
                for step in steps {
                    let at_col = (col + (x + 4).div_euclid(8)).clamp(0, across as i32 - 1);
                    let at_row = (row + (y + 4).div_euclid(8)).clamp(0, down as i32 - 1);
                    let (dx, dy) = step[(at_row * across as i32 + at_col) as usize];
                    let sign = if back { 1 } else { -1 };
                    (x, y) = (x + sign * dx, y + sign * dy);
                }
                (x, y)
            })
            .collect()
    }

    /// The best vector of every superblock from this picture to
    /// `reference`, near no motion, near `guesses` or near what most of
    /// those say; within a sample or two of the best.
    pub(super) fn motion(&self, dsp: &Dsp, reference: &Self, guesses: &Field) -> Vec<Mv> {
        let (across, down) = self.superblocks();
        let common = most_common(guesses);
        let mut out = Vec::with_capacity(across * down);
        #[allow(clippy::needless_range_loop)]
        for sb in 0..down * across {
            let at = (sb % across, sb / across);
            let search = Coarse::new(dsp, self, reference, at, 2);
            let mut best = ((0, 0), search.sad((0, 0)));
            if best.1 < 64 {
                out.push(Mv::ZERO);
                continue;
            }
            best.1 = best.1.saturating_sub(64);
            best = search.window((0, 0), (8, 8), best);
            best = search.window(guesses[sb], (4, 4), best);
            if common != (0, 0) && common != guesses[sb] {
                best = search.window(common, (4, 4), best);
            }
            let mut at_level = best.0;
            for level in [1, 0] {
                let finer = Coarse::new(dsp, self, reference, at, level);
                let center = (at_level.0 * 2, at_level.1 * 2);
                at_level = finer.window(center, (2, 2), (center, u32::MAX)).0;
            }
            out.push(Mv {
                row: at_level.1 * 16,
                col: at_level.0 * 16,
            });
        }
        out
    }
}

/// What a 32x32 block of a picture owes to the picture before.
#[derive(Clone, Copy)]
pub(super) struct Debt {
    /// Where it was, in quarter-size samples.
    from: (i32, i32),
    /// Its detail, and the difference that the picture before leaves.
    detail: f32,
    left: f32,
}

impl Debt {
    pub(super) fn detail(&self) -> f32 {
        self.detail
    }
}

impl Pyramid {
    /// The debts of every 32x32 block to `earlier`, by the vectors `field`
    /// of the superblocks.
    pub(super) fn debts(&self, dsp: &Dsp, earlier: &Self, field: &Field) -> Vec<Debt> {
        let (across, down) = self.superblocks();
        let mut out = Vec::with_capacity(across * down * 4);
        for row in 0..down * 2 {
            for col in 0..across * 2 {
                let search = Coarse::blocks(dsp, self, earlier, (col, row), (1, 8));
                let still = search.sad((0, 0));
                let mut best = ((0, 0), still);
                let vector = field[row / 2 * across + col / 2];
                if still > 0 && vector != (0, 0) {
                    best = search.window((vector.0 * 2, vector.1 * 2), (1, 1), best);
                }
                // At least half a level a sample: flat blocks change too.
                let detail = search.least_detail().max(32) as f32;
                out.push(Debt {
                    from: best.0,
                    detail,
                    left: best.1 as f32,
                });
            }
        }
        out
    }
}

/// How often each 32x32 block of a picture is seen again: 1 for never, and
/// 1 more for every later picture that shows all of it. `later`: the debts
/// of the pictures after it, in order; `beyond`: how often the last of them
/// is taken to be seen again.
pub(super) fn seen_again(
    (across, down): (usize, usize),
    later: &[&Vec<Debt>],
    beyond: f32,
    invisible: f32,
) -> Vec<f32> {
    // Detail that later pictures take from each block.
    let mut taken = vec![0.0f32; across * down];
    for (i, debts) in later.iter().rev().enumerate() {
        let mut before = vec![0.0f32; across * down];
        for (block, debt) in debts.iter().enumerate() {
            let own = if i == 0 { 1.0 + beyond } else { 1.0 };
            let left = (debt.left - invisible).max(0.0);
            let share = (1.0 - left / debt.detail).max(0.0);
            let amount = (debt.detail * own + taken[block]) * share;
            let x = (block % across) as i32 * 8 + debt.from.0;
            let y = (block / across) as i32 * 8 + debt.from.1;
            let (right, below) = (x.rem_euclid(8), y.rem_euclid(8));
            let parts = [
                (0, 0, (8 - right) * (8 - below)),
                (1, 0, right * (8 - below)),
                (0, 1, (8 - right) * below),
                (1, 1, right * below),
            ];
            for (dx, dy, weight) in parts {
                let (col, row) = (x.div_euclid(8) + dx, y.div_euclid(8) + dy);
                let inside = (0..across as i32).contains(&col) && (0..down as i32).contains(&row);
                if inside && weight > 0 {
                    before[row as usize * across + col as usize] += amount * weight as f32 / 64.0;
                }
            }
        }
        taken = before;
    }
    taken
}

/// The vector most superblocks share, but for no motion.
fn most_common(field: &Field) -> (i32, i32) {
    let mut sorted: Field = field.iter().copied().filter(|&v| v != (0, 0)).collect();
    sorted.sort_unstable();
    sorted
        .chunk_by(|a, b| a == b)
        .max_by_key(|run| run.len())
        .map_or((0, 0), |run| run[0])
}

/// A superblock's search at one level of the pyramid.
struct Coarse<'a> {
    dsp: &'a Dsp,
    size: BlockSize,
    side: i32,
    source: PlaneView<'a>,
    other: PlaneView<'a>,
    at: (i32, i32),
}

impl<'a> Coarse<'a> {
    fn new(
        dsp: &'a Dsp,
        picture: &'a Pyramid,
        reference: &'a Pyramid,
        (col, row): (usize, usize),
        level: usize,
    ) -> Self {
        Self::blocks(dsp, picture, reference, (col, row), (level, 32 >> level))
    }

    /// The search of the block at (`col`, `row`) of those of `side` samples
    /// at `level`.
    fn blocks(
        dsp: &'a Dsp,
        picture: &'a Pyramid,
        reference: &'a Pyramid,
        (col, row): (usize, usize),
        (level, side): (usize, usize),
    ) -> Self {
        let (x, y) = (col * side, row * side);
        Self {
            dsp,
            size: BlockSize::new(side, side).expect("a block size"),
            side: side as i32,
            source: picture.levels[level]
                .view()
                .sub_view(x, y, side, side)
                .expect("whole superblocks"),
            other: reference.levels[level].view(),
            at: (x as i32, y as i32),
        }
    }

    /// What the simplest predictions from inside the picture leave.
    fn least_detail(&self) -> u32 {
        let side = self.side as usize;
        let rows = || self.source.rows().map(|row| &row[..side]);
        let across: u32 = rows()
            .flat_map(|row| row.windows(2))
            .map(|pair| u32::from(pair[0].abs_diff(pair[1])))
            .sum();
        let down: u32 = rows()
            .zip(rows().skip(1))
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .sum();
        // One row or column fewer than samples.
        let least = across.min(down) * 8 / 7;
        least.min(self.detail())
    }

    /// Absolute difference of the block from its mean.
    fn detail(&self) -> u32 {
        let area = (self.side * self.side) as u32;
        let samples = || {
            self.source
                .rows()
                .flat_map(|row| &row[..self.side as usize])
        };
        let mean = (samples().map(|&v| u32::from(v)).sum::<u32>() + area / 2) / area;
        samples().map(|&v| u32::from(v).abs_diff(mean)).sum()
    }

    fn position(&self, (dx, dy): (i32, i32)) -> (usize, usize) {
        ((self.at.0 + dx) as usize, (self.at.1 + dy) as usize)
    }

    fn sad(&self, by: (i32, i32)) -> u32 {
        self.dsp
            .sad_at(self.size, &self.source, &self.other, self.position(by))
    }

    /// The best vector within `reach` of `center`, or `best`.
    fn window(
        &self,
        center: (i32, i32),
        reach: (i32, i32),
        mut best: ((i32, i32), u32),
    ) -> ((i32, i32), u32) {
        let (width, height) = (self.other.width() as i32, self.other.height() as i32);
        let (left, right) = (-self.at.0, width - self.side - self.at.0);
        let (top, bottom) = (-self.at.1, height - self.side - self.at.1);
        let columns = (center.0 - reach.0).max(left)..=(center.0 + reach.0).min(right);
        let mut consider = |by: (i32, i32), sad: u32| {
            if sad < best.1 {
                best = (by, sad);
            }
        };
        for dy in (center.1 - reach.1).max(top)..=(center.1 + reach.1).min(bottom) {
            let mut dx = *columns.start();
            while dx + 3 <= *columns.end() {
                let four = [0, 1, 2, 3].map(|i| (dx + i, dy));
                let at = four.map(|by| self.position(by));
                let sads = self.dsp.sad_x4_at(self.size, &self.source, &self.other, at);
                for (by, sad) in four.into_iter().zip(sads) {
                    consider(by, sad);
                }
                dx += 4;
            }
            for dx in dx..=*columns.end() {
                consider((dx, dy), self.sad((dx, dy)));
            }
        }
        best
    }
}
