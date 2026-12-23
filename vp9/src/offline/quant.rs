//! Transform blocks: the bits of their tokens and rate-distortion
//! optimised quantisation (VP9 §8.6, §9.3).

use std::sync::LazyLock;

use crate::dsp::{Dsp, Vp9QuantStep};

use super::bits::Recorder;
use crate::coeff::{Model, ScanOrder, energy, scan_order, write_magnitude};
use crate::probs::{EOB_MODEL_TOKEN, FrameContext};
use crate::recorder::coef_model;
use crate::tables;
use crate::transform::{Steps, TxSize, TxType};
use crate::tree::bit_cost;

/// Levels priced from a table; larger ones are summed bit by bit.
const TABLE_LEVELS: usize = 128;

/// Bits of a level above one after the pivot (its Pareto tail, extra bits
/// and sign), by pivot probability and level.
static TAIL: LazyLock<Vec<[f32; TABLE_LEVELS]>> = LazyLock::new(|| {
    (0..=255u8)
        .map(|pivot| {
            std::array::from_fn(|level| {
                if level < 2 || pivot == 0 {
                    0.0
                } else {
                    tail_bits(level as i32, pivot)
                }
            })
        })
        .collect()
});

fn tail_bits(level: i32, pivot: u8) -> f32 {
    let mut bits = 1.0;
    write_magnitude(
        &mut |bit, prob, _| bits += bit_cost(bit, prob),
        level,
        pivot,
    );
    bits
}

/// Bits of one band and context's tokens.
#[derive(Clone, Copy, Default)]
struct TokenCosts {
    /// `more_coefs` = 0 and 1.
    end: f32,
    more: f32,
    zero: f32,
    /// A level of one with its sign.
    one: f32,
    /// What precedes the tail of a larger level.
    large: f32,
    pivot: u8,
}

impl TokenCosts {
    fn level(&self, tail: &[[f32; TABLE_LEVELS]], level: i32) -> f32 {
        match level {
            0 => self.zero,
            1 => self.one,
            _ => {
                let table = &tail[usize::from(self.pivot)];
                self.large
                    + table
                        .get(level as usize)
                        .copied()
                        .unwrap_or_else(|| tail_bits(level, self.pivot))
            }
        }
    }
}

/// Bits of every token under one frame's starting probabilities, by
/// transform size, plane type, intra/inter, band and context.
pub(super) struct CoefCosts {
    models: Vec<[[TokenCosts; 6]; 6]>,
    tail: &'static [[f32; TABLE_LEVELS]],
}

impl CoefCosts {
    pub(super) fn new(fc: &FrameContext) -> Self {
        let cost = |p: &[u8; 3]| TokenCosts {
            end: bit_cost(false, p[0]),
            more: bit_cost(true, p[0]),
            zero: bit_cost(false, p[1]),
            one: bit_cost(true, p[1]) + bit_cost(false, p[2]) + 1.0,
            large: bit_cost(true, p[1]) + bit_cost(true, p[2]),
            pivot: p[2],
        };
        // Band 0 has three contexts; the others hold zeros nobody reads.
        let cost = |p: &[u8; 3]| {
            if p[2] == 0 {
                TokenCosts::default()
            } else {
                cost(p)
            }
        };
        Self {
            models: fc
                .coef
                .iter()
                .flatten()
                .flatten()
                .map(|bands| std::array::from_fn(|b| std::array::from_fn(|c| cost(&bands[b][c]))))
                .collect(),
            tail: &TAIL,
        }
    }

    fn of(&self, model: Model) -> &[[TokenCosts; 6]; 6] {
        let index = (model.tx as usize * 2 + model.plane as usize) * 2 + usize::from(model.inter);
        &self.models[index]
    }
}

/// One plane's quantiser at every transform size.
pub(super) struct PlaneQuant {
    steps: Steps,
    /// Nearest-level quantisers, without and with the 32x32 halving.
    nearest: [(Vp9QuantStep, Vp9QuantStep); 2],
}

impl PlaneQuant {
    pub(super) fn new(steps: Steps) -> Self {
        Self {
            steps,
            nearest: [0, 1].map(|shift| {
                (
                    Vp9QuantStep::new(steps.dc, 2, shift),
                    Vp9QuantStep::new(steps.ac, 2, shift),
                )
            }),
        }
    }
}

/// A coded transform block's cost.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct TxCost {
    pub eob: u16,
    pub bits: f32,
    /// Squared error in samples, coded and with no coefficients.
    pub sse: f32,
    pub zero_sse: f32,
}

/// One step of a transform block's scan.
#[derive(Clone, Copy)]
struct Step {
    position: u16,
    /// The coded positions its context comes from.
    neighbours: [u16; 2],
    band: u16,
}

impl Step {
    #[inline]
    fn position(self) -> usize {
        usize::from(self.position) & 1023
    }

    #[inline]
    fn context(self, energies: &[u8; 1024]) -> usize {
        let [a, b] = self.neighbours.map(|n| energies[usize::from(n) & 1023]);
        usize::from((1 + a + b) >> 1).min(5)
    }
}

/// The transform types, as they are numbered.
const TYPES: [TxType; 4] = [
    TxType::DctDct,
    TxType::AdstDct,
    TxType::DctAdst,
    TxType::AdstAdst,
];

/// The scan of every transform size and type.
static PATHS: LazyLock<Vec<Vec<Step>>> = LazyLock::new(|| {
    [TxSize::Tx4, TxSize::Tx8, TxSize::Tx16, TxSize::Tx32]
        .into_iter()
        .flat_map(|tx| TYPES.map(|ty| (tx, ty)))
        .map(|(tx, ty)| {
            let order = scan_order(tx, ty);
            let bands: &[u8] = if tx == TxSize::Tx4 {
                &tables::BANDS_4X4
            } else {
                &tables::BANDS_8X8_PLUS
            };
            let neighbours = |c: usize| {
                if c == 0 {
                    [0; 2]
                } else {
                    [order.neighbors[2 * c], order.neighbors[2 * c + 1]]
                }
            };
            (0..tx.area())
                .map(|c| Step {
                    position: order.scan[c],
                    neighbours: neighbours(c),
                    band: u16::from(bands[c]),
                })
                .collect()
        })
        .collect()
});

fn path(tx: TxSize, ty: TxType) -> &'static [Step] {
    &PATHS[tx as usize * TYPES.len() + ty as usize]
}

/// Working memory of the quantiser.
pub(super) struct Quantizer {
    pub residual: Box<[i16; 1024]>,
    coefficients: Box<[i16; 1024]>,
    levels: Box<[i32; 1024]>,
    energies: Box<[u8; 1024]>,
}

impl Quantizer {
    pub(super) fn new() -> Self {
        Self {
            residual: Box::new([0; 1024]),
            coefficients: Box::new([0; 1024]),
            levels: Box::new([0; 1024]),
            energies: Box::new([0; 1024]),
        }
    }

    /// Transform `self.residual` and choose its levels at `lambda` (squared
    /// error per bit) into `out` (raster), given the context `initial` of
    /// its first token.
    ///
    /// Each level is the nearest one or one below, chosen in scan order by
    /// its own cost and what it does to the next token; the block ends
    /// where the total is least.
    pub(super) fn code(
        &mut self,
        dsp: &Dsp,
        (costs, quant): (&CoefCosts, &PlaneQuant),
        model: Model,
        initial: usize,
        lambda: f32,
        out: &mut [i16],
    ) -> TxCost {
        let tx = model.tx;
        let area = tx.area();
        let coefficients = &mut self.coefficients[..area];
        crate::transform::forward(
            dsp,
            tx,
            model.ty,
            false,
            &self.residual[..area],
            coefficients,
        );
        // Coefficients are 8x orthonormal (32x32: 4x).
        let to_sse: f32 = if tx == TxSize::Tx32 {
            1.0 / 16.0
        } else {
            1.0 / 64.0
        };
        let energy_sum: u64 = coefficients
            .chunks(64)
            .map(|c| {
                c.iter()
                    .map(|&c| (i32::from(c) * i32::from(c)) as u32 as u64)
                    .sum::<u64>()
            })
            .sum();
        let zero_sse = energy_sum as f32 * to_sse;
        let table = costs.of(model);
        let empty = TxCost {
            eob: 0,
            bits: table[0][initial].end,
            sse: zero_sse,
            zero_sse,
        };
        let shift = tx.dequant_shift();
        let (dc, ac) = &quant.nearest[shift as usize];
        let steps = quant.steps;
        // Nothing reaches half a step.
        let limit = (steps.dc.min(steps.ac) / 2) as u32 >> shift;
        if dsp.vp9_coefficients_within_limit(coefficients, limit.saturating_sub(1)) {
            return empty;
        }
        let levels = &mut self.levels[..area];
        if !dsp.vp9_quantize(coefficients, dc, ac, levels) {
            return empty;
        }
        let order = scan_order(tx, model.ty);
        let last = dsp.last_nonzero_wide(levels, order.eob);
        if last == 0 {
            return empty;
        }
        let steps_of = path(tx, model.ty);
        let tail = costs.tail;
        // Fixed sizes and masked positions spare the bounds checks.
        let levels: &mut [i32; 1024] = &mut self.levels;
        let coefficients: &[i16; 1024] = &self.coefficients;
        let energies: &mut [u8; 1024] = &mut self.energies;
        let (mut bits, mut saved) = (0.0f32, 0.0f32);
        let mut best = (lambda * empty.bits, 0usize, empty.bits, 0.0f32);
        let mut more = true;
        let mut ctx = initial;
        let mut here = steps_of[0];
        let mut token = &table[usize::from(here.band)][ctx];
        for c in 0..last {
            let position = here.position();
            if more {
                bits += token.more;
            }
            // Past the last coefficient of a full block: never read.
            let after = steps_of.get(c + 1).copied().unwrap_or(here);
            let next_table = &table[usize::from(after.band)];
            let nearest = levels[position].abs();
            if nearest == 0 {
                bits += token.zero;
                more = false;
                energies[position] = 0;
                ctx = after.context(energies);
                (here, token) = (after, &next_table[ctx]);
                continue;
            }
            let step = if c == 0 { steps.dc } else { steps.ac };
            let magnitude = i32::from(coefficients[position]).abs();
            let following = levels[after.position()].abs();
            let price = |level: i32, energies: &mut [u8; 1024]| {
                energies[position] = energy(level);
                let ctx = after.context(energies);
                let next = &next_table[ctx];
                let own = token.level(tail, level);
                let mut following_bits = 0.0;
                if c + 1 < last {
                    following_bits = next.level(tail, following);
                    if level != 0 {
                        following_bits += next.more;
                    }
                } else if level != 0 && c + 1 < area {
                    following_bits = next.end;
                }
                // Squared error saved: m² - (m - v)² = v (2m - v).
                let value = (level * step) >> shift;
                let gain = (value * (2 * magnitude - value)) as f32 * to_sse;
                (lambda * (own + following_bits) - gain, own, gain, ctx)
            };
            let mut level = nearest;
            let mut chosen = price(level, energies);
            // A level rounded down is seldom worth lowering again, but for
            // a lone one.
            if level == 1 || (level * step) >> shift > magnitude {
                let low = price(level - 1, energies);
                if low.0 < chosen.0 {
                    level -= 1;
                    chosen = low;
                } else {
                    energies[position] = energy(level);
                }
            }
            bits += chosen.1;
            saved += chosen.2;
            ctx = chosen.3;
            more = level != 0;
            levels[position] = if coefficients[position] < 0 {
                -level
            } else {
                level
            };
            if more {
                let end = if c + 1 < area {
                    next_table[ctx].end
                } else {
                    0.0
                };
                let total = lambda * (bits + end) - saved;
                if total < best.0 {
                    best = (total, c + 1, bits + end, saved);
                }
            }
            (here, token) = (after, &next_table[ctx]);
        }
        let (_, eob, bits, saved) = best;
        if eob == 0 {
            return empty;
        }
        out[..area].fill(0);
        for &position in &order.scan[..eob] {
            let position = usize::from(position);
            out[position] = levels[position] as i16;
        }
        TxCost {
            eob: eob as u16,
            bits,
            sse: (zero_sse - saved).max(0.0),
            zero_sse,
        }
    }

    /// Add the block of `levels` to the prediction in `dst`.
    pub(super) fn reconstruct(
        &mut self,
        dsp: &Dsp,
        quant: &PlaneQuant,
        (tx, ty): (TxSize, TxType),
        (levels, eob): (&[i16], usize),
        dst: (&mut [u8], usize),
    ) {
        let order = scan_order(tx, ty);
        let area = tx.area();
        let coefficients = &mut self.coefficients[..area];
        coefficients.fill(0);
        let (mut rows, mut columns) = (0, 0);
        let side_log2 = tx.log2();
        for &position in &order.scan[..eob] {
            let position = usize::from(position);
            let level = i32::from(levels[position]);
            if level != 0 {
                rows = rows.max((position >> side_log2) + 1);
                columns = columns.max((position & (tx.side() - 1)) + 1);
                coefficients[position] =
                    crate::transform::dequantize_level(tx, position, level, quant.steps) as i16;
            }
        }
        dsp.vp9_inverse_add(
            side_log2,
            crate::transform::passes(ty),
            coefficients,
            (rows, columns),
            dst,
        );
    }

    /// Record a block's tokens.
    pub(super) fn record(
        &mut self,
        recorder: &mut Recorder,
        model: Model,
        (levels, eob): (&[i16], usize),
        initial: usize,
    ) {
        let area = model.tx.area();
        let order: ScanOrder = scan_order(model.tx, model.ty);
        let bands: &[u8] = if model.tx == TxSize::Tx4 {
            &tables::BANDS_4X4
        } else {
            &tables::BANDS_8X8_PLUS
        };
        let (plane, reference) = (model.plane as usize, usize::from(model.inter));
        let slot = |band, ctx| coef_model(model.tx, plane, reference, band, ctx);
        let mut more = true;
        let mut ctx = initial;
        for (c, &position) in order.scan[..eob].iter().enumerate() {
            let position = usize::from(position);
            let band = usize::from(bands[c]);
            let id = slot(band, ctx);
            let level = i32::from(levels[position]);
            let magnitude = level.abs();
            let counts = &mut recorder.counts.coef[model.tx as usize][plane][reference][band][ctx];
            counts.tokens[magnitude.min(2) as usize] += 1;
            if more {
                counts.eob_branch += 1;
                recorder.coef(id, 0, true);
            }
            recorder.coef(id, 1, magnitude != 0);
            if magnitude != 0 {
                recorder.coef(id, 2, magnitude > 1);
                if magnitude > 1 {
                    // The pivot only prices the tail, which is recorded by
                    // node: any value gives the same decisions.
                    write_magnitude(
                        &mut |bit, prob, node| match node {
                            Some(node) => recorder.coef(id, 3 + node, bit),
                            None => recorder.fixed(bit, prob),
                        },
                        magnitude,
                        1,
                    );
                }
                recorder.fixed(level < 0, 128);
            }
            more = magnitude != 0;
            self.energies[position] = energy(magnitude);
            if c + 1 < area {
                let a = self.energies[usize::from(order.neighbors[2 * c + 2])];
                let b = self.energies[usize::from(order.neighbors[2 * c + 3])];
                ctx = usize::from((1 + a + b) >> 1);
            }
        }
        if eob < area {
            let band = usize::from(bands[eob]);
            let counts = &mut recorder.counts.coef[model.tx as usize][plane][reference][band][ctx];
            counts.eob_branch += 1;
            counts.tokens[EOB_MODEL_TOKEN] += 1;
            recorder.coef(slot(band, ctx), 0, false);
        }
    }
}
