//! Finds scrolled text: blocks of a picture that stand unchanged in
//! another, higher or lower. Text looks alike at reduced size and gives a
//! gradual search nothing to follow, but it moves by whole samples, so
//! equal samples find it at once.

use crate::common::{Picture, PlaneIndex};

/// Side of the compared blocks: their columns are aligned, their rows are
/// not.
const WIDTH: usize = 16;
const HEIGHT: usize = 8;
/// The bits of a hash that are kept.
const HASH: u64 = (1 << 48) - 1;
/// A block found more often than this says little.
const MOST: usize = 12;
/// Vectors offered per superblock.
pub(super) const OFFERED: usize = 2;

/// Every block of a picture by its hash.
pub(super) struct Lines {
    /// Per column of blocks, the hash and first row of each, in order of
    /// the hash: 48 bits of hash, 16 of row. Blocks of equal rows are left
    /// out.
    sorted: Vec<Vec<u64>>,
    /// The hash at every [`HEIGHT`]th row, 0 where left out.
    own: Vec<Vec<u64>>,
}

impl Lines {
    pub(super) fn new(picture: &Picture) -> Self {
        let luma = picture.plane(PlaneIndex::Y).view();
        let height = luma.height();
        let columns = luma.width() / WIDTH;
        let mut rows = vec![vec![0u64; height]; columns];
        for y in 0..height {
            for (column, samples) in rows.iter_mut().zip(luma.row(y).as_chunks::<WIDTH>().0) {
                let value = u128::from_le_bytes(*samples);
                column[y] = mix(value as u64 ^ mix((value >> 64) as u64));
            }
        }
        let hashes = |rows: &[u64]| -> Vec<u64> {
            rows.windows(HEIGHT)
                .map(|window| {
                    if window.iter().all(|&row| row == window[0]) {
                        return 0;
                    }
                    let hash = window.iter().fold(1u64, |hash, &row| {
                        mix(hash.wrapping_mul(31).wrapping_add(row))
                    });
                    (hash | 1) & HASH
                })
                .collect()
        };
        let (mut sorted, mut own) = (Vec::new(), Vec::new());
        for rows in rows {
            let hashes = hashes(&rows);
            own.push(hashes.iter().step_by(HEIGHT).copied().collect());
            let found = hashes.iter().enumerate().filter(|&(_, &hash)| hash != 0);
            let mut blocks: Vec<u64> = found.map(|(y, hash)| hash << 16 | y as u64).collect();
            blocks.sort_unstable();
            blocks.shrink_to_fit();
            sorted.push(blocks);
        }
        Self { sorted, own }
    }

    /// How far down (samples) most of the superblock at (`col`, `row`)
    /// stands in `other`: the likeliest distances, 0 for none.
    pub(super) fn moved(&self, other: &Self, (col, row): (usize, usize)) -> [i32; OFFERED] {
        let mut votes: Vec<(i32, f32)> = Vec::new();
        for column in col * 4..(col + 1) * 4 {
            for y in (row * 64..(row + 1) * 64 - HEIGHT + 1).step_by(HEIGHT) {
                let hash = self.own[column].get(y / HEIGHT).copied().unwrap_or(0);
                if hash == 0 {
                    continue;
                }
                let sorted = &other.sorted[column];
                let first = sorted.partition_point(|&block| block >> 16 < hash);
                let same = sorted[first..].iter().take_while(|&&b| b >> 16 == hash);
                let found: Vec<i32> = same
                    .take(MOST + 1)
                    .map(|&block| i32::from(block as u16) - y as i32)
                    .collect();
                if found.len() > MOST {
                    continue;
                }
                let weight = 1.0 / found.len().max(1) as f32;
                for by in found {
                    match votes.iter_mut().find(|(other, _)| *other == by) {
                        Some((_, vote)) => *vote += weight,
                        None => votes.push((by, weight)),
                    }
                }
            }
        }
        // Among equals the nearest.
        votes.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.abs().cmp(&b.0.abs())));
        votes.retain(|&(by, _)| by != 0);
        std::array::from_fn(|i| votes.get(i).map_or(0, |vote| vote.0))
    }
}

/// Spreads every bit of `value` over the result.
fn mix(value: u64) -> u64 {
    let value = (value ^ value >> 32).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    value ^ value >> 29
}
