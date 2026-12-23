//! AVX2 largest coefficient magnitude (VP9's all-zero test).

use core::arch::x86_64::{
    __m256i, _mm256_abs_epi16, _mm256_loadu_si256, _mm256_max_epu16, _mm256_set1_epi16,
    _mm256_setzero_si256, _mm256_subs_epu16, _mm256_testz_si256,
};

/// Load one packet as unsigned magnitudes, including `i16::MIN`.
#[inline]
#[target_feature(enable = "avx2")]
fn magnitudes(packet: &[i16; 16]) -> __m256i {
    // SAFETY: the array covers a whole unaligned vector load.
    _mm256_abs_epi16(unsafe { _mm256_loadu_si256(packet.as_ptr().cast()) })
}

/// AVX2 threshold test. Subtraction saturates every in-range lane to zero,
/// so neither a horizontal maximum nor lane extraction is needed.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn within_limit(coefficients: &[i16], limit: u16) -> bool {
    let (packets, tail) = coefficients.as_chunks::<16>();
    let largest = match packets {
        [a] => magnitudes(a),
        [a, b, c, d] => _mm256_max_epu16(
            _mm256_max_epu16(magnitudes(a), magnitudes(b)),
            _mm256_max_epu16(magnitudes(c), magnitudes(d)),
        ),
        _ => packets.iter().fold(_mm256_setzero_si256(), |max, packet| {
            _mm256_max_epu16(max, magnitudes(packet))
        }),
    };
    let excess = _mm256_subs_epu16(largest, _mm256_set1_epi16(limit as i16));
    _mm256_testz_si256(excess, excess) == 1 && super::within_limit(tail, limit)
}
