//! VP9 sub-sample motion-compensation kernel (VP9 §8.5.2.4; libvpx
//! `vpx_convolve8_c` with the `vp9_filter.c` kernels, BSD-3-Clause, see
//! `THIRD_PARTY.md`): 8-tap filters at 1/16-sample positions, a horizontal
//! pass rounded and clipped to 8 bits, then a vertical pass likewise.
//! Identity phases (position 0) make the corresponding pass a copy, so
//! always running both passes equals libvpx's copy/horizontal/vertical/2-D
//! dispatch. This is the scalar reference; `simd` holds the AVX2 versions.

pub(crate) mod scaled;
#[allow(unsafe_code)]
pub(crate) mod simd;

use crate::common::{BitDepth, Sample};

/// Filter taps.
pub const VP9_TAPS: usize = 8;
/// Taps before the centre sample: the window starts this far up and left.
pub const VP9_TAPS_BEFORE: usize = 3;
/// Sub-sample positions per sample.
pub const VP9_POSITIONS: usize = 16;
/// Filter output precision (`FILTER_BITS`).
pub(crate) const FILTER_BITS: u32 = 7;

type Kernel = [[i16; VP9_TAPS]; VP9_POSITIONS];

/// `sub_pel_filters_8` (`EIGHTTAP`, "regular").
const REGULAR: Kernel = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 1, -5, 126, 8, -3, 1, 0],
    [-1, 3, -10, 122, 18, -6, 2, 0],
    [-1, 4, -13, 118, 27, -9, 3, -1],
    [-1, 4, -16, 112, 37, -11, 4, -1],
    [-1, 5, -18, 105, 48, -14, 4, -1],
    [-1, 5, -19, 97, 58, -16, 5, -1],
    [-1, 6, -19, 88, 68, -18, 5, -1],
    [-1, 6, -19, 78, 78, -19, 6, -1],
    [-1, 5, -18, 68, 88, -19, 6, -1],
    [-1, 5, -16, 58, 97, -19, 5, -1],
    [-1, 4, -14, 48, 105, -18, 5, -1],
    [-1, 4, -11, 37, 112, -16, 4, -1],
    [-1, 3, -9, 27, 118, -13, 4, -1],
    [0, 2, -6, 18, 122, -10, 3, -1],
    [0, 1, -3, 8, 126, -5, 1, 0],
];

/// `sub_pel_filters_8lp` (`EIGHTTAP_SMOOTH`).
const SMOOTH: Kernel = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [-3, -1, 32, 64, 38, 1, -3, 0],
    [-2, -2, 29, 63, 41, 2, -3, 0],
    [-2, -2, 26, 63, 43, 4, -4, 0],
    [-2, -3, 24, 62, 46, 5, -4, 0],
    [-2, -3, 21, 60, 49, 7, -4, 0],
    [-1, -4, 18, 59, 51, 9, -4, 0],
    [-1, -4, 16, 57, 53, 12, -4, -1],
    [-1, -4, 14, 55, 55, 14, -4, -1],
    [-1, -4, 12, 53, 57, 16, -4, -1],
    [0, -4, 9, 51, 59, 18, -4, -1],
    [0, -4, 7, 49, 60, 21, -3, -2],
    [0, -4, 5, 46, 62, 24, -3, -2],
    [0, -4, 4, 43, 63, 26, -2, -2],
    [0, -3, 2, 41, 63, 29, -2, -2],
    [0, -3, 1, 38, 64, 32, -1, -3],
];

/// `sub_pel_filters_8s` (`EIGHTTAP_SHARP`).
const SHARP: Kernel = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [-1, 3, -7, 127, 8, -3, 1, 0],
    [-2, 5, -13, 125, 17, -6, 3, -1],
    [-3, 7, -17, 121, 27, -10, 5, -2],
    [-4, 9, -20, 115, 37, -13, 6, -2],
    [-4, 10, -23, 108, 48, -16, 8, -3],
    [-4, 10, -24, 100, 59, -19, 9, -3],
    [-4, 11, -24, 90, 70, -21, 10, -4],
    [-4, 11, -23, 80, 80, -23, 11, -4],
    [-4, 10, -21, 70, 90, -24, 11, -4],
    [-3, 9, -19, 59, 100, -24, 10, -4],
    [-3, 8, -16, 48, 108, -23, 10, -4],
    [-2, 6, -13, 37, 115, -20, 9, -4],
    [-2, 5, -10, 27, 121, -17, 7, -3],
    [-1, 3, -6, 17, 125, -13, 5, -2],
    [0, 1, -3, 8, 127, -7, 3, -1],
];

/// `bilinear_filters` (`BILINEAR`).
const BILINEAR: Kernel = {
    let mut kernel = [[0; VP9_TAPS]; VP9_POSITIONS];
    let mut phase = 0;
    while phase < VP9_POSITIONS {
        kernel[phase][3] = 128 - 8 * phase as i16;
        kernel[phase][4] = 8 * phase as i16;
        phase += 1;
    }
    kernel
};

/// VP9 interpolation filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vp9Filter {
    /// `EIGHTTAP` (regular).
    Regular,
    /// `EIGHTTAP_SMOOTH`.
    Smooth,
    /// `EIGHTTAP_SHARP`.
    Sharp,
    /// `BILINEAR`.
    Bilinear,
}

impl Vp9Filter {
    pub(crate) fn kernel(self) -> &'static Kernel {
        match self {
            Self::Regular => &REGULAR,
            Self::Smooth => &SMOOTH,
            Self::Sharp => &SHARP,
            Self::Bilinear => &BILINEAR,
        }
    }
}

pub(crate) fn filter(samples: &[u8], taps: &[i16; VP9_TAPS], step: usize) -> u8 {
    filter_at(samples, taps, step, BitDepth::EIGHT)
}

/// One filtered sample of `depth`: the taps `step` apart, rounded and clipped.
#[inline]
fn filter_at<T: Sample>(samples: &[T], taps: &[i16; VP9_TAPS], step: usize, depth: BitDepth) -> T {
    let sum: i32 = taps
        .iter()
        .enumerate()
        .map(|(k, &t)| i32::from(t) * samples[k * step].to_i32())
        .sum();
    depth.clip_to((sum + (1 << (FILTER_BITS - 1))) >> FILTER_BITS)
}

/// Scalar oracle for strided prediction and averaging with the first reference.
pub(crate) fn vp9_convolve_into(
    filter_kind: Vp9Filter,
    window: &[u8],
    stride: usize,
    phase: (usize, usize),
    size: (usize, usize),
    dst: &mut [u8],
    dst_stride: usize,
    average: bool,
) {
    vp9_convolve_into_at(
        filter_kind,
        (window, stride),
        phase,
        size,
        (dst, dst_stride),
        average,
        BitDepth::EIGHT,
    );
}

/// [`vp9_convolve_into`] on samples of `depth`.
pub(crate) fn vp9_convolve_into_at<T: Sample>(
    filter_kind: Vp9Filter,
    (window, stride): (&[T], usize),
    (frac_x, frac_y): (usize, usize),
    (width, height): (usize, usize),
    (dst, dst_stride): (&mut [T], usize),
    average: bool,
    depth: BitDepth,
) {
    assert!(width <= 64 && height <= 64);
    let kernel = filter_kind.kernel();
    let centre = VP9_TAPS_BEFORE * stride + VP9_TAPS_BEFORE;
    // A zero phase is the identity filter: its pass is a copy (exactly
    // libvpx's copy / horizontal-only / vertical-only dispatch).
    match (frac_x, frac_y) {
        (0, 0) => {
            for y in 0..height {
                let row = &window[centre + y * stride..][..width];
                for (out, &pixel) in dst[y * dst_stride..y * dst_stride + width]
                    .iter_mut()
                    .zip(row)
                {
                    store(out, pixel, average);
                }
            }
        }
        (_, 0) => {
            for y in 0..height {
                let line = &window[centre - VP9_TAPS_BEFORE + y * stride..];
                for x in 0..width {
                    store(
                        &mut dst[y * dst_stride + x],
                        filter_at(&line[x..], &kernel[frac_x], 1, depth),
                        average,
                    );
                }
            }
        }
        (0, _) => {
            for y in 0..height {
                for x in 0..width {
                    let column = &window[VP9_TAPS_BEFORE + x + y * stride..];
                    store(
                        &mut dst[y * dst_stride + x],
                        filter_at(column, &kernel[frac_y], stride, depth),
                        average,
                    );
                }
            }
        }
        _ => {
            // The horizontal pass's rows in a ring of the vertical filter's
            // eight taps (a whole-block buffer, zeroed per call, was a third
            // of a 10-bit decode).
            let mut ring = [[T::default(); 64]; VP9_TAPS];
            let horizontal = |row: usize, ring: &mut [[T; 64]; VP9_TAPS]| {
                let line = &window[row * stride..];
                for (x, out) in ring[row % VP9_TAPS][..width].iter_mut().enumerate() {
                    *out = filter_at(&line[x..], &kernel[frac_x], 1, depth);
                }
            };
            for row in 0..VP9_TAPS - 1 {
                horizontal(row, &mut ring);
            }
            let taps = &kernel[frac_y];
            for y in 0..height {
                horizontal(y + VP9_TAPS - 1, &mut ring);
                for x in 0..width {
                    let sum: i32 = taps
                        .iter()
                        .enumerate()
                        .map(|(k, &t)| i32::from(t) * ring[(y + k) % VP9_TAPS][x].to_i32())
                        .sum();
                    let value = depth.clip_to((sum + (1 << (FILTER_BITS - 1))) >> FILTER_BITS);
                    store(&mut dst[y * dst_stride + x], value, average);
                }
            }
        }
    }
}

/// VP9 averages the two already clipped predictions with upward rounding.
#[inline]
fn store<T: Sample>(dst: &mut T, pixel: T, average: bool) {
    *dst = if average {
        T::from_i32((dst.to_i32() + pixel.to_i32() + 1) >> 1)
    } else {
        pixel
    };
}

/// Largest scaled reference step (`x_step_q4`): a reference at most twice
/// the frame size advances at most 2 samples per output sample.
pub const VP9_MAX_SCALED_STEP: usize = 32;
