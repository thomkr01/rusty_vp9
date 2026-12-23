//! Scalar reference residual and variance kernels.

use super::{DiffFns, Variance, bilinear_taps};

pub(crate) fn diff_fns() -> DiffFns {
    DiffFns {
        residual: [
            residual::<4, false>,
            residual::<8, false>,
            residual::<16, false>,
            residual::<32, false>,
            residual::<64, false>,
        ],
        sub_pixel_variance: [
            sub_pixel_variance::<4>,
            sub_pixel_variance::<8>,
            sub_pixel_variance::<16>,
            sub_pixel_variance::<32>,
            sub_pixel_variance::<64>,
        ],
        plane_sse,
    }
}

fn residual<const W: usize, const SUM_ABS: bool>(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
    out: &mut [i16],
    out_stride: usize,
    h: usize,
) -> u32 {
    let mut sum = 0;
    for r in 0..h {
        for c in 0..W {
            out[r * out_stride + c] =
                i16::from(src[r * src_stride + c]) - i16::from(pred[r * pred_stride + c]);
            if SUM_ABS {
                sum += u32::from(out[r * out_stride + c].unsigned_abs());
            }
        }
    }
    sum
}

fn variance<const W: usize>(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
    h: usize,
) -> Variance {
    let (mut sse, mut sum) = (0u32, 0i32);
    for r in 0..h {
        for c in 0..W {
            let d = i32::from(src[r * src_stride + c]) - i32::from(pred[r * pred_stride + c]);
            sum += d;
            sse += (d * d) as u32;
        }
    }
    Variance { sse, sum }
}

/// One libaom bilinear tap pair applied to two samples.
fn bilinear(a: i32, b: i32, (f0, f1): (i16, i16)) -> i32 {
    (a * i32::from(f0) + b * i32::from(f1) + 64) >> 7
}

fn sub_pixel_variance<const W: usize>(
    rf: &[u8],
    ref_stride: usize,
    x_offset: usize,
    y_offset: usize,
    src: &[u8],
    src_stride: usize,
    h: usize,
) -> Variance {
    let (fx, fy) = (bilinear_taps(x_offset), bilinear_taps(y_offset));
    let first: Vec<i32> = (0..=h)
        .flat_map(|r| {
            (0..W).map(move |c| {
                let row = &rf[r * ref_stride..];
                bilinear(i32::from(row[c]), i32::from(row[c + 1]), fx)
            })
        })
        .collect();
    let mut pred = vec![0u8; W * h];
    for r in 0..h {
        for c in 0..W {
            pred[r * W + c] = bilinear(first[r * W + c], first[(r + 1) * W + c], fy) as u8;
        }
    }
    variance::<W>(src, src_stride, &pred, W, h)
}

/// Total squared error, in raster order, between same-sized planes.
fn plane_sse(a: &crate::common::PlaneView<'_>, b: &crate::common::PlaneView<'_>) -> u64 {
    a.rows()
        .zip(b.rows())
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
        .sum()
}
