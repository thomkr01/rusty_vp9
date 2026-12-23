//! VP9 inverse-transform dispatch with the unchanged scalar fallback.

use crate::dsp::{Isa, Vp9Pass};

mod packed;

/// `(log2, columns, rows, coefficients, (nonzero rows, nonzero columns),
/// dst, dst_stride)`: the inverse added into `dst`
/// ([`crate::dsp::Dsp::vp9_inverse_add`]).
pub(crate) type AddKernel =
    unsafe fn(u8, Vp9Pass, Vp9Pass, &[i16], (usize, usize), &mut [u8], usize);

/// Separate 4x4 entry keeps the tiny transform outside the large inverse frame.
pub(crate) type Add4Kernel =
    unsafe fn(Vp9Pass, Vp9Pass, &[i16; 16], (usize, usize), &mut [u8], usize);

pub(crate) fn add4_kernel(isa: Isa) -> Add4Kernel {
    match isa {
        Isa::Avx2 => packed::avx2::inverse_add4,
        _ => scalar_add4,
    }
}

fn scalar_add4(
    columns: Vp9Pass,
    rows: Vp9Pass,
    input: &[i16; 16],
    nonzero: (usize, usize),
    dst: &mut [u8],
    stride: usize,
) {
    crate::dsp::txfm::vp9::vp9_inverse4_add(columns, rows, input, nonzero, dst, stride);
}

pub(crate) fn add_kernel(isa: Isa) -> AddKernel {
    match isa {
        Isa::Avx2 => packed::avx2::inverse_add,
        _ => scalar_add,
    }
}

/// The scalar oracle; the extent is only a hint for the SIMD kernels.
fn scalar_add(
    log2: u8,
    columns: Vp9Pass,
    rows: Vp9Pass,
    input: &[i16],
    _nonzero: (usize, usize),
    dst: &mut [u8],
    dst_stride: usize,
) {
    crate::dsp::txfm::vp9::vp9_inverse_add(log2, columns, rows, input, dst, dst_stride);
}
