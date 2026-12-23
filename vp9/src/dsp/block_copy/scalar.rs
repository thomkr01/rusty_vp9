//! Portable copy/average/scale reference, also used for exact SIMD tails.

pub(super) struct Scalar;
impl super::rows::Ops for Scalar {
    const COPY_BYTES: usize = 16;
    #[inline(never)]
    unsafe fn copy_width<const W: usize, const AVG: bool>(
        src: &[u8],
        ss: usize,
        dst: &mut [u8],
        ds: usize,
        w: usize,
        h: usize,
    ) {
        // SAFETY: forwarded rectangle and ISA contract. Only this width's
        // loop can contribute register saves to its frame.
        unsafe { super::rows::copy_width::<Self, W, AVG>(src, ss, dst, ds, w, h) }
    }

    #[inline]
    unsafe fn copy<const N: usize, const AVG: bool>(src: *const u8, dst: *mut u8) {
        // SAFETY: the caller provides N initialized, nonoverlapping samples.
        unsafe {
            if AVG {
                for x in 0..N {
                    *dst.add(x) =
                        ((u16::from(*src.add(x)) + u16::from(*dst.add(x)) + 1) >> 1) as u8;
                }
            } else {
                dst.cast::<[u8; N]>()
                    .write_unaligned(src.cast::<[u8; N]>().read_unaligned());
            }
        }
    }
}
