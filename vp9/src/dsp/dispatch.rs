//! [`Dsp`]: a per-instance table of kernel implementations behind safe methods.
//!
//! Soundness rests on two checks, both made here and nowhere else:
//!
//! 1. The table for an ISA is only built when [`Isa::best`] found that the CPU
//!    can run it.
//! 2. Every call validates its views against the block size before calling
//!    a kernel, which is what the kernel contract (`pixel` module docs)
//!    requires.

#![allow(unsafe_code)]

use crate::common::{PlaneView, PlaneViewMut};
use crate::dsp::block::BlockSize;
use crate::dsp::cpu::Isa;
use crate::dsp::diff::{self, DiffFns, SUBPEL_VARIANCE_POSITIONS, Variance};
use crate::dsp::pixel::{self, PixelFns};
use crate::dsp::sample::{self, SampleFns};
use crate::dsp::txfm::{self, DctSize, TxfmFns};

/// Pixel kernels for one ISA. Cheap to copy; create one per encoder or
/// decoder instance.
#[derive(Debug, Clone, Copy)]
pub struct Dsp {
    pixel: PixelFns,
    sample: SampleFns,
    txfm: TxfmFns,
    diff: DiffFns,
    last_nonzero_wide: crate::dsp::txfm::end_of_block::WideEobFn,
    vp9_mc: crate::dsp::mc::vp9::simd::ConvolveFn,
    vp9_inverse_add: crate::dsp::txfm::vp9::inverse::AddKernel,
    vp9_inverse_add4: crate::dsp::txfm::vp9::inverse::Add4Kernel,
    vp9_filter: crate::dsp::deblock::vp9_packed::FilterFn,
    vp9_magnitude_limit: crate::dsp::txfm::vp9::quant::MagnitudeLimitFn,
    vp9_intra: crate::dsp::intra::vp9::PredictFn,
}

impl Dsp {
    /// Kernels for the fastest ISA this CPU supports.
    #[must_use]
    pub fn new() -> Self {
        Self::with_isa(Isa::best())
    }

    /// Kernels for `isa`, which this CPU must support.
    pub(crate) fn with_isa(isa: Isa) -> Self {
        let (pixel, sample, txfm, diff) = match isa {
            Isa::Avx2 => {
                assert!(Isa::best() == Isa::Avx2, "this processor has no AVX2");
                // SAFETY: AVX2 support was checked just above.
                unsafe {
                    (
                        pixel::avx2::pixel_fns(),
                        sample::avx2::sample_fns(),
                        txfm::avx2::txfm_fns(),
                        diff::avx2::diff_fns(),
                    )
                }
            }
            Isa::Scalar => (
                pixel::scalar::pixel_fns(),
                sample::scalar::sample_fns(),
                txfm::scalar::txfm_fns(),
                diff::scalar::diff_fns(),
            ),
        };
        Self {
            pixel,
            sample,
            txfm,
            diff,
            last_nonzero_wide: crate::dsp::txfm::end_of_block::wide_kernel::<false>(isa),
            vp9_mc: crate::dsp::mc::vp9::simd::kernel(isa),
            vp9_inverse_add: crate::dsp::txfm::vp9::inverse::add_kernel(isa),
            vp9_inverse_add4: crate::dsp::txfm::vp9::inverse::add4_kernel(isa),
            vp9_filter: crate::dsp::deblock::vp9_packed::kernel(isa),
            vp9_magnitude_limit: crate::dsp::txfm::vp9::quant::magnitude_limit_kernel(isa),
            vp9_intra: crate::dsp::intra::vp9::kernel(isa),
        }
    }

    /// [`Dsp::sad_x4`] with the four candidates given as top-left positions
    /// (`x`, `y`) inside one `reference` view, the form motion searches use:
    /// checking a position is two comparisons, much cheaper than building a
    /// view per candidate.
    ///
    /// # Panics
    ///
    /// If `src` is smaller than `size` or a candidate block leaves `reference`.
    #[must_use]
    pub fn sad_x4_at(
        &self,
        size: BlockSize,
        src: &PlaneView<'_>,
        reference: &PlaneView<'_>,
        positions: [(usize, usize); 4],
    ) -> [u32; 4] {
        check_covers(size, src, "source");
        let refs = candidate_slices(size, reference, positions);
        let kernel = self.pixel.sad_x4[size.width_class()];
        // SAFETY: the source view covers the block and every candidate slice
        // covers its block at the reference stride (checked above and in
        // `candidate_slices`); the table matches a supported ISA.
        unsafe {
            kernel(
                src.data(),
                src.stride(),
                refs,
                reference.stride(),
                size.height(),
            )
        }
    }

    /// Sum of absolute Hadamard-transformed differences (see the `pixel`
    /// module docs for tiling and normalisation).
    ///
    /// # Panics
    ///
    /// If either view is smaller than `size`.
    #[must_use]
    #[allow(
        clippy::inline_always,
        reason = "constant block sizes eliminate SATD dispatch and redundant view checks"
    )]
    #[inline(always)]
    pub fn satd(&self, size: BlockSize, src: &PlaneView<'_>, rf: &PlaneView<'_>) -> u32 {
        check_covers(size, src, "source");
        check_covers(size, rf, "reference");
        let (w, h) = (size.width(), size.height());
        let kernel = if w >= 8 && h >= 8 {
            self.pixel.satd_8x8
        } else {
            self.pixel.satd_4x4
        };
        // SAFETY: both views cover the block (checked above) and the table
        // matches a supported ISA (checked in `with_isa`).
        unsafe { kernel(src.data(), src.stride(), rf.data(), rf.stride(), w, h) }
    }

    /// Fill all of `dst` with the 2x downscale of the top-left
    /// `2 * dst.width()` x `2 * dst.height()` region of `src`: each output is
    /// the rounded mean of a 2x2 box.
    ///
    /// # Panics
    ///
    /// If `src` is smaller than twice `dst` in either dimension.
    pub fn downscale_2x(&self, src: &PlaneView<'_>, dst: &mut PlaneViewMut<'_>) {
        let (w, h) = (dst.width(), dst.height());
        assert!(
            src.width() >= 2 * w && src.height() >= 2 * h,
            "downscale_2x source {}x{} is smaller than twice the {w}x{h} destination",
            src.width(),
            src.height()
        );
        if w == 0 || h == 0 {
            return;
        }
        let dst_stride = dst.stride();
        // SAFETY: the views cover the source and destination regions
        // (checked above and by the view constructors) and the table matches
        // a supported ISA.
        unsafe {
            (self.sample.downscale_2x)(src.data(), src.stride(), dst.data_mut(), dst_stride, w, h);
        }
    }

    /// Variance of `src` against libaom's bilinear prediction from
    /// `reference` at 1/8-sample offsets (`diff` module docs). `reference`
    /// starts at the whole-sample position and must cover `(w + 1)` x
    /// `(h + 1)` samples.
    ///
    /// # Panics
    ///
    /// If a view is too small or an offset is 8 or more.
    #[must_use]
    pub fn sub_pixel_variance(
        &self,
        size: BlockSize,
        reference: &PlaneView<'_>,
        x_offset: usize,
        y_offset: usize,
        src: &PlaneView<'_>,
    ) -> Variance {
        let (w, h) = (size.width(), size.height());
        assert!(
            reference.width() > w && reference.height() > h,
            "sub-pixel reference {}x{} is smaller than {}x{}",
            reference.width(),
            reference.height(),
            w + 1,
            h + 1
        );
        assert!(
            x_offset < SUBPEL_VARIANCE_POSITIONS && y_offset < SUBPEL_VARIANCE_POSITIONS,
            "sub-pixel offsets ({x_offset}, {y_offset}) out of range"
        );
        check_covers(size, src, "source");
        // SAFETY: as for `residual`.
        unsafe {
            (self.diff.sub_pixel_variance[size.width_class()])(
                reference.data(),
                reference.stride(),
                x_offset,
                y_offset,
                src.data(),
                src.stride(),
                h,
            )
        }
    }

    /// Sum of squared differences between two equally sized planes.
    ///
    /// # Panics
    ///
    /// If the planes differ in size.
    #[must_use]
    pub fn sse(&self, a: &PlaneView<'_>, b: &PlaneView<'_>) -> u64 {
        assert!(
            (a.width(), a.height()) == (b.width(), b.height()),
            "sse: {}x{} and {}x{} planes",
            a.width(),
            a.height(),
            b.width(),
            b.height()
        );
        // SAFETY: the ISA was checked at installation, and both views have
        // the same dimensions and validate their own coverage.
        unsafe { (self.diff.plane_sse)(a, b) }
    }

    /// Scan position plus one of the last nonzero 32-bit level, or zero
    /// when every level is zero. `table` maps raster positions to scan
    /// positions plus one.
    ///
    /// # Panics
    ///
    /// If the slices differ in length.
    #[must_use]
    pub fn last_nonzero_wide(&self, levels: &[i32], table: &[u16]) -> usize {
        assert_eq!(levels.len(), table.len(), "end-of-block table length");
        // SAFETY: the dispatch table contains only kernels for a supported ISA.
        unsafe { (self.last_nonzero_wide)(levels, table).0 }
    }

    /// [`Self::av1_forward_dct`] with raster (row-major) coefficients, the
    /// layout VP9 uses.
    ///
    /// # Panics
    ///
    /// As [`Self::av1_forward_dct`].
    pub fn av1_forward_dct_raster(
        &self,
        size: DctSize,
        residual: &[i16],
        stride: usize,
        out: &mut [i16],
    ) {
        let n = size.side();
        assert!(
            crate::dsp::bounds::covers_rect(residual.len(), stride, n, n) && out.len() >= n * n,
            "AV1 forward DCT slices do not cover {n}x{n}"
        );
        // SAFETY: the table matches a supported ISA; the slices cover the
        // block (as `av1_forward_dct`).
        unsafe { (self.txfm.forward_dct_raster[size as usize])(residual, stride, out) }
    }

    /// VP9 quantization of the 16-bit `coefficients` into `levels`: index 0
    /// at `dc`, the rest at `ac` (`vp9_quant` module docs), by the shared
    /// quantiser of the AV1 family (`txfm` module docs). Returns whether any
    /// level is nonzero.
    ///
    /// # Panics
    ///
    /// If the slices differ in length.
    pub fn vp9_quantize(
        &self,
        coefficients: &[i16],
        dc: &crate::dsp::Vp9QuantStep,
        ac: &crate::dsp::Vp9QuantStep,
        levels: &mut [i32],
    ) -> bool {
        assert_eq!(
            coefficients.len(),
            levels.len(),
            "VP9 quantize lengths differ"
        );
        let q = crate::dsp::txfm::vp9::quant::terms(dc, ac);
        // SAFETY: the table matches the checked CPU ISA; `levels` covers
        // `coefficients`.
        unsafe { (self.txfm.quantize_from_widening)(coefficients, &q, levels) != 0 }
    }

    /// Whether all VP9 transform coefficients have magnitude at most `limit`.
    #[must_use]
    pub fn vp9_coefficients_within_limit(&self, coefficients: &[i16], limit: u32) -> bool {
        let limit = limit.min(u32::from(u16::MAX)) as u16;
        // SAFETY: the table matches the checked CPU ISA; the kernel reads
        // only within the slice.
        unsafe { (self.vp9_magnitude_limit)(coefficients, limit) }
    }

    /// [`Self::vp9_inverse_transform`] added to the prediction in the
    /// block at the start of `dst` (rows `dst_stride` apart), clipped to 8
    /// bits; `log2` 2..=5 (4x4 to 32x32). The free `vp9_inverse_add` is the
    /// scalar oracle of 8x8 and larger. `nonzero`
    /// is `(rows, columns)`: every coefficient at or past row `rows` or
    /// column `columns` must be zero (the decoder knows where its tokens
    /// went). The kernels pick their zero-region variant from it: DC only,
    /// a top-left 4x4/8x8/16x16 corner, or the whole block (libvpx's eob
    /// classes).
    ///
    /// # Panics
    ///
    /// As [`Self::vp9_inverse_transform`], if a coefficient outside the
    /// extent is nonzero (debug builds), or if `dst` is too small.
    // Keep the checked dispatch outside the decoder's reconstruction loop.
    #[inline(never)]
    pub fn vp9_inverse_add(
        &self,
        log2: u8,
        (columns, rows): (crate::dsp::Vp9Pass, crate::dsp::Vp9Pass),
        input: &[i16],
        nonzero: (usize, usize),
        (dst, dst_stride): (&mut [u8], usize),
    ) {
        assert!((2..=5).contains(&log2), "VP9 transform size outside 4..=32");
        assert!(
            log2 != 5 || (columns == crate::dsp::Vp9Pass::Dct && rows == crate::dsp::Vp9Pass::Dct),
            "VP9 32-point ADST is unsupported"
        );
        let side = 1_usize << log2;
        let input = &input[..side * side];
        debug_assert!(
            input
                .iter()
                .enumerate()
                .all(|(i, &c)| c == 0 || (i / side < nonzero.0 && i % side < nonzero.1))
        );
        assert!(
            dst_stride >= side
                && (side - 1)
                    .checked_mul(dst_stride)
                    .and_then(|last| last.checked_add(side))
                    .is_some_and(|end| end <= dst.len())
        );
        // SAFETY: the table matches the checked CPU ISA; the slices cover the
        // validated transform and destination block.
        unsafe {
            if log2 == 2 {
                (self.vp9_inverse_add4)(
                    columns,
                    rows,
                    input.first_chunk().expect("checked 4x4 coefficients"),
                    nonzero,
                    dst,
                    dst_stride,
                );
            } else {
                (self.vp9_inverse_add)(log2, columns, rows, input, nonzero, dst, dst_stride);
            }
        }
    }

    /// VP9 intra prediction of a `side`x`side` transform block (4, 8, 16 or
    /// 32) from its gathered `edges` into `out` (row stride `side`).
    ///
    /// # Panics
    ///
    /// If `side` is not a VP9 transform side or `out` is shorter than
    /// `side * side`.
    pub fn vp9_intra_predict(
        &self,
        mode: crate::dsp::Vp9IntraMode,
        side: usize,
        edges: &crate::dsp::Vp9IntraEdges,
        out: &mut [u8],
    ) {
        assert!(matches!(side, 4 | 8 | 16 | 32), "VP9 transform side {side}");
        debug_assert!(
            side == 4
                || edges.above[side + 1..=2 * side]
                    .iter()
                    .all(|&s| s == edges.above[side]),
            "VP9 above-right samples must repeat the last above sample past 4x4"
        );
        let out = &mut out[..side * side];
        // SAFETY: the table matches the checked CPU ISA; kernels index only
        // within `out` and the fixed-size edge arrays.
        unsafe { (self.vp9_intra)(mode, side, edges, out) }
    }

    /// VP9 prediction directly into strided picture rows, with the source-window
    /// and size contract of [`Self::vp9_convolve`]. Padding between rows is preserved.
    pub fn vp9_convolve_into(
        &self,
        kind: crate::dsp::Vp9Filter,
        window: &[u8],
        stride: usize,
        phase: (usize, usize),
        size: (usize, usize),
        dst: &mut [u8],
        dst_stride: usize,
    ) {
        self.vp9_convolve_mode(kind, window, stride, phase, size, dst, dst_stride, false);
    }

    /// Predict and average into existing strided picture rows. Combines the
    /// clipped prediction with each destination byte as `(a + b + 1) >> 1`.
    /// Source-window and size contracts are as [`Self::vp9_convolve_into`].
    pub fn vp9_convolve_avg_into(
        &self,
        kind: crate::dsp::Vp9Filter,
        window: &[u8],
        stride: usize,
        phase: (usize, usize),
        size: (usize, usize),
        dst: &mut [u8],
        dst_stride: usize,
    ) {
        self.vp9_convolve_mode(kind, window, stride, phase, size, dst, dst_stride, true);
    }

    fn vp9_convolve_mode(
        &self,
        kind: crate::dsp::Vp9Filter,
        window: &[u8],
        stride: usize,
        phase: (usize, usize),
        (width, height): (usize, usize),
        dst: &mut [u8],
        dst_stride: usize,
        average: bool,
    ) {
        assert!(
            width <= crate::dsp::mc::vp9::simd::MAX_SIDE
                && height <= crate::dsp::mc::vp9::simd::MAX_SIDE
                && phase.0 < crate::dsp::mc::vp9::VP9_POSITIONS
                && phase.1 < crate::dsp::mc::vp9::VP9_POSITIONS
        );
        if width == 0 || height == 0 {
            return;
        }
        crate::dsp::mc::generic::check_plane(
            window,
            stride,
            width + crate::dsp::VP9_TAPS - 1,
            height + crate::dsp::VP9_TAPS - 1,
        );
        crate::dsp::mc::generic::check_plane(dst, dst_stride, width, height);
        // SAFETY: the dispatch table matches this CPU. The assertions cover
        // every source tap and destination store, including exact final rows.
        unsafe {
            (self.vp9_mc)(
                kind,
                window,
                stride,
                phase,
                (width, height),
                dst,
                dst_stride,
                average,
            );
        }
    }

    /// VP9 deblocking with the same arguments as [`crate::dsp::vp9_filter_edge`].
    /// The full SIMD footprint is checked up front. If it does not fit, use
    /// the scalar function so that its lazy outer-tap access remains unchanged.
    /// Zero lines do nothing. Arbitrary strides and short tails use the oracle.
    pub fn vp9_filter_edge(
        &self,
        data: &mut [u8],
        edge: usize,
        step: usize,
        along: usize,
        lines: usize,
        width: crate::dsp::Vp9FilterWidth,
        limits: crate::dsp::Vp9FilterLimits,
    ) {
        if lines == 0 {
            return;
        }
        let reach: usize = if width == crate::dsp::Vp9FilterWidth::Sixteen {
            8
        } else {
            4
        };
        let before = reach.checked_mul(step).is_some_and(|before| edge >= before);
        let last = (lines - 1)
            .checked_mul(along)
            .and_then(|x| edge.checked_add(x))
            .and_then(|x| (reach - 1).checked_mul(step).and_then(|y| x.checked_add(y)))
            .is_some_and(|last| last < data.len());
        if !before || !last {
            crate::dsp::vp9_filter_edge(data, edge, step, along, lines, width, limits);
            return;
        }
        // SAFETY: construction checked the ISA; the checks above cover every tap.
        unsafe {
            (self.vp9_filter)(data, edge, step, along, lines, width, limits);
        }
    }

    /// [`Dsp::sad`] with the reference block given as a top-left position
    /// (`x`, `y`) inside a `reference` view, the form motion searches use (see
    /// [`Dsp::sad_x4_at`]).
    ///
    /// # Panics
    ///
    /// If `src` is smaller than `size` or the reference block leaves
    /// `reference`.
    #[must_use]
    pub fn sad_at(
        &self,
        size: BlockSize,
        src: &PlaneView<'_>,
        reference: &PlaneView<'_>,
        position: (usize, usize),
    ) -> u32 {
        check_covers(size, src, "source");
        let rf = block_slice(size, reference, position);
        let kernel = self.pixel.sad[size.width_class()];
        // SAFETY: the source view covers the block, the reference slice covers
        // its block at the reference stride (checked above and in
        // `block_slice`); the table matches a supported ISA.
        unsafe {
            kernel(
                src.data(),
                src.stride(),
                rf,
                reference.stride(),
                size.height(),
            )
        }
    }

    /// `src - pred` of a `size` block into `out` (row-major at `out_stride`).
    ///
    /// # Panics
    ///
    /// If a view is smaller than `size`, `out_stride < w`, or `out` does not
    /// cover `h` rows.
    pub fn residual(
        &self,
        size: BlockSize,
        src: &PlaneView<'_>,
        pred: &PlaneView<'_>,
        out: &mut [i16],
        out_stride: usize,
    ) {
        check_covers(size, src, "source");
        check_covers(size, pred, "prediction");
        check_covers_i16(size, out.len(), out_stride, "residual");
        // SAFETY: every slice covers the block (checked above); the table
        // matches a supported ISA.
        unsafe {
            (self.diff.residual[size.width_class()])(
                src.data(),
                src.stride(),
                pred.data(),
                pred.stride(),
                out,
                out_stride,
                size.height(),
            );
        }
    }
}

/// The data of four `size` blocks at `positions` inside `reference`, each
/// slice covering its block at the reference stride.
fn candidate_slices<'a>(
    size: BlockSize,
    reference: &PlaneView<'a>,
    positions: [(usize, usize); 4],
) -> [&'a [u8]; 4] {
    positions.map(|position| block_slice(size, reference, position))
}

/// The data of the `size` block at `position` inside `reference`, covering
/// the block at the reference stride.
fn block_slice<'a>(size: BlockSize, reference: &PlaneView<'a>, (x, y): (usize, usize)) -> &'a [u8] {
    // Checked additions: a huge position must not wrap around and pass.
    let fits = x
        .checked_add(size.width())
        .is_some_and(|end| end <= reference.width())
        && y.checked_add(size.height())
            .is_some_and(|end| end <= reference.height());
    assert!(
        fits,
        "block at ({x}, {y}) leaves the {}x{} reference",
        reference.width(),
        reference.height()
    );
    &reference.data()[y * reference.stride() + x..]
}

#[allow(
    clippy::inline_always,
    reason = "per-call bounds check; out of line it showed as a separate hot function in callgrind"
)]
#[inline(always)]
pub(crate) fn check_covers<T: crate::common::Sample>(
    size: BlockSize,
    view: &PlaneView<'_, T>,
    what: &str,
) {
    assert!(
        view.width() >= size.width() && view.height() >= size.height(),
        "{what} view {}x{} is smaller than the {}x{} block",
        view.width(),
        view.height(),
        size.width(),
        size.height()
    );
}

/// An `i16` buffer of `len` values at `stride` must cover the block.
#[allow(
    clippy::inline_always,
    reason = "per-call bounds check; out of line it showed as a separate hot function in callgrind"
)]
#[inline(always)]
pub(crate) fn check_covers_i16(size: BlockSize, len: usize, stride: usize, what: &str) {
    let (w, h) = (size.width(), size.height());
    assert!(
        crate::dsp::bounds::covers_rect(len, stride, w, h),
        "{what} buffer of {len} values at stride {stride} does not cover {w}x{h}"
    );
}
