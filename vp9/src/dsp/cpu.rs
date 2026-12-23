//! Instruction-set selection.

/// An instruction set a kernel implementation targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    /// Portable Rust; the reference every other implementation must match.
    Scalar,
    /// x86-64 AVX2 (implies SSE4.1/SSSE3).
    Avx2,
}

impl Isa {
    /// The fastest supported ISA.
    #[must_use]
    pub fn best() -> Isa {
        if std::arch::is_x86_feature_detected!("avx2") {
            Isa::Avx2
        } else {
            Isa::Scalar
        }
    }
}
