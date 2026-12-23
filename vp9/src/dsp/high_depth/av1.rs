use std::fmt::Debug;

/// A dequantised transform coefficient.
pub trait Av1Coefficient: Copy + Default + Debug + Send + Sync + 'static {
    /// `value` stored (the caller has clamped it to the depth's range).
    fn from_i32(value: i32) -> Self;
    /// The coefficient as `i32`.
    fn to_i32(self) -> i32;
}

impl Av1Coefficient for i16 {
    #[inline]
    fn from_i32(value: i32) -> Self {
        value as i16
    }
    #[inline]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }
}
