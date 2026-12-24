//! Fast exponential, scalar and 4-wide, matching microGPT-Blood's bit-trick exp.
//! Within 7% of `exp` for the ranges softmax uses.

pub const EXP_SCALE: f32 = 12102203.1615614;
pub const EXP_BIAS: i32 = 1065353216;

pub fn fast_exp(x: f32) -> f32 {
    f32::from_bits(((x * EXP_SCALE) as i32).wrapping_add(EXP_BIAS) as u32)
}

pub fn fast_exp4(x: [f32; 4]) -> [f32; 4] {
    [
        fast_exp(x[0]),
        fast_exp(x[1]),
        fast_exp(x[2]),
        fast_exp(x[3]),
    ]
}
