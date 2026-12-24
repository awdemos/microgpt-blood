//! 4-wide f32 SIMD primitives for the decoder's hot loops.
//!
//! Three interchangeable backends behind one `V16` API:
//! - aarch64: NEON intrinsics (baseline aarch64 includes NEON)
//! - x86_64: SSE2 intrinsics (baseline x86-64 includes SSE2; no FMA required)
//! - everything else: portable scalar `[f32; 4]` (LLVM may still vectorize)
//!
//! All `unsafe` in this crate lives here, contained in raw-pointer loads and
//! stores that require the caller to pass slices with at least 4 readable
//! floats at the offset. The decoder's parity test (logits within 2e-5 of the
//! Trainer, which never uses this module) is the correctness gate for every
//! backend.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
type Raw = float32x4_t;
#[cfg(target_arch = "x86_64")]
type Raw = __m128;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
type Raw = [f32; 4];

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use crate::math::fast_exp;
use crate::math::{EXP_BIAS, EXP_SCALE};

/// One 4-wide f32 vector. `Copy`, fixed size, no padding guarantees beyond
/// what the backend gives.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct V16(Raw);

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl V16 {
    #[inline(always)]
    pub fn splat(x: f32) -> Self {
        #[cfg(target_arch = "aarch64")]
        return Self(unsafe { vdupq_n_f32(x) });
        #[cfg(target_arch = "x86_64")]
        return Self(unsafe { _mm_set1_ps(x) });
    }

    /// Reads `s[0..4]`. Safety: `s.len() >= 4`.
    #[inline(always)]
    pub fn load(s: &[f32]) -> Self {
        debug_assert!(s.len() >= 4);
        #[cfg(target_arch = "aarch64")]
        let v = unsafe { vld1q_f32(s.as_ptr()) };
        #[cfg(target_arch = "x86_64")]
        let v = unsafe { _mm_loadu_ps(s.as_ptr()) };
        Self(v)
    }

    /// Writes `s[0..4]`. Safety: `s.len() >= 4`.
    #[inline(always)]
    pub fn store(s: &mut [f32], v: Self) {
        debug_assert!(s.len() >= 4);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            vst1q_f32(s.as_mut_ptr(), v.0)
        };
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_storeu_ps(s.as_mut_ptr(), v.0)
        };
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        return Self(unsafe { vaddq_f32(self.0, o.0) });
        #[cfg(target_arch = "x86_64")]
        return Self(unsafe { _mm_add_ps(self.0, o.0) });
    }

    #[inline(always)]
    pub fn mul(self, o: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        return Self(unsafe { vmulq_f32(self.0, o.0) });
        #[cfg(target_arch = "x86_64")]
        return Self(unsafe { _mm_mul_ps(self.0, o.0) });
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        return Self(unsafe { vsubq_f32(self.0, o.0) });
        #[cfg(target_arch = "x86_64")]
        return Self(unsafe { _mm_sub_ps(self.0, o.0) });
    }

    #[inline(always)]
    pub fn max(self, o: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        return Self(unsafe { vmaxq_f32(self.0, o.0) });
        #[cfg(target_arch = "x86_64")]
        return Self(unsafe { _mm_max_ps(self.0, o.0) });
    }

    #[inline(always)]
    pub fn div(self, o: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        return Self(unsafe { vdivq_f32(self.0, o.0) });
        #[cfg(target_arch = "x86_64")]
        return Self(unsafe { _mm_div_ps(self.0, o.0) });
    }

    /// `a * b + self`.
    #[inline(always)]
    pub fn fma(self, a: Self, b: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        return Self(unsafe { vfmaq_f32(self.0, a.0, b.0) });
        #[cfg(target_arch = "x86_64")]
        return Self(unsafe { _mm_add_ps(_mm_mul_ps(a.0, b.0), self.0) });
    }

    /// Horizontal sum of the 4 lanes.
    #[inline(always)]
    pub fn sum(self) -> f32 {
        #[cfg(target_arch = "aarch64")]
        {
            let s = unsafe { vadd_f32(vget_low_f32(self.0), vget_high_f32(self.0)) };
            let p = unsafe { vpadd_f32(s, s) };
            unsafe { vget_lane_f32(p, 0) }
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SSE2-safe horizontal sum (no SSE3 movehl): [a0+a2, a1+a3, *, *]
            // then broadcast lane 1 down and add.
            unsafe {
                let hi = _mm_shuffle_ps::<0b11_10_11_10>(self.0, self.0); // [a2,a3,a2,a3]
                let t = _mm_add_ps(self.0, hi);
                let b = _mm_shuffle_ps::<0b01_01_01_01>(t, t); // [a1+a3, ...]
                _mm_cvtss_f32(_mm_add_ss(t, b))
            }
        }
    }

    /// The 4 lanes, in order.
    #[inline(always)]
    pub fn to_array(self) -> [f32; 4] {
        let mut a = [0.0f32; 4];
        Self::store(&mut a, self);
        a
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
impl V16 {
    #[inline(always)]
    pub fn splat(x: f32) -> Self {
        Self([x; 4])
    }
    #[inline(always)]
    pub fn load(s: &[f32]) -> Self {
        debug_assert!(s.len() >= 4);
        Self([s[0], s[1], s[2], s[3]])
    }
    #[inline(always)]
    pub fn store(s: &mut [f32], v: Self) {
        debug_assert!(s.len() >= 4);
        s[0] = v.0[0];
        s[1] = v.0[1];
        s[2] = v.0[2];
        s[3] = v.0[3];
    }
    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self([
            self.0[0] + o.0[0],
            self.0[1] + o.0[1],
            self.0[2] + o.0[2],
            self.0[3] + o.0[3],
        ])
    }
    #[inline(always)]
    pub fn mul(self, o: Self) -> Self {
        Self([
            self.0[0] * o.0[0],
            self.0[1] * o.0[1],
            self.0[2] * o.0[2],
            self.0[3] * o.0[3],
        ])
    }
    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        Self([
            self.0[0] - o.0[0],
            self.0[1] - o.0[1],
            self.0[2] - o.0[2],
            self.0[3] - o.0[3],
        ])
    }
    #[inline(always)]
    pub fn max(self, o: Self) -> Self {
        Self([
            self.0[0].max(o.0[0]),
            self.0[1].max(o.0[1]),
            self.0[2].max(o.0[2]),
            self.0[3].max(o.0[3]),
        ])
    }
    #[inline(always)]
    pub fn div(self, o: Self) -> Self {
        Self([
            self.0[0] / o.0[0],
            self.0[1] / o.0[1],
            self.0[2] / o.0[2],
            self.0[3] / o.0[3],
        ])
    }
    #[inline(always)]
    pub fn fma(self, a: Self, b: Self) -> Self {
        Self([
            a.0[0] * b.0[0] + self.0[0],
            a.0[1] * b.0[1] + self.0[1],
            a.0[2] * b.0[2] + self.0[2],
            a.0[3] * b.0[3] + self.0[3],
        ])
    }
    #[inline(always)]
    pub fn sum(self) -> f32 {
        (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
    }
    #[inline(always)]
    pub fn to_array(self) -> [f32; 4] {
        self.0
    }
}

/// Blood's bit-trick exponential, 4 lanes at once. Same 7% bound as scalar
/// `fast_exp` (the math test holds it per lane).
#[inline(always)]
pub fn fast_exp4(v: V16) -> V16 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let scaled = v.mul(V16::splat(EXP_SCALE));
        // Value conversion (truncate toward zero), matching scalar `as i32`.
        // NOT a bit reinterpret: the scalar fast_exp converts the float VALUE
        // to an integer, and reinterpreting the bits instead gives garbage.
        #[cfg(target_arch = "aarch64")]
        return V16(unsafe {
            vreinterpretq_f32_s32(vaddq_s32(
                vcvtq_s32_f32(scaled.0),
                vdupq_n_s32(EXP_BIAS),
            ))
        });
        #[cfg(target_arch = "x86_64")]
        return V16(unsafe {
            _mm_castsi128_ps(_mm_add_epi32(
                _mm_set1_epi32(EXP_BIAS),
                _mm_cvttps_epi32(scaled.0),
            ))
        });
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let a = v.to_array();
        V16([
            fast_exp(a[0]),
            fast_exp(a[1]),
            fast_exp(a[2]),
            fast_exp(a[3]),
        ])
    }
}

/// Row-major matvec, four output rows at a time sharing each x load, fused
/// into 4-lane accumulators. `out.len()` rows of `x.len()` columns.
#[inline(always)]
pub fn matvec4(w: &[f32], x: &[f32], out: &mut [f32]) {
    let nin = x.len();
    let nout = out.len();
    let mut r = 0;
    while r + 4 <= nout {
        let mut acc = [V16::splat(0.0); 4];
        let mut c = 0;
        while c + 4 <= nin {
            let xv = V16::load(&x[c..]);
            for j in 0..4 {
                acc[j] = acc[j].fma(V16::load(&w[(r + j) * nin + c..]), xv);
            }
            c += 4;
        }
        while c < nin {
            for j in 0..4 {
                acc[j] = acc[j].add(V16::splat(w[(r + j) * nin + c] * x[c]));
            }
            c += 1;
        }
        for j in 0..4 {
            out[r + j] = acc[j].sum();
        }
        r += 4;
    }
    while r < nout {
        let mut s = 0.0f32;
        for c in 0..nin {
            s += w[r * nin + c] * x[c];
        }
        out[r] = s;
        r += 1;
    }
}
