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

    /// Broadcast lane `i` (0..4) to all lanes.
    #[inline(always)]
    pub fn splat_lane(self, i: u32) -> V16 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            return V16(match i {
                0 => vdupq_n_f32(vgetq_lane_f32(self.0, 0)),
                1 => vdupq_n_f32(vgetq_lane_f32(self.0, 1)),
                2 => vdupq_n_f32(vgetq_lane_f32(self.0, 2)),
                _ => vdupq_n_f32(vgetq_lane_f32(self.0, 3)),
            });
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            return V16(match i {
                0 => _mm_shuffle_ps::<0b00_00_00_00>(self.0, self.0),
                1 => _mm_shuffle_ps::<0b01_01_01_01>(self.0, self.0),
                2 => _mm_shuffle_ps::<0b10_10_10_10>(self.0, self.0),
                _ => _mm_shuffle_ps::<0b11_11_11_11>(self.0, self.0),
            });
        }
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
    #[inline(always)]
    pub fn splat_lane(self, i: u32) -> V16 {
        Self([self.0[i as usize]; 4])
    }
    #[inline(always)]
    pub fn div(self, o: V16) -> V16 {
        Self([
            self.0[0] / o.0[0],
            self.0[1] / o.0[1],
            self.0[2] / o.0[2],
            self.0[3] / o.0[3],
        ])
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
            vreinterpretq_f32_s32(vaddq_s32(vcvtq_s32_f32(scaled.0), vdupq_n_s32(EXP_BIAS)))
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

/// Blood's 16-wide vector (microgpt.blood `V16`): four 4-wide lanes
/// `a,b,c,d`. Putting 16 output rows across the lanes lets a matvec reduce
/// over input columns with plain FMA into those lanes and never horizontally,
/// which is where Blood's decode throughput comes from. Built on the 4-wide
/// `V16`, so NEON / SSE2 / scalar all work unchanged.
#[derive(Clone, Copy)]
pub struct W16 {
    pub a: V16,
    pub b: V16,
    pub c: V16,
    pub d: V16,
}

impl W16 {
    #[inline(always)]
    pub fn zero() -> Self {
        Self {
            a: V16::splat(0.0),
            b: V16::splat(0.0),
            c: V16::splat(0.0),
            d: V16::splat(0.0),
        }
    }
    /// Reads 16 contiguous floats. Safety: `s.len() >= 16`.
    #[inline(always)]
    pub fn load(s: &[f32]) -> Self {
        debug_assert!(s.len() >= 16);
        Self {
            a: V16::load(&s[0..4]),
            b: V16::load(&s[4..8]),
            c: V16::load(&s[8..12]),
            d: V16::load(&s[12..16]),
        }
    }
    #[inline(always)]
    pub fn of(x: [f32; 16]) -> Self {
        Self::load(&x)
    }
    /// Writes 16 floats. Safety: `s.len() >= 16`.
    #[inline(always)]
    pub fn store(&self, s: &mut [f32]) {
        debug_assert!(s.len() >= 16);
        V16::store(&mut s[0..4], self.a);
        V16::store(&mut s[4..8], self.b);
        V16::store(&mut s[8..12], self.c);
        V16::store(&mut s[12..16], self.d);
    }
    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self {
            a: self.a.add(o.a),
            b: self.b.add(o.b),
            c: self.c.add(o.c),
            d: self.d.add(o.d),
        }
    }
    /// Multiply every lane by the broadcast `s`.
    #[inline(always)]
    pub fn scale(self, s: V16) -> Self {
        Self {
            a: self.a.mul(s),
            b: self.b.mul(s),
            c: self.c.mul(s),
            d: self.d.mul(s),
        }
    }
    /// `self + a * b`, with `b` a broadcast applied to every lane.
    #[inline(always)]
    pub fn fma(self, a: Self, b: V16) -> Self {
        Self {
            a: self.a.fma(a.a, b),
            b: self.b.fma(a.b, b),
            c: self.c.fma(a.c, b),
            d: self.d.fma(a.d, b),
        }
    }
    /// relu^2 on every lane (Blood's `relu_squared`, 2-homogeneous).
    #[inline(always)]
    pub fn relu_sq(self) -> Self {
        let z = V16::splat(0.0);
        let a = self.a.max(z);
        let b = self.b.max(z);
        let c = self.c.max(z);
        let d = self.d.max(z);
        Self {
            a: a.mul(a),
            b: b.mul(b),
            c: c.mul(c),
            d: d.mul(d),
        }
    }
}

pub const IN_ORDER: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Blood's head-interleaved permutation: output row `r` takes weight row
/// `INTERLEAVED[r]`, so a 16-wide q/k/v vector's lane `j` (within each dim
/// sub-vector) is head `j`. That is what lets `score4` compute all four
/// heads' dots at once with no horizontal sum.
pub const INTERLEAVED: [usize; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// Packed attention score: lane `j` is head `j`'s 4-dim dot product `q_j . k_j`
/// (unscaled). The head dimension is the lane, so there is no reduction.
#[inline(always)]
pub fn score4(q: W16, k: W16) -> V16 {
    q.a.mul(k.a).fma(q.b, k.b).fma(q.c, k.c).fma(q.d, k.d)
}

/// Blood's `Strip` (microgpt.blood line 560): a 4-output-row x 16-input block
/// used for the vocab projection. Each of the 16 input columns is a 4-wide
/// vector holding one weight per output row, so `Strip.mul` emits 4 logits at
/// once (one per lane) with no horizontal sum. Rows past the vocab are packed
/// from row 0, so padded logits equal logit 0 (Blood line 629).
#[derive(Clone, Copy)]
pub struct Strip {
    pub cols: [V16; 16],
}

impl Strip {
    /// Pack row-major `w` (`nout` rows x 16 cols) into strips of 4 rows. Rows
    /// at or beyond `vocab` reuse row 0's weights, so padded logits equal
    /// logit 0.
    pub fn pack(w: &[f32], nout: usize, vocab: usize) -> Vec<Strip> {
        let mut s = Vec::with_capacity((nout + 3) / 4);
        let mut r = 0;
        while r < nout {
            let mut cols = [V16::splat(0.0); 16];
            for c in 0..16 {
                let mut col = [0.0f32; 4];
                for i in 0..4 {
                    let row = if r + i < vocab { r + i } else { 0 };
                    col[i] = w[row * 16 + c];
                }
                cols[c] = V16::load(&col);
            }
            s.push(Strip { cols });
            r += 4;
        }
        s
    }

    #[inline(always)]
    fn half(&self, at: usize, x: V16, y: V16) -> V16 {
        let mut s = self.cols[at].mul(x.splat_lane(0));
        s = s.fma(self.cols[at + 1], x.splat_lane(1));
        s = s.fma(self.cols[at + 2], x.splat_lane(2));
        s = s.fma(self.cols[at + 3], x.splat_lane(3));
        s = s.fma(self.cols[at + 8], y.splat_lane(0));
        s = s.fma(self.cols[at + 9], y.splat_lane(1));
        s = s.fma(self.cols[at + 10], y.splat_lane(2));
        s = s.fma(self.cols[at + 11], y.splat_lane(3));
        s
    }

    /// 4 logits for the 16-wide input, one per lane, no horizontal sum.
    #[inline(always)]
    pub fn mul(&self, x: W16) -> V16 {
        self.half(0, x.a, x.c).add(self.half(4, x.b, x.d))
    }
}

/// Blood's `Tile` (microgpt.blood line 525): a 16x16 weight block stored as
/// 16 packed columns, each a 16-wide vector holding one weight per output row.
/// `Tile.mul` therefore maps all 16 output rows onto vector lanes and reduces
/// over the 16 input columns with FMA -- no horizontal sums anywhere.
#[derive(Clone, Copy)]
pub struct Tile {
    pub cols: [W16; 16],
}

impl Tile {
    /// Pack row-major `w` (`nin` columns) so `cols[c][r] = w[rows[r]*nin + cols[c]]`.
    pub fn pack(w: &[f32], nin: usize, rows: &[usize; 16], cols: &[usize; 16]) -> Self {
        let mut t = Self {
            cols: [W16::zero(); 16],
        };
        for c in 0..16 {
            let mut col = [0.0f32; 16];
            for r in 0..16 {
                col[r] = w[rows[r] * nin + cols[c]];
            }
            t.cols[c] = W16::of(col);
        }
        t
    }
    /// First four input columns (broadcasts of sub-vector `x`) into a fresh
    /// accumulator. `at` is the column-group offset (0, 4, 8, or 12).
    #[inline(always)]
    fn start4(&self, at: usize, x: V16) -> W16 {
        self.cols[at]
            .scale(x.splat_lane(0))
            .fma(self.cols[at + 1], x.splat_lane(1))
            .fma(self.cols[at + 2], x.splat_lane(2))
            .fma(self.cols[at + 3], x.splat_lane(3))
    }
    /// Accumulate four input columns into `acc`.
    #[inline(always)]
    pub fn mul4(&self, at: usize, x: V16, acc: W16) -> W16 {
        acc.fma(self.cols[at], x.splat_lane(0))
            .fma(self.cols[at + 1], x.splat_lane(1))
            .fma(self.cols[at + 2], x.splat_lane(2))
            .fma(self.cols[at + 3], x.splat_lane(3))
    }
    /// Full 16x16 matvec: `out[r] = sum_c w[r*16+c] * x[c]`, no horizontal sum.
    #[inline(always)]
    pub fn mul(&self, x: W16) -> W16 {
        self.start4(0, x.a)
            .add(self.start4(4, x.b))
            .add(self.start4(8, x.c).add(self.start4(12, x.d)))
    }
    /// Same math as `mul`, reassociated for instruction-level parallelism
    /// (Blood's `mul_long`, used for fc1).
    #[inline(always)]
    pub fn mul_long(&self, x: W16) -> W16 {
        self.mul4(8, x.c, self.start4(0, x.a))
            .add(self.mul4(12, x.d, self.start4(4, x.b)))
    }
}
