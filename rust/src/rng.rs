//! xorshift64 RNG, identical to microGPT-Blood's `Rng` (seed 42 reproduces runs).

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// Uniform in [0, 1) with 53-bit precision, as f64.
    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// Box-Muller normal draw.
    pub fn gauss(&mut self, std_dev: f32) -> f32 {
        let u1 = self.uniform().max(1e-30);
        let u2 = self.uniform();
        std_dev * ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    /// Fisher-Yates shuffle in place.
    pub fn shuffle<T: Copy>(&mut self, xs: &mut [T]) {
        let mut i = xs.len();
        while i > 1 {
            i -= 1;
            let j = (self.uniform() * (i + 1) as f64) as usize;
            xs.swap(i, j);
        }
    }
}
