use super::ParticleType;

/// Pair potential between particles, type-aware so binary mixtures
/// (or larger N-component systems) can be supported behind one trait.
///
/// Implementations are responsible for any per-pair cutoff and energy shifting;
/// the integrator only sees `eval` and `cutoff_sq`.
pub trait PairPotential: Send + Sync {
    /// Squared cutoff for the (i, j) pair beyond which the force/energy is zero.
    fn cutoff_sq(&self, ti: ParticleType, tj: ParticleType) -> f32;

    /// Maximum cutoff² across all pair-type combinations. A conservative
    /// bound useful for outer-loop early exits and renderer scaling.
    fn max_cutoff_sq(&self) -> f32;

    /// At squared distance `r2` between particles of types `ti` and `tj`,
    /// returns `(force_over_r, energy)`.
    ///
    /// `force_over_r * (r_i - r_j)` is the force on particle `i` from `j`.
    /// `energy` is already truncated-and-shifted (zero at the cutoff).
    fn eval(&self, r2: f32, ti: ParticleType, tj: ParticleType) -> (f32, f32);
}

/// Truncated-and-shifted Lennard-Jones for a binary A/B system.
/// All matrices are indexed `[ti as usize][tj as usize]`, are symmetric,
/// and truncate at `r_c = 2.5 · σ_pair`.
#[derive(Clone, Debug)]
pub struct BinaryLennardJones {
    eps: [[f32; 2]; 2],
    sigma_sq: [[f32; 2]; 2],
    cutoff_sq: [[f32; 2]; 2],
    energy_shift: [[f32; 2]; 2],
    max_cutoff_sq: f32,
}

impl BinaryLennardJones {
    pub fn new(eps_aa: f32, eps_bb: f32, eps_ab: f32, sigma_aa: f32, sigma_bb: f32) -> Self {
        let sigma_ab = 0.5 * (sigma_aa + sigma_bb);
        let eps = [[eps_aa, eps_ab], [eps_ab, eps_bb]];
        let sigma = [[sigma_aa, sigma_ab], [sigma_ab, sigma_bb]];

        let mut sigma_sq = [[0.0_f32; 2]; 2];
        let mut cutoff_sq = [[0.0_f32; 2]; 2];
        let mut energy_shift = [[0.0_f32; 2]; 2];
        let mut max_cutoff_sq = 0.0_f32;

        for i in 0..2 {
            for j in 0..2 {
                let s = sigma[i][j];
                let s2 = s * s;
                sigma_sq[i][j] = s2;
                let rc = 2.5 * s;
                let rc2 = rc * rc;
                cutoff_sq[i][j] = rc2;
                if rc2 > max_cutoff_sq {
                    max_cutoff_sq = rc2;
                }
                let inv_rc2 = s2 / rc2;
                let inv_rc6 = inv_rc2 * inv_rc2 * inv_rc2;
                let inv_rc12 = inv_rc6 * inv_rc6;
                energy_shift[i][j] = 4.0 * eps[i][j] * (inv_rc12 - inv_rc6);
            }
        }

        Self {
            eps,
            sigma_sq,
            cutoff_sq,
            energy_shift,
            max_cutoff_sq,
        }
    }

    /// Bragg-Williams convenience: ε_AA = ε_BB ≡ 1, ε_AB = 1 + χ.
    /// χ < 0 makes A-B contacts unfavorable (demixing); χ > 0 favors mixing.
    pub fn from_chi(chi: f32, sigma_a: f32, sigma_b: f32) -> Self {
        Self::new(1.0, 1.0, 1.0 + chi, sigma_a, sigma_b)
    }
}

impl PairPotential for BinaryLennardJones {
    fn cutoff_sq(&self, ti: ParticleType, tj: ParticleType) -> f32 {
        self.cutoff_sq[ti as usize][tj as usize]
    }

    fn max_cutoff_sq(&self) -> f32 {
        self.max_cutoff_sq
    }

    fn eval(&self, r2: f32, ti: ParticleType, tj: ParticleType) -> (f32, f32) {
        let i = ti as usize;
        let j = tj as usize;
        let inv_r2 = self.sigma_sq[i][j] / r2;
        let inv_r6 = inv_r2 * inv_r2 * inv_r2;
        let inv_r12 = inv_r6 * inv_r6;
        let eps = self.eps[i][j];
        let force_over_r = 24.0 * eps * (2.0 * inv_r12 - inv_r6) / r2;
        let energy = 4.0 * eps * (inv_r12 - inv_r6) - self.energy_shift[i][j];
        (force_over_r, energy)
    }
}
