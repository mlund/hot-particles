use super::ParticleType;
use super::potential::PairPotential;
use super::vec2::Vec2;

/// Naive O(N²) pair-force accumulator with gravity. Returns the total
/// configurational potential energy (pair + gravitational).
///
/// `forces` is fully overwritten on entry. Newton's 3rd law is exploited
/// by accumulating `+f` on `i` and `-f` on `j` from the upper triangle.
pub(super) fn compute(
    positions: &[Vec2],
    kinds: &[ParticleType],
    forces: &mut [Vec2],
    potential: &dyn PairPotential,
    gravity: f32,
) -> f32 {
    debug_assert_eq!(positions.len(), kinds.len());
    debug_assert_eq!(positions.len(), forces.len());

    for f in forces.iter_mut() {
        *f = Vec2::ZERO;
    }

    let mut potential_energy = 0.0_f32;
    let n = positions.len();

    for i in 0..n {
        let pi = positions[i];
        let ti = kinds[i];
        for j in (i + 1)..n {
            let dr = pi - positions[j];
            let r2 = dr.length_sq();
            let cut2 = potential.cutoff_sq(ti, kinds[j]);
            if r2 < cut2 && r2 > 1e-10 {
                let (f_over_r, u) = potential.eval(r2, ti, kinds[j]);
                let f = dr * f_over_r;
                forces[i] += f;
                forces[j] -= f;
                potential_energy += u;
            }
        }
    }

    if gravity != 0.0 {
        for (p, f) in positions.iter().zip(forces.iter_mut()) {
            f.y -= gravity;
            potential_energy += gravity * p.y;
        }
    }

    potential_energy
}
