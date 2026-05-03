use rand_distr::{Distribution, StandardNormal};
use rand_xoshiro::Xoshiro256PlusPlus;

use super::ParticleType;
use super::forces;
use super::potential::PairPotential;
use super::vec2::Vec2;

/// BAOAB Langevin integrator (Leimkuhler & Matthews) for unit-mass particles
/// in a reflective box. Returns the configurational potential energy after
/// the final force evaluation, so the caller need not recompute it.
pub(super) struct Integrator {
    pub dt: f32,
    pub kt: f32,
    pub gamma: f32,
}

impl Integrator {
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        positions: &mut [Vec2],
        velocities: &mut [Vec2],
        kinds: &[ParticleType],
        forces_buf: &mut [Vec2],
        box_size: Vec2,
        gravity: f32,
        potential: &dyn PairPotential,
        rng: &mut Xoshiro256PlusPlus,
    ) -> f32 {
        let dt = self.dt;
        let half_dt = 0.5 * dt;

        // B: half-kick using forces from the previous step.
        for (v, f) in velocities.iter_mut().zip(forces_buf.iter()) {
            v.x += half_dt * f.x;
            v.y += half_dt * f.y;
        }

        // A: half-drift with reflective walls.
        half_drift_with_walls(positions, velocities, half_dt, box_size);

        // O: Ornstein-Uhlenbeck velocity update — applies friction & noise.
        let c = (-self.gamma * dt).exp();
        let sigma_v = ((1.0 - c * c) * self.kt).sqrt();
        for v in velocities.iter_mut() {
            let xi_x: f32 = StandardNormal.sample(rng);
            let xi_y: f32 = StandardNormal.sample(rng);
            v.x = c * v.x + sigma_v * xi_x;
            v.y = c * v.y + sigma_v * xi_y;
        }

        // A: second half-drift with reflective walls.
        half_drift_with_walls(positions, velocities, half_dt, box_size);

        // Recompute forces at the new configuration.
        let pe = forces::compute(positions, kinds, forces_buf, potential, gravity);

        // B: final half-kick with the freshly computed forces.
        for (v, f) in velocities.iter_mut().zip(forces_buf.iter()) {
            v.x += half_dt * f.x;
            v.y += half_dt * f.y;
        }

        pe
    }
}

fn half_drift_with_walls(
    positions: &mut [Vec2],
    velocities: &mut [Vec2],
    half_dt: f32,
    box_size: Vec2,
) {
    for (p, v) in positions.iter_mut().zip(velocities.iter_mut()) {
        p.x += half_dt * v.x;
        p.y += half_dt * v.y;
        reflect_axis(&mut p.x, &mut v.x, box_size.x);
        reflect_axis(&mut p.y, &mut v.y, box_size.y);
    }
}

#[inline]
fn reflect_axis(p: &mut f32, v: &mut f32, length: f32) {
    if *p < 0.0 {
        *p = -*p;
        *v = -*v;
    } else if *p > length {
        *p = 2.0 * length - *p;
        *v = -*v;
    }
    // Defensive clamp: with very large dt or gravity, a single reflection
    // could leave us still outside; pin to the box so the histogram bins
    // never see invalid coordinates.
    if *p < 0.0 {
        *p = 0.0;
        *v = v.abs();
    } else if *p > length {
        *p = length;
        *v = -v.abs();
    }
}
