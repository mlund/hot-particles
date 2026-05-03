//! 2D molecular dynamics core.
//!
//! The `physics` module exposes a small public surface — `Simulation`,
//! `Config`, `Particle`, `ParticleType`, `Diagnostics`, and the analysis
//! enum re-exported from [`statistics`] — and hides the integrator,
//! force kernels, RNG, and accumulators behind it.
//!
//! Reduced LJ units are used throughout (mass = 1, ε_AA = ε_BB = 1
//! when constructed via [`BinaryLennardJones::from_chi`]).

mod forces;
mod integrator;
mod potential;
pub mod statistics;
mod vec2;

use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_distr::{Distribution, StandardNormal, Uniform};
use rand_xoshiro::Xoshiro256PlusPlus;

use integrator::Integrator;
use vec2::Vec2;

pub use potential::{BinaryLennardJones, PairPotential};
pub use statistics::{AnalysisChoice, AnalysisView, NamedSeries, Statistics};

/// Two-component label. `as usize` matches the row/column index used by
/// [`BinaryLennardJones`].
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ParticleType {
    A = 0,
    B = 1,
}

/// All knobs needed to construct a [`Simulation`]. Reduced LJ units.
#[derive(Clone, Debug)]
pub struct Config {
    pub n_particles: usize,
    pub fraction_b: f32,
    pub box_width: f32,
    pub box_height: f32,
    pub temperature: f32,
    pub gravity: f32,
    pub friction: f32,
    pub dt: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            n_particles: 100,
            fraction_b: 0.5,
            box_width: 30.0,
            box_height: 20.0,
            temperature: 0.0,
            gravity: 1.0,
            friction: 1.0,
            dt: 0.005,
        }
    }
}

/// Snapshot of a single particle, suitable for rendering.
#[derive(Copy, Clone, Debug)]
pub struct Particle {
    pub position: [f32; 2],
    pub velocity: [f32; 2],
    pub kind: ParticleType,
}

/// Cheap-to-fetch readouts shown in the App's diagnostics panel.
#[derive(Copy, Clone, Debug)]
pub struct Diagnostics {
    pub n_particles: usize,
    pub elapsed_time: f32,
    pub kinetic_energy: f32,
    pub potential_energy: f32,
    pub instantaneous_temperature: f32,
    pub heat_capacity_per_particle: f32,
}

/// Runs the BAOAB Langevin dynamics on a binary LJ mixture.
pub struct Simulation {
    positions: Vec<Vec2>,
    velocities: Vec<Vec2>,
    forces: Vec<Vec2>,
    kinds: Vec<ParticleType>,
    box_size: Vec2,
    gravity: f32,
    integrator: Integrator,
    potential: Box<dyn PairPotential>,
    last_potential_energy: f32,
    elapsed: f32,
    spatial_sample_counter: u32,
    rng: Xoshiro256PlusPlus,
    statistics: Statistics,
}

const SPATIAL_SAMPLE_EVERY: u32 = 10;

impl Simulation {
    pub fn new(cfg: Config, seed: u64) -> Self {
        let box_size = Vec2::new(cfg.box_width, cfg.box_height);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

        let (positions, velocities, kinds) = sample_initial_state(
            cfg.n_particles,
            cfg.fraction_b,
            cfg.temperature,
            box_size,
            &mut rng,
        );
        let n = positions.len();
        let (n_a, n_b) = count_kinds(&kinds);

        let potential: Box<dyn PairPotential> =
            Box::new(BinaryLennardJones::from_chi(0.0, 1.0, 1.0));

        let mut forces = vec![Vec2::ZERO; n];
        let pe = forces::compute(
            &positions,
            &kinds,
            &mut forces,
            potential.as_ref(),
            cfg.gravity,
        );

        let statistics = Statistics::new(n_a, n_b, box_size);

        Self {
            positions,
            velocities,
            forces,
            kinds,
            box_size,
            gravity: cfg.gravity,
            integrator: Integrator {
                dt: cfg.dt,
                kt: cfg.temperature,
                gamma: cfg.friction,
            },
            potential,
            last_potential_energy: pe,
            elapsed: 0.0,
            spatial_sample_counter: 0,
            rng,
            statistics,
        }
    }

    pub fn step(&mut self) {
        let pe = self.integrator.step(
            &mut self.positions,
            &mut self.velocities,
            &self.kinds,
            &mut self.forces,
            self.box_size,
            self.gravity,
            self.potential.as_ref(),
            &mut self.rng,
        );
        self.last_potential_energy = pe;
        self.elapsed += self.integrator.dt;

        let ke = self.kinetic_energy();
        self.statistics
            .record_step(self.elapsed, ke, pe, self.integrator.kt);

        self.spatial_sample_counter += 1;
        if self.spatial_sample_counter >= SPATIAL_SAMPLE_EVERY {
            self.spatial_sample_counter = 0;
            self.statistics.record_spatial(&self.positions, &self.kinds);
        }
    }

    pub fn set_temperature(&mut self, kt: f32) {
        self.integrator.kt = kt.max(0.0);
    }

    pub fn set_gravity(&mut self, g: f32) {
        self.gravity = g;
    }

    pub fn set_friction(&mut self, gamma: f32) {
        self.integrator.gamma = gamma.max(0.0);
    }

    pub fn set_binary_lj_chi(&mut self, chi: f32, sigma_a: f32, sigma_b: f32) {
        let sa = sigma_a.max(1e-3);
        let sb = sigma_b.max(1e-3);
        self.potential = Box::new(BinaryLennardJones::from_chi(chi, sa, sb));
        // Refresh force buffer so the next half-kick uses parameters consistent
        // with the slider release.
        self.last_potential_energy = forces::compute(
            &self.positions,
            &self.kinds,
            &mut self.forces,
            self.potential.as_ref(),
            self.gravity,
        );
    }

    pub fn set_potential(&mut self, p: Box<dyn PairPotential>) {
        self.potential = p;
        self.last_potential_energy = forces::compute(
            &self.positions,
            &self.kinds,
            &mut self.forces,
            self.potential.as_ref(),
            self.gravity,
        );
    }

    pub fn reseed(&mut self, n_particles: usize, fraction_b: f32, kt: f32) {
        let (positions, velocities, kinds) =
            sample_initial_state(n_particles, fraction_b, kt, self.box_size, &mut self.rng);
        let n = positions.len();
        let (n_a, n_b) = count_kinds(&kinds);

        self.positions = positions;
        self.velocities = velocities;
        self.kinds = kinds;
        self.forces = vec![Vec2::ZERO; n];
        self.elapsed = 0.0;
        self.spatial_sample_counter = 0;

        self.last_potential_energy = forces::compute(
            &self.positions,
            &self.kinds,
            &mut self.forces,
            self.potential.as_ref(),
            self.gravity,
        );
        self.statistics.reconfigure(n_a, n_b, self.box_size);
    }

    pub fn reset_statistics(&mut self) {
        self.statistics.reset();
    }

    pub fn box_size(&self) -> [f32; 2] {
        [self.box_size.x, self.box_size.y]
    }

    pub fn particles(&self) -> impl Iterator<Item = Particle> + '_ {
        self.positions
            .iter()
            .zip(self.velocities.iter())
            .zip(self.kinds.iter())
            .map(|((p, v), k)| Particle {
                position: [p.x, p.y],
                velocity: [v.x, v.y],
                kind: *k,
            })
    }

    pub fn diagnostics(&self) -> Diagnostics {
        let ke = self.kinetic_energy();
        let n = self.positions.len();
        let t_inst = if n > 0 { ke / n as f32 } else { 0.0 };
        Diagnostics {
            n_particles: n,
            elapsed_time: self.elapsed,
            kinetic_energy: ke,
            potential_energy: self.last_potential_energy,
            instantaneous_temperature: t_inst,
            heat_capacity_per_particle: self
                .statistics
                .heat_capacity_per_particle(self.integrator.kt),
        }
    }

    pub fn statistics(&self) -> &Statistics {
        &self.statistics
    }

    fn kinetic_energy(&self) -> f32 {
        self.velocities
            .iter()
            .map(|v| 0.5 * (v.x * v.x + v.y * v.y))
            .sum()
    }
}

fn count_kinds(kinds: &[ParticleType]) -> (usize, usize) {
    let n_b = kinds.iter().filter(|k| **k == ParticleType::B).count();
    (kinds.len() - n_b, n_b)
}

fn sample_initial_state(
    n_particles: usize,
    fraction_b: f32,
    kt: f32,
    box_size: Vec2,
    rng: &mut Xoshiro256PlusPlus,
) -> (Vec<Vec2>, Vec<Vec2>, Vec<ParticleType>) {
    let n = n_particles.max(1);

    // Place on a jittered grid that fits comfortably in the box.
    let aspect = box_size.x / box_size.y;
    let cols = ((n as f32 * aspect).sqrt().ceil() as usize).max(1);
    let rows = n.div_ceil(cols).max(1);
    let dx = box_size.x / (cols as f32 + 1.0);
    let dy = box_size.y / (rows as f32 + 1.0);
    let jitter_amp = 0.1 * dx.min(dy);
    let jitter = Uniform::new_inclusive(-jitter_amp, jitter_amp);

    let mut positions = Vec::with_capacity(n);
    'fill: for r in 0..rows {
        for c in 0..cols {
            if positions.len() >= n {
                break 'fill;
            }
            let x = (c as f32 + 1.0) * dx + jitter.sample(rng);
            let y = (r as f32 + 1.0) * dy + jitter.sample(rng);
            positions.push(Vec2::new(
                x.clamp(0.0, box_size.x),
                y.clamp(0.0, box_size.y),
            ));
        }
    }

    // Maxwell-Boltzmann velocities; remove COM drift so the simulation
    // doesn't acquire net translational motion at start.
    let sigma_v = kt.max(0.0).sqrt();
    let mut velocities: Vec<Vec2> = (0..positions.len())
        .map(|_| {
            let vx: f32 = StandardNormal.sample(rng);
            let vy: f32 = StandardNormal.sample(rng);
            Vec2::new(vx * sigma_v, vy * sigma_v)
        })
        .collect();
    if !velocities.is_empty() {
        let inv_n = 1.0 / velocities.len() as f32;
        let com = velocities.iter().fold(Vec2::ZERO, |a, b| a + *b) * inv_n;
        for v in velocities.iter_mut() {
            *v -= com;
        }
    }

    // Assign types with the requested composition; shuffle so the grid
    // doesn't bake in a deterministic A/B pattern.
    let n_total = positions.len();
    let target_b = ((fraction_b.clamp(0.0, 1.0) * n_total as f32).round() as usize).min(n_total);
    let mut kinds: Vec<ParticleType> = std::iter::repeat_n(ParticleType::B, target_b)
        .chain(std::iter::repeat_n(ParticleType::A, n_total - target_b))
        .collect();
    kinds.shuffle(rng);

    (positions, velocities, kinds)
}
