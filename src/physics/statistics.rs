use std::collections::VecDeque;

use rand::Rng;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::ParticleType;
use super::vec2::Vec2;

const RDF_BINS: usize = 80;
const DENSITY_BINS: usize = 50;
const HISTORY_CAPACITY: usize = 2000;

const COLOR_A: [u8; 3] = [232, 90, 79];
const COLOR_B: [u8; 3] = [79, 132, 232];
const COLOR_AB: [u8; 3] = [155, 89, 182];
const COLOR_TOTAL: [u8; 3] = [170, 170, 170];
const COLOR_KE: [u8; 3] = [232, 162, 79];
const COLOR_PE: [u8; 3] = [79, 200, 170];
const COLOR_E: [u8; 3] = [220, 220, 220];
const COLOR_T: [u8; 3] = [232, 200, 79];
const COLOR_CV: [u8; 3] = [180, 220, 240];

/// One curve to be plotted; tightly self-contained so the App layer
/// just iterates and draws.
#[derive(Clone, Debug)]
pub struct NamedSeries {
    pub label: &'static str,
    pub color: [u8; 3],
    pub points: Vec<[f64; 2]>,
}

/// Everything a plot panel needs to render an analysis. May contain
/// multiple curves on shared axes (e.g. g_AA, g_BB, g_AB overlaid).
#[derive(Clone, Debug)]
pub struct AnalysisView {
    pub name: &'static str,
    pub x_label: &'static str,
    pub y_label: &'static str,
    pub series: Vec<NamedSeries>,
}

/// Closed enumeration of every analysis the App's dropdowns offer.
/// Adding a new entry: extend `ALL`, add a `label`, and handle it in `Statistics::view`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AnalysisChoice {
    /// g(r) overlaying total / AA / BB / AB.
    RadialDistribution,
    /// ρ(y) overlaying total / A / B.
    DensityProfileY,
    /// KE / PE / total energy versus time.
    Energies,
    /// Instantaneous kinetic temperature versus time.
    InstantaneousTemperature,
    /// Running heat capacity per particle versus time.
    HeatCapacityPerParticle,
}

impl AnalysisChoice {
    pub const ALL: &'static [AnalysisChoice] = &[
        Self::RadialDistribution,
        Self::DensityProfileY,
        Self::Energies,
        Self::InstantaneousTemperature,
        Self::HeatCapacityPerParticle,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::RadialDistribution => "Radial distribution g(r)",
            Self::DensityProfileY => "Density profile ρ(y)",
            Self::Energies => "Energies (KE / PE / total)",
            Self::InstantaneousTemperature => "Instantaneous temperature T(t)",
            Self::HeatCapacityPerParticle => "Heat capacity Cv/N (running)",
        }
    }
}

/// All running observables for one simulation run. Cheap to query;
/// owners typically hold one of these per simulation.
pub struct Statistics {
    n_a: usize,
    n_b: usize,
    box_size: Vec2,
    rdf: RdfHist,
    density_y: DensityYHist,
    energy: EnergyHistory,
}

impl Statistics {
    pub(super) fn new(n_a: usize, n_b: usize, box_size: Vec2) -> Self {
        Self {
            n_a,
            n_b,
            box_size,
            rdf: RdfHist::new(box_size),
            density_y: DensityYHist::new(box_size),
            energy: EnergyHistory::new(),
        }
    }

    pub(super) fn reconfigure(&mut self, n_a: usize, n_b: usize, box_size: Vec2) {
        self.n_a = n_a;
        self.n_b = n_b;
        self.box_size = box_size;
        self.rdf = RdfHist::new(box_size);
        self.density_y = DensityYHist::new(box_size);
        self.energy.reset();
    }

    pub fn reset(&mut self) {
        self.rdf.reset();
        self.density_y.reset();
        self.energy.reset();
    }

    pub(super) fn record_step(&mut self, time: f32, ke: f32, pe: f32, kt: f32) {
        let n = self.n_a + self.n_b;
        let t_inst = if n > 0 { ke / n as f32 } else { 0.0 };
        // Push the new sample first; cv is then computed from the up-to-date
        // sliding window so the history-buffer length sets the integration
        // time for the running average.
        self.energy.push_step(time, ke, pe, t_inst);
        let cv_per_n = self.energy.heat_capacity_per_particle(n, kt);
        self.energy.set_latest_cv(cv_per_n);
    }

    pub(super) fn record_spatial(&mut self, positions: &[Vec2], kinds: &[ParticleType]) {
        self.rdf.accumulate(positions, kinds);
        self.density_y.accumulate(positions, kinds);
    }

    pub fn view(&self, choice: AnalysisChoice) -> AnalysisView {
        match choice {
            AnalysisChoice::RadialDistribution => AnalysisView {
                name: "g(r)",
                x_label: "r / σ",
                y_label: "g(r)",
                series: self.rdf.curves(self.n_a, self.n_b, self.box_size),
            },
            AnalysisChoice::DensityProfileY => AnalysisView {
                name: "ρ(y)",
                x_label: "y",
                y_label: "ρ",
                series: self.density_y.curves(self.box_size.x),
            },
            AnalysisChoice::Energies => AnalysisView {
                name: "Energies",
                x_label: "t",
                y_label: "energy / N",
                series: self.energy.energy_curves(self.n_a + self.n_b),
            },
            AnalysisChoice::InstantaneousTemperature => AnalysisView {
                name: "T_inst(t)",
                x_label: "t",
                y_label: "T_inst",
                series: vec![NamedSeries {
                    label: "T_inst",
                    color: COLOR_T,
                    points: self.energy.t_inst_curve(),
                }],
            },
            AnalysisChoice::HeatCapacityPerParticle => AnalysisView {
                name: "Cv/N",
                x_label: "t",
                y_label: "Cv / N",
                series: vec![NamedSeries {
                    label: "Cv/N",
                    color: COLOR_CV,
                    points: self.energy.cv_curve(),
                }],
            },
        }
    }

    pub fn heat_capacity_per_particle(&self, kt: f32) -> f32 {
        self.energy
            .heat_capacity_per_particle(self.n_a + self.n_b, kt)
    }

    pub fn mean_total_energy(&self) -> f32 {
        self.energy.mean_total()
    }
}

/// Pair-distance histogram with type resolution. Normalization uses a
/// Monte-Carlo estimate of the ideal-gas pair-distance distribution for
/// the actual (rectangular, reflective-wall) box geometry, so g(r) → 1
/// at large r without requiring periodic boundaries.
#[derive(Clone, Debug)]
struct RdfHist {
    bin_width: f32,
    r_max: f32,
    total: [u64; RDF_BINS],
    aa: [u64; RDF_BINS],
    bb: [u64; RDF_BINS],
    ab: [u64; RDF_BINS],
    samples: u64,
    /// Probability that a pair of independent uniform points in the box
    /// has separation falling in bin `i`. Computed once at construction.
    ideal_pair_pdf: [f64; RDF_BINS],
}

impl RdfHist {
    fn new(box_size: Vec2) -> Self {
        let r_max = 0.5 * box_size.x.min(box_size.y);
        let bin_width = r_max / RDF_BINS as f32;
        let ideal_pair_pdf = monte_carlo_pair_pdf(box_size, bin_width);
        Self {
            bin_width,
            r_max,
            total: [0; RDF_BINS],
            aa: [0; RDF_BINS],
            bb: [0; RDF_BINS],
            ab: [0; RDF_BINS],
            samples: 0,
            ideal_pair_pdf,
        }
    }

    fn reset(&mut self) {
        self.total = [0; RDF_BINS];
        self.aa = [0; RDF_BINS];
        self.bb = [0; RDF_BINS];
        self.ab = [0; RDF_BINS];
        self.samples = 0;
    }

    fn accumulate(&mut self, positions: &[Vec2], kinds: &[ParticleType]) {
        let r_max_sq = self.r_max * self.r_max;
        let n = positions.len();
        for i in 0..n {
            let pi = positions[i];
            let ti = kinds[i];
            for j in (i + 1)..n {
                let dr = pi - positions[j];
                let r2 = dr.length_sq();
                if r2 < r_max_sq && r2 > 0.0 {
                    let r = r2.sqrt();
                    let bin = (r / self.bin_width) as usize;
                    if bin < RDF_BINS {
                        self.total[bin] += 1;
                        match (ti, kinds[j]) {
                            (ParticleType::A, ParticleType::A) => self.aa[bin] += 1,
                            (ParticleType::B, ParticleType::B) => self.bb[bin] += 1,
                            _ => self.ab[bin] += 1,
                        }
                    }
                }
            }
        }
        self.samples += 1;
    }

    fn curves(&self, n_a: usize, n_b: usize, _box_size: Vec2) -> Vec<NamedSeries> {
        let n = n_a + n_b;
        if self.samples == 0 || n < 2 {
            return Vec::new();
        }
        let s = self.samples as f64;

        let pairs_total = (n * (n - 1)) as f64 / 2.0;
        let pairs_aa = (n_a * n_a.saturating_sub(1)) as f64 / 2.0;
        let pairs_bb = (n_b * n_b.saturating_sub(1)) as f64 / 2.0;
        let pairs_ab = (n_a as f64) * (n_b as f64);

        let mk = |hist: &[u64; RDF_BINS], pairs: f64| -> Vec<[f64; 2]> {
            let mut pts = Vec::with_capacity(RDF_BINS);
            for (i, &count) in hist.iter().enumerate() {
                let r_center = (i as f32 + 0.5) * self.bin_width;
                let r_c = r_center as f64;
                let expected = pairs * self.ideal_pair_pdf[i];
                let g = if pairs > 0.0 && expected > 0.0 {
                    (count as f64 / s) / expected
                } else {
                    0.0
                };
                pts.push([r_c, g]);
            }
            pts
        };

        vec![
            NamedSeries {
                label: "Total",
                color: COLOR_TOTAL,
                points: mk(&self.total, pairs_total),
            },
            NamedSeries {
                label: "AA",
                color: COLOR_A,
                points: mk(&self.aa, pairs_aa),
            },
            NamedSeries {
                label: "BB",
                color: COLOR_B,
                points: mk(&self.bb, pairs_bb),
            },
            NamedSeries {
                label: "AB",
                color: COLOR_AB,
                points: mk(&self.ab, pairs_ab),
            },
        ]
    }
}

#[derive(Clone, Debug)]
struct DensityYHist {
    bin_width: f32,
    total: [u64; DENSITY_BINS],
    a: [u64; DENSITY_BINS],
    b: [u64; DENSITY_BINS],
    samples: u64,
}

impl DensityYHist {
    fn new(box_size: Vec2) -> Self {
        Self {
            bin_width: box_size.y / DENSITY_BINS as f32,
            total: [0; DENSITY_BINS],
            a: [0; DENSITY_BINS],
            b: [0; DENSITY_BINS],
            samples: 0,
        }
    }

    fn reset(&mut self) {
        self.total = [0; DENSITY_BINS];
        self.a = [0; DENSITY_BINS];
        self.b = [0; DENSITY_BINS];
        self.samples = 0;
    }

    fn accumulate(&mut self, positions: &[Vec2], kinds: &[ParticleType]) {
        for (p, &k) in positions.iter().zip(kinds.iter()) {
            let raw = (p.y / self.bin_width) as i64;
            let bin = raw.clamp(0, DENSITY_BINS as i64 - 1) as usize;
            self.total[bin] += 1;
            match k {
                ParticleType::A => self.a[bin] += 1,
                ParticleType::B => self.b[bin] += 1,
            }
        }
        self.samples += 1;
    }

    fn curves(&self, box_x: f32) -> Vec<NamedSeries> {
        if self.samples == 0 {
            return Vec::new();
        }
        let s = self.samples as f64;
        let dy = self.bin_width as f64;
        let area_per_bin = box_x as f64 * dy;
        let mk = |hist: &[u64; DENSITY_BINS]| -> Vec<[f64; 2]> {
            (0..DENSITY_BINS)
                .map(|i| {
                    let y = (i as f32 + 0.5) * self.bin_width;
                    let rho = hist[i] as f64 / (s * area_per_bin);
                    [y as f64, rho]
                })
                .collect()
        };

        vec![
            NamedSeries {
                label: "Total",
                color: COLOR_TOTAL,
                points: mk(&self.total),
            },
            NamedSeries {
                label: "A",
                color: COLOR_A,
                points: mk(&self.a),
            },
            NamedSeries {
                label: "B",
                color: COLOR_B,
                points: mk(&self.b),
            },
        ]
    }
}

#[derive(Clone, Debug)]
struct EnergyHistory {
    times: VecDeque<f32>,
    ke: VecDeque<f32>,
    pe: VecDeque<f32>,
    total: VecDeque<f32>,
    t_inst: VecDeque<f32>,
    cv_per_n: VecDeque<f32>,
    /// Streaming sum of PE values currently in the buffer; pairs with
    /// `pe_sum_sq` to give O(1) sliding-window variance for Cv/N.
    pe_sum: f64,
    pe_sum_sq: f64,
}

impl EnergyHistory {
    fn new() -> Self {
        Self {
            times: VecDeque::with_capacity(HISTORY_CAPACITY),
            ke: VecDeque::with_capacity(HISTORY_CAPACITY),
            pe: VecDeque::with_capacity(HISTORY_CAPACITY),
            total: VecDeque::with_capacity(HISTORY_CAPACITY),
            t_inst: VecDeque::with_capacity(HISTORY_CAPACITY),
            cv_per_n: VecDeque::with_capacity(HISTORY_CAPACITY),
            pe_sum: 0.0,
            pe_sum_sq: 0.0,
        }
    }

    fn reset(&mut self) {
        self.times.clear();
        self.ke.clear();
        self.pe.clear();
        self.total.clear();
        self.t_inst.clear();
        self.cv_per_n.clear();
        self.pe_sum = 0.0;
        self.pe_sum_sq = 0.0;
    }

    /// Push everything except `cv` (which is computed once the new sample
    /// is included in the sliding window). Maintains running sum and
    /// sum-of-squares of PE so variance is O(1) to evaluate.
    fn push_step(&mut self, t: f32, ke: f32, pe: f32, t_inst: f32) {
        if self.times.len() == HISTORY_CAPACITY {
            self.times.pop_front();
            self.ke.pop_front();
            if let Some(old_pe) = self.pe.pop_front() {
                let old = old_pe as f64;
                self.pe_sum -= old;
                self.pe_sum_sq -= old * old;
            }
            self.total.pop_front();
            self.t_inst.pop_front();
            self.cv_per_n.pop_front();
        }
        let pe_d = pe as f64;
        self.pe_sum += pe_d;
        self.pe_sum_sq += pe_d * pe_d;
        self.times.push_back(t);
        self.ke.push_back(ke);
        self.pe.push_back(pe);
        self.total.push_back(ke + pe);
        self.t_inst.push_back(t_inst);
        // Placeholder until set_latest_cv runs immediately after.
        self.cv_per_n.push_back(0.0);
    }

    fn set_latest_cv(&mut self, cv: f32) {
        if let Some(slot) = self.cv_per_n.back_mut() {
            *slot = cv;
        }
    }

    fn pe_variance(&self) -> f64 {
        let n = self.pe.len();
        if n < 2 {
            return 0.0;
        }
        let n_f = n as f64;
        let mean = self.pe_sum / n_f;
        let raw = (self.pe_sum_sq - self.pe_sum * mean) / (n_f - 1.0);
        // Numerical floor: streaming sums can drift slightly negative for
        // a near-constant signal.
        raw.max(0.0)
    }

    fn heat_capacity_per_particle(&self, n_particles: usize, kt: f32) -> f32 {
        if n_particles == 0 || kt <= 0.0 || self.pe.len() < 2 {
            return 1.0;
        }
        let var_u = self.pe_variance() as f32;
        1.0 + var_u / (n_particles as f32 * kt * kt)
    }

    fn pair_curve(&self, ys: &VecDeque<f32>) -> Vec<[f64; 2]> {
        self.times
            .iter()
            .zip(ys.iter())
            .map(|(t, v)| [*t as f64, *v as f64])
            .collect()
    }

    fn pair_curve_per(&self, ys: &VecDeque<f32>, n: usize) -> Vec<[f64; 2]> {
        let inv_n = if n > 0 { 1.0 / n as f64 } else { 0.0 };
        self.times
            .iter()
            .zip(ys.iter())
            .map(|(t, v)| [*t as f64, *v as f64 * inv_n])
            .collect()
    }

    fn energy_curves(&self, n_particles: usize) -> Vec<NamedSeries> {
        if self.times.is_empty() {
            return Vec::new();
        }
        vec![
            NamedSeries {
                label: "KE/N",
                color: COLOR_KE,
                points: self.pair_curve_per(&self.ke, n_particles),
            },
            NamedSeries {
                label: "PE/N",
                color: COLOR_PE,
                points: self.pair_curve_per(&self.pe, n_particles),
            },
            NamedSeries {
                label: "E_total/N",
                color: COLOR_E,
                points: self.pair_curve_per(&self.total, n_particles),
            },
        ]
    }

    fn t_inst_curve(&self) -> Vec<[f64; 2]> {
        self.pair_curve(&self.t_inst)
    }

    fn cv_curve(&self) -> Vec<[f64; 2]> {
        self.pair_curve(&self.cv_per_n)
    }

    fn mean_total(&self) -> f32 {
        if self.total.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.total.iter().sum();
        sum / self.total.len() as f32
    }
}

/// Monte-Carlo estimate of P(separation falls in bin i) for two
/// independent uniform points in a rectangular box. Used as the
/// ideal-gas reference distribution for g(r), correctly accounting
/// for the finite, non-periodic box geometry.
fn monte_carlo_pair_pdf(box_size: Vec2, bin_width: f32) -> [f64; RDF_BINS] {
    const SAMPLES: u64 = 500_000;
    let mut counts = [0_u64; RDF_BINS];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xC0DEF00D_DEADBEEF);
    for _ in 0..SAMPLES {
        let x1 = rng.r#gen::<f32>() * box_size.x;
        let y1 = rng.r#gen::<f32>() * box_size.y;
        let x2 = rng.r#gen::<f32>() * box_size.x;
        let y2 = rng.r#gen::<f32>() * box_size.y;
        let dx = x1 - x2;
        let dy = y1 - y2;
        let r = (dx * dx + dy * dy).sqrt();
        let bin = (r / bin_width) as usize;
        if bin < RDF_BINS {
            counts[bin] += 1;
        }
    }
    let mut pdf = [0.0_f64; RDF_BINS];
    for (i, &c) in counts.iter().enumerate() {
        pdf[i] = c as f64 / SAMPLES as f64;
    }
    pdf
}
