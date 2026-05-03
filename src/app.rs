//! egui front-end: sliders, dropdown plots, and the particle canvas.
//!
//! The App owns a [`Simulation`] and pushes UI state to it each frame.
//! All physics lives behind `physics::*` — this file is purely presentation.

use eframe::egui;
use egui_plot::{Legend, Line, Plot};

use crate::physics::{AnalysisChoice, AnalysisView, Config, Particle, ParticleType, Simulation};

// ---------- Tooltip strings, written for an undergraduate audience. ----------

const TIP_N: &str = "Number of particles in the box. More particles give smoother statistics but slow the \
     O(N²) force loop.";
const TIP_X_B: &str = "Fraction of blue (type-B) particles; the remainder are red (type-A). Applied when you \
     press Reset Particles.";
const TIP_KT: &str = "Temperature in reduced units (kB = 1, ε = 1). kT ≈ 1 is comparable to the LJ well depth. \
     Higher kT melts the system; lower kT freezes it.";
const TIP_GRAVITY: &str = "Downward gravitational acceleration (reduced units). Positive g produces a barometric \
     density profile ρ(y); zero recovers a uniform fluid.";
const TIP_FRICTION: &str = "Langevin friction γ — coupling to the heat bath. Small γ gives nearly Newtonian \
     (NVE-like) dynamics; large γ over-damps the motion and thermalizes quickly.";
const TIP_CHI: &str = "Bragg-Williams interaction parameter χ = ε_AB − ½(ε_AA + ε_BB). With ε_AA = ε_BB ≡ 1 \
     fixed by reduced units, χ < 0 makes A-B contacts unfavorable (demixing); χ > 0 favors \
     mixing; χ = 0 reproduces a single-species LJ fluid.";
const TIP_SIGMA_A: &str = "Effective diameter of type A. Cross-diameter follows Lorentz mixing σ_AB = ½(σ_A + σ_B). \
     Cutoff is 2.5 · σ_pair.";
const TIP_SIGMA_B: &str = "Effective diameter of type B (see σ_A).";
const TIP_SUBSTEPS: &str = "Physics integration steps per displayed frame. Higher values let simulated time progress \
     faster at the cost of CPU.";
const TIP_PLAY: &str = "Toggle the simulation. Statistics only accumulate while running.";
const TIP_RESET_PARTICLES: &str = "Re-seed positions on a jittered grid and Maxwell-Boltzmann velocities at the current kT, \
     applying the current x_B. Statistics are also cleared.";
const TIP_RESET_STATS: &str = "Zero all running averages (RDFs, ρ(y), energy history, heat-capacity moments) without \
     disturbing the particles.";
const TIP_PLOT_DROPDOWN: &str = "Choose what this panel displays. Each entry can overlay several related curves \
     (e.g. g(r) shows total / AA / BB / AB). Use the two slots to cross-correlate.";
const TIP_T_INST: &str = "Instantaneous kinetic temperature from equipartition in 2D: T = KE / N. Should fluctuate \
     around the slider kT.";
const TIP_KE_PE_E: &str = "Kinetic, pair-potential (incl. gravity), and total energy, shown per particle. \
     With γ > 0 the bath exchanges energy with the system — only bath-averaged values are conserved.";
const TIP_CV: &str = "Heat capacity per particle from canonical fluctuations: Cv/N = 1 + Var(U) / (N·T²). \
     Converges as more samples accumulate.";

// ---------- Particle colors. ----------

const COLOR_PARTICLE_A: egui::Color32 = egui::Color32::from_rgb(232, 90, 79);
const COLOR_PARTICLE_B: egui::Color32 = egui::Color32::from_rgb(79, 132, 232);
const COLOR_BOX_OUTLINE: egui::Color32 = egui::Color32::from_rgb(110, 110, 120);

// ---------- App state. ----------

pub struct HotParticlesApp {
    sim: Simulation,
    target_n: usize,
    fraction_b: f32,
    kt: f32,
    gravity: f32,
    friction: f32,
    chi: f32,
    sigma_a: f32,
    sigma_b: f32,
    substeps: u32,
    paused: bool,
    plot_choices: [AnalysisChoice; 2],
}

impl HotParticlesApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let cfg = Config::default();
        let mut sim = Simulation::new(cfg.clone(), 0xC0FFEE_u64);
        sim.set_binary_lj_chi(0.0, 1.0, 1.0);
        Self {
            sim,
            target_n: cfg.n_particles,
            fraction_b: cfg.fraction_b,
            kt: cfg.temperature,
            gravity: cfg.gravity,
            friction: cfg.friction,
            chi: 0.0,
            sigma_a: 1.0,
            sigma_b: 1.0,
            substeps: 5,
            paused: false,
            plot_choices: [
                AnalysisChoice::RadialDistribution,
                AnalysisChoice::Energies,
            ],
        }
    }
}

impl eframe::App for HotParticlesApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.draw_left_panel(ctx);
        self.draw_right_panel(ctx);
        self.draw_central_panel(ctx);

        if !self.paused {
            for _ in 0..self.substeps {
                self.sim.step();
            }
        }
        ctx.request_repaint();
    }
}

impl HotParticlesApp {
    fn draw_left_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("controls")
            .resizable(false)
            .exact_width(260.0)
            .show(ctx, |ui| {
                ui.heading("hot_particles");
                ui.label("2D Lennard-Jones MD (binary mixture)");
                ui.separator();

                ui.add(egui::Slider::new(&mut self.target_n, 10..=300).text("N"))
                    .on_hover_text(TIP_N);
                ui.add(
                    egui::Slider::new(&mut self.fraction_b, 0.0..=1.0)
                        .text("x_B (blue)")
                        .fixed_decimals(2),
                )
                .on_hover_text(TIP_X_B);

                ui.separator();
                ui.add(egui::Slider::new(&mut self.kt, 0.0..=5.0).text("kT"))
                    .on_hover_text(TIP_KT);
                ui.add(egui::Slider::new(&mut self.gravity, 0.0..=2.0).text("g"))
                    .on_hover_text(TIP_GRAVITY);
                ui.add(
                    egui::Slider::new(&mut self.friction, 0.05..=10.0)
                        .text("γ")
                        .logarithmic(true),
                )
                .on_hover_text(TIP_FRICTION);

                ui.separator();
                ui.label("Lennard-Jones (Bragg-Williams)");
                let chi_changed = ui
                    .add(egui::Slider::new(&mut self.chi, -1.0..=1.0).text("χ"))
                    .on_hover_text(TIP_CHI)
                    .changed();
                let sa_changed = ui
                    .add(egui::Slider::new(&mut self.sigma_a, 0.4..=2.0).text("σ_A"))
                    .on_hover_text(TIP_SIGMA_A)
                    .changed();
                let sb_changed = ui
                    .add(egui::Slider::new(&mut self.sigma_b, 0.4..=2.0).text("σ_B"))
                    .on_hover_text(TIP_SIGMA_B)
                    .changed();
                ui.label(format!(
                    "  derived  ε_AB = {:.3}   σ_AB = {:.3}",
                    1.0 + self.chi,
                    0.5 * (self.sigma_a + self.sigma_b)
                ));

                ui.separator();
                ui.add(egui::Slider::new(&mut self.substeps, 1..=20).text("substeps/frame"))
                    .on_hover_text(TIP_SUBSTEPS);

                ui.separator();
                ui.horizontal(|ui| {
                    let label = if self.paused { "▶ Play" } else { "⏸ Pause" };
                    if ui.button(label).on_hover_text(TIP_PLAY).clicked() {
                        self.paused = !self.paused;
                    }
                });
                let mut reset_particles = false;
                let mut reset_stats = false;
                ui.horizontal(|ui| {
                    if ui
                        .button("Reset particles")
                        .on_hover_text(TIP_RESET_PARTICLES)
                        .clicked()
                    {
                        reset_particles = true;
                    }
                    if ui
                        .button("Reset statistics")
                        .on_hover_text(TIP_RESET_STATS)
                        .clicked()
                    {
                        reset_stats = true;
                    }
                });

                ui.separator();
                let d = self.sim.diagnostics();
                let inv_n = if d.n_particles > 0 {
                    1.0 / d.n_particles as f32
                } else {
                    0.0
                };
                ui.label(format!("N = {}", d.n_particles));
                ui.label(format!("t = {:.2}", d.elapsed_time));
                ui.label(format!("T_inst = {:.3}", d.instantaneous_temperature))
                    .on_hover_text(TIP_T_INST);
                ui.label(format!("KE/N = {:.3}", d.kinetic_energy * inv_n))
                    .on_hover_text(TIP_KE_PE_E);
                ui.label(format!("PE/N = {:.3}", d.potential_energy * inv_n))
                    .on_hover_text(TIP_KE_PE_E);
                ui.label(format!(
                    "E_total/N = {:.3}",
                    (d.kinetic_energy + d.potential_energy) * inv_n
                ))
                .on_hover_text(TIP_KE_PE_E);
                ui.label(format!("Cv/N = {:.3}", d.heat_capacity_per_particle))
                    .on_hover_text(TIP_CV);

                // Push live slider values to the simulation (cheap setters).
                self.sim.set_temperature(self.kt);
                self.sim.set_gravity(self.gravity);
                self.sim.set_friction(self.friction);
                if chi_changed || sa_changed || sb_changed {
                    self.sim
                        .set_binary_lj_chi(self.chi, self.sigma_a, self.sigma_b);
                }
                if reset_particles {
                    self.sim.reseed(self.target_n, self.fraction_b, self.kt);
                    self.sim
                        .set_binary_lj_chi(self.chi, self.sigma_a, self.sigma_b);
                }
                if reset_stats {
                    self.sim.reset_statistics();
                }
            });
    }

    fn draw_right_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("plots")
            .resizable(true)
            .default_width(380.0)
            .show(ctx, |ui| {
                let total_h = ui.available_height();
                let slot_h = (total_h / 2.0 - 12.0).max(160.0);
                for slot in 0..2 {
                    self.draw_plot_slot(ui, slot, slot_h);
                    if slot < 1 {
                        ui.separator();
                    }
                }
            });
    }

    fn draw_plot_slot(&mut self, ui: &mut egui::Ui, slot: usize, height: f32) {
        ui.horizontal(|ui| {
            ui.label(format!("Plot {}", slot + 1));
            egui::ComboBox::from_id_salt(("plot_choice", slot))
                .selected_text(self.plot_choices[slot].label())
                .show_ui(ui, |ui| {
                    for &choice in AnalysisChoice::ALL {
                        ui.selectable_value(&mut self.plot_choices[slot], choice, choice.label());
                    }
                })
                .response
                .on_hover_text(TIP_PLOT_DROPDOWN);
        });

        let view: AnalysisView = self.sim.statistics().view(self.plot_choices[slot]);
        let plot_id = ("plot", slot);
        Plot::new(plot_id)
            .height(height)
            .legend(Legend::default())
            .x_axis_label(view.x_label)
            .y_axis_label(view.y_label)
            .show(ui, |plot_ui| {
                for series in &view.series {
                    if series.points.is_empty() {
                        continue;
                    }
                    let line = Line::new(series.points.clone())
                        .name(series.label)
                        .color(rgb_to_color(series.color));
                    plot_ui.line(line);
                }
            });
    }

    fn draw_central_panel(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            let avail = ui.available_size();
            let (response, painter) = ui.allocate_painter(avail, egui::Sense::hover());
            let rect = response.rect;

            let [bx, by] = self.sim.box_size();
            let scale = (rect.width() / bx).min(rect.height() / by);
            let draw_w = bx * scale;
            let draw_h = by * scale;
            let center = rect.center();
            let bottom_left = egui::pos2(center.x - draw_w * 0.5, center.y + draw_h * 0.5);
            let top_left = egui::pos2(bottom_left.x, bottom_left.y - draw_h);
            let box_rect = egui::Rect::from_min_size(top_left, egui::vec2(draw_w, draw_h));

            painter.rect_filled(box_rect, 0.0, egui::Color32::from_rgb(20, 22, 28));
            painter.rect_stroke(box_rect, 0.0, egui::Stroke::new(1.0, COLOR_BOX_OUTLINE));

            for p in self.sim.particles() {
                draw_particle(&painter, &p, bottom_left, scale, self.sigma_a, self.sigma_b);
            }
        });
    }
}

fn draw_particle(
    painter: &egui::Painter,
    particle: &Particle,
    bottom_left: egui::Pos2,
    scale: f32,
    sigma_a: f32,
    sigma_b: f32,
) {
    let (color, sigma) = match particle.kind {
        ParticleType::A => (COLOR_PARTICLE_A, sigma_a),
        ParticleType::B => (COLOR_PARTICLE_B, sigma_b),
    };
    let cx = bottom_left.x + particle.position[0] * scale;
    let cy = bottom_left.y - particle.position[1] * scale;
    let radius_px = (0.5 * sigma * scale).max(1.0);
    painter.circle_filled(egui::pos2(cx, cy), radius_px, color);
}

fn rgb_to_color(rgb: [u8; 3]) -> egui::Color32 {
    egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2])
}
