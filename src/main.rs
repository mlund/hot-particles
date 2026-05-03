#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    env_logger::init();

    let viewport = eframe::egui::ViewportBuilder::default()
        .with_title("hot_particles")
        .with_inner_size([1200.0, 760.0])
        .with_min_inner_size([900.0, 600.0]);

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "hot_particles",
        options,
        Box::new(|cc| Ok(Box::new(hot_particles::HotParticlesApp::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    // The browser entry point lives in `lib.rs::start`; this stub keeps
    // `cargo build --target wasm32-unknown-unknown` happy.
}
