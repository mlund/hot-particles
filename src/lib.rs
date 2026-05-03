//! Library crate for `hot_particles` — also the WASM entry point.
//!
//! The native binary in `src/main.rs` re-exports `HotParticlesApp` from
//! here. Browser builds invoke [`start`] from JavaScript via wasm-bindgen.

mod app;
pub mod physics;

pub use app::HotParticlesApp;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

/// Auto-runs when the wasm module loads in the browser. Looks up the
/// `<canvas id="the_canvas_id">` element trunk's loader has prepared
/// and mounts the egui app onto it.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn start() -> Result<(), JsValue> {
    use wasm_bindgen::JsCast as _;

    console_error_panic_hook::set_once();

    let document = web_sys::window()
        .ok_or_else(|| JsValue::from_str("no `window`"))?
        .document()
        .ok_or_else(|| JsValue::from_str("no `document`"))?;
    let canvas = document
        .get_element_by_id("the_canvas_id")
        .ok_or_else(|| JsValue::from_str("canvas element not found"))?
        .dyn_into::<web_sys::HtmlCanvasElement>()
        .map_err(|_| JsValue::from_str("element is not a <canvas>"))?;

    if let Some(loading) = document.get_element_by_id("loading") {
        loading.remove();
    }

    wasm_bindgen_futures::spawn_local(async move {
        if let Err(err) = eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| Ok(Box::new(HotParticlesApp::new(cc)))),
            )
            .await
        {
            web_sys::console::error_1(
                &format!("eframe failed to start: {err:?}").into(),
            );
        }
    });

    Ok(())
}
