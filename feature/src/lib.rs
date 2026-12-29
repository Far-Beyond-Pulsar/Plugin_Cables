//! GPU cable drawing feature.
//!
//! The feature moves the frame's cable spans (`cables_api::CABLE_SPANS`, the
//! connectors the host paired by ID) on the GPU and draws them as ribbons and
//! tubes, looking up each cable's motion and appearance in the packed
//! definition rows. Pairing is the cable producer's.

use helio_feature_api::BuildEnv;
use helio_feature_api::{Feature, FeatureRegistrar, pass_node};
use helio_frame_api::lighting::{InputsOrder, inputs_order};
use helio_frame_api::{FrameNode, Slot};

#[cfg(test)]
mod gpu_tests;
mod render;
mod settings;
mod simulate;
mod strands;
pub use render::{CableRenderPass, CableTarget, DrawPorts, FeedbackPorts};
pub use settings::{CABLES, CableSettings};
pub use simulate::{CableSimulatePass, SimulatePorts};

/// Where the cables draw in [`Slot::Lighting`]: over the finished lighting
/// (what keeps the lit colour of the surfaces ran), before the sky's
/// composite puts the air in front of what the depth holds.
const DRAW_ORDER: i32 = -100;

fn settings_of(env: &BuildEnv<'_>) -> CableSettings {
    env.setting::<CableSettings>().copied().unwrap_or_default()
}

/// What the cables draw into in the graph being built.
fn target_of(env: &BuildEnv<'_>) -> CableTarget {
    CableTarget {
        color: env.scene_format(),
        // A frame that lights while it draws has no G-buffer.
        motion: inputs_order(env) == InputsOrder::BeforeLighting,
        clipped: helio_frame_api::view::clipped(env),
    }
}

/// Cable rendering and simulation feature.
pub struct CablesFeature;

impl Feature for CablesFeature {
    fn id(&self) -> &'static str {
        "pulsar.cables.render"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(cables_api::CABLE_DEFINITIONS);
        registrar.consumes(helio_mesh_api::MESH_VERTICES);
        registrar.consumes(helio_mesh_api::MESH_INDICES);
        registrar.node(
            pass_node(
                "cables_simulate",
                "Cables: Simulate",
                "Passes: Scene Prep",
                "Moves the cables: their sag, wind and swing after their connectors.",
                |build| {
                    let settings = settings_of(build.env);
                    helio_frame_api::wind::request(build)?;
                    build
                        .graph
                        .add_pass(Box::new(CableSimulatePass::new(build.env.device, settings)));
                    Ok(())
                },
            )
            .with_ports::<SimulatePorts>()
            .once_per_frame()
            .in_slot(Slot::Prepare, 0),
        );
        registrar.node(
            pass_node(
                "cables",
                "Cables",
                "Passes: Geometry",
                "GPU-driven cable strands: opaque geometry with its own light.",
                |build| {
                    let settings = settings_of(build.env);
                    build.graph.add_pass(Box::new(CableRenderPass::new(
                        build.env.device,
                        helio_mats::MaterialBindingConfig::for_device(build.env.device),
                        target_of(build.env),
                        settings,
                    )));
                    Ok(())
                },
            )
            .with_ports::<DrawPorts>()
            .with_marker_after()
            .in_slot(Slot::Lighting, DRAW_ORDER),
        );
        // The cables' texture feedback (`helio_mats::feedback`): the strands
        // again at a fraction of the resolution, into no target, noting the
        // images they read where they are the frame's visible surface. The
        // drawing pass records nothing, so it keeps early depth rejection.
        registrar.node(
            pass_node(
                "cables_feedback",
                "Feedback: Cable Textures",
                "Passes: Feedback",
                "The cable strands again at a fraction of the resolution, noting which images they read (texture streaming's demand) where they are visible. Draws no pixels.",
                |build| {
                    let layout = build
                        .env
                        .setting::<helio_mats::FeedbackLayout>()
                        .copied()
                        .unwrap_or_default();
                    // Off: no kind registers a feedback pass (`helio_mats::FeedbackLayout`).
                    if !layout.enabled {
                        return Ok(());
                    }
                    let settings = settings_of(build.env);
                    build.graph.add_pass(Box::new(CableRenderPass::feedback(
                        build.env.device,
                        helio_mats::MaterialBindingConfig::for_device(build.env.device),
                        target_of(build.env),
                        settings,
                        layout,
                    )));
                    Ok(())
                },
            )
            .with_ports::<FeedbackPorts>()
            .in_slot(Slot::Feedback, 70),
        );
    }
}
