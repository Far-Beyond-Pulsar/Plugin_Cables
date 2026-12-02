//! GPU cable drawing feature.
//!
//! The feature draws the frame's cable spans (`cables_api::CABLE_SPANS`, the
//! connectors the host paired by ID) as ribbons and tubes, looking up each
//! cable's appearance in the packed definition rows. Vertex generation is
//! GPU work; pairing is the cable producer's.

use helio_feature_api::{Feature, FeatureRegistrar, pass_node};
use helio_frame_api::{FrameNode, Phase, Slot};

mod render;
mod settings;
pub use render::CableRenderPass;
pub use settings::{CABLES, CableSettings};

/// Cable rendering and simulation feature.
pub struct CablesFeature;

impl Feature for CablesFeature {
    fn id(&self) -> &'static str {
        "pulsar.cables.render"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(cables_api::CABLE_DEFINITIONS);
        registrar.node(helio_frame_api::host_input("cable_definitions"));
        registrar.node(
            pass_node(
                "cables",
                "Overlay: Cables",
                "Passes: Overlays",
                "GPU-driven cable strands.",
                |build| {
                    let settings = build
                        .env
                        .setting::<CableSettings>()
                        .copied()
                        .unwrap_or_default();
                    build.graph.add_pass(Box::new(CableRenderPass::new(
                        build.env.device,
                        helio_mats::MaterialBindingConfig::for_device(build.env.device),
                        build.env.scene_format(),
                        settings,
                    )));
                    Ok(())
                },
            )
            .with_marker_after()
            .drawer(Phase::Overlay, 20),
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
                    let settings = build
                        .env
                        .setting::<CableSettings>()
                        .copied()
                        .unwrap_or_default();
                    build.graph.add_pass(Box::new(CableRenderPass::feedback(
                        build.env.device,
                        helio_mats::MaterialBindingConfig::for_device(build.env.device),
                        build.env.scene_format(),
                        settings,
                        layout,
                    )));
                    Ok(())
                },
            )
            .in_slot(Slot::Feedback, 70),
        );
    }
}
