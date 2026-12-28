//! What the cables plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use helio_component::texture_assets::TextureBindingRegistration;

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.add(
        engine_backend::subsystems::render::RenderFeatureRegistration {
            origin: p.origin(),
            features: cables_component::render_features,
            configure: configure_renderer,
        },
    );
    // Wind moves cables on the frame clock.
    for (name, watch) in [
        ("cables.wind", cables_component::watch_wind as fn(&_) -> _),
        ("cables.level_wind", cables_component::watch_level_wind),
    ] {
        p.add(
            engine_backend::subsystems::render::AnimatedContentRegistration {
                origin: p.origin(),
                name,
                watch,
                animated: cables_component::wind_live,
            },
        );
    }
    // The project's `cables` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &cables_feature::CABLES,
        },
    );
    p.add(engine_backend::scene::helio_bridge::SceneRowsRegistration {
        origin: p.origin(),
        name: "cables.rows",
        register_columns: cables_component::register_columns,
        derivation: Some(cables_component::row_derivation),
    });
    // Each frame, every renderer pairs the connectors that share a cable ID.
    p.add(engine_backend::scene::SpaceProducerRegistration {
        origin: p.origin(),
        name: "cables",
        new: || Box::new(cables_component::CableSync::default()),
    });
    // The meshes the scene's cables are made of, asked of the meshes plugin.
    p.add(
        engine_backend::subsystems::render::helio_renderer::RenderHostPartRegistration {
            origin: p.origin(),
            name: "cables",
            new: || Box::new(cables_component::CableMeshHost::default()),
        },
    );
    p.add(TextureBindingRegistration {
        origin: p.origin(),
        name: "cables.textures",
        register: cables_component::register_texture_binding,
    });
}

/// The cable pass's settings from the project's `cables` settings.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config.with_feature(cables_feature::CableSettings::from_settings(
        &project_settings::resolved(&cables_feature::CABLES),
    ))
}
