//! Cables (`pulsar.cables`), the root crate for cable registrations.

pulsar_plugins::installed!("pulsar-plugin.toml", build);

#[cfg(feature = "editor")]
rust_i18n::i18n!("locales", fallback = "en");

#[cfg(feature = "editor")]
mod editor;

pub use cables_component;
pub use cables_feature;

/// Registers authored cable types, their GPU rows, and the Helio feature.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The icon the editor shows beside this plugin (Extensions window).
    #[cfg(feature = "editor")]
    p.add(pulsar_plugins::PluginIcon {
        origin: p.origin(),
        format: pulsar_plugins::IconFormat::Png,
        bytes: include_bytes!("../icon.png"),
    });
    // What a new component's texture choice starts as: the project's.
    p.add(pulsar_settings::project::ProjectSettingsRegistration {
        origin: p.origin(),
        name: "cables.textures_settings",
        register: cables_component::register_texture_settings,
    });
    p.add(helio_component::asset_component::NewComponentRegistration {
        origin: p.origin(),
        class_name: cables_component::CABLE_CLASS_NAME,
        seed: cables_component::seed_new,
    });

    use engine_backend::scene::{ClassSpec, ComponentsBuilder};
    use helio_component::texture_assets::TextureBindingRegistration;
    p.components()
        .class::<cables_component::CableComponent>(ClassSpec::default())
        .class::<cables_component::CableConnectorComponent>(ClassSpec::default());

    p.add(
        engine_backend::subsystems::render::RenderFeatureRegistration {
            origin: p.origin(),
            features: cables_component::render_features,
            configure: configure_renderer,
        },
    );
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

// The plugin as a library of its own, loaded by the editor from `plugins/editor`
// (`cargo build -p <this package> --release --features dll`).
#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();

/// The cable pass's settings from the project's `cables` settings.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config.with_feature(cables_feature::CableSettings::from_settings(
        &project_settings::resolved(&cables_feature::CABLES),
    ))
}
