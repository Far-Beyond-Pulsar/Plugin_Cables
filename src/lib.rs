//! Cables (`pulsar.cables`), the root crate for cable registrations.

pulsar_plugins::installed!("pulsar-plugin.toml", build);

#[cfg(feature = "editor")]
rust_i18n::i18n!("locales", fallback = "en");

#[cfg(feature = "editor")]
mod editor;

pub use cables_component;
#[cfg(feature = "gpu")]
pub use cables_feature;

#[cfg(feature = "gpu")]
mod rendering;

/// Registers authored cable types, their GPU rows, and the Helio feature.
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The icon the editor shows beside this plugin (Extensions window).
    #[cfg(feature = "editor")]
    p.add(pulsar_plugins::PluginIcon {
        origin: p.origin(),
        format: pulsar_plugins::IconFormat::Png,
        bytes: include_bytes!("../icon.png"),
    });
    // The property categories of the component, translated where shown.
    #[cfg(feature = "editor")]
    pulsar_plugins::translations!(p);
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
    p.components()
        .class::<cables_component::CableComponent>(ClassSpec::default())
        .class::<cables_component::CableConnectorComponent>(ClassSpec::default());

    #[cfg(feature = "gpu")]
    rendering::build(p);
}

// The plugin as a library of its own, loaded by the editor from `plugins/editor`
// (`cargo build -p <this package> --release --features dll`).
#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();
