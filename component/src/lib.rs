//! Authored cable definitions and connectors for `pulsar.cables`.
//!
//! A cable definition describes appearance and simulation for one nonzero ID.
//! Connectors sharing that ID are paired on the CPU (`sync`, as
//! portals pair by Link ID) and published as the frame's cable spans; the
//! feature draws them with the definition's GPU row.

#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

#[cfg(feature = "gpu")]
pub mod mesh;
#[cfg(feature = "gpu")]
pub mod sync;
#[cfg(feature = "gpu")]
pub use mesh::CableMeshHost;
#[cfg(feature = "gpu")]
pub use sync::{CableProblem, CableSync, Pairing, pair_cables};

use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::{Reflectable, TextureSrc};
use serde::{Deserialize, Serialize};

pub const CABLE_CLASS_NAME: &str = "CableComponent";
pub const CONNECTOR_CLASS_NAME: &str = "CableConnectorComponent";

/// Selects the geometry path used by a cable definition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum CableRenderMode {
    /// Camera-facing textured ribbon.
    #[default]
    TwoD,
    /// A round cable section rendered along the simulated path.
    ThreeD,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum CableSurface {
    SolidColor,
    #[default]
    TileTexture,
}

pulsar_world_registry::asset_path_type! {
    /// The mesh a 3D cable is made of.
    pub CableMeshPath, empty = "Round tube", extensions = ["mesh"]
}

/// Which of its axes a cable's mesh was modelled along.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, Reflectable)]
pub enum CableMeshAxis {
    X,
    Y,
    #[default]
    Z,
}

/// How often a cable's simulation was started over: a number of its own type,
/// so the properties panel shows it as the action it stands for (the plugin
/// root's `editor`). Saved as the plain number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SimulationReset(pub u32);

impl SimulationReset {
    /// The value that starts the simulation over.
    pub fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

const _: () = {
    #[pulsar_reflection::pulsar_type(
        serialize_json_with = reset_to_json,
        deserialize_json_with = reset_from_json
    )]
    #[allow(dead_code)]
    type Registered = SimulationReset;
};

fn reset_to_json(reset: &SimulationReset) -> pulsar_reflection::ReflectResult<serde_json::Value> {
    Ok(reset.0.into())
}

fn reset_from_json(value: serde_json::Value) -> pulsar_reflection::ReflectResult<SimulationReset> {
    serde_json::from_value(value.clone()).map_err(|_| {
        pulsar_reflection::ReflectError::TypeMismatch {
            expected: "a number of resets",
            found: value.to_string(),
        }
    })
}

#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[category("Cable", category_color = "#D6A85A")]
#[category("Simulation", category_color = "#74A8D8")]
#[category("Appearance", category_color = "#9D83C7")]
#[serde(default)]
pub struct CableComponent {
    /// Shared matching key. Connectors with this ID form every unique pair.
    #[property(min = 1.0, max = 4_294_967_295.0, step = 1.0, category = "Cable")]
    pub id: u32,
    #[property(category = "Cable")]
    pub enabled: bool,
    #[property(category = "Appearance")]
    pub render_mode: CableRenderMode,
    /// What a 3D cable is made of: copies of this mesh, end to end and bent
    /// along it (a chain's link, a braid, a square duct), in place of the
    /// round tube. It is drawn in the cable's color and texture, with the
    /// mesh's own texture coordinates, and sized to be as wide as the tube:
    /// its widest side is `radius` from its axis. A mesh that has to bend smoothly needs
    /// vertices along its length.
    #[property(category = "Appearance")]
    pub mesh: CableMeshPath,
    /// The mesh's axis that runs along the cable.
    #[property(category = "Appearance")]
    pub mesh_axis: CableMeshAxis,
    /// Resolved by the cable asset bindings when using 2D mode.
    #[property(category = "Appearance")]
    pub tile_texture: TextureSrc,
    /// Hold the image compressed in video memory (see
    /// `helio_component::texture_options`).
    #[property(category = "Appearance")]
    pub texture_compressed: bool,
    /// The largest side, in texels, the GPU holds the image at; 0 for no
    /// limit of this component's own.
    #[property(min = 0, max = 16384, category = "Appearance")]
    pub texture_max_size: i32,
    #[property(category = "Appearance")]
    pub surface: CableSurface,
    #[property(category = "Appearance")]
    pub color: [f32; 4],
    /// The alpha a texel (the texture's times the color's) needs to be drawn.
    /// A lower one is cut out: cables write depth, so they are never blended
    /// over what is behind them. 0 draws every texel, 1 only opaque ones.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Appearance")]
    pub alpha_cutoff: f32,
    /// Runtime binding for `tile_texture`; populated by the texture asset
    /// lifecycle and deliberately excluded from serialized scene data.
    #[serde(skip)]
    pub tile_image: helio_component::texture_assets::BoundTexture,
    #[property(min = 0.001, max = 100.0, step = 0.001, category = "Appearance")]
    pub radius: f32,
    /// Number of parallel strands (1 disables bundling).
    #[property(min = 1.0, max = 64.0, step = 1.0, category = "Appearance")]
    pub bundle_count: u32,
    #[property(min = 0.0, max = 100.0, step = 0.001, category = "Appearance")]
    pub bundle_spacing: f32,
    /// Rest-shape sag as a fraction of span length.
    #[property(min = 0.0, max = 1.0, step = 0.001, category = "Simulation")]
    pub droop: f32,
    /// The direction of the cable's own wind, in world space. Zero: it hangs
    /// in the level's wind (World Settings).
    #[property(category = "Simulation")]
    pub wind_direction: [f32; 3],
    /// How hard the wind pushes. Its own: at 1 the strongest gust weighs as
    /// much as the cable, times the direction's length. The level's: at 1 a
    /// wind of 10 m/s does, one twice as fast four times as much. 0: no wind
    /// moves it, and it costs no simulation once it hangs still.
    #[property(min = 0.0, max = 100.0, step = 0.01, category = "Simulation")]
    pub wind_strength: f32,
    /// How fast the gusts of its own wind follow each other.
    #[property(min = 0.0, max = 100.0, step = 0.01, category = "Simulation")]
    pub wind_speed: f32,
    /// Another value starts the cable over from a straight span
    /// ([`CableComponent::reset_simulation`]).
    #[property(display_name = "Reset Simulation", category = "Simulation")]
    pub reset_revision: SimulationReset,
}

/// The project settings new components of this kind take their texture
/// choice from.
pub const TEXTURE_SETTINGS_OWNER: &str = "cable_textures";

/// Registers [`TEXTURE_SETTINGS_OWNER`] (the plugin root submits it).
pub fn register_texture_settings(cfg: &'static engine_state::settings::ConfigManager) {
    helio_component::texture_options::register_settings(
        cfg,
        TEXTURE_SETTINGS_OWNER,
        "Cable Textures",
        "cables",
    );
}

/// Gives a new component the project's texture choice (the plugin root
/// submits it as a `NewComponentRegistration`).
pub fn seed_new(value: &mut dyn std::any::Any) {
    if let Some(component) = value.downcast_mut::<CableComponent>() {
        let options =
            helio_component::texture_options::TextureOptions::from_project(TEXTURE_SETTINGS_OWNER);
        component.texture_compressed = options.compressed;
        component.texture_max_size = options.max_size as i32;
    }
}

impl CableComponent {
    /// How this component wants its images held.
    pub fn texture_options(&self) -> helio_component::texture_options::TextureOptions {
        helio_component::texture_options::TextureOptions::new(
            self.texture_compressed,
            self.texture_max_size,
        )
    }
}

impl Default for CableComponent {
    fn default() -> Self {
        Self {
            texture_compressed: true,
            texture_max_size: 0,
            id: 1,
            enabled: true,
            render_mode: CableRenderMode::TwoD,
            mesh: CableMeshPath::default(),
            mesh_axis: CableMeshAxis::default(),
            tile_texture: TextureSrc::default(),
            surface: CableSurface::TileTexture,
            color: [0.58, 0.52, 0.42, 1.0],
            alpha_cutoff: 0.5,
            tile_image: Default::default(),
            radius: 0.025,
            bundle_count: 1,
            bundle_spacing: 0.05,
            droop: 0.04,
            wind_direction: [0.0; 3],
            wind_strength: 0.0,
            wind_speed: 1.0,
            reset_revision: SimulationReset::default(),
        }
    }
}

/// Whether the level in `world` has a wind that is not calm.
pub fn level_blows(world: &pulsar_scenedb::World) -> bool {
    pulsar_air::wind(world).is_some_and(|wind| wind.velocity != Default::default())
}

impl CableComponent {
    /// Whether wind keeps this cable moving in a level whose own wind blows or
    /// does not ([`level_blows`]): one without comes to rest and costs no
    /// simulation.
    pub fn is_windy(&self, level_blows: bool) -> bool {
        let blows = if self.wind_direction == [0.0; 3] {
            level_blows
        } else {
            self.wind_speed > 0.0
        };
        blows && self.wind_strength > 0.0
    }
}

#[world_component]
impl CableComponent {}

#[pulsar_scenedb::component_methods]
impl CableComponent {
    /// Start the cable over: it is pulled straight, lets its sag out again and
    /// swings to rest. The simulation observes the revision; nothing is read
    /// back from it.
    #[reflect_method(category = "Cable")]
    pub fn reset_simulation(&mut self) {
        self.reset_revision = self.reset_revision.next();
    }
}

/// An endpoint whose transform is connected to the cable definition with the
/// same nonzero ID. Two or more connectors can share an ID.
#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[category("Cable", category_color = "#D6A85A")]
#[serde(default)]
pub struct CableConnectorComponent {
    #[property(min = 1.0, max = 4_294_967_295.0, step = 1.0, category = "Cable")]
    pub id: u32,
    #[property(category = "Cable")]
    pub enabled: bool,
}

impl Default for CableConnectorComponent {
    fn default() -> Self {
        Self {
            id: 1,
            enabled: true,
        }
    }
}

#[world_component]
impl CableConnectorComponent {}
