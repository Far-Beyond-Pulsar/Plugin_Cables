//! Authored cable definitions and connectors for `pulsar.cables`.
//!
//! A cable definition describes appearance and simulation for one nonzero ID.
//! Connectors sharing that ID are paired each frame on the CPU (`sync`, as
//! portals pair by Link ID) and published as the frame's cable spans; the
//! feature draws them with the definition's GPU row.

pub mod mesh;
pub mod sync;
pub use mesh::CableMeshHost;
pub use sync::{CableProblem, CableSync, Pairing, pair_cables};

use engine_class_derive::{engine_class, world_component};
use pulsar_reflection::{Reflectable, TextureSrc};
use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;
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
    /// Wind direction in world space. Zero uses the project's wind direction.
    #[property(category = "Simulation")]
    pub wind_direction: [f32; 3],
    /// How hard the wind pushes, times the wind direction: at 1 the strongest
    /// gust weighs as much as the cable.
    #[property(min = 0.0, max = 100.0, step = 0.01, category = "Simulation")]
    pub wind_strength: f32,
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
            wind_direction: [1.0, 0.0, 0.0],
            wind_strength: 0.0,
            wind_speed: 1.0,
            reset_revision: SimulationReset::default(),
        }
    }
}

impl CableComponent {
    fn tile_path(&self) -> Option<std::path::PathBuf> {
        if let Some(reference) = self.tile_texture.asset_ref() {
            let root = std::path::PathBuf::from(engine_state::get_project_path()?);
            let index = engine_fs::open_project_file_index(&root).ok().flatten()?;
            let path = index
                .path_for_asset_id_kind("texture", reference.as_str())
                .ok()
                .flatten()?;
            return Some(root.join(path));
        }
        let path = self.tile_texture.legacy_path()?.trim();
        (!path.is_empty()).then(|| std::path::PathBuf::from(path))
    }

    /// Whether wind keeps this cable moving: one without comes to rest and
    /// costs no simulation.
    pub fn is_windy(&self) -> bool {
        self.wind_strength > 0.0 && self.wind_speed > 0.0 && self.wind_direction != [0.0; 3]
    }

    /// Project the authored settings into the feature's GPU contract row.
    pub fn gpu_row(&self, texture_slot: u32) -> cables_api::CableDefinitionRow {
        cables_api::CableDefinitionRow {
            id: self.id,
            enabled: u32::from(self.enabled && self.id != 0),
            mode: match self.render_mode {
                CableRenderMode::TwoD => 0,
                CableRenderMode::ThreeD => 1,
            },
            bundle_count: self.bundle_count.clamp(1, 64),
            radius: self.radius.max(0.001),
            bundle_spacing: self.bundle_spacing.max(0.0),
            droop: self.droop.clamp(0.0, 1.0),
            wind_strength: self.wind_strength.max(0.0),
            wind_direction_speed: [
                self.wind_direction[0],
                self.wind_direction[1],
                self.wind_direction[2],
                self.wind_speed.max(0.0),
            ],
            reset_revision: self.reset_revision.0,
            texture_slot,
            color_rgba8: u32::from_le_bytes(
                self.color
                    .map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8),
            ),
            alpha_cutoff: self.alpha_cutoff.clamp(0.0, 1.0),
        }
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

/// SceneDB-owned source columns for cable definitions. Fields marked `#[gpu]`
/// are mirrored on component edits; rendering never walks component storage.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "cable_definition_sources")]
pub struct CableDefinitionSourceRow {
    #[gpu]
    pub id: u32,
    #[gpu]
    pub enabled: u32,
    #[gpu]
    pub mode: u32,
    #[gpu]
    pub bundle_count: u32,
    #[gpu]
    pub radius: f32,
    #[gpu]
    pub bundle_spacing: f32,
    #[gpu]
    pub droop: f32,
    #[gpu]
    pub wind_strength: f32,
    #[gpu]
    pub wind_direction_speed: [f32; 4],
    #[gpu]
    pub reset_revision: u32,
    #[gpu]
    pub texture_slot: u32,
    #[gpu]
    pub color_rgba8: u32,
    #[gpu]
    pub alpha_cutoff: f32,
}

impl CableDefinitionSourceRow {
    fn of(c: &CableComponent, texture_slot: u32) -> Self {
        let row = c.gpu_row(texture_slot);
        bytemuck::pod_read_unaligned(bytemuck::bytes_of(&row))
    }
}

fn definition_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new: bool) {
    // SAFETY: SceneDB invokes this registration with the live component value.
    let component = unsafe { &*(data as *const CableComponent) };
    let texture_slot = if component.enabled && component.surface == CableSurface::TileTexture {
        component.tile_path().map_or(u32::MAX, |path| {
            helio_component::texture_assets::texture_slot(
                &component.tile_image,
                &path.to_string_lossy(),
                component.texture_options(),
                mirror,
                "cable",
            )
        })
    } else {
        u32::MAX
    };
    pulsar_scenedb::gpu::write_derived_row(
        mirror,
        row,
        &CableDefinitionSourceRow::of(component, texture_slot),
        is_new,
    );
}

fn definition_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<CableDefinitionSourceRow>(mirror, row);
}

fn collect_cable_handles(value: *const (), out: &mut Vec<pulsar_scenedb::handle_ledger::HandleId>) {
    // SAFETY: SceneDB calls this for the CableComponent attachment only.
    let cable = unsafe { &*(value as *const CableComponent) };
    let path = cable.tile_path();
    let path = path
        .as_deref()
        .and_then(std::path::Path::to_str)
        .unwrap_or_default();
    helio_component::texture_assets::collect_texture(path, out);
}

/// Resolve the authored tile texture through the shared texture asset flow.
pub fn bind_cable_texture(cable: &mut CableComponent, view: &pulsar_scenedb::AssetView) {
    let Some(path) = cable.tile_path() else {
        return;
    };
    helio_component::texture_assets::bind_texture(
        &mut cable.tile_image,
        &path.to_string_lossy(),
        view,
        "cable",
    );
}

/// Registers the CableComponent texture asset binding with SceneDB.
pub fn register_texture_binding() {
    pulsar_scenedb::register_binding::<CableComponent>(
        helio_component::texture_assets::TEXTURE_ASSET_KIND,
        bind_cable_texture,
    );
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::handle_ledger::HandleLedgerRegistration {
        component_id: pulsar_scenedb::component_id::<CableComponent>,
        collect_from_value: collect_cable_handles,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<CableComponent>,
        dispatch: definition_dispatch,
    }
}
pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<CableComponent>,
        clear: definition_clear,
    }
}

/// Registers growable SceneDB columns for authored cable definitions.
pub fn register_columns(store: &mut SceneGpuStore, device: &std::sync::Arc<wgpu::Device>) {
    CableDefinitionSourceRow::register_gpu_columns_growable(store, 16, device);
}

/// Packs the enabled cable definitions into the rows the feature draws from.
///
/// A source row sits at its owning object's scene slot, so a definition on
/// the 1,700th object is row ~1,700; the join packs the enabled ones into
/// the leading rows, as every kind's `*_sources` column is joined.
pub fn row_derivation(
    device: &wgpu::Device,
    keys: helio_scene_join::RowJoinKeys,
) -> Box<dyn helio_scene_join::SceneDerivation> {
    use helio_scene_join::{BufferKey, RowJoin, RowTable};
    /// `CableDefinitionSourceRow::enabled` (word 1).
    const ENABLED_WORD: u32 = 1;
    /// Enabled definitions the draw can address.
    const CAPACITY: u32 = 256;
    Box::new(RowJoin::new(
        device,
        "CableDefinitionRows",
        keys,
        vec![
            RowTable::new(
                "Cable Definition Rows",
                BufferKey::of("cable_definitions"),
                BufferKey::of("cable_definition_sources"),
                std::mem::size_of::<CableDefinitionSourceRow>() as u64,
                (std::mem::size_of::<CableDefinitionSourceRow>() / 4) as u32,
                0,
            )
            .packed(CAPACITY)
            .gated_on(ENABLED_WORD),
        ],
    ))
}

/// The cable plugin's Helio render feature set.
pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(cables_feature::CablesFeature)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scene_saved_before_the_alpha_cutoff_keeps_half() {
        let mut saved = serde_json::to_value(CableComponent::default()).unwrap();
        saved
            .as_object_mut()
            .unwrap()
            .remove("alpha_cutoff")
            .expect("the cutoff is saved");
        let loaded: CableComponent = serde_json::from_value(saved).unwrap();
        assert_eq!(loaded.alpha_cutoff, 0.5);
    }

    /// The revision is saved as the number it always was, and a reset is
    /// another number.
    #[test]
    fn a_reset_is_saved_as_a_number_and_reaches_the_row() {
        let mut saved = serde_json::to_value(CableComponent::default()).unwrap();
        assert_eq!(saved["reset_revision"], serde_json::json!(0));
        saved["reset_revision"] = serde_json::json!(u32::MAX);
        let mut cable: CableComponent = serde_json::from_value(saved).unwrap();
        assert_eq!(cable.gpu_row(0).reset_revision, u32::MAX);
        cable.reset_simulation();
        assert_eq!(cable.gpu_row(0).reset_revision, 0);
        assert!(reset_from_json(serde_json::json!("again")).is_err());
    }

    #[test]
    fn only_wind_that_blows_keeps_a_cable_awake() {
        let blown = CableComponent {
            wind_strength: 1.0,
            ..Default::default()
        };
        assert!(blown.is_windy());
        assert!(!CableComponent::default().is_windy());
        for still in [
            CableComponent {
                wind_speed: 0.0,
                ..blown.clone()
            },
            CableComponent {
                wind_direction: [0.0; 3],
                ..blown.clone()
            },
        ] {
            assert!(!still.is_windy());
        }
    }

    #[test]
    fn the_authored_alpha_cutoff_reaches_the_source_row() {
        for (authored, drawn) in [
            (0.0, 0.0),
            (0.25, 0.25),
            (1.0, 1.0),
            (-3.0, 0.0),
            (7.0, 1.0),
        ] {
            let cable = CableComponent {
                alpha_cutoff: authored,
                ..Default::default()
            };
            assert_eq!(
                CableDefinitionSourceRow::of(&cable, 0).alpha_cutoff,
                drawn,
                "{authored}"
            );
        }
    }
}
