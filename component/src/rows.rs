//! The GPU half of a cable: its definition row, the join that packs the rows, its texture and the render features.

use super::*;

use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;

/// Wind keeps a cable moving on the frame clock: with a still camera and no
/// edit, only an animated-content registration keeps a realtime viewport
/// drawing it.
pub fn wind_live(world: &pulsar_scenedb::World) -> bool {
    let wind = pulsar_air::wind(world);
    world.query::<&CableComponent>().any(|(instance, cable)| {
        cable.enabled
            && cable.id != 0
            && cable.is_windy(wind)
            && pulsar_scene_model::attachments::is_enabled(world, instance)
    })
}

/// The changes that can change [`wind_live`]'s answer.
pub fn watch_wind(world: &pulsar_scenedb::World) -> pulsar_scenedb::ChangeCursor {
    world.open_change_cursor::<CableComponent>()
}

/// Those of the level's wind, which can change it too.
pub fn watch_level_wind(world: &pulsar_scenedb::World) -> pulsar_scenedb::ChangeCursor {
    pulsar_air::watch(world).unwrap_or_else(|| watch_wind(world))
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
    fn only_an_enabled_windy_cable_keeps_the_viewport_drawing() {
        let mut world = pulsar_scenedb::World::new();
        let (owner, entity) = (world.spawn(), world.spawn());
        world.insert(
            entity,
            pulsar_scene_model::attachments::ComponentOwner::new(owner, true),
        );
        let windy = CableComponent {
            wind_strength: 1.0,
            wind_speed: 1.0,
            wind_direction: [1.0, 0.0, 0.0],
            ..Default::default()
        };
        let still = CableComponent {
            wind_strength: 0.0,
            ..windy.clone()
        };
        world.insert(entity, still);
        assert!(!wind_live(&world));
        world.insert(entity, windy);
        assert!(wind_live(&world));
        pulsar_scene_model::attachments::set_enabled(&mut world, entity, false);
        assert!(!wind_live(&world), "a disabled instance holds still");
    }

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
            wind_direction: [1.0, 0.0, 0.0],
            ..Default::default()
        };
        let level = |speed: f32| {
            Some(pulsar_air::Wind {
                velocity: glam::Vec3::X * speed,
                gust_amplitude: 0.5,
                gust_frequency: 0.2,
                gust_size: 20.0,
            })
        };
        assert!(blown.is_windy(None));
        assert!(blown.is_windy(level(0.0)), "in its own");
        assert!(!CableComponent::default().is_windy(level(5.0)));
        let joins = CableComponent {
            wind_direction: [0.0; 3],
            ..blown.clone()
        };
        assert!(joins.is_windy(level(5.0)));
        assert!(!joins.is_windy(level(0.0)) && !joins.is_windy(None));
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
            assert!(!still.is_windy(None));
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
