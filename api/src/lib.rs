//! Contracts for Pulsar's Cables plugin.
//!
//! This crate owns contracts only. It has no registry or runtime state.
//!
//! Two things cross from the cable component to the cable feature:
//!
//! - the authored cable definitions, as GPU rows ([`CABLE_DEFINITIONS`]): the
//!   appearance and simulation parameters, and the scene texture slot;
//! - the frame's spans ([`CABLE_SPANS`]): which two connector positions each
//!   cable joins. Connectors sharing an ID are paired on the CPU,
//!   as portals pair by Link ID, and published as one payload.

use bytemuck::{Pod, Zeroable};

/// Authored cable configuration mirrored for the GPU. `mode` is 0 for 2D
/// ribbons and 1 for 3D cable geometry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CableDefinitionRow {
    pub id: u32,
    pub enabled: u32,
    pub mode: u32,
    pub bundle_count: u32,
    pub radius: f32,
    pub bundle_spacing: f32,
    pub droop: f32,
    pub wind_strength: f32,
    pub wind_direction_speed: [f32; 4],
    pub reset_revision: u32,
    pub texture_slot: u32,
    pub color_rgba8: u32,
    /// The alpha a texel (the texture's times the tint's) needs to be drawn,
    /// `0..=1`: a lower one is cut out.
    pub alpha_cutoff: f32,
}

/// GPU buffer contract for the enabled cable definitions, packed into the
/// leading rows.
pub const CABLE_DEFINITIONS: helio_core::BufferContract<CableDefinitionRow> =
    helio_core::BufferContract::new("cable_definitions");

/// The SceneDB source column the enabled definitions are joined from: the
/// same layout as [`CableDefinitionRow`]. Its generation changes when a
/// definition does, and with no live row in it no cable pass runs.
pub const CABLE_DEFINITION_SOURCES: helio_core::BufferContract<CableDefinitionRow> =
    helio_core::BufferContract::new("cable_definition_sources");

/// The most bundle lanes one tube cable draws.
pub const MAX_BUNDLE_LANES: u32 = 64;

/// Which cable a span is from frame to frame: its two connectors, whatever
/// their positions. The simulation keeps a cable's motion under it.
pub type CableKey = [u64; 2];

/// A mesh drawn along a cable in place of the round tube: as many copies of
/// it, end to end, as fit the cable, bent along it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CableMesh {
    /// Its triangles in the meshes' pools (`helio_mesh_api::OwnedMesh`).
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    /// The mesh's axis that runs along the cable: 0, 1 or 2 for x, y or z.
    pub axis: u32,
    /// Where along that axis the mesh begins, and how long it is there.
    pub start: f32,
    pub length: f32,
    /// The size it is drawn at, across the cable. Along it a copy is as long
    /// as its share of the cable.
    pub scale: f32,
    /// Copies along the cable, at least one.
    pub copies: u32,
}

/// One cable: the two connectors sharing `id`, in the frame's space (the
/// world position minus the frame's origin).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CableSpan {
    pub key: CableKey,
    pub id: u32,
    pub from: [f32; 3],
    pub to: [f32; 3],
    /// The definition's render mode: a 3D tube (with `lanes` strands) or a
    /// camera-facing ribbon (one lane).
    pub tube: bool,
    /// Parallel strands, `1..=MAX_BUNDLE_LANES`.
    pub lanes: u32,
    /// What a tube is drawn as, when not as a round section.
    pub mesh: Option<CableMesh>,
    /// A wind moves the cable, its definition's or the level's, so it never
    /// comes to rest.
    pub windy: bool,
}

/// The frame's cables ([`CABLE_SPANS`]): every pair of connectors that share
/// the ID of an enabled definition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CableSpans {
    pub spans: Vec<CableSpan>,
    /// What moves those whose definition has no wind of its own (a
    /// `wind_direction_speed` without a direction).
    pub wind: CableWind,
}

/// The level's wind as it pushes a cable whose `wind_strength` is 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CableWind {
    /// As a share of the cable's weight.
    pub push: [f32; 3],
    /// How much a gust adds to that, as a share of it.
    pub gust: f32,
    pub gusts_per_second: f32,
}

impl CableSpans {
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }
}

/// The spans, published by the host's cable producer every frame. Without
/// them nothing is drawn.
pub const CABLE_SPANS: helio_core::PayloadContract<CableSpans> =
    helio_core::PayloadContract::new("cable_spans");
