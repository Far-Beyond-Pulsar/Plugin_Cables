//! Pairing connectors by cable ID, as portals pair by Link ID.
//!
//! [`CableSync`] is a space producer (`engine_backend::scene::SpaceProducer`):
//! the engine makes one per renderer and runs it every frame. It reads the
//! world's enabled [`CableConnectorComponent`]s and [`CableComponent`]
//! definitions, pairs every two connectors that share the ID of an enabled
//! definition, and publishes the frame's [`CableSpans`] under
//! [`CABLE_SPANS`]. The payload is replaced only when it changed, so a still
//! scene republishes nothing.
//!
//! It does not walk the world each frame. It follows SceneDB's change
//! journals: a still scene reads empty journals and stops; a moved object
//! recomputes the ends of the connectors on it or under it and patches their
//! spans; anything that can change which ends are paired (a cable or
//! connector written, attached, hidden, reparented) pairs again.
//!
//! Appearance and the texture slot stay on the GPU (the definition rows);
//! this only decides which two points each cable joins.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use cables_api::{CABLE_SPANS, CableMesh, CableSpan, CableSpans, CableWind, MAX_BUNDLE_LANES};
use engine_backend::scene::{SpaceProducer, SpaceTable};
use glam::{DVec3, Vec3};
use helio_mesh_api::{OwnedGeometryWant, OwnedGeometryWants};
use pulsar_scene_model::attachments::{ComponentAttachments, ComponentOwner, enabled_components};
use pulsar_scene_model::hierarchy_transform::{MAX_DEPTH, world_matrix_of};
use pulsar_scene_model::shown::is_shown;
use pulsar_scene_model::{Parent, Transform, Visibility};
use pulsar_scenedb::{ChangeCursor, ChangeRead, ComponentChange, Entity, World};

use crate::{CableComponent, CableConnectorComponent, CableRenderMode};

/// Connectors a single ID may pair before it is reported as crowded: `n`
/// connectors make `n(n-1)/2` cables.
const MAX_CONNECTORS_PER_ID: usize = 64;

/// The most spans one frame publishes.
const MAX_SPANS: usize = 4096;

/// Why a cable ID shows less than authored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CableProblem {
    /// An enabled connector's ID has no enabled definition.
    NoDefinition { id: u32 },
    /// Several enabled definitions share this ID (the first, by instance, wins).
    DuplicateDefinition { id: u32, count: usize },
    /// An ID with more connectors than [`MAX_CONNECTORS_PER_ID`].
    Crowded { id: u32, count: usize },
}

impl std::fmt::Display for CableProblem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoDefinition { id } => write!(
                f,
                "cable ID {id} has connectors but no enabled cable definition"
            ),
            Self::DuplicateDefinition { id, count } => write!(
                f,
                "cable ID {id} is defined by {count} cables (the first is used)"
            ),
            Self::Crowded { id, count } => write!(
                f,
                "cable ID {id} has {count} connectors (at most {MAX_CONNECTORS_PER_ID} are paired)"
            ),
        }
    }
}

/// The spans of a world and the IDs that did not fully draw.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pairing {
    pub spans: CableSpans,
    pub problems: Vec<CableProblem>,
}

struct Definition {
    tube: bool,
    /// What it is made of, but for the copies each cable has room for.
    mesh: Option<CableMesh>,
    droop: f32,
    lanes: u32,
    windy: bool,
}

/// Give `span`'s mesh the copies its length has room for.
fn fit_copies(span: &mut CableSpan, droop: f32) {
    if let Some(mesh) = &mut span.mesh {
        let straight = Vec3::from(span.from).distance(Vec3::from(span.to));
        mesh.copies = crate::mesh::copies(mesh, straight, droop);
    }
}

/// Pair the connectors of `world` by ID, relative to `origin`.
pub fn pair_cables(world: &World, origin: DVec3) -> Pairing {
    Paired::of(world, origin).pairing
}

/// `wind` as it pushes a cable. Air pushes with the square of its speed: at
/// 10 m/s as hard as the cable is heavy.
fn push_of(wind: pulsar_air::Wind) -> CableWind {
    CableWind {
        push: (wind.velocity * wind.velocity.length() * 0.01).to_array(),
        gust: wind.gust_amplitude,
        gusts_per_second: wind.gust_frequency,
    }
}

/// A connector's end: its object's world position in the frame's space.
fn end_of(world: &World, owner: Entity, origin: DVec3) -> Option<[f32; 3]> {
    let at = world_matrix_of(world, owner)?.w_axis.truncate() - origin;
    at.is_finite().then(|| at.as_vec3().to_array())
}

/// An enabled, shown connector: where it is and which spans end at it.
struct Connector {
    owner: Entity,
    at: Option<[f32; 3]>,
    /// Span index, and whether the connector is the span's `to` end.
    spans: Vec<(usize, bool)>,
}

/// A pairing, and what of the world it was made from, so a change can be told
/// apart from one that does not concern it.
#[derive(Default)]
struct Paired {
    pairing: Pairing,
    connectors: Vec<Connector>,
    /// Each connector's object and every ancestor of it, with the connectors
    /// (indices into `connectors`) that move with it.
    chains: HashMap<Entity, Vec<usize>>,
    /// The objects holding a cable or connector, enabled or not.
    owners: HashSet<Entity>,
    /// Those and every ancestor of them: what says whether each is shown.
    shown_by: HashSet<Entity>,
    /// The component instances of those.
    instances: HashSet<Entity>,
    /// The meshes the cables ask for, and the revision of the answer used. An
    /// answer arrives without a write to the world.
    meshes: Vec<(OwnedGeometryWant, u64)>,
    /// Each span's droop, which with its length says how many copies of a
    /// mesh it has room for.
    droops: Vec<f32>,
}

impl Paired {
    fn of(world: &World, origin: DVec3) -> Self {
        let mut paired = Self::default();
        paired.pair(world, origin);
        for (instance, (_, link)) in world.query::<(&CableComponent, &ComponentOwner)>() {
            paired.instances.insert(instance);
            paired.owners.insert(link.entity());
        }
        for (instance, (_, link)) in world.query::<(&CableConnectorComponent, &ComponentOwner)>() {
            paired.instances.insert(instance);
            paired.owners.insert(link.entity());
        }
        for &owner in &paired.owners {
            let mut at = Some(owner);
            while let Some(entity) = at.filter(|entity| paired.shown_by.insert(*entity)) {
                at = world.get::<Parent>(entity).map(|parent| parent.0);
            }
        }
        paired
    }

    fn pair(&mut self, world: &World, origin: DVec3) {
        let visible = |owner| is_shown(world, owner);
        let wind = pulsar_air::wind(world);
        self.pairing.spans.wind = wind.map(push_of).unwrap_or_default();

        let mut cables: Vec<_> = enabled_components::<CableComponent>(world)
            .filter(|(_, owner, cable)| cable.enabled && cable.id != 0 && visible(*owner))
            .map(|(instance, _, cable)| (instance, cable))
            .collect();
        cables.sort_by_key(|(instance, _)| instance.bits());
        let mut definitions: BTreeMap<u32, (Definition, usize)> = BTreeMap::new();
        for (instance, cable) in cables {
            let tube = cable.render_mode == CableRenderMode::ThreeD;
            if let Some(want) = crate::mesh::asked(world, instance) {
                // The revision first: an answer in between is read next frame.
                self.meshes.push((want.clone(), want.revision()));
            }
            let definition = Definition {
                tube,
                mesh: crate::mesh::resolved(world, instance, cable),
                droop: cable.droop.clamp(0.0, 1.0),
                windy: cable.is_windy(wind),
                lanes: if tube {
                    cable.bundle_count.clamp(1, MAX_BUNDLE_LANES)
                } else {
                    1
                },
            };
            definitions
                .entry(cable.id)
                .and_modify(|(_, count)| *count += 1)
                .or_insert((definition, 1));
        }

        // Per ID: instance, position, index into `self.connectors`.
        let mut ends: BTreeMap<u32, Vec<(u64, [f32; 3], usize)>> = BTreeMap::new();
        for (instance, owner, connector) in enabled_components::<CableConnectorComponent>(world) {
            if !connector.enabled || connector.id == 0 || !visible(owner) {
                continue;
            }
            let index = self.connectors.len();
            let mut at_entity = Some(owner);
            for _ in 0..=MAX_DEPTH {
                let Some(entity) = at_entity else {
                    break;
                };
                self.chains.entry(entity).or_default().push(index);
                at_entity = world.get::<Parent>(entity).map(|parent| parent.0);
            }
            let at = end_of(world, owner, origin);
            self.connectors.push(Connector {
                owner,
                at,
                spans: Vec::new(),
            });
            if let Some(at) = at {
                ends.entry(connector.id)
                    .or_default()
                    .push((instance.bits(), at, index));
            }
        }

        let pairing = &mut self.pairing;
        for (id, (_, count)) in &definitions {
            if *count > 1 {
                pairing.problems.push(CableProblem::DuplicateDefinition {
                    id: *id,
                    count: *count,
                });
            }
        }
        for (id, mut points) in ends {
            let Some((definition, _)) = definitions.get(&id) else {
                pairing.problems.push(CableProblem::NoDefinition { id });
                continue;
            };
            // A stable order, so a cable keeps its identity while the scene is still.
            points.sort_by_key(|(bits, ..)| *bits);
            if points.len() > MAX_CONNECTORS_PER_ID {
                pairing.problems.push(CableProblem::Crowded {
                    id,
                    count: points.len(),
                });
                points.truncate(MAX_CONNECTORS_PER_ID);
            }
            for (i, (first, from, a)) in points.iter().enumerate() {
                for (second, to, b) in &points[i + 1..] {
                    let span = pairing.spans.spans.len();
                    if span == MAX_SPANS {
                        return;
                    }
                    self.connectors[*a].spans.push((span, false));
                    self.connectors[*b].spans.push((span, true));
                    let mut cable = CableSpan {
                        key: [*first, *second],
                        id,
                        from: *from,
                        to: *to,
                        tube: definition.tube,
                        lanes: definition.lanes,
                        mesh: definition.mesh,
                        windy: definition.windy,
                    };
                    fit_copies(&mut cable, definition.droop);
                    self.droops.push(definition.droop);
                    pairing.spans.spans.push(cable);
                }
            }
        }
    }
}

/// The components whose journals a [`CableSync`] follows.
#[derive(Clone, Copy)]
enum Followed {
    Cable,
    Connector,
    Owner,
    Attachments,
    Visibility,
    Parent,
    Transform,
    Mesh,
}

/// What the changes since the last frame ask for.
enum Step {
    /// Pair again.
    Pair,
    /// These connectors' objects may have moved.
    Moved(Vec<usize>),
}

/// Builds the frame's cable spans each frame and publishes them to the
/// cable feature.
pub struct CableSync {
    /// Problems already reported, so a standing problem is logged once.
    reported: HashSet<CableProblem>,
    spans: Arc<CableSpans>,
    paired: Paired,
    origin: DVec3,
    /// The level's.
    wind: Option<pulsar_air::Wind>,
    cursors: Vec<(Followed, ChangeCursor)>,
    changes: Vec<ComponentChange>,
    /// How many times the world was paired.
    #[cfg(test)]
    pairs: usize,
}

impl Default for CableSync {
    fn default() -> Self {
        Self {
            reported: HashSet::new(),
            spans: Arc::new(CableSpans::default()),
            paired: Paired::default(),
            origin: DVec3::ZERO,
            wind: None,
            cursors: Vec::new(),
            changes: Vec::new(),
            #[cfg(test)]
            pairs: 0,
        }
    }
}

impl CableSync {
    /// Bring the spans up to `world`, relative to `origin`.
    fn update(&mut self, world: &World, origin: DVec3) {
        let wind = pulsar_air::wind(world);
        let another = wind != std::mem::replace(&mut self.wind, wind);
        match self.follow(world) {
            _ if another => self.pair(world, origin),
            Step::Moved(moved) if origin == self.origin => {
                for index in moved {
                    let connector = &self.paired.connectors[index];
                    let at = end_of(world, connector.owner, origin);
                    if at == connector.at {
                        continue;
                    }
                    let (Some(at), true) = (at, connector.at.is_some()) else {
                        // An end appeared or vanished: the pairs change.
                        return self.pair(world, origin);
                    };
                    self.paired.connectors[index].at = Some(at);
                    let connector = &self.paired.connectors[index];
                    if connector.spans.is_empty() {
                        continue;
                    }
                    // Copies the spans once if a pass still holds them.
                    let spans = Arc::make_mut(&mut self.spans);
                    for &(index, is_to) in &connector.spans {
                        let span = &mut spans.spans[index];
                        if is_to {
                            span.to = at;
                        } else {
                            span.from = at;
                        }
                        fit_copies(span, self.paired.droops[index]);
                    }
                }
            }
            _ => self.pair(world, origin),
        }
    }

    /// Read the journals: what the changes since the last call concern.
    fn follow(&mut self, world: &World) -> Step {
        if self.cursors.is_empty() {
            // Opened before the first pairing, so no write falls between.
            self.cursors = vec![
                (
                    Followed::Cable,
                    world.open_change_cursor::<CableComponent>(),
                ),
                (
                    Followed::Connector,
                    world.open_change_cursor::<CableConnectorComponent>(),
                ),
                (
                    Followed::Owner,
                    world.open_change_cursor::<ComponentOwner>(),
                ),
                (
                    Followed::Attachments,
                    world.open_change_cursor::<ComponentAttachments>(),
                ),
                (
                    Followed::Visibility,
                    world.open_change_cursor::<Visibility>(),
                ),
                (Followed::Parent, world.open_change_cursor::<Parent>()),
                (Followed::Transform, world.open_change_cursor::<Transform>()),
                (
                    Followed::Mesh,
                    world.open_change_cursor::<OwnedGeometryWants>(),
                ),
            ];
            return Step::Pair;
        }
        let paired = &self.paired;
        // One load per cable that asks for a mesh.
        let mut pair = paired
            .meshes
            .iter()
            .any(|(want, revision)| want.revision() != *revision);
        let mut moved = Vec::new();
        for (followed, cursor) in &mut self.cursors {
            self.changes.clear();
            // Read every cursor, even once pairing is due, so none lags.
            if world.read_changes(cursor, &mut self.changes) != ChangeRead::Complete {
                pair = true;
                continue;
            }
            for change in &self.changes {
                let entity = change.entity;
                pair |= match followed {
                    Followed::Cable | Followed::Connector => true,
                    Followed::Owner => {
                        paired.instances.contains(&entity)
                            || world.get::<CableComponent>(entity).is_some()
                            || world.get::<CableConnectorComponent>(entity).is_some()
                    }
                    Followed::Attachments => paired.owners.contains(&entity),
                    Followed::Visibility | Followed::Parent => paired.shown_by.contains(&entity),
                    Followed::Mesh => paired.instances.contains(&entity),
                    Followed::Transform => {
                        if let Some(connectors) = paired.chains.get(&entity) {
                            moved.extend_from_slice(connectors);
                        }
                        false
                    }
                };
            }
        }
        if pair {
            return Step::Pair;
        }
        moved.sort_unstable();
        moved.dedup();
        Step::Moved(moved)
    }

    /// Pair the whole world again and report what is new about its problems.
    fn pair(&mut self, world: &World, origin: DVec3) {
        self.paired = Paired::of(world, origin);
        self.origin = origin;
        #[cfg(test)]
        {
            self.pairs += 1;
        }
        let problems = std::mem::take(&mut self.paired.pairing.problems);
        let current: HashSet<CableProblem> = problems.into_iter().collect();
        for problem in &current {
            if self.reported.insert(*problem) {
                tracing::warn!("{problem}");
            }
        }
        self.reported.retain(|problem| current.contains(problem));
        let spans = std::mem::take(&mut self.paired.pairing.spans);
        if *self.spans != spans {
            self.spans = Arc::new(spans);
        }
    }
}

impl SpaceProducer for CableSync {
    fn apply(
        &mut self,
        world: &World,
        origin: DVec3,
        _table: &mut SpaceTable,
        payloads: &mut helio_core::ScenePayloads,
    ) {
        self.update(world, origin);
        payloads.insert(&CABLE_SPANS, self.spans.clone());
    }

    fn derivation(
        &self,
        _device: &wgpu::Device,
    ) -> Option<Box<dyn helio_scene_join::SceneDerivation>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use pulsar_scene_model::attachments::{NewInstance, set_enabled, spawn_instance};
    use pulsar_scene_model::{SceneWorldExt as _, SpawnObject, TransformValue};

    fn object(world: &mut World, parent: Option<Entity>, position: [f64; 3]) -> Entity {
        let mut spec = SpawnObject::new("o").with_parent(parent);
        spec.transform.position = position;
        world.spawn_object(spec).unwrap()
    }

    fn connector(world: &mut World, owner: Entity, id: u32) -> Entity {
        let instance = spawn_instance(world, owner, NewInstance::new("c")).unwrap();
        world.insert(instance, CableConnectorComponent { id, enabled: true });
        instance
    }

    fn place(world: &World, entity: Entity, position: [f64; 3]) {
        let value = TransformValue {
            position,
            ..world.get::<Transform>(entity).unwrap().load()
        };
        world
            .shared_view()
            .write::<Transform>(entity, value)
            .unwrap();
    }

    /// `count` cables, each its own ID between two objects, and the objects.
    fn cabled(count: u32) -> (World, Vec<Entity>) {
        let mut world = World::new();
        let mut objects = Vec::new();
        for id in 1..=count {
            let definition = object(&mut world, None, [0.0; 3]);
            let instance = spawn_instance(&mut world, definition, NewInstance::new("d")).unwrap();
            world.insert(
                instance,
                CableComponent {
                    id,
                    ..Default::default()
                },
            );
            for x in [0.0, 4.0] {
                let end = object(&mut world, None, [x, 0.0, f64::from(id)]);
                connector(&mut world, end, id);
                objects.push(end);
            }
        }
        (world, objects)
    }

    /// What `sync` holds is what pairing the world from nothing gives.
    fn assert_as_paired(sync: &CableSync, world: &World) {
        assert_eq!(*sync.spans, pair_cables(world, sync.origin).spans);
    }

    #[test]
    fn a_still_world_is_paired_once() {
        let (world, _) = cabled(4);
        let mut sync = CableSync::default();
        sync.update(&world, DVec3::ZERO);
        let first = sync.spans.clone();
        for _ in 0..3 {
            sync.update(&world, DVec3::ZERO);
        }
        assert_eq!(sync.pairs, 1);
        assert!(Arc::ptr_eq(&first, &sync.spans));
    }

    #[test]
    fn a_moved_end_changes_only_its_span_without_pairing_again() {
        let (mut world, objects) = cabled(8);
        // An object that concerns no cable.
        let other = object(&mut world, None, [0.0; 3]);
        let mut sync = CableSync::default();
        sync.update(&world, DVec3::ZERO);
        let before = sync.spans.clone();

        place(&world, other, [5.0; 3]);
        sync.update(&world, DVec3::ZERO);
        assert!(Arc::ptr_eq(&before, &sync.spans));

        place(&world, objects[5], [4.0, 2.0, 3.0]);
        sync.update(&world, DVec3::ZERO);
        let changed: Vec<usize> = (0..8)
            .filter(|&i| before.spans[i] != sync.spans.spans[i])
            .collect();
        assert_eq!(changed.len(), 1);
        assert_eq!(sync.pairs, 1);
        assert_as_paired(&sync, &world);
    }

    #[test]
    fn an_end_follows_its_objects_parent() {
        let (mut world, objects) = cabled(2);
        let group = object(&mut world, None, [0.0; 3]);
        world.reparent(objects[0], Some(group)).unwrap();
        let mut sync = CableSync::default();
        sync.update(&world, DVec3::ZERO);

        place(&world, group, [0.0, 10.0, 0.0]);
        sync.update(&world, DVec3::ZERO);
        assert_eq!(sync.pairs, 1);
        assert_as_paired(&sync, &world);
    }

    /// A mesh is answered without a write to the world, and how many copies a
    /// cable takes follows its length.
    #[test]
    fn a_meshed_cable_follows_the_answer_and_its_length() {
        let (mut world, objects) = cabled(1);
        let (instance, _) = world.query::<&CableComponent>().next().unwrap();
        world.insert(
            instance,
            CableComponent {
                id: 1,
                mesh: "assets/chain.mesh".into(),
                render_mode: CableRenderMode::ThreeD,
                ..Default::default()
            },
        );
        let want = OwnedGeometryWant::new("assets/chain.mesh", "");
        world.insert(instance, OwnedGeometryWants(vec![want.clone()]));
        let mut sync = CableSync::default();
        sync.update(&world, DVec3::ZERO);
        assert_eq!(sync.spans.spans[0].mesh, None);

        want.publish(Some(Arc::new(helio_mesh_api::OwnedGeometryInfo {
            mesh: helio_mesh_api::OwnedMesh {
                first_index: 0,
                index_count: 36,
                base_vertex: 0,
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 2.0],
            },
            section_first: 0,
            sections: Arc::new([]),
        })));
        sync.update(&world, DVec3::ZERO);
        let short = sync.spans.spans[0].mesh.expect("loaded").copies;
        assert_eq!(sync.pairs, 2);

        place(&world, objects[1], [40.0, 0.0, 1.0]);
        sync.update(&world, DVec3::ZERO);
        assert!(sync.spans.spans[0].mesh.unwrap().copies > short);
        assert_eq!(sync.pairs, 2);
        assert_as_paired(&sync, &world);
    }

    #[test]
    fn what_changes_the_pairs_pairs_again() {
        let (mut world, objects) = cabled(3);
        let mut sync = CableSync::default();
        let mut pairs = 0;
        let mut check = |sync: &mut CableSync, world: &World, origin: DVec3, spans: usize| {
            sync.update(world, origin);
            pairs += 1;
            assert_eq!((sync.pairs, sync.spans.spans.len()), (pairs, spans));
            assert_as_paired(sync, world);
        };
        check(&mut sync, &world, DVec3::ZERO, 3);
        world.insert(
            objects[0],
            Visibility {
                visible: false,
                ..Default::default()
            },
        );
        check(&mut sync, &world, DVec3::ZERO, 2);
        world.insert(objects[0], Visibility::default());
        check(&mut sync, &world, DVec3::ZERO, 3);
        // Hidden with its parent, and shown again with it.
        let group = object(&mut world, None, [0.0; 3]);
        world.insert(objects[0], Parent(group));
        check(&mut sync, &world, DVec3::ZERO, 3);
        world.insert(
            group,
            Visibility {
                visible: false,
                ..Default::default()
            },
        );
        check(&mut sync, &world, DVec3::ZERO, 2);
        world.remove::<Parent>(objects[0]);
        check(&mut sync, &world, DVec3::ZERO, 3);
        let third = object(&mut world, None, [1.0; 3]);
        let added = connector(&mut world, third, 1);
        check(&mut sync, &world, DVec3::ZERO, 5);
        set_enabled(&mut world, added, false);
        check(&mut sync, &world, DVec3::ZERO, 3);
        world.despawn_tree(objects[2]);
        check(&mut sync, &world, DVec3::ZERO, 2);
        check(&mut sync, &world, DVec3::new(1024.0, 0.0, 0.0), 2);
    }

    #[test]
    fn problems_read_as_sentences() {
        assert!(
            CableProblem::NoDefinition { id: 3 }
                .to_string()
                .contains("no enabled cable definition")
        );
        assert!(
            CableProblem::Crowded { id: 3, count: 70 }
                .to_string()
                .contains("70 connectors")
        );
    }
}
