//! The mesh a 3D cable is made of ([`CableComponent::mesh`]).
//!
//! Cables ask for it as an owner that draws a mesh without an object
//! (`helio_mesh_api::OwnedGeometryWants`, on the cable's own component
//! entity): the meshes' host then holds it in the shared pools and answers
//! where it is. A game without the meshes plugin has no such host, and its
//! cables stay round tubes, as they are until a mesh is loaded.

use cables_api::CableMesh;
use engine_backend::scene::SharedScene;
use engine_backend::subsystems::render::helio_renderer::{RenderHostPart, project_settings};
use helio_mesh_api::{OwnedGeometryWant, OwnedGeometryWants, OwnedMesh};
use pulsar_scenedb::{Entity, World};

use crate::{CableComponent, CableMeshAxis, CableRenderMode};

/// Most copies of a mesh along one cable: a longer cable stretches them.
const MAX_COPIES: u32 = 4096;

/// The mesh `cable` is to be drawn with, if any.
fn wanted(cable: &CableComponent) -> Option<&str> {
    let path = cable.mesh.trim();
    (cable.enabled && cable.render_mode == CableRenderMode::ThreeD && !path.is_empty())
        .then_some(path)
}

/// What a cable's component entity asks for now.
pub(crate) fn asked(world: &World, instance: Entity) -> Option<&OwnedGeometryWant> {
    world.get::<OwnedGeometryWants>(instance)?.0.first()
}

/// Asks the meshes' host for the meshes a scene's cables are made of. One per
/// renderer; the wants are the scene's, so several agree.
#[derive(Default)]
pub struct CableMeshHost {
    /// The world revision the wants were last compared at.
    seen: u64,
}

/// Brings the wants up to date with the cables.
fn ask(world: &World) -> Vec<(Entity, Option<OwnedGeometryWant>)> {
    world
        .query::<&CableComponent>()
        .filter_map(|(instance, cable)| {
            let want = wanted(cable);
            (asked(world, instance).map(OwnedGeometryWant::mesh_asset) != want)
                .then(|| (instance, want.map(|path| OwnedGeometryWant::new(path, ""))))
        })
        .collect()
}

fn apply(world: &mut World, changes: Vec<(Entity, Option<OwnedGeometryWant>)>) {
    for (instance, want) in changes {
        match want {
            Some(want) => world.insert(instance, OwnedGeometryWants(vec![want])),
            None => {
                world.remove::<OwnedGeometryWants>(instance);
            }
        }
    }
}

impl RenderHostPart for CableMeshHost {
    fn prepare_frame(&mut self, scene: &SharedScene) {
        let changes = {
            let store = scene.read();
            // A world without change tracking reads revision 0: always compare.
            let now = store.world.revision();
            let unchanged = now != 0 && now == self.seen && project_settings::skip_unchanged_work();
            self.seen = now;
            if unchanged {
                return;
            }
            ask(&store.world)
        };
        if !changes.is_empty() {
            apply(&mut scene.write().world, changes);
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// The mesh of the cable at `instance` as the meshes' host answered, sized to
/// the cable: `None` while it is not loaded, and for one with no length or no
/// thickness.
pub(crate) fn resolved(
    world: &World,
    instance: Entity,
    cable: &CableComponent,
) -> Option<CableMesh> {
    let want = asked(world, instance).filter(|want| Some(want.mesh_asset()) == wanted(cable))?;
    fit(&want.info()?.mesh, cable.mesh_axis, cable.radius.max(0.001))
}

fn fit(mesh: &OwnedMesh, axis: CableMeshAxis, radius: f32) -> Option<CableMesh> {
    let along = axis as usize;
    // How far its box reaches from the axis it is bent along: a round mesh is
    // then as thick as the tube, a square one as wide.
    let reach = |side: usize| mesh.min[side].abs().max(mesh.max[side].abs());
    let reach = reach((along + 1) % 3).max(reach((along + 2) % 3));
    let length = mesh.max[along] - mesh.min[along];
    let usable = |size: f32| size.is_finite() && size > 1e-6;
    (mesh.index_count >= 3 && usable(reach) && usable(length)).then(|| CableMesh {
        first_index: mesh.first_index,
        index_count: mesh.index_count,
        base_vertex: mesh.base_vertex,
        axis: along as u32,
        start: mesh.min[along],
        length,
        scale: radius / reach,
        copies: 1,
    })
}

/// How many copies of `mesh` fit a cable between ends `straight` apart that
/// sags by `droop` of that: as many as come closest to their own proportions.
pub(crate) fn copies(mesh: &CableMesh, straight: f32, droop: f32) -> u32 {
    // The arc of the parabola a cable hangs in.
    let slope = 4.0 * droop;
    let arc = if slope < 1e-3 {
        1.0
    } else {
        0.5 * ((1.0 + slope * slope).sqrt() + slope.asinh() / slope)
    };
    let copies = (straight * arc / (mesh.length * mesh.scale)).round();
    // A cable of no length has one.
    (copies as u32).clamp(1, MAX_COPIES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_mesh_api::OwnedGeometryInfo;
    use std::sync::Arc;

    /// A box 2 long, reaching 4 from its axis.
    const BOX: OwnedMesh = OwnedMesh {
        first_index: 12,
        index_count: 36,
        base_vertex: 7,
        min: [-3.0, -4.0, 1.0],
        max: [3.0, 4.0, 3.0],
    };

    #[test]
    fn a_mesh_is_as_thick_as_the_cable_and_keeps_its_proportions() {
        let mesh = fit(&BOX, CableMeshAxis::Z, 0.04).expect("fits");
        assert_eq!((mesh.axis, mesh.start, mesh.length), (2, 1.0, 2.0));
        assert!((mesh.scale - 0.01).abs() < 1e-7);
        // Each copy is 2 cm long at that size.
        assert_eq!(copies(&mesh, 4.0, 0.0), 200);
        assert_eq!(copies(&mesh, 0.0, 0.0), 1);
        assert_eq!(copies(&mesh, 1e9, 0.0), MAX_COPIES);
        // y = 4 d x (1 - x) at d = 0.5, summed over a thousand chords.
        let point = |i: u32| {
            (
                f64::from(i) / 1000.0,
                2.0 * f64::from(i) / 1000.0 * (1.0 - f64::from(i) / 1000.0),
            )
        };
        let arc: f64 = (0..1000)
            .map(|i| (point(i), point(i + 1)))
            .map(|(a, b)| (b.0 - a.0).hypot(b.1 - a.1))
            .sum();
        assert_eq!(copies(&mesh, 4.0, 0.5), (200.0 * arc).round() as u32);
    }

    #[test]
    fn a_flat_or_empty_mesh_leaves_the_tube() {
        let flat = OwnedMesh {
            max: [3.0, 4.0, 1.0],
            ..BOX
        };
        assert_eq!(fit(&flat, CableMeshAxis::Z, 0.05), None);
        assert!(fit(&flat, CableMeshAxis::X, 0.05).is_some());
        let line = OwnedMesh {
            min: [0.0; 3],
            max: [0.0, 0.0, 1.0],
            ..BOX
        };
        assert_eq!(fit(&line, CableMeshAxis::Z, 0.05), None);
        assert_eq!(
            fit(
                &OwnedMesh {
                    index_count: 0,
                    ..BOX
                },
                CableMeshAxis::Z,
                0.05
            ),
            None
        );
    }

    /// The want follows the component: made once, kept while the path stands,
    /// replaced with it, and gone with the mode or the path.
    #[test]
    fn a_cable_asks_for_its_mesh_while_it_is_made_of_one() {
        let mut world = World::new();
        let cable = world.spawn();
        let edit = |path: &str, render_mode| CableComponent {
            mesh: path.into(),
            render_mode,
            ..Default::default()
        };
        let mut show = |component: CableComponent| {
            world.insert(cable, component.clone());
            let changes = ask(&world);
            let count = changes.len();
            apply(&mut world, changes);
            if let Some(want) = asked(&world, cable) {
                want.publish(Some(Arc::new(OwnedGeometryInfo {
                    mesh: BOX,
                    section_first: 0,
                    sections: Arc::new([]),
                })));
            }
            let mesh = resolved(&world, cable, &component);
            (
                count,
                asked(&world, cable).map(|want| want.mesh_asset().to_owned()),
                mesh.is_some(),
            )
        };
        let chain = Some("assets/chain.mesh".to_owned());
        assert_eq!(
            show(edit("assets/chain.mesh", CableRenderMode::TwoD)),
            (0, None, false)
        );
        assert_eq!(
            show(edit("assets/chain.mesh", CableRenderMode::ThreeD)),
            (1, chain.clone(), true)
        );
        assert_eq!(
            show(edit("assets/chain.mesh ", CableRenderMode::ThreeD)),
            (0, chain, true)
        );
        assert_eq!(
            show(edit("assets/duct.mesh", CableRenderMode::ThreeD)).1,
            Some("assets/duct.mesh".into())
        );
        assert_eq!(show(edit("", CableRenderMode::ThreeD)), (1, None, false));
    }
}
