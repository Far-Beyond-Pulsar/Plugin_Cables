//! What the CPU keeps of the frame's cables: which GPU state slot each cable
//! holds, when the simulation has to run, and the records both the simulation
//! and the drawing read. The positions themselves live on the GPU
//! ([`crate::simulate`]) and are never read back.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use cables_api::{CableKey, CableMesh, CableSpan, CableSpans, CableWind, MAX_BUNDLE_LANES};
use glam::{DVec3, Vec3};

/// Links along each simulated cable. The drawing's segments follow a curve
/// through the points between them, so this is the simulation's cost, not the
/// drawn smoothness.
pub(crate) const LINKS: u32 = 16;
pub(crate) const POINTS: u32 = LINKS + 1;
/// Words of four per cable in the state buffer: three of header, then each
/// point's position, its velocity and where it was drawn last frame.
pub(crate) const STATE_HEADER: u32 = 3;
pub(crate) const STATE_VECS: u32 = STATE_HEADER + 3 * POINTS;
pub(crate) const STATE_BYTES: u64 = STATE_VECS as u64 * 16;

/// The longest simulation step, in seconds. A frame is split into as many
/// equal steps as this needs, so motion is as smooth as the frame rate.
const STEP: f32 = 1.0 / 120.0;
/// The most steps a frame runs: under 15 frames a second cables fall behind
/// the clock instead of costing more.
const MAX_STEPS: u32 = 8;
/// How long a disturbed cable without wind keeps moving before the simulation
/// stops: the simulation's damping leaves 1/400 of a swing by then.
const SETTLE_SECONDS: f32 = 8.0;
/// How far an end has to be from where the simulation last saw it to disturb
/// its cable, in metres.
const DISTURBED: f64 = 1e-3;

/// One cable as the shaders read it (`Span` in `strand_state.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SpanRow {
    pub from: [f32; 3],
    /// Its state's slot.
    pub slot: u32,
    pub to: [f32; 3],
    /// The cable ID, which names its definition row.
    pub id: u32,
    /// Which tenancy of the slot this is: state of another is not this
    /// cable's, and it starts at rest.
    pub epoch: u32,
    pub _pad: [u32; 3],
}

/// One drawn strand: which row of the spans, and which lane of its bundle.
pub(crate) type Strand = [u32; 2];

/// One copy of a mesh along a strand, as the drawing's vertex stage reads it
/// ([`MeshCopy::LAYOUT`]; `MeshIn` in `cables.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MeshCopy {
    /// Its strand, among the tubes' and the meshes' together.
    pub strand: u32,
    /// Which copy of how many along the cable.
    pub index: u32,
    pub count: u32,
    /// As [`CableMesh`].
    pub axis: u32,
    pub start: f32,
    pub length: f32,
    pub scale: f32,
    pub _pad: u32,
}

impl MeshCopy {
    /// The copies as a per-instance vertex buffer, beside the mesh's vertices.
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32x4,
                offset: 0,
                shader_location: 6,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 7,
            },
        ],
    };
}

/// One draw: a mesh's triangles, and its copies among [`Strands::copies`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MeshDraw {
    pub indices: Range<u32>,
    pub base_vertex: i32,
    pub copies: Range<u32>,
}

/// What a frame's simulation runs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Plan {
    /// Whether the GPU has anything to do.
    pub run: bool,
    /// Whether a cable is drawn somewhere else than last frame.
    pub moving: bool,
    /// Steps, and seconds each. No steps while the clock stands still: ends
    /// that moved then carry their cable along.
    pub steps: u32,
    pub step: f32,
    /// What to add to a position the state holds in the frame coordinates of
    /// its last run to have it in this frame's.
    pub origin_shift: Vec3,
}

struct Held {
    slot: u32,
    epoch: u32,
    /// The ends in the world when they last disturbed the cable.
    ends: [DVec3; 2],
}

/// The cables a renderer shows and what its state buffer holds for them.
#[derive(Default)]
pub(crate) struct Strands {
    held: HashMap<CableKey, Held>,
    free: Vec<u32>,
    slots: u32,
    epoch: u32,
    published: Option<Arc<CableSpans>>,
    pub spans: Vec<SpanRow>,
    /// The level's, on those without their own.
    pub wind: CableWind,
    pub ribbons: Vec<Strand>,
    /// The strands drawn as round tubes, and those made of a mesh.
    pub tubes: Vec<Strand>,
    pub meshed: Vec<Strand>,
    pub copies: Vec<MeshCopy>,
    pub draws: Vec<MeshDraw>,
    /// Strands left out of a full list this time.
    pub dropped: bool,
    windy: bool,
    /// The definitions' content when they last disturbed the cables.
    definitions: Option<u64>,
    /// Seconds of motion left.
    unsettled: f32,
    /// Whether the last run left cables on the move: they are drawn there
    /// once more with nothing moving before the simulation stops.
    moved: bool,
    /// Whether the last plan took steps: none while the clock stands still.
    advancing: bool,
    /// The frame origin of the last run.
    origin: DVec3,
}

impl Strands {
    /// State slots the records name.
    pub fn slots(&self) -> u32 {
        self.slots
    }

    /// Forget what was uploaded: the next [`Self::update`] answers true.
    pub fn invalidate(&mut self) {
        self.published = None;
        self.spans.clear();
    }

    /// Takes the frame's spans, relative to `origin`. Answers whether the
    /// records changed and need uploading. `most` bounds each strand list.
    pub fn update(&mut self, spans: Option<Arc<CableSpans>>, origin: DVec3, most: usize) -> bool {
        // The publisher replaces the payload only when it changed.
        let same = match (&self.published, &spans) {
            (Some(old), Some(new)) => Arc::ptr_eq(old, new),
            (None, None) => self.spans.is_empty(),
            _ => false,
        };
        if same {
            return false;
        }
        self.wind = spans
            .as_ref()
            .map_or_else(Default::default, |spans| spans.wind);
        let list: &[CableSpan] = spans.as_ref().map_or(&[], |spans| &spans.spans);
        let shown: std::collections::HashSet<CableKey> = list.iter().map(|span| span.key).collect();
        self.held.retain(|key, held| {
            let kept = shown.contains(key);
            if !kept {
                self.free.push(held.slot);
            }
            kept
        });
        self.spans.clear();
        self.ribbons.clear();
        self.tubes.clear();
        self.meshed.clear();
        let mut meshes: BTreeMap<(u32, u32, i32), Vec<MeshCopy>> = BTreeMap::new();
        let mut copies = 0;
        self.dropped = false;
        self.windy = false;
        for span in list {
            let ends = [span.from, span.to].map(|end| Vec3::from(end).as_dvec3() + origin);
            let held = self.held.entry(span.key).or_insert_with(|| {
                self.epoch += 1;
                self.unsettled = SETTLE_SECONDS;
                Held {
                    slot: self.free.pop().unwrap_or_else(|| {
                        self.slots += 1;
                        self.slots - 1
                    }),
                    epoch: self.epoch,
                    ends,
                }
            });
            if (0..2).any(|end| held.ends[end].distance_squared(ends[end]) > DISTURBED * DISTURBED)
            {
                held.ends = ends;
                self.unsettled = SETTLE_SECONDS;
            }
            self.windy |= span.windy;
            let row = self.spans.len() as u32;
            self.spans.push(SpanRow {
                from: span.from,
                slot: held.slot,
                to: span.to,
                id: span.id,
                epoch: held.epoch,
                _pad: [0; 3],
            });
            let mesh = span.mesh.filter(|_| span.tube);
            let (strands, lanes) = match (span.tube, mesh) {
                (false, _) => (&mut self.ribbons, 1),
                (true, None) => (&mut self.tubes, span.lanes),
                (true, Some(_)) => (&mut self.meshed, span.lanes),
            };
            let lanes = lanes.clamp(1, MAX_BUNDLE_LANES);
            let mut room = most.saturating_sub(strands.len()).min(lanes as usize) as u32;
            if let Some(mesh) = mesh {
                // A strand is drawn whole or not at all.
                let each = mesh.copies.max(1) as usize;
                room = room.min((most.saturating_sub(copies) / each) as u32);
                copies += room as usize * each;
                let first = strands.len() as u32;
                meshes
                    .entry((mesh.first_index, mesh.index_count, mesh.base_vertex))
                    .or_default()
                    .extend((0..room).flat_map(|lane| copies_of(mesh, first + lane)));
            }
            self.dropped |= room < lanes;
            strands.extend((0..room).map(|lane| [row, lane]));
        }
        self.copies.clear();
        self.draws.clear();
        // The meshes' strands follow the tubes.
        let tubes = self.tubes.len() as u32;
        for ((first_index, index_count, base_vertex), copies) in meshes {
            let first = self.copies.len() as u32;
            self.copies.extend(copies.into_iter().map(|copy| MeshCopy {
                strand: tubes + copy.strand,
                ..copy
            }));
            self.draws.push(MeshDraw {
                indices: first_index..first_index + index_count,
                base_vertex,
                copies: first..self.copies.len() as u32,
            });
        }
        self.published = spans;
        true
    }

    /// Whether cables without wind are still coming to rest, so further
    /// frames are wanted though nothing changes. Windy ones never rest: they
    /// are animated content, which only a realtime view draws.
    pub fn settling(&self) -> bool {
        !self.windy && self.advancing && (self.unsettled > 0.0 || self.moved)
    }

    /// The pass left the frame: nothing runs until it plans again.
    pub fn halt(&mut self) {
        self.advancing = false;
    }

    /// What this frame runs, `delta` seconds after the last. `definitions`
    /// changes with the cable definitions' content.
    pub fn plan(&mut self, definitions: u64, origin: DVec3, delta: f32) -> Plan {
        if self.definitions.replace(definitions) != Some(definitions) {
            self.unsettled = SETTLE_SECONDS;
        }
        if self.spans.is_empty() {
            self.moved = false;
            self.advancing = false;
            return Plan::default();
        }
        // Set by `update` and above this very frame, so an end moved while the
        // clock stands still is seen.
        let disturbed = self.unsettled == SETTLE_SECONDS;
        let running = self.windy || self.unsettled > 0.0;
        let delta = if running {
            delta.clamp(0.0, STEP * MAX_STEPS as f32)
        } else {
            0.0
        };
        let steps = (delta / STEP).ceil() as u32;
        let steps = steps.min(MAX_STEPS);
        self.advancing = steps > 0;
        let moving = steps > 0 || disturbed;
        let run = moving || self.moved;
        self.moved = moving;
        // Under the settle time from here on, so that only what disturbs a
        // cable reads as such.
        self.unsettled = (self.unsettled - delta.max(f32::EPSILON * SETTLE_SECONDS)).max(0.0);
        let origin_shift = (self.origin - origin).as_vec3();
        if run {
            self.origin = origin;
        }
        Plan {
            run,
            moving,
            steps,
            step: if steps > 0 { delta / steps as f32 } else { 0.0 },
            origin_shift,
        }
    }
}

/// The copies of `mesh` along the strand `strand`.
fn copies_of(mesh: CableMesh, strand: u32) -> impl Iterator<Item = MeshCopy> {
    let count = mesh.copies.max(1);
    (0..count).map(move |index| MeshCopy {
        strand,
        index,
        count,
        axis: mesh.axis,
        start: mesh.start,
        length: mesh.length,
        scale: mesh.scale,
        _pad: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: f32 = 1.0 / 60.0;

    fn span(key: u64, from: [f32; 3], to: [f32; 3]) -> CableSpan {
        CableSpan {
            key: [key, key + 1],
            id: 1,
            from,
            to,
            tube: false,
            lanes: 1,
            mesh: None,
            windy: false,
        }
    }

    fn published(spans: &[CableSpan]) -> Option<Arc<CableSpans>> {
        Some(Arc::new(CableSpans {
            spans: spans.to_vec(),
            ..Default::default()
        }))
    }

    /// Frames until nothing runs.
    fn frames_to_rest(strands: &mut Strands, origin: DVec3) -> usize {
        (0..10_000)
            .position(|_| !strands.plan(1, origin, FRAME).run)
            .expect("a cable without wind comes to rest")
    }

    #[test]
    fn a_settling_cable_asks_for_frames_and_a_resting_or_frozen_one_does_not() {
        let mut strands = Strands::default();
        assert!(!strands.settling());
        let cable = span(1, [0.0; 3], [4.0, 0.0, 0.0]);
        strands.update(published(&[cable]), DVec3::ZERO, 100);
        strands.plan(1, DVec3::ZERO, FRAME);
        assert!(strands.settling());
        let mut frames = 0;
        while strands.settling() {
            strands.plan(1, DVec3::ZERO, FRAME);
            frames += 1;
            assert!(frames < 10_000, "it comes to rest");
        }
        assert!(
            !strands.plan(1, DVec3::ZERO, FRAME).run,
            "the resting frame was drawn"
        );

        let moved = span(1, [0.0, 1.0, 0.0], [4.0, 0.0, 0.0]);
        strands.update(published(&[moved]), DVec3::ZERO, 100);
        strands.plan(1, DVec3::ZERO, 0.0);
        assert!(!strands.settling(), "a standing clock runs nothing more");
    }

    #[test]
    fn a_still_cable_stops_and_a_moved_end_starts_it_again() {
        let mut strands = Strands::default();
        let cable = span(1, [0.0; 3], [4.0, 0.0, 0.0]);
        assert!(strands.update(published(&[cable]), DVec3::ZERO, 100));
        let frames = frames_to_rest(&mut strands, DVec3::ZERO);
        let settle = (SETTLE_SECONDS / FRAME) as usize;
        assert!((settle..settle + 3).contains(&frames), "{frames}");

        let moved = span(1, [0.0; 3], [4.0, 0.5, 0.0]);
        assert!(strands.update(published(&[moved]), DVec3::ZERO, 100));
        let plan = strands.plan(1, DVec3::ZERO, FRAME);
        assert!(plan.run && plan.moving && plan.steps == 2, "{plan:?}");
    }

    /// The frame before the last ran moved the cables, so the last draws them
    /// with no motion of their own; nothing changes after it.
    #[test]
    fn the_last_run_stands_still() {
        let mut strands = Strands::default();
        strands.update(
            published(&[span(1, [0.0; 3], [4.0, 0.0, 0.0])]),
            DVec3::ZERO,
            100,
        );
        let mut plans = Vec::new();
        while plans.last().is_none_or(|plan: &Plan| plan.run) {
            plans.push(strands.plan(1, DVec3::ZERO, FRAME));
        }
        let [.., moved, closing, _] = plans.as_slice() else {
            panic!("runs, then rests");
        };
        assert!(moved.moving && moved.steps > 0);
        assert!(closing.run && !closing.moving && closing.steps == 0);
    }

    /// The camera carries the frame's origin: every position in the payload
    /// changes and no cable has moved.
    #[test]
    fn a_new_origin_disturbs_nothing() {
        let mut strands = Strands::default();
        strands.update(
            published(&[span(1, [10.0, 0.0, 0.0], [14.0, 0.0, 0.0])]),
            DVec3::ZERO,
            100,
        );
        frames_to_rest(&mut strands, DVec3::ZERO);
        let origin = DVec3::new(256.0, 0.0, 0.0);
        let seen = span(1, [-246.0, 0.0, 0.0], [-242.0, 0.0, 0.0]);
        assert!(strands.update(published(&[seen]), origin, 100));
        assert!(!strands.plan(1, origin, FRAME).run);
        // The next run brings what the state holds to where the frame is.
        assert_eq!(
            strands.plan(2, origin, FRAME).origin_shift,
            Vec3::new(-256.0, 0.0, 0.0)
        );
    }

    #[test]
    fn wind_and_edited_definitions_keep_cables_moving() {
        let mut strands = Strands::default();
        let mut cable = span(1, [0.0; 3], [4.0, 0.0, 0.0]);
        strands.update(published(&[cable]), DVec3::ZERO, 100);
        frames_to_rest(&mut strands, DVec3::ZERO);
        assert!(strands.plan(2, DVec3::ZERO, FRAME).moving);

        cable.windy = true;
        strands.update(published(&[cable]), DVec3::ZERO, 100);
        for _ in 0..2000 {
            assert!(strands.plan(2, DVec3::ZERO, FRAME).moving);
        }
        // A stopped clock stops the wind, after the run that stands still.
        assert!(!strands.plan(2, DVec3::ZERO, 0.0).moving);
        assert!(!strands.plan(2, DVec3::ZERO, 0.0).run);
    }

    /// An end dragged in the editor while the clock stands still takes its
    /// cable along.
    #[test]
    fn an_end_moves_its_cable_without_a_clock() {
        let mut strands = Strands::default();
        strands.update(
            published(&[span(1, [0.0; 3], [4.0, 0.0, 0.0])]),
            DVec3::ZERO,
            100,
        );
        strands.plan(1, DVec3::ZERO, 0.0);
        strands.plan(1, DVec3::ZERO, 0.0);
        assert!(!strands.plan(1, DVec3::ZERO, 0.0).run);
        strands.update(
            published(&[span(1, [0.0; 3], [4.0, 1.0, 0.0])]),
            DVec3::ZERO,
            100,
        );
        let plan = strands.plan(1, DVec3::ZERO, 0.0);
        assert!(plan.run && plan.moving && plan.steps == 0, "{plan:?}");
    }

    #[test]
    fn a_cable_keeps_its_slot_and_a_new_one_never_takes_its_motion() {
        let mut strands = Strands::default();
        let [a, b, c] = [1, 10, 20].map(|key| span(key, [0.0; 3], [4.0, 0.0, 0.0]));
        strands.update(published(&[a, b]), DVec3::ZERO, 100);
        let first = strands.spans.clone();
        strands.update(published(&[b, c]), DVec3::ZERO, 100);
        assert_eq!(strands.spans[0], first[1], "b stays where it was");
        assert_eq!(strands.spans[1].slot, first[0].slot, "c takes a's slot");
        assert_ne!(strands.spans[1].epoch, first[0].epoch);
        assert_eq!(strands.slots(), 2);
    }

    #[test]
    fn bundles_fill_a_list_to_its_limit() {
        let mut strands = Strands::default();
        let mut bundle = span(1, [0.0; 3], [4.0, 0.0, 0.0]);
        (bundle.tube, bundle.lanes) = (true, 6);
        let mut second = bundle;
        second.key = [7, 8];
        strands.update(published(&[bundle, second]), DVec3::ZERO, 8);
        assert_eq!(strands.tubes.len(), 8);
        assert_eq!(strands.tubes[6], [1, 0]);
        assert!(strands.ribbons.is_empty() && strands.dropped);
    }

    /// One draw a mesh, whatever cables it is on; its copies name strands that
    /// come after the tubes'. A strand its copies do not fit is left out.
    #[test]
    fn cables_of_one_mesh_are_one_draw() {
        let mesh = |first_index, copies| CableMesh {
            first_index,
            index_count: 6,
            base_vertex: 3,
            axis: 2,
            start: 0.0,
            length: 1.0,
            scale: 0.1,
            copies,
        };
        let cable = |key, lanes, mesh| CableSpan {
            tube: true,
            lanes,
            mesh,
            ..span(key, [0.0; 3], [4.0, 0.0, 0.0])
        };
        let cables = [
            cable(1, 2, Some(mesh(60, 5))),
            cable(10, 3, None),
            cable(20, 1, Some(mesh(12, 7))),
            cable(30, 1, Some(mesh(60, 4))),
        ];
        let mut strands = Strands::default();
        strands.update(published(&cables), DVec3::ZERO, 100);
        assert_eq!(strands.tubes, [[1, 0], [1, 1], [1, 2]]);
        assert_eq!(strands.meshed, [[0, 0], [0, 1], [2, 0], [3, 0]]);
        let draw = |first, copies| MeshDraw {
            indices: first..first + 6,
            base_vertex: 3,
            copies,
        };
        assert_eq!(strands.draws, [draw(12, 0..7), draw(60, 7..21)]);
        let named: Vec<[u32; 3]> = strands
            .copies
            .iter()
            .map(|copy| [copy.strand, copy.index, copy.count])
            .collect();
        assert_eq!(
            named[..8],
            [
                [5, 0, 7],
                [5, 1, 7],
                [5, 2, 7],
                [5, 3, 7],
                [5, 4, 7],
                [5, 5, 7],
                [5, 6, 7],
                [3, 0, 5]
            ]
        );
        assert_eq!(named[20], [6, 3, 4]);
        assert!(!strands.dropped);

        strands.update(published(&cables), DVec3::ZERO, 13);
        assert_eq!(
            strands.meshed,
            [[0, 0], [0, 1]],
            "10 copies leave no room for 7 or 4"
        );
        assert!(strands.dropped);
    }

    /// Slow frames take more steps of the same length, up to the most.
    #[test]
    fn a_frame_is_split_into_short_steps() {
        for (delta, steps) in [(0.004, 1), (FRAME, 2), (0.05, 6), (1.0, 8)] {
            let mut strands = Strands::default();
            strands.update(
                published(&[span(1, [0.0; 3], [4.0, 0.0, 0.0])]),
                DVec3::ZERO,
                100,
            );
            let plan = strands.plan(1, DVec3::ZERO, delta);
            assert_eq!(plan.steps, steps, "{delta}");
            assert!(plan.step <= STEP * 1.0001, "{delta}: {}", plan.step);
        }
    }
}
