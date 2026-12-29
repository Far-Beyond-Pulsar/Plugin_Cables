//! The cables' motion on the GPU: [`CableSimulatePass`] moves every cable the
//! host paired, once a frame before anything is drawn, and publishes where
//! they are ([`CableStrands`]) to whatever draws them.

use std::ops::Range;

use std::sync::Arc;

use cables_api::{CABLE_DEFINITION_SOURCES, CABLE_DEFINITIONS, CABLE_SPANS, CableSpans};
use helio_core::frame_values::{DEPTH_DRAW_SIGNATURE, fold_depth_draws};
use helio_core::graph::ports::{Access, Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::wind;

use crate::CableSettings;
use crate::strands::{
    LINKS, MeshCopy, MeshDraw, POINTS, Plan, STATE_BYTES, STATE_HEADER, STATE_VECS, SpanRow,
    Strand, Strands,
};

/// Definition rows the shaders search (the join's packed capacity).
const MAX_DEFINITIONS: u32 = 256;
/// Cables and strands the buffers start with room for; they double.
const MIN_ROWS: u64 = 64;
/// Cables one workgroup moves (`simulate.wgsl`'s workgroup size).
const CABLES_PER_GROUP: u32 = 32;
/// The frame's cables as [`CableSimulatePass`] leaves them, for the passes
/// that draw them.
#[derive(Clone)]
pub(crate) struct CableStrands {
    pub spans: wgpu::Buffer,
    pub state: wgpu::Buffer,
    /// The ribbons, then the tubes, then the strands made of a mesh.
    pub strands: wgpu::Buffer,
    /// Each span's definition row, as its first word, or `u32::MAX`.
    pub span_definitions: wgpu::Buffer,
    pub ribbon_count: u32,
    pub tube_count: u32,
    pub meshed_count: u32,
    /// The copies of meshes along the last ([`MeshCopy`]), and their draws.
    pub copies: wgpu::Buffer,
    pub draws: Arc<[MeshDraw]>,
    /// Whether any of them is drawn somewhere else than last frame.
    pub moving: bool,
}

/// Where [`CableStrands`] is published. A frame without a simulation has none,
/// and nothing to draw.
pub(crate) const STRANDS: Contract<Value<CableStrands>> =
    Contract::<Value<CableStrands>>::value("cable_strands", "pulsar.cable_strands");

#[derive(Clone, Copy)]
pub struct SimulatePorts {
    definitions: Port<Buffer>,
    sources: Port<Buffer>,
    spans: Opt<Value<CableSpans>>,
    /// Zeros without one: still air.
    wind: Port<Buffer>,
    strands: Port<Value<CableStrands>>,
    signature: Port<Value<u64>>,
}

impl Ports for SimulatePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            definitions: io.scene(CABLE_DEFINITIONS),
            sources: io.scene(CABLE_DEFINITION_SOURCES),
            spans: io.payload(CABLE_SPANS),
            wind: io.optional(wind::FRAME.name, wind::FRAME),
            strands: io.publish("strands", STRANDS),
            signature: io.contribute("depth_draw_signature", DEPTH_DRAW_SIGNATURE, Access::Cpu),
        }
    }
}

/// How many rows of the joined definitions the shaders search.
pub(crate) fn definition_count(rows: Option<helio_core::BufferHandle>) -> u32 {
    rows.map_or(0, |handle| {
        (handle.buffer.size() / std::mem::size_of::<cables_api::CableDefinitionRow>() as u64)
            .min(u64::from(MAX_DEFINITIONS)) as u32
    })
}

/// The WGSL both programs share: the state's layout, from the Rust constants
/// so the two languages cannot drift, and its reading (`strand_state.wgsl`).
pub(crate) fn state_wgsl() -> String {
    format!(
        "const DEFINITION_WORDS: u32 = {}u;\n\
         const LINKS: u32 = {LINKS}u;\n\
         const POINTS: u32 = {POINTS}u;\n\
         const STATE_VECS: u32 = {STATE_VECS}u;\n\
         const STATE_POSITIONS: u32 = {}u;\n\
         const STATE_VELOCITIES: u32 = {}u;\n\
         const STATE_DRAWN: u32 = {}u;\n\
         fn fword(word: u32) -> f32 {{ return bitcast<f32>(word); }}\n\
         {}",
        std::mem::size_of::<cables_api::CableDefinitionRow>() / 4,
        STATE_HEADER,
        STATE_HEADER + POINTS,
        STATE_HEADER + 2 * POINTS,
        include_str!("strand_state.wgsl"),
    )
}

fn simulate_wgsl() -> String {
    include_str!("simulate.wgsl").replace("// @common", &state_wgsl())
}

fn resolve_wgsl() -> String {
    include_str!("cables_resolve.wgsl").replace("// @common", &state_wgsl())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResolveUniforms {
    span_count: u32,
    definition_count: u32,
    _pad: [u32; 2],
}

/// What the definition rows were resolved against: their buffer, epoch,
/// content generation and the rows searched.
type ResolvedAgainst = Option<(wgpu::Buffer, u64, u64, u32)>;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimUniforms {
    origin_shift: [f32; 3],
    step: f32,
    time: f32,
    steps: u32,
    span_count: u32,
    definition_count: u32,
}

/// A GPU list of rows that doubles when it runs out.
struct Rows {
    label: &'static str,
    stride: u64,
    capacity: u64,
    buffer: wgpu::Buffer,
    /// What [`Self::upload`] last left in the buffer. It goes where the buffer
    /// does (a rebuilt graph swaps both).
    written: Vec<u8>,
}

/// Brings `written` up to `rows`, rows of `stride` bytes, and returns the byte
/// ranges that differ: one for each run of rows that do. Rows past the end of
/// `rows` stay as they were.
fn differing(written: &mut Vec<u8>, rows: &[u8], stride: usize) -> Vec<Range<usize>> {
    let mut writes: Vec<Range<usize>> = Vec::new();
    for (i, row) in rows.chunks(stride).enumerate() {
        let at = i * stride..i * stride + row.len();
        if written.get(at.clone()) == Some(row) {
            continue;
        }
        match writes.last_mut() {
            Some(run) if run.end == at.start => run.end = at.end,
            _ => writes.push(at),
        }
    }
    if written.len() < rows.len() {
        written.resize(rows.len(), 0);
    }
    for run in &writes {
        written[run.clone()].copy_from_slice(&rows[run.clone()]);
    }
    writes
}

impl Rows {
    fn new(device: &wgpu::Device, label: &'static str, stride: u64) -> Self {
        Self {
            label,
            stride,
            capacity: MIN_ROWS,
            buffer: Self::allocate(device, label, MIN_ROWS * stride),
            written: Vec::new(),
        }
    }

    fn allocate(device: &wgpu::Device, label: &'static str, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            // COPY_SRC: the state is carried into a larger buffer.
            // VERTEX: the copies of a mesh step with its instances.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Makes room for `count` rows; answers the buffer it replaced.
    fn reserve(&mut self, device: &wgpu::Device, count: u64) -> Option<wgpu::Buffer> {
        if count <= self.capacity {
            return None;
        }
        self.capacity = count.next_power_of_two();
        let grown = Self::allocate(device, self.label, self.capacity * self.stride);
        // The new buffer holds none of it.
        self.written.clear();
        Some(std::mem::replace(&mut self.buffer, grown))
    }

    fn upload<T: bytemuck::Pod>(&mut self, ctx: &PrepareContext, rows: &[T]) {
        self.reserve(ctx.device, rows.len() as u64);
        let bytes: &[u8] = bytemuck::cast_slice(rows);
        for run in differing(&mut self.written, bytes, self.stride as usize) {
            ctx.write_buffer(&self.buffer, run.start as u64, &bytes[run]);
        }
    }
}

/// What outlives a rebuilt graph: the cables and where they are.
struct Simulation {
    strands: Strands,
    spans: Rows,
    state: Rows,
    list: Rows,
    copies: Rows,
    /// Each span's definition row, written by `cables_resolve.wgsl`.
    definitions: Rows,
    /// The spans' cable IDs the rows were resolved for, or are about to be.
    ids: Vec<u32>,
    /// The IDs or the rows changed since the last resolve.
    unresolved: bool,
    resolved_against: ResolvedAgainst,
    /// The state before it grew, until its content is carried over.
    outgrown: Option<wgpu::Buffer>,
    /// The mesh draws as readers hold them.
    draws: Arc<[MeshDraw]>,
    /// Changes whenever the cables' depth can.
    generation: u64,
    moving: bool,
}

/// Moves the frame's cables ([`CABLE_SPANS`]) and publishes them
/// ([`CableStrands`]). The simulation is the frame's, whatever views draw it.
pub struct CableSimulatePass {
    decls: Vec<PortDecl>,
    io: SimulatePorts,
    pipeline: helio_core::shader::DeferredCompute,
    layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    simulation: Simulation,
    settings: CableSettings,
    overflow_reported: bool,
    plan: Plan,
    bound: Option<([wgpu::Buffer; 5], wgpu::BindGroup)>,
    resolve: helio_core::shader::DeferredCompute,
    resolve_layout: wgpu::BindGroupLayout,
    resolve_uniforms: wgpu::Buffer,
    resolve_bound: Option<([wgpu::Buffer; 3], wgpu::BindGroup)>,
}

impl CableSimulatePass {
    pub fn new(device: &wgpu::Device, settings: CableSettings) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cable simulation bindings"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, storage(true)),
                entry(2, storage(true)),
                entry(3, storage(false)),
                entry(4, storage(true)),
                entry(5, wgpu::BufferBindingType::Uniform),
            ],
        });
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cable resolve bindings"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, storage(true)),
                entry(2, storage(true)),
                entry(3, storage(false)),
            ],
        });
        let resolve_shader =
            helio_core::shader::module(device, "Cable definition resolve", &resolve_wgsl());
        let resolve_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Cable resolve layout"),
                bind_group_layouts: &[Some(&resolve_layout)],
                immediate_size: 0,
            });
        let resolve = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Cable definition resolve"),
                layout: Some(&resolve_pipeline_layout),
                module: &resolve_shader,
                entry_point: Some("resolve_spans"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let shader = helio_core::shader::module_with(
            device,
            "Cable simulation",
            &simulate_wgsl(),
            &[wind::SNIPPET],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cable simulation layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Cable simulation"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("simulate"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let (decls, io) = SimulatePorts::declared(Vec::new());
        Self {
            decls,
            io,
            pipeline,
            layout,
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Cable simulation uniforms"),
                size: std::mem::size_of::<SimUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            simulation: Simulation {
                strands: Strands::default(),
                spans: Rows::new(device, "Cable spans", std::mem::size_of::<SpanRow>() as u64),
                state: Rows::new(device, "Cable simulation state", STATE_BYTES),
                list: Rows::new(
                    device,
                    "Cable strands",
                    std::mem::size_of::<Strand>() as u64,
                ),
                copies: Rows::new(
                    device,
                    "Cable mesh copies",
                    std::mem::size_of::<MeshCopy>() as u64,
                ),
                definitions: Rows::new(
                    device,
                    "Cable span definitions",
                    std::mem::size_of::<u32>() as u64,
                ),
                ids: Vec::new(),
                unresolved: true,
                resolved_against: None,
                outgrown: None,
                draws: Arc::from([]),
                generation: 0,
                moving: false,
            },
            settings,
            overflow_reported: false,
            plan: Plan::default(),
            bound: None,
            resolve,
            resolve_layout,
            resolve_uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Cable resolve uniforms"),
                size: std::mem::size_of::<ResolveUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            resolve_bound: None,
        }
    }
}

impl RenderPass for CableSimulatePass {
    fn name(&self) -> &'static str {
        "CableSimulatePass"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene.holds_rows(CABLE_DEFINITION_SOURCES.name())
    }

    /// A swung cable comes to rest with a still camera and no edit.
    fn needs_frame(&self) -> bool {
        self.simulation.strands.settling()
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.simulation.strands.halt();
    }

    /// A rebuilt graph (a resize, a changed setting) keeps its cables where
    /// they swing.
    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        std::mem::swap(&mut self.simulation, &mut previous.simulation);
        // The strand lists follow this graph's settings.
        self.simulation.strands.invalidate();
        self.bound = None;
        self.resolve_bound = None;
        true
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let sim = &self.simulation;
        ports.publish(
            self.io.strands,
            CableStrands {
                spans: sim.spans.buffer.clone(),
                state: sim.state.buffer.clone(),
                strands: sim.list.buffer.clone(),
                span_definitions: sim.definitions.buffer.clone(),
                ribbon_count: sim.strands.ribbons.len() as u32,
                tube_count: sim.strands.tubes.len() as u32,
                meshed_count: sim.strands.meshed.len() as u32,
                copies: sim.copies.buffer.clone(),
                draws: sim.draws.clone(),
                moving: sim.moving,
            },
        );
        // Cables move with neither the camera nor a scene row changing, and
        // they are in the depth: a pyramid of it is stale once they have.
        let prior = if ports.read().written(self.io.signature) {
            *ports.read().value(self.io.signature)
        } else {
            0
        };
        ports.publish(self.io.signature, fold_depth_draws(prior, sim.generation));
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let sim = &mut self.simulation;
        let spans = ctx.try_value(self.io.spans);
        if sim
            .strands
            .update(spans, ctx.world_origin, self.settings.max_strands)
        {
            sim.spans.upload(ctx, &sim.strands.spans);
            sim.list.upload(
                ctx,
                &[
                    sim.strands.ribbons.as_slice(),
                    &sim.strands.tubes,
                    &sim.strands.meshed,
                ]
                .concat(),
            );
            sim.copies.upload(ctx, &sim.strands.copies);
            sim.draws = sim.strands.draws.iter().cloned().collect();
            let ids = sim.strands.spans.iter().map(|span| span.id);
            if !ids.clone().eq(sim.ids.iter().copied()) {
                sim.ids = ids.collect();
                sim.unresolved = true;
            }
            // Never shorter than the spans; a grown one holds nothing.
            let rows = sim.strands.spans.len() as u64;
            sim.unresolved |= sim.definitions.reserve(ctx.device, rows).is_some();
            if let Some(old) = sim
                .state
                .reserve(ctx.device, u64::from(sim.strands.slots()))
            {
                sim.outgrown.get_or_insert(old);
            }
            sim.generation += 1;
            if sim.strands.dropped && !self.overflow_reported {
                self.overflow_reported = true;
                tracing::warn!(
                    "cables: more than {} strands in a list; the rest are not drawn",
                    self.settings.max_strands
                );
            }
        }
        let definitions = ctx
            .rows(self.io.sources)
            .or_else(|| ctx.rows(self.io.definitions))
            .map_or(0, |handle| {
                handle.content_generation ^ handle.epoch.rotate_left(32)
            });
        let count = definition_count(ctx.rows(self.io.definitions));
        let against: ResolvedAgainst = ctx.rows(self.io.definitions).map(|handle| {
            (
                handle.buffer.clone(),
                handle.epoch,
                handle.content_generation,
                count,
            )
        });
        if against != sim.resolved_against {
            sim.unresolved = true;
            sim.resolved_against = against;
        }
        if sim.unresolved && !sim.strands.spans.is_empty() {
            ctx.write_buffer(
                &self.resolve_uniforms,
                0,
                bytemuck::bytes_of(&ResolveUniforms {
                    span_count: sim.strands.spans.len() as u32,
                    definition_count: count,
                    _pad: [0; 2],
                }),
            );
        }
        self.plan = sim
            .strands
            .plan(definitions, ctx.world_origin, ctx.time_delta);
        sim.moving = self.plan.moving;
        if self.plan.run {
            sim.generation += 1;
            ctx.write_buffer(
                &self.uniforms,
                0,
                bytemuck::bytes_of(&SimUniforms {
                    origin_shift: self.plan.origin_shift.to_array(),
                    step: self.plan.step,
                    time: ctx.time,
                    steps: self.plan.steps,
                    span_count: sim.strands.spans.len() as u32,
                    definition_count: count,
                }),
            );
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let definitions_rows = ctx.rows(self.io.definitions);
        let frame_wind = ctx.buffer(self.io.wind);
        let sim = &mut self.simulation;
        let mut cmds = ctx.compute_cmds();
        if let Some(old) = sim.outgrown.take() {
            cmds.copy_buffer_to_buffer(&old, 0, &sim.state.buffer, 0, old.size());
        }
        let Some(definitions) = definitions_rows else {
            return Ok(());
        };
        // Ahead of the simulation, which reads the rows.
        if sim.unresolved && !sim.strands.spans.is_empty() {
            let key = [
                definitions.buffer.clone(),
                sim.spans.buffer.clone(),
                sim.definitions.buffer.clone(),
            ];
            if self.resolve_bound.as_ref().map(|(key, _)| key) != Some(&key) {
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Cable resolve bindings"),
                    layout: &self.resolve_layout,
                    entries: &[
                        crate::render::entry(0, &self.resolve_uniforms),
                        crate::render::entry(1, &key[0]),
                        crate::render::entry(2, &key[1]),
                        crate::render::entry(3, &key[2]),
                    ],
                });
                self.resolve_bound = Some((key, group));
            }
            let (_, group) = self.resolve_bound.as_ref().expect("bound above");
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Cable definition resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups((sim.strands.spans.len() as u32).div_ceil(64), 1, 1);
            sim.unresolved = false;
        }
        if !self.plan.run {
            return Ok(());
        }
        let key = [
            definitions.buffer.clone(),
            sim.spans.buffer.clone(),
            sim.state.buffer.clone(),
            sim.definitions.buffer.clone(),
            frame_wind,
        ];
        if self.bound.as_ref().map(|(key, _)| key) != Some(&key) {
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Cable simulation bindings"),
                layout: &self.layout,
                entries: &[
                    crate::render::entry(0, &self.uniforms),
                    crate::render::entry(1, &key[0]),
                    crate::render::entry(2, &key[1]),
                    crate::render::entry(3, &key[2]),
                    crate::render::entry(4, &key[3]),
                    crate::render::entry(5, &key[4]),
                ],
            });
            self.bound = Some((key, group));
        }
        let (_, group) = self.bound.as_ref().expect("bound above");
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Cable simulation"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        let cables = sim.strands.spans.len() as u32;
        pass.dispatch_workgroups(cables.div_ceil(CABLES_PER_GROUP), 1, 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cables_api::{CableSpan, CableSpans};
    use glam::DVec3;
    use std::sync::Arc;

    #[test]
    fn the_resolve_validates_and_no_other_program_searches() {
        let source = resolve_wgsl();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("the shader parses: {}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("the shader validates");
        assert_eq!(std::mem::size_of::<ResolveUniforms>(), 16);
        for other in [
            simulate_wgsl(),
            include_str!("cables.wgsl").to_owned(),
            state_wgsl(),
        ] {
            assert!(!other.contains("find_definition"));
        }
    }

    /// One end of one cable among many moves: what reaches the GPU is that
    /// cable's span row.
    #[test]
    fn one_moving_cable_uploads_only_its_span_row() {
        let span = |key: u64, height: f32| CableSpan {
            key: [key, key + 1],
            id: 1,
            from: [key as f32, 0.0, 0.0],
            to: [key as f32, height, 0.0],
            tube: key % 4 == 0,
            lanes: 1,
            mesh: None,
            windy: false,
        };
        let mut spans: Vec<CableSpan> = (0..1000).map(|i| span(i * 2, 1.0)).collect();
        let mut strands = Strands::default();
        let mut mirrors = [Vec::new(), Vec::new(), Vec::new()];
        let mut upload = |spans: &[CableSpan]| {
            let payload = Some(Arc::new(CableSpans {
                spans: spans.to_vec(),
                ..Default::default()
            }));
            assert!(strands.update(payload, DVec3::ZERO, 65_536));
            let list = [strands.ribbons.as_slice(), &strands.tubes, &strands.meshed].concat();
            [
                (
                    bytemuck::cast_slice::<_, u8>(&strands.spans),
                    size_of_val(&strands.spans[0]),
                ),
                (bytemuck::cast_slice(&list), size_of_val(&list[0])),
                (bytemuck::cast_slice(&strands.copies), size_of::<MeshCopy>()),
            ]
            .into_iter()
            .zip(&mut mirrors)
            .map(|((bytes, stride), mirror)| {
                let writes = differing(mirror, bytes, stride);
                assert_eq!(mirror, bytes, "as a whole upload would leave it");
                writes.iter().map(Range::len).sum::<usize>()
            })
            .collect::<Vec<_>>()
        };
        assert_eq!(upload(&spans), [1000 * 48, 1000 * 8, 0]);
        spans[500] = span(1000, 2.0);
        assert_eq!(upload(&spans), [48, 0, 0]);
    }

    #[test]
    fn the_simulation_validates_as_compiled() {
        let source = simulate_wgsl();
        let source = helio_core::shader::resolve_with(&source, &[wind::SNIPPET]).into_owned();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("the shader parses: {}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("the shader validates");
        // The records as WGSL lays them out.
        assert_eq!(std::mem::size_of::<SimUniforms>(), 32);
        assert_eq!(std::mem::size_of::<SpanRow>(), 48);
        assert!(source.contains(&format!("@workgroup_size({CABLES_PER_GROUP})")));
    }

    /// `simulate.wgsl` reads the definition by word.
    #[test]
    fn the_simulation_reads_the_definition_where_the_row_holds_it() {
        use cables_api::CableDefinitionRow as Row;
        // One read spans two lines: match it on any checkout's line endings.
        let source = include_str!("simulate.wgsl").replace("\r\n", "\n");
        for (offset, read) in [
            (
                std::mem::offset_of!(Row, droop),
                "let authored = clamp(fword(definition_words[d + {}u])",
            ),
            (
                std::mem::offset_of!(Row, reset_revision),
                "let revision = definition_words[d + {}u];",
            ),
            (
                std::mem::offset_of!(Row, wind_strength),
                "let strength = max(fword(definition_words[d + {}u]), 0.0) * GRAVITY;",
            ),
            (
                std::mem::offset_of!(Row, wind_direction_speed),
                "vec3<u32>(\n        definition_words[d + {}u],",
            ),
            (
                std::mem::offset_of!(Row, wind_direction_speed) + 12,
                "let gust_speed = max(fword(definition_words[d + {}u]), 0.0);",
            ),
        ] {
            let read = read.replace("{}", &(offset / 4).to_string());
            assert!(source.contains(&read), "{read}");
        }
    }
}
