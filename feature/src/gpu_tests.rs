//! The cables as the frame has them: the simulation and the drawing run in a
//! render graph on a real device, and the state, the colour, the motion and
//! the depth are read back. A GPU adapter is required; its absence is a
//! failure, never a silent pass.

use std::sync::{Arc, Mutex, MutexGuard};

use bytemuck::Zeroable;
use cables_api::{
    CABLE_DEFINITION_SOURCES, CABLE_DEFINITIONS, CABLE_SPANS, CableDefinitionRow, CableMesh,
    CableSpan, CableSpans,
};
use glam::{DVec3, Mat4, Vec3, Vec4};
use helio_core::frame_values::DEPTH_DRAW_SIGNATURE;
use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    BufferHandle, GpuCameraUniforms, PassContext, PortReads, RenderGraph, RenderPass,
    SceneBufferProjection, SceneInput, ScenePayloads,
};
use helio_frame_api::{color::SCENE_COLOR, gbuffer, wind};
use helio_mats::{MaterialBindingConfig, MaterialBindingMode, MaterialTable, MaterialTextureTable};
use helio_mesh_api::{MESH_INDICES, MESH_VERTICES, PackedVertex};

use crate::simulate::{CableStrands, STRANDS};
use crate::strands::{LINKS, POINTS, STATE_BYTES, STATE_HEADER, STATE_VECS};
use crate::{CableRenderPass, CableSettings, CableSimulatePass, CableTarget};

const SIDE: u32 = 64;
const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const FRAME: f32 = 1.0 / 60.0;

/// One device for the file, one test at a time on it (Pulsar-Native#1647).
fn device() -> MutexGuard<'static, (Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    static GPU: std::sync::LazyLock<Mutex<(Arc<wgpu::Device>, Arc<wgpu::Queue>)>> =
        std::sync::LazyLock::new(|| {
            let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
            let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
                .expect("GPU adapter required");
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    required_limits: adapter.limits(),
                    ..Default::default()
                }))
                .expect("GPU device");
            Mutex::new((Arc::new(device), Arc::new(queue)))
        });
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the last frame published, noted by a pass after the cables.
#[derive(Clone, Default)]
struct Noted {
    state: Option<wgpu::Buffer>,
    signature: u64,
    moving: bool,
    span_definitions: Option<wgpu::Buffer>,
}

/// Stands for the materials plugin and the level's wind: publishes the material
/// texture table and the frame's wind.
struct Feed {
    decls: Vec<PortDecl>,
    wind_port: Port<Buffer>,
    wind: wgpu::Buffer,
    table_port: Port<Value<MaterialTable>>,
    table: MaterialTable,
}

struct FeedPorts {
    table: Port<Value<MaterialTable>>,
    wind: Port<Buffer>,
    /// The frame's depth is the one handed to `execute`, as the passes that
    /// draw the level's geometry take it. With only the cables drawing into
    /// it the graph would allocate its own, and the test would read a depth
    /// nothing was drawn into.
    _depth: Port<Texture>,
}

impl Ports for FeedPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            table: io.publish("material_textures", helio_mats::MATERIAL_TABLE),
            wind: io.publish("wind", wind::FRAME),
            _depth: io.host_target("depth", gbuffer::DEPTH),
        }
    }
}

impl Feed {
    /// A table of one white-less texture over `words` buffers.
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, wind: &wgpu::Buffer) -> Self {
        let (decls, ports) = FeedPorts::declared(Vec::new());
        let words = buffer(device, &[0; 64]);
        let image = device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: Default::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let mut table = MaterialTextureTable::new(device, queue, None, None).snapshot();
        table.material_textures = words.clone();
        table.texture_views = Arc::from([image]);
        table.sampler = device.create_sampler(&Default::default());
        table.entries = words.clone();
        table.graph_textures = words.clone();
        table.demand = words.clone();
        table.feedback = words;
        table.feedback_origin = [0; 2];
        table.version = 1;
        Self {
            decls,
            wind_port: ports.wind,
            wind: wind.clone(),
            table_port: ports.table,
            table,
        }
    }
}

impl RenderPass for Feed {
    fn name(&self) -> &'static str {
        "Feed"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        ctx.publish_value(self.table_port, self.table.clone());
        ctx.publish_buffer(self.wind_port, &self.wind);
        Ok(())
    }
}

struct NotePorts {
    color: Port<Texture>,
    motion: Port<Texture>,
    strands: Opt<Value<CableStrands>>,
    signature: Port<Value<u64>>,
}

impl Ports for NotePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            color: io.read_as("color", SCENE_COLOR, Access::CopySrc),
            motion: io.read_as("velocity", gbuffer::VELOCITY, Access::CopySrc),
            strands: io.maybe("strands", STRANDS),
            signature: io.read("depth_draw_signature", DEPTH_DRAW_SIGNATURE),
        }
    }
}

struct Note {
    decls: Vec<PortDecl>,
    io: NotePorts,
    noted: Arc<Mutex<Noted>>,
    color: wgpu::Texture,
    motion: wgpu::Texture,
}

impl Note {
    fn new(noted: Arc<Mutex<Noted>>, color: wgpu::Texture, motion: wgpu::Texture) -> Self {
        let (decls, io) = NotePorts::declared(Vec::new());
        Self {
            decls,
            io,
            noted,
            color,
            motion,
        }
    }
}

impl RenderPass for Note {
    fn name(&self) -> &'static str {
        "Note"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let cables = ctx.try_value(self.io.strands);
        *self.noted.lock().unwrap() = Noted {
            state: cables.as_deref().map(|cables| cables.state.clone()),
            signature: *ctx.value(self.io.signature),
            moving: cables.as_deref().is_some_and(|cables| cables.moving),
            span_definitions: cables
                .as_deref()
                .map(|cables| cables.span_definitions.clone()),
        };
        for (port, into) in [(self.io.color, &self.color), (self.io.motion, &self.motion)] {
            if !ctx.written(port) {
                continue;
            }
            let from = ctx.texture(port).expect("a graph texture");
            ctx.graphics_cmds().copy_texture_to_texture(
                from.as_image_copy(),
                into.as_image_copy(),
                into.size(),
            );
        }
        Ok(())
    }
}

struct Stage {
    /// The frame's wind (`FrameWind`), zeros without one.
    wind: wgpu::Buffer,
    /// The meshes' vertex and index pools, when there are any.
    pools: Vec<wgpu::Buffer>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    graph: RenderGraph,
    noted: Arc<Mutex<Noted>>,
    color: wgpu::Texture,
    motion: wgpu::Texture,
    depth: wgpu::Texture,
    camera: GpuCameraUniforms,
    definition: CableDefinitionRow,
    /// Rows the join packed ahead of [`Self::definition`].
    ahead: Vec<CableDefinitionRow>,
    /// Changes with the definition, as SceneDB's does.
    definition_content: u64,
    spans: Option<Arc<CableSpans>>,
    origin: DVec3,
    time: f32,
    frame: u64,
}

struct Input<'a> {
    stage: &'a Stage,
    camera: wgpu::Buffer,
    buffers: SceneBufferProjection,
}

impl SceneInput for Input<'_> {
    fn world_origin(&self) -> DVec3 {
        self.stage.origin
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.stage.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.stage.queue
    }
    fn frame_count(&self) -> u64 {
        self.stage.frame
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.stage.camera
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.buffers
    }
}

fn buffer(device: &wgpu::Device, bytes: &[u8]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::UNIFORM
            | wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::INDEX
            | wgpu::BufferUsages::COPY_SRC,
    })
}

/// White, opaque, half a metre in radius, without wind.
fn definition() -> CableDefinitionRow {
    CableDefinitionRow {
        id: 7,
        enabled: 1,
        bundle_count: 1,
        radius: 0.5,
        texture_slot: u32::MAX,
        color_rgba8: u32::MAX,
        alpha_cutoff: 0.5,
        ..Default::default()
    }
}

fn span(key: u64, from: Vec3, to: Vec3) -> CableSpan {
    CableSpan {
        key: [key, key + 1],
        id: 7,
        from: from.to_array(),
        to: to.to_array(),
        tube: false,
        lanes: 1,
        mesh: None,
        windy: false,
    }
}

fn graph(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    noted: &Arc<Mutex<Noted>>,
    [color, motion]: [&wgpu::Texture; 2],
    wind: &wgpu::Buffer,
    clipped: bool,
) -> RenderGraph {
    let binding = MaterialBindingConfig {
        mode: MaterialBindingMode::Expanded,
        max_textures: 1,
    };
    let settings = CableSettings::default();
    let mut graph = RenderGraph::new(device, queue);
    graph.set_scene_color_format(COLOR);
    graph.add_pass(Box::new(Feed::new(device, queue, wind)));
    graph.add_pass(Box::new(CableSimulatePass::new(device, settings)));
    graph.add_pass(Box::new(CableRenderPass::new(
        device,
        binding,
        CableTarget {
            color: COLOR,
            motion: true,
            clipped,
        },
        settings,
    )));
    graph.add_pass(Box::new(Note::new(
        noted.clone(),
        color.clone(),
        motion.clone(),
    )));
    graph.lock(SIDE, SIDE);
    graph
}

impl Stage {
    /// Cables of `definition` seen from 10 m along +Z, a view 10 m across at
    /// the origin's plane.
    fn new(definition: CableDefinitionRow, spans: &[CableSpan]) -> Self {
        let (device, queue) = device().clone();
        let noted = Arc::default();
        let texture = |format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: SIDE,
                    height: SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -10.0));
        let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(
            2.0 * 0.5f32.atan(),
            1.0,
            0.1,
        );
        let mut camera = GpuCameraUniforms::zeroed();
        camera.view = view.to_cols_array();
        camera.proj = proj.to_cols_array();
        camera.view_proj = (proj * view).to_cols_array();
        camera.prev_view_proj = camera.view_proj;
        let color = texture(COLOR);
        let motion = texture(gbuffer::VELOCITY_FORMAT);
        let wind = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: wind::FRAME_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut stage = Self {
            graph: graph(&device, &queue, &noted, [&color, &motion], &wind, false),
            wind,
            noted,
            color,
            motion,
            depth: texture(wgpu::TextureFormat::Depth32Float),
            device,
            queue,
            camera,
            definition,
            ahead: Vec::new(),
            definition_content: 1,
            spans: None,
            origin: DVec3::ZERO,
            pools: Vec::new(),
            time: 0.0,
            frame: 0,
        };
        // The scene's rows are found by a readback, a few frames later.
        for _ in 0..100 {
            stage.frame(0.0);
            if stage.noted.lock().unwrap().state.is_some() {
                stage.publish(spans);
                return stage;
            }
        }
        panic!("the cables never joined the frame");
    }

    fn publish(&mut self, spans: &[CableSpan]) {
        self.spans = Some(Arc::new(CableSpans {
            spans: spans.to_vec(),
            ..Default::default()
        }));
    }

    /// The level's wind blows at `velocity`, its strongest gust `gusts` times
    /// as hard again. They are 20 m wide and have gone `gone` m along +X, the
    /// last `step` of them since the frame before.
    fn blow(&self, velocity: Vec3, gusts: f32, gone: f32, step: f32) {
        let scale = |size: f32, faster: f32| {
            let part = -gone * faster / size;
            let moved = step * faster / size;
            [
                0.0, 0.0, 0.0, size, part, 0.0, 0.0, 0.0, moved, 0.0, 0.0, 0.0,
            ]
        };
        let words = [
            &[velocity.x, velocity.y, velocity.z, gusts][..],
            &scale(20.0, 1.0),
            &scale(80.0, 1.4),
            // (How far the air has gone: a cable goes nowhere.)
            &[0.0; 4],
        ]
        .concat();
        assert_eq!(size_of_val(words.as_slice()) as u64, wind::FRAME_BYTES);
        self.queue
            .write_buffer(&self.wind, 0, bytemuck::cast_slice(&words));
    }

    fn edit(&mut self, edit: impl FnOnce(&mut CableDefinitionRow)) {
        edit(&mut self.definition);
        self.definition_content += 1;
    }

    fn frame(&mut self, delta: f32) {
        let device = self.device.clone();
        self.time += delta;
        self.frame += 1;
        self.graph.set_delta_time(FRAME);
        self.graph.set_frame_clock(self.time, delta);
        let mut packed = self.ahead.clone();
        packed.push(self.definition);
        let rows = buffer(&device, bytemuck::cast_slice(&packed));
        let handle = || BufferHandle {
            buffer: rows.clone(),
            epoch: 0,
            row_bytes: 0,
            content_generation: self.definition_content,
        };
        let pools = [MESH_VERTICES.key(), MESH_INDICES.key()]
            .into_iter()
            .zip(&self.pools)
            .map(|(key, pool)| {
                let handle = BufferHandle {
                    buffer: pool.clone(),
                    epoch: 0,
                    row_bytes: 0,
                    content_generation: 1,
                };
                (key, handle)
            });
        let rows_of = [
            (CABLE_DEFINITIONS.key(), handle()),
            (CABLE_DEFINITION_SOURCES.key(), handle()),
        ];
        let mut buffers = SceneBufferProjection::from_handles(rows_of.into_iter().chain(pools));
        let mut payloads = ScenePayloads::default();
        if let Some(spans) = &self.spans {
            payloads.insert(&CABLE_SPANS, spans.clone());
        }
        buffers.set_payloads(payloads);

        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let [color, motion, depth] = [&self.color, &self.motion, &self.depth].map(view);
        let mut encoder = device.create_command_encoder(&Default::default());
        let clear = |view, color| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[
                clear(&color, wgpu::Color::TRANSPARENT),
                clear(&motion, wgpu::Color::TRANSPARENT),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        }));
        self.queue.submit([encoder.finish()]);

        let camera = buffer(&device, bytemuck::cast_slice(&[self.camera, self.camera]));
        let mut graph = std::mem::replace(&mut self.graph, RenderGraph::new(&device, &self.queue));
        graph
            .execute(
                &Input {
                    stage: self,
                    camera,
                    buffers,
                },
                &color,
                &depth,
            )
            .expect("the frame renders");
        self.graph = graph;
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the frame finishes");
    }

    fn run(&mut self, seconds: f32) {
        for _ in 0..(seconds / FRAME).round() as u32 {
            self.frame(FRAME);
        }
    }

    fn read(&self, source: &wgpu::Buffer) -> Vec<u8> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: source.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
        self.queue.submit([encoder.finish()]);
        self.mapped(&staging)
    }

    fn mapped(&self, staging: &wgpu::Buffer) -> Vec<u8> {
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        staging.slice(..).get_mapped_range().unwrap().to_vec()
    }

    fn picture(&self, texture: &wgpu::Texture) -> Vec<u8> {
        let bytes = SIDE * texture.format().block_copy_size(None).unwrap();
        let row = bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * SIDE),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        self.mapped(&staging)
            .chunks_exact(row as usize)
            .flat_map(|line| line[..bytes as usize].to_vec())
            .collect()
    }

    /// Points of the cable in `slot`, from its end `from`; `which` is 0 for
    /// where it is, 1 for its velocity, 2 for where it was drawn.
    fn points(&self, slot: u32, which: u32) -> Vec<Vec3> {
        let state = self.noted.lock().unwrap().state.clone().unwrap();
        let words: Vec<Vec4> = bytemuck::pod_collect_to_vec(&self.read(&state));
        assert_eq!(words.len() as u64 * 16 % STATE_BYTES, 0);
        let first = slot * STATE_VECS + STATE_HEADER + which * POINTS;
        words[first as usize..][..POINTS as usize]
            .iter()
            .map(|word| word.truncate())
            .collect()
    }

    fn covered(&self) -> usize {
        self.picture(&self.color)
            .chunks_exact(4)
            .filter(|pixel| pixel[0] != 0)
            .count()
    }

    fn noted(&self) -> Noted {
        self.noted.lock().unwrap().clone()
    }
}

/// The authored shape: a parabola hanging `droop` of the span's length below
/// it in the middle.
fn authored(chord: Vec3, droop: f32) -> Vec<Vec3> {
    (0..POINTS)
        .map(|i| {
            let t = i as f32 / LINKS as f32;
            chord * t - Vec3::Y * (droop * chord.length() * 4.0 * t * (1.0 - t))
        })
        .collect()
}

fn furthest(a: &[Vec3], b: &[Vec3]) -> f32 {
    std::iter::zip(a, b)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0, f32::max)
}

/// A cable starts as authored and, left alone, is still that shape: the
/// parabola is what equal weights at equal spacing hang as with those links.
/// The solver's give lets a taut one sag, by the cube root of the give: under
/// 1% of the span.
#[test]
fn a_cable_at_rest_is_the_authored_shape() {
    for (chord, droop) in [
        (Vec3::new(4.0, 0.0, 0.0), 0.04),
        (Vec3::new(3.0, 2.0, -1.0), 0.1),
        (Vec3::new(1.0, -4.0, 0.5), 0.3),
        (Vec3::new(40.0, 6.0, 0.0), 0.04),
        (Vec3::new(4.0, 0.0, 0.0), 1.0),
        (Vec3::new(0.0, 3.0, 0.0), 0.1),
        (Vec3::new(4.0, 0.0, 0.0), 0.0),
    ] {
        let row = CableDefinitionRow {
            droop,
            ..definition()
        };
        let from = Vec3::new(100.0, 5.0, -30.0);
        let mut stage = Stage::new(row, &[span(1, from, from + chord)]);
        stage.frame(0.0);
        let extent = chord.length();
        let start = furthest(&stage.points(0, 0), &authored(chord, droop)) / extent;
        assert!(start < 1e-4, "{chord} {droop}: starts {start} off");
        stage.run(6.0);
        let settled = furthest(&stage.points(0, 0), &authored(chord, droop)) / extent;
        assert!(settled < 0.01, "{chord} {droop}: settles {settled} off");
        println!("{chord} droop {droop}: {settled:.5} of the span off");
    }
}

/// A higher reset revision straightens the cable and lets it fall back into
/// its sag, swinging; the same revision does nothing.
#[test]
fn a_reset_starts_over_from_a_straight_span() {
    let chord = Vec3::new(4.0, 1.0, 0.0);
    let row = CableDefinitionRow {
        droop: 0.2,
        ..definition()
    };
    let mut stage = Stage::new(row, &[span(1, Vec3::ZERO, chord)]);
    stage.run(0.5);
    let rest = stage.points(0, 0);
    stage.edit(|row| row.reset_revision += 1);
    stage.frame(FRAME);
    let straight = furthest(&stage.points(0, 0), &authored(chord, 0.0));
    let sag = 0.2 * chord.length();
    assert!(straight < 0.1 * sag, "{straight} of {sag} at once");
    let mut lowest = f32::MAX;
    for _ in 0..60 {
        stage.frame(FRAME);
        lowest = lowest.min(stage.points(0, 0)[LINKS as usize / 2].y);
    }
    assert!(lowest < 0.5 - 0.8 * sag, "it falls: {lowest}");
    stage.run(8.0);
    let settled = furthest(&stage.points(0, 0), &rest);
    assert!(settled < 0.01 * chord.length(), "{settled}");
}

/// Whatever the ends do, links keep their length and nothing diverges: ends
/// shaken two metres each way three times a second, wind ten times the
/// cable's weight, at 250 to 10 frames a second. Two frames of the slowest
/// carry an end past the cable's length, in the most steps a frame has.
#[test]
fn a_shaken_cable_keeps_its_length() {
    let row = CableDefinitionRow {
        droop: 0.15,
        wind_strength: 10.0,
        wind_direction_speed: [0.0, 0.0, 1.0, 5.0],
        ..definition()
    };
    let mut stage = Stage::new(row, &[]);
    let mut time = 0.0f32;
    for (delta, most) in [(0.004, 0.02), (FRAME, 0.02), (0.03, 0.02), (0.1, 0.1)] {
        let mut worst = 0.0f32;
        for _ in 0..60 {
            time += delta;
            let shake = Vec3::new(0.0, (time * 19.0).sin(), (time * 13.0).cos()) * 2.0;
            let mut cable = span(1, shake, Vec3::new(6.0, 0.0, 0.0) - shake * 0.5);
            cable.windy = true;
            stage.publish(&[cable]);
            stage.frame(delta);
            let chord = Vec3::from(cable.to) - Vec3::from(cable.from);
            let points = stage.points(0, 0);
            assert!(points.iter().all(|p| p.is_finite()));
            assert!(points[0].length() < 1e-3);
            assert!(points[LINKS as usize].distance(chord) < 1e-3);
            let shape = authored(chord, 0.15);
            for i in 0..LINKS as usize {
                let rest = shape[i].distance(shape[i + 1]);
                worst = worst.max((points[i].distance(points[i + 1]) / rest - 1.0).abs());
            }
        }
        println!("frames of {delta} s: a link is off by {worst:.5} at most");
        assert!(worst < most, "frames of {delta} s: {worst}");
    }
}

/// The level's wind leans a cable without its own over, as far as it pushes:
/// at 10 m/s as hard as the cable is heavy, so it hangs half way to the side.
/// One with its own wind does not feel it.
#[test]
fn the_levels_wind_leans_a_cable_over() {
    let joins = CableDefinitionRow {
        droop: 0.2,
        wind_strength: 1.0,
        ..definition()
    };
    let mut cable = span(1, Vec3::ZERO, Vec3::X * 4.0);
    cable.windy = true;
    let mut stage = Stage::new(joins, &[cable]);
    let middle = |stage: &Stage| stage.points(0, 0)[LINKS as usize / 2];
    stage.blow(Vec3::Z * 10.0, 0.0, 0.0, 0.0);
    stage.run(9.0);
    let leans = middle(&stage);
    assert!(leans.y < -0.4, "{leans}");
    assert!((leans.z / -leans.y - 1.0).abs() < 0.02, "{leans}");

    stage.edit(|row| row.wind_direction_speed = [0.0, 1e-3, 0.0, 1.0]);
    stage.run(9.0);
    assert!(middle(&stage).z.abs() < 0.01, "{}", middle(&stage));
}

/// A gust that travels along a row of cables swings one after another, and
/// two that hang in the same air alike.
#[test]
fn a_gust_reaches_one_cable_after_another() {
    let joins = CableDefinitionRow {
        droop: 0.2,
        wind_strength: 1.0,
        ..definition()
    };
    // Across the way the gusts go, so each is whole in one.
    let cables: Vec<_> = [0.0, 0.0, 10.0]
        .into_iter()
        .zip([1, 3, 5])
        .map(|(x, key)| {
            let from = Vec3::new(x, 0.0, 0.0);
            let mut cable = span(key, from, from + Vec3::Z * 4.0);
            cable.windy = true;
            cable
        })
        .collect();
    let mut stage = Stage::new(joins, &cables);
    // 10 m/s: from the first to the last in one second.
    let (speed, seconds) = (10.0, 24.0);
    let mut leans = [const { Vec::new() }; 3];
    for frame in 1..=(seconds / FRAME) as u32 {
        let step = speed * FRAME;
        stage.blow(Vec3::X * 7.0, 1.0, frame as f32 * step, step);
        stage.frame(FRAME);
        // Reading back costs more than the frame: ten times a second does.
        if frame % 6 == 0 {
            for (slot, leans) in (0..).zip(&mut leans) {
                leans.push(stage.points(slot, 0)[LINKS as usize / 2].x);
            }
        }
    }
    assert_eq!(leans[0], leans[1]);
    // Past the first four seconds, in which they lean over.
    let alike = |later: usize| {
        let (a, b) = (&leans[0][40..leans[0].len() - 20], &leans[2][40 + later..]);
        let mean = |of: &[f32]| of.iter().sum::<f32>() / of.len() as f32;
        let b = &b[..a.len()];
        let (ma, mb) = (mean(a), mean(b));
        let sum = |of: &dyn Fn(f32, f32) -> f32| -> f32 {
            a.iter().zip(b).map(|(a, b)| of(a - ma, b - mb)).sum()
        };
        sum(&|a, b| a * b) / (sum(&|a, _| a * a) * sum(&|_, b| b * b)).sqrt()
    };
    let likeness: Vec<f32> = (0..=20).map(alike).collect();
    println!("how alike they swing, by tenths of a second later: {likeness:.2?}");
    let best = (0..=20).max_by(|a, b| likeness[*a].total_cmp(&likeness[*b]));
    // The patches go 1.4 times as fast as the gusts.
    assert!((7..=10).contains(&best.unwrap()), "{best:?}");
    assert!(likeness[best.unwrap()] > 0.9 && likeness[0] < 0.6);
    let swing = leans[0][40..]
        .iter()
        .fold([f32::MAX, f32::MIN], |m, &x| [m[0].min(x), m[1].max(x)]);
    assert!(swing[1] - swing[0] > 0.1, "{swing:?}");
}

/// The depth signature says when a depth pyramid is stale: every frame that
/// wind moves a cable with the camera and the scene still, and never once a
/// cable without wind is at rest.
#[test]
fn a_moving_cable_changes_the_depth_signature() {
    let windy = CableDefinitionRow {
        droop: 0.1,
        wind_strength: 1.0,
        wind_direction_speed: [0.0, 0.0, 1.0, 2.0],
        ..definition()
    };
    let mut cable = span(1, Vec3::ZERO, Vec3::X * 4.0);
    cable.windy = true;
    let mut stage = Stage::new(windy, &[cable]);
    stage.run(9.0);
    let mut seen = std::collections::HashSet::new();
    let before = stage.points(0, 0);
    for _ in 0..30 {
        stage.frame(FRAME);
        let noted = stage.noted();
        assert!(noted.moving && seen.insert(noted.signature));
    }
    assert!(furthest(&before, &stage.points(0, 0)) > 0.01, "it sways");

    cable.windy = false;
    stage.publish(&[cable]);
    stage.edit(|row| row.wind_strength = 0.0);
    stage.run(9.0);
    let rest = stage.noted();
    let points = stage.points(0, 0);
    assert!(!rest.moving);
    // Drawn where it was drawn: no motion of its own is left over.
    assert_eq!(points, stage.points(0, 2));
    stage.run(0.5);
    assert_eq!(stage.noted().signature, rest.signature);
    assert_eq!(stage.points(0, 0), points);
}

/// Neither the frame's origin following the camera nor another cable growing
/// the buffers touches a cable; what it does next is what it would have done.
#[test]
fn a_cable_keeps_its_motion_through_new_origins_and_neighbours() {
    let row = CableDefinitionRow {
        droop: 0.2,
        ..definition()
    };
    let cable = |origin: Vec3| {
        let from = Vec3::new(3.0, 0.0, 0.0) - origin;
        span(1, from, from + Vec3::new(4.0, 1.0, 0.0))
    };
    let swing = |disturbed: bool| {
        let mut stage = Stage::new(row, &[cable(Vec3::ZERO)]);
        stage.frame(FRAME);
        stage.edit(|row| row.reset_revision += 1);
        for frame in 0..60 {
            if disturbed && frame == 20 {
                stage.origin = DVec3::new(512.0, 0.0, -256.0);
            }
            let here = cable(stage.origin.as_vec3());
            let neighbours = if disturbed && frame > 30 { 200 } else { 0 };
            stage.publish(
                &(0..neighbours)
                    .map(|i| span(100 + 2 * i, Vec3::ZERO, Vec3::X * 2.0))
                    .chain([here])
                    .collect::<Vec<_>>(),
            );
            stage.frame(FRAME);
        }
        stage.points(0, 0)
    };
    let apart = furthest(&swing(false), &swing(true));
    // Positions 500 m out hold 1/16384 m.
    assert!(apart < 2e-3, "{apart}");
}

fn middle_row(bytes: &[u8]) -> Vec<[f32; 4]> {
    let all: Vec<[half::f16; 4]> = bytemuck::pod_collect_to_vec(bytes);
    all[(SIDE * SIDE / 2) as usize..][..SIDE as usize]
        .iter()
        .map(|texel| texel.map(half::f16::to_f32))
        .collect()
}

/// A cable carried 0.4 m sideways, 2.56 pixels, writes that motion where it
/// is drawn, and its depth; around it both targets keep what they held.
#[test]
fn a_carried_cable_writes_its_motion_and_depth() {
    let ends = |x: f32| [span(1, Vec3::new(x, -3.0, 0.0), Vec3::new(x, 3.0, 0.0))];
    for tube in [false, true] {
        let mut stage = Stage::new(definition(), &[]);
        let show = |stage: &mut Stage, x: f32| {
            let mut spans = ends(x);
            spans[0].tube = tube;
            stage.publish(&spans);
            // The clock stands still: the cable is carried by its ends.
            stage.frame(0.0);
        };
        show(&mut stage, 0.0);
        show(&mut stage, 0.4);
        let motion = middle_row(&stage.picture(&stage.motion));
        let depth: Vec<f32> = bytemuck::pod_collect_to_vec(&stage.picture(&stage.depth));
        let depth = &depth[(SIDE * SIDE / 2) as usize..][..SIDE as usize];
        let mut drawn = 0;
        for x in 0..SIDE as usize {
            // Half a metre either side of the cable, 6.4 pixels a metre.
            let metres = (x as f32 + 0.5 - 32.0) / 6.4 - 0.4;
            if metres.abs() > 0.65 {
                assert_eq!(motion[x], [0.0; 4], "{x}");
                assert_eq!(depth[x], helio_core::depth::CLEAR);
            } else if metres.abs() < 0.4 {
                drawn += 1;
                let [right, down, _, flags] = motion[x];
                assert!((right - 2.56).abs() < 0.2, "tube {tube}, {x}: {right}");
                assert!(down.abs() < 0.05, "tube {tube}, {x}: {down}");
                assert_eq!(flags as u32 & 1, 1, "it moves by itself");
                // Reversed depth: the near plane over the distance.
                let distance = 0.1 / depth[x];
                assert!((9.4..=10.1).contains(&distance), "{distance}");
            }
        }
        assert!(drawn >= 4);
        // The run after has nothing moving: only the camera's motion is left.
        stage.frame(0.0);
        assert!(!stage.noted().moving);
        let motion = middle_row(&stage.picture(&stage.motion));
        assert!(motion.iter().all(|texel| texel[0].abs() < 0.01));
        assert!(motion.iter().all(|texel| texel[3] as u32 & 1 == 0));
    }
}

/// The definition's cutoff decides what is drawn: the same tint is drawn
/// under a lower cutoff and cut out under a higher one.
#[test]
fn a_ribbon_is_cut_out_at_its_definitions_alpha() {
    let pixels = |alpha: f32, cutoff: f32| {
        let row = CableDefinitionRow {
            color_rgba8: u32::from_le_bytes([255, 255, 255, (alpha * 255.0).round() as u8]),
            alpha_cutoff: cutoff,
            ..definition()
        };
        let mut stage = Stage::new(row, &[span(1, Vec3::X * -4.0, Vec3::X * 4.0)]);
        stage.frame(0.0);
        stage.covered()
    };
    let covered = pixels(0.4, 0.3);
    // 8 by 1 metres at 6.4 pixels a metre.
    assert!((280..=370).contains(&covered), "{covered}");
    assert_eq!(pixels(0.4, 0.5), 0, "an alpha under the cutoff is cut out");
    assert_eq!(pixels(0.6, 0.5), covered, "the default cutoff draws 0.6");
    assert_eq!(pixels(1.0, 1.0), covered, "an opaque tint is always drawn");
}

/// A capture with a clip plane (a mirror's) draws no cable past it.
#[test]
fn a_clipped_view_cuts_cables_at_its_plane() {
    let cable = [span(1, Vec3::X * -4.0, Vec3::X * 4.0)];
    let mut stage = Stage::new(definition(), &cable);
    stage.frame(0.0);
    let whole = stage.covered();
    stage.graph = graph(
        &stage.device,
        &stage.queue,
        &stage.noted,
        [&stage.color, &stage.motion],
        &stage.wind,
        true,
    );
    stage.camera.clip_plane = [1.0, 0.0, 0.0, 0.0];
    stage.camera.view_info[1] = helio_core::view::VIEW_CLIPPED;
    // The new graph finds the scene's rows as the first did.
    *stage.noted.lock().unwrap() = Noted::default();
    while stage.noted().state.is_none() {
        stage.frame(0.0);
    }
    let half = stage.covered();
    assert!(half.abs_diff(whole / 2) <= whole / 50, "{half} of {whole}");
}

/// A mesh of `points` in the axes sideways, up and along, modelled along its
/// axis `axis`, with something else before it in the pools.
fn modelled(
    axis: u32,
    points: &[[f32; 3]],
    indices: &[u32],
) -> (Vec<PackedVertex>, Vec<u32>, CableMesh) {
    let vertex = |[side, up, along]: [f32; 3]| {
        // Up is y in the mesh, or z for one modelled along y; what is
        // sideways completes a turn, never a mirror image.
        let position = match axis {
            0 => [along, up, side],
            1 => [side, along, up],
            _ => [-side, up, along],
        };
        PackedVertex::from_components(position, [0.0, 1.0, 0.0], [0.0; 2], [1.0, 0.0, 0.0], 1.0)
    };
    let other = [[9.0; 3]; 5];
    let along = points.iter().map(|point| point[2]);
    let (start, end) = along.fold((f32::MAX, f32::MIN), |(a, b), at| (a.min(at), b.max(at)));
    let mesh = CableMesh {
        first_index: 3,
        index_count: indices.len() as u32,
        base_vertex: other.len() as i32,
        axis,
        start,
        length: end - start,
        scale: 1.0,
        copies: 1,
    };
    let vertices = other
        .iter()
        .chain(points)
        .map(|&point| vertex(point))
        .collect();
    (vertices, [&[0, 1, 2], indices].concat(), mesh)
}

fn meshed(
    stage: &mut Stage,
    (vertices, indices, mesh): (Vec<PackedVertex>, Vec<u32>, CableMesh),
    cable: CableSpan,
) {
    stage.pools = vec![
        buffer(&stage.device, bytemuck::cast_slice(&vertices)),
        buffer(&stage.device, bytemuck::cast_slice(&indices)),
    ];
    stage.publish(&[CableSpan {
        tube: true,
        mesh: Some(mesh),
        ..cable
    }]);
    stage.frame(0.0);
}

/// A mesh of the tube's own shape draws what the tube does: it is bent along
/// the same line, in the same directions, and four short ones make a long one.
#[test]
fn a_mesh_of_the_tubes_shape_draws_the_tube() {
    let sagging = CableDefinitionRow {
        droop: 0.3,
        bundle_count: 2,
        bundle_spacing: 1.5,
        ..definition()
    };
    let cable = span(1, Vec3::new(-4.0, 1.0, 0.0), Vec3::new(4.0, 2.0, 0.0));
    let settings = CableSettings::default();
    let mut stage = Stage::new(
        sagging,
        &[CableSpan {
            tube: true,
            lanes: 2,
            ..cable
        }],
    );
    stage.frame(0.0);
    let tube = [&stage.color, &stage.depth].map(|target| stage.picture(target));
    let covered = stage.covered();
    assert!(covered > 300, "{covered}");
    for (axis, copies) in [(0, 1), (1, 4), (2, 4), (2, 1)] {
        let (rings, sides) = (settings.segments / copies, settings.tube_sides);
        let points: Vec<[f32; 3]> = (0..=rings)
            .flat_map(|ring| (0..sides).map(move |side| (ring, side)))
            .map(|(ring, side)| {
                let angle = std::f32::consts::TAU * side as f32 / sides as f32;
                [2.0 * angle.cos(), 2.0 * angle.sin(), 5.0 + ring as f32]
            })
            .collect();
        let indices: Vec<u32> = (0..rings)
            .flat_map(|ring| (0..sides).map(move |side| (ring, side)))
            .flat_map(|(ring, side)| {
                let at = |ring, side| ring * sides + side % sides;
                let [a, b, c, d] = [
                    at(ring, side),
                    at(ring + 1, side),
                    at(ring + 1, side + 1),
                    at(ring, side + 1),
                ];
                [a, b, c, a, c, d]
            })
            .collect();
        let mut mesh = modelled(axis, &points, &indices);
        // Two units thick, drawn as the tube's half metre.
        (mesh.2.scale, mesh.2.copies) = (0.25, copies);
        meshed(&mut stage, mesh, CableSpan { lanes: 2, ..cable });
        let drawn = [&stage.color, &stage.depth].map(|target| stage.picture(target));
        let differing = |target: usize, same: fn(&[u8], &[u8]) -> bool| {
            tube[target]
                .chunks_exact(4)
                .zip(drawn[target].chunks_exact(4))
                .filter(|(a, b)| !same(a, b))
                .count()
        };
        // The edges are the same lines up to rounding.
        let edges = differing(0, |a, b| a == b);
        let depth = differing(1, |a, b| {
            let [a, b] = [a, b].map(|depth| f32::from_le_bytes(depth.try_into().unwrap()));
            (a - b).abs() <= 1e-3 * a.max(b)
        });
        assert!(
            edges <= covered / 100,
            "axis {axis}, {copies} copies: {edges} of {covered} pixels"
        );
        assert!(
            depth <= covered / 20,
            "axis {axis}, {copies} copies: {depth} of {covered} depths"
        );
    }
}

/// A sail: a triangle that stands up from the cable at its start and comes
/// down to it at its end. Two of them stand one after the other above it.
#[test]
fn copies_of_a_mesh_stand_upright_one_after_the_other() {
    let sail = [[0.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 3.0]];
    for axis in 0..3 {
        let mut stage = Stage::new(definition(), &[]);
        let mut mesh = modelled(axis, &sail, &[0, 1, 2]);
        (mesh.2.scale, mesh.2.copies) = (2.0, 2);
        // 8 m at 6.4 pixels a metre: the ends are at 6.4 and 57.6.
        meshed(&mut stage, mesh, span(1, Vec3::X * -4.0, Vec3::X * 4.0));
        let depth: Vec<f32> = bytemuck::pod_collect_to_vec(&stage.picture(&stage.depth));
        let height = |x: usize| {
            let rows: Vec<usize> = (0..SIDE as usize)
                .filter(|y| depth[y * SIDE as usize + x] > 0.0)
                .collect();
            assert!(
                rows.iter().all(|&y| y < SIDE as usize / 2 + 1),
                "axis {axis}: below the cable at {x}: {rows:?}"
            );
            rows.len() as f32 / 6.4
        };
        for (x, share) in [
            (8, 0.0),
            (19, 0.0),
            (30, 0.0),
            (34, 1.0),
            (45, 1.0),
            (55, 1.0),
        ] {
            let along = (x as f32 + 0.5 - 6.4) / 25.6 - share;
            let expected = 2.0 * (1.0 - along);
            assert!(
                (height(x) - expected).abs() < 0.25,
                "axis {axis}, {x}: {} not {expected}",
                height(x)
            );
        }
        assert_eq!(
            [height(3), height(61)],
            [0.0; 2],
            "axis {axis}: past the ends"
        );
    }
}

/// Each cable's row is the one a search of the rows finds, the first enabled
/// row of its ID, so every vertex reads what searching at that vertex read.
/// A moved end keeps it.
#[test]
fn each_span_is_resolved_to_the_row_a_search_finds() {
    let cable = |key, id, y: f32| CableSpan {
        id,
        ..span(key, Vec3::new(-2.0, y, 0.0), Vec3::new(2.0, y, 0.0))
    };
    let mut stage = Stage::new(definition(), &[cable(1, 7, 0.0)]);
    let row = |id, enabled| CableDefinitionRow {
        id,
        enabled,
        ..definition()
    };
    stage.ahead = vec![row(9, 1), row(7, 0), row(7, 1)];
    stage.edit(|_| {});
    for y in [0.0, 1.0] {
        stage.publish(&[cable(1, 7, y), cable(10, 9, 0.0), cable(20, 77, 0.0)]);
        stage.frame(FRAME);
        let buffer = stage.noted().span_definitions.expect("published");
        let resolved: Vec<u32> = bytemuck::pod_collect_to_vec(&stage.read(&buffer));
        let searched = |id: u32| {
            let mut rows = stage.ahead.iter().chain([&stage.definition]);
            rows.position(|row| row.id == id && row.enabled != 0)
                .map_or(u32::MAX, |k| {
                    (k * std::mem::size_of::<CableDefinitionRow>() / 4) as u32
                })
        };
        assert_eq!(resolved[..3], [7, 9, 77].map(searched));
    }
}
