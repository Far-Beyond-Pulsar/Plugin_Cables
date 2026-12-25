use cables_api::{CABLE_DEFINITION_SOURCES, CABLE_DEFINITIONS, MAX_BUNDLE_LANES};
use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    DescriptorContext, PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::gbuffer;
use helio_mesh_api::{MESH_INDICES, MESH_VERTICES, PackedVertex};

use crate::CableSettings;
use crate::simulate::{CableStrands, STRANDS, definition_count, state_wgsl};
use crate::strands::MeshCopy;

/// Renderer debug modes this feature lists (the next free ids after the
/// shading-cost view's 60).
pub const CABLE_DIAGNOSTICS_VIEW: u32 = 70;
pub const CABLE_SOLID_VIEW: u32 = 71;

const DEBUG_VIEWS: &[helio_core::DebugViewDescriptor] = &[
    helio_core::DebugViewDescriptor {
        name: "Cable Diagnostics",
        debug_mode: CABLE_DIAGNOSTICS_VIEW,
        description: "Bars for what each cable stage found (definition rows, texture table, \
                      ribbon and tube instances), a cross at every cable end and a line along \
                      the first cables.",
    },
    helio_core::DebugViewDescriptor {
        name: "Cable Solid",
        debug_mode: CABLE_SOLID_VIEW,
        description: "Cable geometry painted flat magenta, ignoring colour and texture.",
    },
];

/// `CableUniforms::flags` bits, shared with the shaders.
const FLAG_ROWS_LIVE: u32 = 1;
const FLAG_TEXTURES_OK: u32 = 2;
const FLAG_SOLID: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CableUniforms {
    definition_count: u32,
    frame: u32,
    flags: u32,
    ribbon_count: u32,
    /// Tubes, those made of a mesh included.
    tube_count: u32,
    /// Whether a cable is drawn somewhere else than last frame: its motion
    /// is then its own, not only the camera's.
    moving: u32,
    viewport: [f32; 2],
}

/// The WGSL the shader shares with this file, generated from the Rust
/// constants and `settings`
/// so the two languages cannot drift.
fn common_wgsl(settings: CableSettings) -> String {
    let CableSettings {
        segments,
        tube_sides,
        ..
    } = settings;
    format!(
        "struct CableUniforms {{\n\
         definition_count: u32, frame: u32, flags: u32, ribbon_count: u32,\n\
         tube_count: u32, moving: u32, viewport: vec2<f32>,\n\
         }};\n\
         const FLAG_ROWS_LIVE: u32 = {FLAG_ROWS_LIVE}u;\n\
         const FLAG_TEXTURES_OK: u32 = {FLAG_TEXTURES_OK}u;\n\
         const FLAG_SOLID: u32 = {FLAG_SOLID}u;\n\
         const BUNDLE_LANES: u32 = {MAX_BUNDLE_LANES}u;\n\
         const SEGMENTS: u32 = {segments}u;\n\
         const TUBE_SIDES: u32 = {tube_sides}u;\n\
         const TAU: f32 = 6.283185307179586;\n\
         {}",
        state_wgsl(),
    )
}

fn is_cable_view(mode: u32) -> bool {
    mode == CABLE_DIAGNOSTICS_VIEW || mode == CABLE_SOLID_VIEW
}

fn storage_entry(
    binding: u32,
    read_only: bool,
    stage: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stage,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, size: u64, stage: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: stage,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

pub(crate) fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// What the drawing pass draws into, decided when its graph is built.
#[derive(Clone, Copy, Debug)]
pub struct CableTarget {
    /// The scene colour's format.
    pub color: wgpu::TextureFormat,
    /// Whether the frame has motion vectors ([`gbuffer::VELOCITY`]).
    pub motion: bool,
    /// Whether the view has a clip plane (`helio_frame_api::view::clipped`).
    pub clipped: bool,
}

/// What a cable draw reads and draws into. The drawing pass draws the scene
/// colour (and the motion vectors where the frame has them) over the frame's
/// depth; the feedback pass only reads the depth.
#[derive(Clone, Copy)]
struct RenderPorts {
    color: Option<Port<Texture>>,
    motion: Option<Port<Texture>>,
    depth: Port<Texture>,
    strands: Opt<Value<CableStrands>>,
    table: Opt<Value<helio_mats::MaterialTable>>,
    definitions: Port<Buffer>,
    vertices: Port<Buffer>,
    indices: Port<Buffer>,
}

impl RenderPorts {
    fn declare_for(io: &mut Io, role: helio_mats::ProgramRole, motion: bool) -> Self {
        let shading = role == helio_mats::ProgramRole::Shading;
        let color = shading.then(|| {
            io.modify(
                "color",
                helio_frame_api::color::SCENE_COLOR,
                Access::ColorAttachment,
            )
        });
        let motion = (shading && motion).then(|| {
            io.modify("velocity", gbuffer::VELOCITY, Access::ColorAttachment)
        });
        let depth = if shading {
            io.draw("depth", gbuffer::DEPTH)
        } else {
            io.read("depth", gbuffer::DEPTH)
        };
        Self {
            color,
            motion,
            depth,
            strands: io.maybe("strands", STRANDS),
            table: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
            definitions: io.scene(CABLE_DEFINITIONS),
            vertices: io.scene(MESH_VERTICES),
            indices: io.scene(MESH_INDICES),
        }
    }
}

/// The pins of the drawing node: the superset over what a graph's settings
/// (motion vectors or not) make the pass declare.
pub struct DrawPorts;

impl Ports for DrawPorts {
    fn declare(io: &mut Io) -> Self {
        RenderPorts::declare_for(io, helio_mats::ProgramRole::Shading, true);
        Self
    }
}

/// The pins of the texture feedback node.
pub struct FeedbackPorts;

impl Ports for FeedbackPorts {
    fn declare(io: &mut Io) -> Self {
        RenderPorts::declare_for(io, helio_mats::ProgramRole::Feedback, false);
        Self
    }
}

/// Draws the frame's cables where the simulation left them
/// ([`crate::simulate::CableStrands`]) as camera-facing ribbons and 3D tubes,
/// each looking up its definition row by ID.
///
/// They are opaque surfaces of the scene that light themselves: depth-tested
/// and written into the frame's depth after the lighting and before the sky's
/// composite, so everything that reads the depth from there on (aerial
/// perspective, fog, water, the lens) treats them as the geometry they are.
/// In a frame with a G-buffer they also write its motion vectors, which the
/// temporal resolve and motion blur read.
pub struct CableRenderPass {
    decls: Vec<PortDecl>,
    io: RenderPorts,
    /// What the pass is for: drawing the cables, or the texture feedback pass
    /// that re-draws them at a reduced resolution to note which images they
    /// read ([`Self::feedback`], `helio_mats::feedback`).
    role: helio_mats::ProgramRole,
    /// The feedback pass's resolution (`helio_mats::FeedbackLayout`, the table's).
    feedback_layout: helio_mats::FeedbackLayout,
    target: CableTarget,
    ribbon_pipeline: wgpu::RenderPipeline,
    tube_pipeline: wgpu::RenderPipeline,
    mesh_pipeline: wgpu::RenderPipeline,
    /// Fullscreen diagnostics view; binds group 0 only. The feedback pass has
    /// none.
    debug_pipeline: Option<wgpu::RenderPipeline>,
    bind_group_layout: wgpu::BindGroupLayout,
    texture_binding: helio_mats::MaterialBindingConfig,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    texture_bind_group: Option<wgpu::BindGroup>,
    /// What the texture group was built from: the table's version and, for
    /// the feedback pass, the frame depth it samples.
    texture_version: Option<(u64, Option<wgpu::TextureView>)>,
    uniforms: wgpu::Buffer,
    fallback_definitions: wgpu::Buffer,
    settings: CableSettings,
    ribbon_count: u32,
    tube_count: u32,
    meshed_count: u32,
    definition_count: u32,
    rows_live: bool,
    debug_mode: u32,
    bind_group: Option<wgpu::BindGroup>,
    bound_buffers: Option<[wgpu::Buffer; 6]>,
}

impl CableRenderPass {
    pub fn new(
        device: &wgpu::Device,
        texture_binding: helio_mats::MaterialBindingConfig,
        target: CableTarget,
        settings: CableSettings,
    ) -> Self {
        Self::build(
            device,
            texture_binding,
            target,
            settings,
            helio_mats::ProgramRole::Shading,
            helio_mats::FeedbackLayout::default(),
        )
    }

    /// The texture feedback pass of the cables (`helio_mats::feedback`): the
    /// same strands drawn again, in the frame's `Slot::Feedback`, at a fraction
    /// of the resolution into no target, with a fragment shader that only
    /// notes the image each strand reads, where the strand is the frame's
    /// visible surface. The drawing pass records nothing, so it keeps early
    /// depth rejection. `layout` is the resolution the table measures at.
    pub fn feedback(
        device: &wgpu::Device,
        texture_binding: helio_mats::MaterialBindingConfig,
        target: CableTarget,
        settings: CableSettings,
        layout: helio_mats::FeedbackLayout,
    ) -> Self {
        Self::build(
            device,
            texture_binding,
            target,
            settings,
            helio_mats::ProgramRole::Feedback,
            layout,
        )
    }

    fn build(
        device: &wgpu::Device,
        texture_binding: helio_mats::MaterialBindingConfig,
        target: CableTarget,
        settings: CableSettings,
        role: helio_mats::ProgramRole,
        feedback_layout: helio_mats::FeedbackLayout,
    ) -> Self {
        let feedback = role == helio_mats::ProgramRole::Feedback;
        // The debug views read the rows and counts in the fragment stage too.
        let v = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cable render bindings"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<CableUniforms>() as u64, v),
                storage_entry(1, true, v),
                // The prelude's `Camera`: the whole camera uniform.
                uniform_entry(
                    2,
                    std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
                    v,
                ),
                storage_entry(3, true, v),
                storage_entry(4, true, v),
                storage_entry(5, true, v),
                storage_entry(6, true, wgpu::ShaderStages::VERTEX),
            ],
        });
        let mut texture_entries = Vec::new();
        texture_binding.append_layout_entries(
            &mut texture_entries,
            0,
            wgpu::ShaderStages::FRAGMENT,
        );
        // Only the feedback pass records: the drawing pass's group stops at
        // the table.
        if feedback {
            texture_binding.append_feedback_layout_entries(
                &mut texture_entries,
                0,
                wgpu::ShaderStages::FRAGMENT,
            );
        }
        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Cable scene texture table"),
                entries: &texture_entries,
            });
        let source = cable_shader_source(texture_binding, settings, role);
        let shader = helio_core::shader::module(
            device,
            if feedback {
                "GPU cable feedback"
            } else {
                "GPU cable vertex generation"
            },
            &source,
        );
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cable render pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout), Some(&texture_bind_group_layout)],
            immediate_size: 0,
        });
        let debug_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cable debug pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let color_target = Some(wgpu::ColorTargetState {
            format: target.color,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let motion_target = |write_mask| {
            target.motion.then_some(Some(wgpu::ColorTargetState {
                format: gbuffer::VELOCITY_FORMAT,
                blend: None,
                write_mask,
            }))
        };
        // The debug views draw no motion.
        let color_targets = |solid| -> Vec<_> {
            let writes = if solid {
                wgpu::ColorWrites::ALL
            } else {
                wgpu::ColorWrites::empty()
            };
            std::iter::once(color_target.clone())
                .chain(motion_target(writes))
                .collect()
        };
        let clip = [(helio_frame_api::view::CLIP_CONSTANT, 1.0)];
        let constants: &[(&str, f64)] = if target.clipped { &clip } else { &[] };
        // A mesh's vertices, and its copies beside them; the other entries
        // make their own.
        let mesh_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: PackedVertex::STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[PackedVertex::POSITION, PackedVertex::UV0],
            }),
            Some(MeshCopy::LAYOUT),
        ];
        let pipeline = |label, layout, vertex_entry, fragment_entry, solid: bool| {
            let color_targets = color_targets(solid);
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex_entry),
                    compilation_options: Default::default(),
                    buffers: if vertex_entry == "vs_mesh" {
                        &mesh_buffers
                    } else {
                        &[]
                    },
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                // Cables are opaque scene geometry: tested against the scene depth
                // and written to it, so meshes occlude them and later passes
                // (billboards, particles, fog) see them. The diagnostics HUD
                // neither tests nor writes.
                //
                // The feedback pass tests nothing and writes nothing: its
                // guard decides what is visible, and the attachment is the
                // frame's depth only because a pass needs one.
                depth_stencil: Some(if feedback {
                    helio_mats::feedback::depth_stencil_state()
                } else {
                    wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(solid),
                        depth_compare: Some(if solid {
                            helio_core::depth::NEARER_EQUAL
                        } else {
                            wgpu::CompareFunction::Always
                        }),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment_entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    // The feedback pass draws into no target.
                    targets: if feedback { &[] } else { &color_targets },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let fragment = match (feedback, target.motion) {
            (true, _) => "fs_feedback",
            (false, true) => "fs_motion",
            (false, false) => "fs_main",
        };
        let mut io = Io::default();
        let ports = RenderPorts::declare_for(&mut io, role, target.motion);
        Self {
            decls: io.into_ports(),
            io: ports,
            role,
            feedback_layout,
            target,
            ribbon_pipeline: pipeline("GPU cable ribbons", &layout, "vs_ribbon", fragment, true),
            tube_pipeline: pipeline("GPU cable tubes", &layout, "vs_tube", fragment, true),
            mesh_pipeline: pipeline("GPU cable meshes", &layout, "vs_mesh", fragment, true),
            debug_pipeline: (!feedback).then(|| {
                pipeline(
                    "Cable diagnostics view",
                    &debug_layout,
                    "vs_debug",
                    "fs_debug",
                    false,
                )
            }),
            bind_group_layout,
            texture_binding,
            texture_bind_group_layout,
            texture_bind_group: None,
            texture_version: None,
            uniforms: buffer(
                "Cable view uniforms",
                std::mem::size_of::<CableUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            fallback_definitions: buffer(
                "Empty cable definition rows",
                std::mem::size_of::<cables_api::CableDefinitionRow>() as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            settings,
            ribbon_count: 0,
            tube_count: 0,
            meshed_count: 0,
            definition_count: 0,
            rows_live: false,
            debug_mode: 0,
            bind_group: None,
            bound_buffers: None,
        }
    }
}

impl RenderPass for CableRenderPass {
    fn name(&self) -> &'static str {
        match self.role {
            helio_mats::ProgramRole::Shading => "CableRenderPass",
            helio_mats::ProgramRole::Feedback => "CableFeedbackPass",
        }
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.rows_live = scene.holds_rows(CABLE_DEFINITION_SOURCES.name());
        // A cable debug view runs the pass without rows so it can say so (the
        // feedback pass has no debug view).
        self.rows_live
            || (self.role == helio_mats::ProgramRole::Shading && is_cable_view(self.debug_mode))
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    fn debug_views(&self) -> &'static [helio_core::DebugViewDescriptor] {
        match self.role {
            helio_mats::ProgramRole::Shading => DEBUG_VIEWS,
            helio_mats::ProgramRole::Feedback => &[],
        }
    }

    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        "Cables"
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let depth = ctx.ports.view(self.io.depth);
        if self.role == helio_mats::ProgramRole::Feedback {
            // A render the pass does not run in opens no render pass at all.
            if helio_mats::feedback::skips(
                ctx.ports.texture(self.io.depth),
                ctx.ports.try_value(self.io.table).as_deref(),
            ) {
                return None;
            }
            // No target: the frame's depth, read-only (the pass samples it as
            // its guard), is the one attachment a pass needs.
            return Some(wgpu::RenderPassDescriptor {
                label: Some("Cable feedback"),
                color_attachments: &[],
                depth_stencil_attachment: Some(helio_mats::feedback::depth_attachment(depth)),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        let attachments = storage.retain_boxed_slice(
            [self.io.color, self.io.motion]
                .into_iter()
                .flatten()
                .map(|port| {
                    Some(wgpu::RenderPassColorAttachment {
                        view: ctx.ports.view(port),
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })
                })
                .collect(),
        );
        Some(wgpu::RenderPassDescriptor {
            label: Some("Cables"),
            color_attachments: attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.definition_count = definition_count(ctx.rows(self.io.definitions));
        let cables = ctx.try_value(self.io.strands);
        let cables = cables.as_deref();
        self.ribbon_count = cables.map_or(0, |cables| cables.ribbon_count);
        self.tube_count = cables.map_or(0, |cables| cables.tube_count);
        self.meshed_count = cables.map_or(0, |cables| cables.meshed_count);
        let textures_ok = ctx.try_value(self.io.table).is_some();
        let flags = (u32::from(self.rows_live) * FLAG_ROWS_LIVE)
            | (u32::from(textures_ok) * FLAG_TEXTURES_OK)
            | (u32::from(self.debug_mode == CABLE_SOLID_VIEW) * FLAG_SOLID);
        ctx.write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&CableUniforms {
                definition_count: self.definition_count,
                frame: ctx.frame_num as u32,
                flags,
                ribbon_count: self.ribbon_count,
                tube_count: self.tube_count + self.meshed_count,
                moving: u32::from(cables.is_some_and(|cables| cables.moving)),
                viewport: [ctx.width as f32, ctx.height as f32],
            }),
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let feedback = self.role == helio_mats::ProgramRole::Feedback;
        let diagnostics = !feedback && self.debug_mode == CABLE_DIAGNOSTICS_VIEW;
        let nothing = self.definition_count == 0
            || (self.ribbon_count | self.tube_count | self.meshed_count) == 0;
        if !diagnostics && nothing {
            return Ok(());
        }
        // Without the simulation (a graph that leaves it out) there is
        // nothing to draw: the diagnostics view bins no lists.
        let empty = &self.fallback_definitions;
        let cables = ctx.try_value(self.io.strands);
        let (spans, state, strands, span_definitions, copies, draws) = match cables.as_deref() {
            Some(c) => (
                &c.spans,
                &c.state,
                &c.strands,
                &c.span_definitions,
                &c.copies,
                &c.draws[..],
            ),
            None => (empty, empty, empty, empty, empty, &[][..]),
        };
        let definitions = ctx.buffer(self.io.definitions);
        let camera = ctx.camera.clone();
        let key = [
            definitions.clone(),
            camera.clone(),
            strands.clone(),
            spans.clone(),
            state.clone(),
            span_definitions.clone(),
        ];
        if self.bound_buffers.as_ref() != Some(&key) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Cable scene rows"),
                layout: &self.bind_group_layout,
                entries: &[
                    entry(0, &self.uniforms),
                    entry(1, &definitions),
                    entry(2, &camera),
                    entry(3, strands),
                    entry(4, spans),
                    entry(5, state),
                    entry(6, span_definitions),
                ],
            }));
            self.bound_buffers = Some(key);
        }
        if diagnostics {
            let mut pass = ctx
                .render_cmds()
                .ok_or_else(|| helio_core::Error::ResourceNotFound("cable render pass".into()))?;
            let debug_pipeline = self
                .debug_pipeline
                .as_ref()
                .expect("the drawing pass has the diagnostics pipeline");
            pass.set_pipeline(debug_pipeline);
            pass.set_bind_group(0, self.bind_group.as_ref().expect("bind group built"), &[]);
            pass.draw(0..3, 0..1);
            return Ok(());
        }
        let Some(table) = ctx.try_value(self.io.table) else {
            return Ok(());
        };
        let views = table.view_refs();
        let textures = table.bindings(&views);
        let depth = ctx.view(self.io.depth);
        if feedback
            && helio_mats::feedback::skips(
                ctx.texture(self.io.depth).as_ref(),
                Some(&table),
            )
        {
            // Not a render the feedback pass runs in (its cadence, off, or a multiview frame).
            return Ok(());
        }
        let mut pass = ctx
            .render_cmds()
            .ok_or_else(|| helio_core::Error::ResourceNotFound("cable render pass".into()))?;
        let bound = (textures.version, feedback.then(|| depth.clone()));
        if self.texture_version.as_ref() != Some(&bound) || self.texture_bind_group.is_none() {
            let mut entries = Vec::new();
            self.texture_binding.append_bind_group_entries(
                &mut entries,
                0,
                textures.texture_views,
                textures.sampler,
                textures.entries,
                textures.graph_textures,
            );
            if feedback {
                // The demand buffer and the guard's inputs: only the feedback
                // pass records.
                self.texture_binding.append_feedback_bind_group_entries(
                    &mut entries,
                    0,
                    &textures,
                    &depth,
                );
            }
            self.texture_bind_group =
                Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Cable material texture bindings"),
                    layout: &self.texture_bind_group_layout,
                    entries: &entries,
                }));
            self.texture_version = Some(bound);
        }
        if feedback {
            // A fraction of the frame's resolution, each pixel standing for
            // one texel of its block this frame (`helio_mats::feedback`).
            let [x, y, width, height] = helio_mats::feedback::viewport_for(
                self.feedback_layout,
                ctx.width,
                ctx.height,
                textures.feedback_origin,
            );
            pass.set_viewport(x, y, width, height, 0.0, 1.0);
            helio_mats::feedback::note_drawn_at(Some(&table), self.feedback_layout.divisor);
        }
        pass.set_bind_group(0, self.bind_group.as_ref().expect("bind group built"), &[]);
        pass.set_bind_group(
            1,
            self.texture_bind_group
                .as_ref()
                .expect("texture group built"),
            &[],
        );
        if self.ribbon_count > 0 {
            pass.set_pipeline(&self.ribbon_pipeline);
            pass.draw(0..self.settings.segments * 6, 0..self.ribbon_count);
        }
        if self.tube_count > 0 {
            pass.set_pipeline(&self.tube_pipeline);
            let vertices = self.settings.segments * self.settings.tube_sides * 6;
            pass.draw(0..vertices, 0..self.tube_count);
        }
        let (vertices, indices) = (ctx.rows(self.io.vertices), ctx.rows(self.io.indices));
        if let (false, Some(vertices), Some(indices)) = (
            draws.is_empty(),
            vertices.as_ref().map(|handle| handle.buffer.slice(..)),
            indices.as_ref().map(|handle| handle.buffer.slice(..)),
        ) {
            pass.set_pipeline(&self.mesh_pipeline);
            pass.set_vertex_buffer(0, vertices);
            pass.set_vertex_buffer(1, copies.slice(..));
            pass.set_index_buffer(indices, wgpu::IndexFormat::Uint32);
            for draw in draws {
                pass.draw_indexed(draw.indices.clone(), draw.base_vertex, draw.copies.clone());
            }
        }
        Ok(())
    }
}

/// The draw shader as the GPU compiles it, before the texture table's size is
/// fixed: the shared constants spliced in and the prelude (the one `Camera`)
/// prepended, for a pass of `role`.
fn draw_wgsl(settings: CableSettings, role: helio_mats::ProgramRole) -> String {
    let source = include_str!("cables.wgsl").replace("// @common", &common_wgsl(settings));
    let source = match role {
        // The drawing pass records nothing (`helio_mats::without_texture_demand`).
        helio_mats::ProgramRole::Shading => helio_mats::without_texture_demand(&source),
        helio_mats::ProgramRole::Feedback => helio_mats::inline_texture_demand(&source),
    };
    helio_core::shader::resolve_with(&source, &[gbuffer::MOTION_SNIPPET]).into_owned()
}

/// [`draw_wgsl`] for a device's texture table.
fn cable_shader_source(
    binding: helio_mats::MaterialBindingConfig,
    settings: CableSettings,
    role: helio_mats::ProgramRole,
) -> String {
    binding.lower_scene_texture_table(&draw_wgsl(settings, role))
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_mats::{MaterialBindingConfig, MaterialBindingMode, ProgramRole};

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("the shader parses: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("the shader validates");
    }

    #[test]
    fn the_uniform_block_matches_its_wgsl_layout() {
        // Six words, then the viewport at offset 24.
        assert_eq!(std::mem::size_of::<CableUniforms>(), 32);
    }

    #[test]
    fn the_draw_shader_validates_as_compiled() {
        // Every quality's shader, in both roles.
        for (segments, tube_sides) in [(16, 6), (24, 8), (32, 12), (48, 16)] {
            for role in [ProgramRole::Shading, ProgramRole::Feedback] {
                let binding = MaterialBindingConfig {
                    mode: MaterialBindingMode::BindingArray,
                    max_textures: 4,
                };
                validate(&cable_shader_source(
                    binding,
                    CableSettings {
                        segments,
                        tube_sides,
                        ..CableSettings::default()
                    },
                    role,
                ));
            }
        }
    }

    /// Both roles, for a device with texture binding arrays and for one with
    /// WebGPU's expanded bindings.
    #[test]
    fn both_programs_validate_in_both_tiers() {
        for mode in [
            MaterialBindingMode::BindingArray,
            MaterialBindingMode::Expanded,
        ] {
            let binding = MaterialBindingConfig {
                mode,
                max_textures: 4,
            };
            for role in [ProgramRole::Shading, ProgramRole::Feedback] {
                validate(&cable_shader_source(
                    binding,
                    CableSettings::default(),
                    role,
                ));
            }
        }
    }

    /// `cables.wgsl` reads the definition by word.
    #[test]
    fn the_shader_reads_the_cutoff_where_the_row_holds_it() {
        let word = std::mem::offset_of!(cables_api::CableDefinitionRow, alpha_cutoff) / 4;
        let read = format!("out.alpha_cutoff = fword(definition_words[definition + {word}u]);");
        assert!(include_str!("cables.wgsl").contains(&read), "{read}");
    }
}
