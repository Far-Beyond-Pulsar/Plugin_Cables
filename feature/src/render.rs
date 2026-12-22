use std::sync::Arc;

use cables_api::{CABLE_DEFINITIONS, CABLE_SPANS, CableSpans, MAX_BUNDLE_LANES};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};

use crate::CableSettings;

/// Definition rows the draw searches (the join's packed capacity).
const MAX_DEFINITIONS: u32 = 256;
/// Instances a list starts with; it grows to the host's most
/// ([`CableSettings::max_strands`]): a pair with a bundle adds one instance
/// per lane. Past that the rest are dropped and reported once.
const MIN_INSTANCES: usize = 256;
/// Words per instance record: from (3), lane, to (3), id.
const INSTANCE_WORDS: u32 = 8;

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
    tube_count: u32,
    _pad: u32,
    viewport: [f32; 2],
}

/// One instance: `from`, `lane`, `to`, `id`.
type Instance = [u32; INSTANCE_WORDS as usize];

fn instance(from: [f32; 3], to: [f32; 3], lane: u32, id: u32) -> Instance {
    [
        from[0].to_bits(),
        from[1].to_bits(),
        from[2].to_bits(),
        lane,
        to[0].to_bits(),
        to[1].to_bits(),
        to[2].to_bits(),
        id,
    ]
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
         tube_count: u32, _pad: u32, viewport: vec2<f32>,\n\
         }};\n\
         const FLAG_ROWS_LIVE: u32 = {FLAG_ROWS_LIVE}u;\n\
         const FLAG_TEXTURES_OK: u32 = {FLAG_TEXTURES_OK}u;\n\
         const FLAG_SOLID: u32 = {FLAG_SOLID}u;\n\
         const DEFINITION_WORDS: u32 = {}u;\n\
         const INSTANCE_WORDS: u32 = {INSTANCE_WORDS}u;\n\
         const BUNDLE_LANES: u32 = {MAX_BUNDLE_LANES}u;\n\
         const SEGMENTS: u32 = {segments}u;\n\
         const TUBE_SIDES: u32 = {tube_sides}u;\n\
         const TAU: f32 = 6.283185307179586;\n\
         fn fword(word: u32) -> f32 {{ return bitcast<f32>(word); }}\n",
        std::mem::size_of::<cables_api::CableDefinitionRow>() / 4,
    )
}

fn is_cable_view(mode: u32) -> bool {
    mode == CABLE_DIAGNOSTICS_VIEW || mode == CABLE_SOLID_VIEW
}

/// A growable GPU list of instance records.
struct InstanceList {
    label: &'static str,
    buffer: wgpu::Buffer,
    capacity: usize,
}

impl InstanceList {
    fn new(device: &wgpu::Device, label: &'static str, capacity: usize) -> Self {
        Self {
            label,
            buffer: Self::allocate(device, label, capacity),
            capacity,
        }
    }

    fn allocate(device: &wgpu::Device, label: &'static str, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (capacity * std::mem::size_of::<Instance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Room for `count` records; true when the buffer was replaced (the
    /// bind group must be rebuilt).
    fn reserve(&mut self, device: &wgpu::Device, count: usize) -> bool {
        if count <= self.capacity {
            return false;
        }
        self.capacity = count.next_power_of_two();
        self.buffer = Self::allocate(device, self.label, self.capacity);
        true
    }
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

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Draws the frame's cables: the spans the host published
/// ([`CABLE_SPANS`]) as camera-facing ribbons and 3D tubes, each looking up
/// its definition row by ID.
pub struct CableRenderPass {
    /// What the pass is for: drawing the cables, or the texture feedback pass
    /// that re-draws them at a reduced resolution to note which images they
    /// read ([`Self::feedback`], `helio_mats::feedback`).
    role: helio_mats::ProgramRole,
    /// The feedback pass's resolution (`helio_mats::FeedbackLayout`, the table's).
    feedback_layout: helio_mats::FeedbackLayout,
    ribbon_pipeline: wgpu::RenderPipeline,
    tube_pipeline: wgpu::RenderPipeline,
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
    ribbons: InstanceList,
    tubes: InstanceList,
    /// The spans the lists were last built from.
    uploaded: Option<Arc<CableSpans>>,
    settings: CableSettings,
    overflow_reported: bool,
    ribbon_count: u32,
    tube_count: u32,
    definition_count: u32,
    rows_live: bool,
    debug_mode: u32,
    bind_group: Option<wgpu::BindGroup>,
    bound_buffers: Option<[wgpu::Buffer; 4]>,
}

impl CableRenderPass {
    pub fn new(
        device: &wgpu::Device,
        texture_binding: helio_mats::MaterialBindingConfig,
        color_format: wgpu::TextureFormat,
        settings: CableSettings,
    ) -> Self {
        Self::build(
            device,
            texture_binding,
            color_format,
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
        color_format: wgpu::TextureFormat,
        settings: CableSettings,
        layout: helio_mats::FeedbackLayout,
    ) -> Self {
        Self::build(
            device,
            texture_binding,
            color_format,
            settings,
            helio_mats::ProgramRole::Feedback,
            layout,
        )
    }

    fn build(
        device: &wgpu::Device,
        texture_binding: helio_mats::MaterialBindingConfig,
        color_format: wgpu::TextureFormat,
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
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if feedback {
                "GPU cable feedback"
            } else {
                "GPU cable vertex generation"
            }),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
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
        let color_targets = [Some(wgpu::ColorTargetState {
            format: color_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let pipeline = |label, layout, vertex_entry, fragment_entry, solid: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex_entry),
                    compilation_options: Default::default(),
                    buffers: &[],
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
                    compilation_options: Default::default(),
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
        let fragment = if feedback { "fs_feedback" } else { "fs_main" };
        Self {
            role,
            feedback_layout,
            ribbon_pipeline: pipeline("GPU cable ribbons", &layout, "vs_ribbon", fragment, true),
            tube_pipeline: pipeline("GPU cable tubes", &layout, "vs_tube", fragment, true),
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
            ribbons: InstanceList::new(device, "Cable ribbon instances", MIN_INSTANCES),
            tubes: InstanceList::new(device, "Cable tube instances", MIN_INSTANCES),
            uploaded: None,
            settings,
            overflow_reported: false,
            ribbon_count: 0,
            tube_count: 0,
            definition_count: 0,
            rows_live: false,
            debug_mode: 0,
            bind_group: None,
            bound_buffers: None,
        }
    }

    /// Rebuild both instance lists from `spans` and upload them.
    fn upload(&mut self, ctx: &PrepareContext, spans: &CableSpans) {
        let mut ribbons: Vec<Instance> = Vec::new();
        let mut tubes: Vec<Instance> = Vec::new();
        let mut dropped = false;
        let most = self.settings.max_strands;
        for span in &spans.0 {
            if span.tube {
                for lane in 0..span.lanes.clamp(1, MAX_BUNDLE_LANES) {
                    if tubes.len() >= most {
                        dropped = true;
                        break;
                    }
                    tubes.push(instance(span.from, span.to, lane, span.id));
                }
            } else if ribbons.len() < most {
                ribbons.push(instance(span.from, span.to, 0, span.id));
            } else {
                dropped = true;
            }
        }
        if dropped && !self.overflow_reported {
            self.overflow_reported = true;
            tracing::warn!("cables: more than {most} strands in a list; the rest are not drawn");
        }
        let mut grew = self.ribbons.reserve(ctx.device, ribbons.len());
        grew |= self.tubes.reserve(ctx.device, tubes.len());
        if grew {
            self.bound_buffers = None;
        }
        if !ribbons.is_empty() {
            ctx.write_buffer(&self.ribbons.buffer, 0, bytemuck::cast_slice(&ribbons));
        }
        if !tubes.is_empty() {
            ctx.write_buffer(&self.tubes.buffer, 0, bytemuck::cast_slice(&tubes));
        }
        self.ribbon_count = ribbons.len() as u32;
        self.tube_count = tubes.len() as u32;
    }
}

impl RenderPass for CableRenderPass {
    fn name(&self) -> &'static str {
        match self.role {
            helio_mats::ProgramRole::Shading => "CableRenderPass",
            helio_mats::ProgramRole::Feedback => "CableFeedbackPass",
        }
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        &["cable_definitions"]
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.rows_live = scene.holds_rows("cable_definition_sources");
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

    fn reads(&self) -> &'static [&'static str] {
        match self.role {
            helio_mats::ProgramRole::Shading => &[
                helio_frame_api::color::SCENE_COLOR,
                helio_frame_api::gbuffer::DEPTH,
            ],
            // The frame's depth, final at the feedback slot; no colour.
            helio_mats::ProgramRole::Feedback => &[helio_frame_api::gbuffer::DEPTH],
        }
    }

    fn writes(&self) -> &'static [&'static str] {
        match self.role {
            helio_mats::ProgramRole::Shading => &[
                helio_frame_api::color::SCENE_COLOR,
                helio_frame_api::gbuffer::DEPTH,
            ],
            // The feedback pass writes nothing the frame holds.
            helio_mats::ProgramRole::Feedback => &[],
        }
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        if self.role == helio_mats::ProgramRole::Shading {
            builder.read(helio_frame_api::color::SCENE_COLOR);
        }
        builder.read(helio_mats::MATERIAL_TEXTURES);
        builder.read("cable_definitions");
    }

    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        target: &'a wgpu::TextureView,
        depth: &'a wgpu::TextureView,
        resources: &'a helio_core::ResourceRegistry<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if self.role == helio_mats::ProgramRole::Feedback {
            // A render the pass does not run in opens no render pass at all.
            if helio_mats::feedback::skips(resources) {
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
        let scene_color = resources
            .get(helio_core::ResourceKey::new(
                helio_frame_api::color::SCENE_COLOR,
            ))
            .unwrap_or(target);
        let attachments =
            storage.retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: scene_color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Cable overlay"),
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
        self.definition_count = ctx
            .scene_buffers
            .get(CABLE_DEFINITIONS.key())
            .map_or(0, |h| {
                (h.buffer.size() / std::mem::size_of::<cables_api::CableDefinitionRow>() as u64)
                    .min(u64::from(MAX_DEFINITIONS)) as u32
            });

        // The publisher replaces the payload only when it changed, so an
        // unchanged pointer means unchanged lists.
        let spans = ctx.scene_buffers.payload(&CABLE_SPANS);
        let changed = match (&self.uploaded, &spans) {
            (Some(old), Some(new)) => !Arc::ptr_eq(old, new),
            (None, None) => false,
            _ => true,
        };
        if changed {
            match &spans {
                Some(spans) => self.upload(ctx, spans),
                None => {
                    self.ribbon_count = 0;
                    self.tube_count = 0;
                }
            }
            self.uploaded = spans;
        }

        let textures_ok = ctx
            .registry
            .get::<helio_mats::MaterialTextureBindings<'_>>(helio_mats::material_textures())
            .is_some();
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
                tube_count: self.tube_count,
                _pad: 0,
                viewport: [ctx.width as f32, ctx.height as f32],
            }),
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let feedback = self.role == helio_mats::ProgramRole::Feedback;
        let diagnostics = !feedback && self.debug_mode == CABLE_DIAGNOSTICS_VIEW;
        let nothing = self.definition_count == 0 || (self.ribbon_count | self.tube_count) == 0;
        if !diagnostics && nothing {
            return Ok(());
        }
        let definitions = ctx
            .scene_buffers
            .get(CABLE_DEFINITIONS.key())
            .map(|handle| &handle.buffer)
            .unwrap_or(&self.fallback_definitions);
        let key = [
            definitions.clone(),
            ctx.camera.clone(),
            self.ribbons.buffer.clone(),
            self.tubes.buffer.clone(),
        ];
        if self.bound_buffers.as_ref() != Some(&key) {
            self.bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Cable scene rows"),
                layout: &self.bind_group_layout,
                entries: &[
                    entry(0, &self.uniforms),
                    entry(1, definitions),
                    entry(2, ctx.camera),
                    entry(3, &self.ribbons.buffer),
                    entry(4, &self.tubes.buffer),
                ],
            }));
            self.bound_buffers = Some(key);
        }
        if diagnostics {
            let mut pass = ctx.render_cmds().ok_or_else(|| {
                helio_core::Error::ResourceNotFound("cable overlay render pass".into())
            })?;
            let debug_pipeline = self
                .debug_pipeline
                .as_ref()
                .expect("the drawing pass has the diagnostics pipeline");
            pass.set_pipeline(debug_pipeline);
            pass.set_bind_group(0, self.bind_group.as_ref().expect("bind group built"), &[]);
            pass.draw(0..3, 0..1);
            return Ok(());
        }
        let textures = ctx
            .registry
            .get::<helio_mats::MaterialTextureBindings<'_>>(helio_mats::material_textures());
        let Some(textures) = textures else {
            return Ok(());
        };
        if feedback && helio_mats::feedback::skips(ctx.registry) {
            // Not a render the feedback pass runs in (its cadence, off, or a multiview frame).
            return Ok(());
        }
        let mut pass = ctx.render_cmds().ok_or_else(|| {
            helio_core::Error::ResourceNotFound("cable overlay render pass".into())
        })?;
        let bound = (textures.version, feedback.then(|| ctx.depth.clone()));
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
                    ctx.depth,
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
            helio_mats::feedback::note_drawn_at(ctx.registry, self.feedback_layout.divisor);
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
    helio_core::shader::resolve(&source).into_owned()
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
        // five counters, a pad, then the viewport at offset 24.
        assert_eq!(std::mem::size_of::<CableUniforms>(), 32);
    }

    #[test]
    fn an_instance_is_eight_words() {
        assert_eq!(std::mem::size_of::<Instance>(), INSTANCE_WORDS as usize * 4);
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

    /// How many pixels of a 64 by 64 target a ribbon across the view covers,
    /// for a tint of `alpha` and a definition cut out at `cutoff`. Draws with
    /// the pass's own pipeline and bind group layouts; no texture (slot
    /// `u32::MAX`), so the tint's alpha is the texel's.
    fn ribbon_pixels(alpha: f32, cutoff: f32) -> usize {
        const SIZE: u32 = 64;
        let gpu = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(gpu.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("GPU adapter required");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("GPU device");
        let binding = MaterialBindingConfig {
            mode: MaterialBindingMode::Expanded,
            max_textures: 1,
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let pass = CableRenderPass::new(&device, binding, format, CableSettings::default());

        let filled = |bytes: &[u8], usage| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes.len() as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytes);
            buffer
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let uniform = wgpu::BufferUsages::UNIFORM;
        let definition = cables_api::CableDefinitionRow {
            id: 7,
            enabled: 1,
            bundle_count: 1,
            radius: 0.5,
            texture_slot: u32::MAX,
            color_rgba8: u32::from_le_bytes([255, 255, 255, (alpha * 255.0).round() as u8]),
            alpha_cutoff: cutoff,
            ..Default::default()
        };
        let definitions = filled(bytemuck::bytes_of(&definition), storage);
        let ribbon = instance([-0.9, 0.0, 0.5], [0.9, 0.0, 0.5], 0, definition.id);
        let ribbons = filled(bytemuck::cast_slice(&[ribbon]), storage);
        let tubes = filled(bytemuck::cast_slice(&[ribbon]), storage);
        // World space is clip space: the ribbon lies in the z = 0.5 plane.
        const IDENTITY: [f32; 16] = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let camera = helio_core::GpuCameraUniforms {
            view: IDENTITY,
            view_proj: IDENTITY,
            ..bytemuck::Zeroable::zeroed()
        };
        let camera = filled(bytemuck::bytes_of(&camera), uniform);
        let uniforms = CableUniforms {
            definition_count: 1,
            frame: 0,
            flags: 0,
            ribbon_count: 1,
            tube_count: 0,
            _pad: 0,
            viewport: [SIZE as f32; 2],
        };
        let uniforms = filled(bytemuck::bytes_of(&uniforms), uniform);
        let rows = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pass.bind_group_layout,
            entries: &[
                entry(0, &uniforms),
                entry(1, &definitions),
                entry(2, &camera),
                entry(3, &ribbons),
                entry(4, &tubes),
            ],
        });
        let target = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let image = view(&target(format, wgpu::TextureUsages::TEXTURE_BINDING));
        let sampler = device.create_sampler(&Default::default());
        let table_words = filled(&[0; 16], storage);
        let views = [&image];
        let mut entries = Vec::new();
        binding.append_bind_group_entries(
            &mut entries,
            0,
            &views,
            &sampler,
            &table_words,
            &table_words,
        );
        let textures = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pass.texture_bind_group_layout,
            entries: &entries,
        });
        let color = target(format, attachment | wgpu::TextureUsages::COPY_SRC);
        let depth = target(wgpu::TextureFormat::Depth32Float, attachment);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(SIZE * SIZE * 4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut draw = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view(&color),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view(&depth),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            draw.set_pipeline(&pass.ribbon_pipeline);
            draw.set_bind_group(0, &rows, &[]);
            draw.set_bind_group(1, &textures, &[]);
            draw.draw(0..pass.settings.segments * 6, 0..1);
        }
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIZE * 4),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .expect("mapped readback");
        mapped.chunks_exact(4).filter(|pixel| pixel[0] != 0).count()
    }

    /// The definition's cutoff decides what is drawn: the same tint is drawn
    /// under a lower cutoff and cut out under a higher one. The ribbon is 1.8
    /// by 1 of a 2 by 2 view, so it covers 0.45 of the 4096 pixels.
    /// Requires a GPU adapter; absence is a failure, never a silent pass.
    #[test]
    fn a_ribbon_is_cut_out_at_its_definitions_alpha() {
        let covered = ribbon_pixels(0.4, 0.3);
        assert!(
            (1600..=2100).contains(&covered),
            "{covered} pixels under a lower cutoff"
        );
        assert_eq!(
            ribbon_pixels(0.4, 0.5),
            0,
            "an alpha under the cutoff is cut out"
        );
        assert_eq!(
            ribbon_pixels(0.6, 0.5),
            covered,
            "the default cutoff draws 0.6"
        );
        assert_eq!(
            ribbon_pixels(1.0, 1.0),
            covered,
            "an opaque tint is always drawn"
        );
    }

    /// `cables.wgsl` reads the definition by word.
    #[test]
    fn the_shader_reads_the_cutoff_where_the_row_holds_it() {
        let word = std::mem::offset_of!(cables_api::CableDefinitionRow, alpha_cutoff) / 4;
        let read = format!("out.alpha_cutoff = fword(definition_words[definition + {word}u]);");
        assert!(include_str!("cables.wgsl").contains(&read), "{read}");
    }
}
