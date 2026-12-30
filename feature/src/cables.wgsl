enable wgpu_binding_array;
//!use helio_prelude
//!use frame_motion
//!use texture_demand
//!use scene_texture_table
//!use texture_feedback

@group(0) @binding(0) var<uniform> u: CableUniforms;
@group(0) @binding(1) var<storage, read> definition_words: array<u32>;
@group(0) @binding(2) var<uniform> camera: Camera;
// The drawn strands, the ribbons before the tubes, those made of a mesh last: which span, and which
// lane of its bundle.
@group(0) @binding(3) var<storage, read> strands: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> spans: array<Span>;
@group(0) @binding(5) var<storage, read> state: array<vec4<u32>>;
// Each cable's definition row (`cables_resolve.wgsl`), by span.
@group(0) @binding(6) var<storage, read> span_definitions: array<u32>;
//!declare scene_texture_table(1, 0)
// The feedback pass's (`CableRenderPass::feedback`; the drawing program drops
// these three, `helio_mats::without_texture_demand`): the mip each table slot is
// read at this frame (`texture_demand.wgsl`), the frame's depth and which texel
// of each block this frame samples (`texture_feedback.wgsl`).
//!declare texture_demand(1, 0)
//!declare texture_feedback(1, 0)

// @common

// Whether the view cuts what lies past the camera's clip plane.
override HELIO_VIEW_CLIP: bool = false;

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) texture_index: u32,
    @location(3) @interpolate(flat) alpha_cutoff: f32,
    // In the frame's space, and last frame's clip space.
    @location(4) world: vec3<f32>,
    @location(5) before: vec4<f32>,
};

// One cable strand: its cable and which strand of a bundle it is.
struct Strand {
    span: Span,
    // The span's row.
    row: u32,
    lane: u32,
};

fn ribbon_strand(i: u32) -> Strand {
    let row = strands[i];
    return Strand(spans[row.x], row.x, row.y);
}

fn tube_strand(i: u32) -> Strand {
    return ribbon_strand(u.ribbon_count + i);
}

// Point `i` of a cable, from its end `start`: `points` is where in its state
// they start.
fn state_point(points: u32, i: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(state[points + i].xyz);
}

struct PathPoint {
    at: vec3<f32>,
    // Along the cable; its length is that of a link.
    along: vec3<f32>,
};

// The smooth curve through a cable's points (Catmull-Rom) at `t` of the way.
// Past the ends the curve goes on as the parabola of the last three points,
// so a cable at rest is drawn as exactly its parabola.
fn path(points: u32, t: f32) -> PathPoint {
    let link = min(u32(t * f32(LINKS)), LINKS - 1u);
    let f = t * f32(LINKS) - f32(link);
    let b = state_point(points, link);
    let c = state_point(points, link + 1u);
    var a: vec3<f32>;
    var d: vec3<f32>;
    if (link > 0u) { a = state_point(points, link - 1u); }
    if (link + 1u < LINKS) { d = state_point(points, link + 2u); }
    if (link == 0u) { a = 3.0 * (b - c) + d; }
    if (link + 1u == LINKS) { d = 3.0 * (c - b) + a; }
    let leave = (c - a) * 0.5;
    let arrive = (d - b) * 0.5;
    let square = 3.0 * (c - b) - 2.0 * leave - arrive;
    let cube = 2.0 * (b - c) + leave + arrive;
    var out: PathPoint;
    out.at = b + f * (leave + f * (square + f * cube));
    out.along = leave + f * (2.0 * square + f * 3.0 * cube);
    return out;
}

fn sample_cable_texture(texture_index: u32, uv: vec2<f32>) -> vec4<f32> {
    return scene_texture_sample_level(texture_index, uv, 0.0);
}

fn dead_vertex() -> VertexOut {
    var out: VertexOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0);
    out.uv = vec2<f32>(0.0);
    out.texture_index = 0xffffffffu;
    out.alpha_cutoff = 1.0;
    out.world = vec3<f32>(0.0);
    out.before = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return out;
}

// A place along a strand, and the directions its surface is built in.
struct Station {
    // The strand's line there, and where it was drawn last frame.
    at: vec3<f32>,
    before: vec3<f32>,
    along: vec3<f32>,
    // Around the strand: sideways, and across that and the strand (downwards,
    // on one that hangs).
    side: vec3<f32>,
    down: vec3<f32>,
    // Metres from the cable's start, on the straight line between its ends.
    distance: f32,
};

// Station `t` of the way along a strand of the definition at `definition`,
// a bundle's lane set off to its place when `bundled`.
fn station_at(strand: Strand, definition: u32, t: f32, bundled: bool) -> Station {
    let chord = strand.span.end - strand.span.start;
    let straight = normalize(chord + vec3<f32>(0.00001, 0.0, 0.0));
    let base = strand.span.slot * STATE_VECS;
    let point = path(base + STATE_POSITIONS, t);
    var out: Station;
    out.along = normalize(point.along + straight * 1e-6);
    out.distance = t * length(chord);
    // The frame follows the curve around one sideways axis, the whole
    // cable's, so it does not twist along the way. The cable hangs in the
    // plane that axis stands on, so the two are never close to parallel
    // unless the wind turns the cable out of it.
    let reference = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(straight.y) > 0.9);
    let sideways = normalize(cross(straight, reference));
    out.down = normalize(cross(out.along, sideways) + reference * 1e-6);
    out.side = cross(out.down, out.along);
    var offset = vec3<f32>(0.0);
    if (bundled) {
        let spacing = fword(definition_words[definition + 5u]);
        let lanes = clamp(definition_words[definition + 3u], 1u, BUNDLE_LANES);
        let across = u32(ceil(sqrt(f32(lanes))));
        let place = vec2<f32>(f32(strand.lane % across), f32(strand.lane / across));
        let set_off = (place - (f32(across) - 1.0) * 0.5) * spacing;
        offset = out.side * set_off.x + out.down * set_off.y;
    }
    out.at = strand.span.start + point.at + offset;
    // Where the same point was drawn last frame. Its offset from the cable's
    // line is taken as this frame's: a cable turns little in a frame.
    out.before = out.at;
    if (u.moving != 0u) {
        let start_moved = bitcast<vec3<f32>>(state[base + 2u].xyz);
        out.before = strand.span.start - start_moved + path(base + STATE_DRAWN, t).at + offset;
    }
    return out;
}

// The strand's definition, or 0xffffffff when it draws nothing.
fn strand_definition(strand: Strand, bundled: bool) -> u32 {
    let definition = span_definitions[strand.row];
    if (definition == 0xffffffffu) { return definition; }
    let lanes = select(1u, clamp(definition_words[definition + 3u], 1u, BUNDLE_LANES), bundled);
    return select(definition, 0xffffffffu, strand.lane >= lanes);
}

// The surface point `offset` from a station's line.
fn emit(station: Station, definition: u32, offset: vec3<f32>, uv: vec2<f32>) -> VertexOut {
    var out: VertexOut;
    out.world = station.at + offset;
    out.clip = camera.view_proj * vec4<f32>(out.world, 1.0);
    out.before = camera.prev_view_proj * vec4<f32>(station.before + offset, 1.0);
    out.color = unpack4x8unorm(definition_words[definition + 14u]);
    out.uv = uv;
    out.texture_index = definition_words[definition + 13u];
    out.alpha_cutoff = fword(definition_words[definition + 15u]);
    return out;
}

// Corner `corner` of a segment's quad: how far along the strand, and which
// side of the quad (-1 or 1).
fn quad(segment: u32, corner: u32) -> vec2<f32> {
    let next = corner == 1u || corner == 2u || corner == 4u;
    let t = min(f32(segment + u32(next)) / f32(SEGMENTS), 1.0);
    return vec2<f32>(t, select(-1.0, 1.0, corner == 2u || corner == 4u || corner == 5u));
}

fn cable_radius(definition: u32) -> f32 {
    return max(fword(definition_words[definition + 4u]), 0.001);
}

@vertex
fn vs_ribbon(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOut {
    let strand = ribbon_strand(instance);
    let definition = strand_definition(strand, false);
    if (definition == 0xffffffffu) { return dead_vertex(); }
    let corner = quad(vertex / 6u, vertex % 6u);
    let station = station_at(strand, definition, corner.x, false);
    // Camera-facing: the width runs perpendicular to both the cable and the
    // view direction. Edge-on (cable along the view axis) the ribbon has no
    // visible width, so fall back to the camera's right axis, never a NaN.
    let view_back = vec3<f32>(camera.view[0][2], camera.view[1][2], camera.view[2][2]);
    let facing = cross(station.along, view_back);
    var across = normalize(vec3<f32>(camera.view[0][0], camera.view[1][0], camera.view[2][0]));
    if (dot(facing, facing) > 1e-8) { across = normalize(facing); }
    return emit(station, definition, across * (corner.y * cable_radius(definition)),
        vec2<f32>(station.distance, corner.y * 0.5 + 0.5));
}

@vertex
fn vs_tube(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOut {
    let strand = tube_strand(instance);
    let definition = strand_definition(strand, true);
    if (definition == 0xffffffffu) { return dead_vertex(); }
    let corner = quad(vertex / (TUBE_SIDES * 6u), vertex % 6u);
    let station = station_at(strand, definition, corner.x, true);
    let edge = ((vertex / 6u) % TUBE_SIDES + u32(corner.y > 0.0)) % TUBE_SIDES;
    let angle = TAU * f32(edge) / f32(TUBE_SIDES);
    let around = station.side * cos(angle) + station.down * sin(angle);
    return emit(station, definition, around * cable_radius(definition),
        vec2<f32>(station.distance, corner.y * 0.5 + 0.5));
}

// A vertex of a mesh a cable is made of, and which copy of it (`MeshCopy`):
// strand, copy, copies, the mesh's axis along the cable; where the mesh
// begins on that axis, its length there, its scale.
struct MeshIn {
    @location(0) position: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(6) mesh_copy: vec4<u32>,
    @location(7) fit: vec4<f32>,
};

@vertex
fn vs_mesh(in: MeshIn) -> VertexOut {
    let strand = tube_strand(in.mesh_copy.x);
    let definition = strand_definition(strand, true);
    if (definition == 0xffffffffu) { return dead_vertex(); }
    // The mesh turned so that its axis runs along the cable and what was up
    // in it (its z, for one modelled along y) stays up: a rotation, whichever
    // the axis, so its triangles keep their sides.
    let p = in.position;
    var turned = vec3<f32>(-p.x, p.y, p.z);
    if (in.mesh_copy.w == 0u) { turned = vec3<f32>(p.z, p.y, p.x); }
    if (in.mesh_copy.w == 1u) { turned = vec3<f32>(p.x, p.z, p.y); }
    let within = clamp((turned.z - in.fit.x) / in.fit.y, 0.0, 1.0);
    let t = (f32(in.mesh_copy.y) + within) / f32(in.mesh_copy.z);
    let station = station_at(strand, definition, t, true);
    let offset = (station.side * turned.x - station.down * turned.y) * in.fit.z;
    return emit(station, definition, offset, in.uv);
}

// ── Debug views ─────────────────────────────────────────────────────────────
// "Cable Solid" (flag FLAG_SOLID) paints the generated geometry flat magenta,
// separating geometry problems from surface/texture problems. "Cable
// Diagnostics" draws a HUD of what each stage found, a cross at every cable
// end and straight lines along the first cables.

struct Projected {
    px: vec2<f32>,
    visible: bool,
};

fn project(world: vec3<f32>) -> Projected {
    let clip = camera.view_proj * vec4<f32>(world, 1.0);
    var out: Projected;
    out.visible = clip.w > 0.0001;
    let ndc = clip.xy / max(clip.w, 0.0001);
    out.px = vec2<f32>((ndc.x * 0.5 + 0.5) * u.viewport.x, (0.5 - ndc.y * 0.5) * u.viewport.y);
    return out;
}

fn segment_distance(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let len2 = max(dot(ab, ab), 1e-4);
    let t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
    return length(p - (a + ab * t));
}

@vertex
fn vs_debug(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn bar(px: vec2<f32>, row: u32, value: u32, color: vec3<f32>) -> vec4<f32> {
    let y0 = 16.0 + f32(row) * 24.0;
    if (px.y < y0 || px.y >= y0 + 18.0) { return vec4<f32>(0.0); }
    let x = px.x - 16.0;
    if (x < 0.0) { return vec4<f32>(0.0); }
    if (x < f32(min(value, 128u)) * 4.0) { return vec4<f32>(color, 1.0); }
    // A faint tick every 8 units so counts can be read off the bar.
    if (u32(x) % 32u == 0u) { return vec4<f32>(1.0, 1.0, 1.0, 0.35); }
    return vec4<f32>(0.0);
}

fn cross_hit(px: vec2<f32>, at: Projected) -> bool {
    if (!at.visible) { return false; }
    let d = abs(px - at.px);
    return (d.x < 12.0 && d.y < 2.0) || (d.y < 12.0 && d.x < 2.0);
}

@fragment
fn fs_debug(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let px = frag.xy;
    var color = vec4<f32>(0.0);

    // HUD: one bar per stage; length is the count (4 px per unit, 128 max).
    if (px.x < 16.0 + 128.0 * 4.0 + 8.0 && px.y < 16.0 + 13.0 * 24.0) {
        color = vec4<f32>(0.0, 0.0, 0.0, 0.45);
        var enabled = 0u;
        for (var d = 0u; d < u.definition_count; d++) {
            if (definition_words[d * DEFINITION_WORDS + 1u] != 0u) { enabled++; }
        }
        // Raw definition buffer: how many rows it holds, how many carry any
        // data (scanning up to 1024 rows), and the first such row's words.
        let total_rows = arrayLength(&definition_words) / DEFINITION_WORDS;
        var nonzero_rows = 0u;
        var first_row = 0xffffffffu;
        for (var d = 0u; d < min(total_rows, 1024u); d++) {
            var any_data = false;
            for (var w = 0u; w < DEFINITION_WORDS; w++) {
                if (definition_words[d * DEFINITION_WORDS + w] != 0u) { any_data = true; }
            }
            if (any_data) {
                nonzero_rows++;
                if (first_row == 0xffffffffu) { first_row = d; }
            }
        }
        let first_base = select(0u, first_row * DEFINITION_WORDS, first_row != 0xffffffffu);
        let rows_live = u.flags & FLAG_ROWS_LIVE;
        let textures_ok = (u.flags & FLAG_TEXTURES_OK) >> 1u;
        var layers: array<vec4<f32>, 13>;
        layers[0] = bar(px, 0u, rows_live * 128u, vec3<f32>(0.2, 0.9, 0.2));         // definition sources hold rows
        layers[1] = bar(px, 1u, textures_ok * 128u, vec3<f32>(0.9, 0.9, 0.9));       // material texture table present
        layers[2] = bar(px, 2u, u.ribbon_count, vec3<f32>(1.0, 0.6, 0.1));           // ribbon strands published
        layers[3] = bar(px, 3u, u.tube_count, vec3<f32>(1.0, 0.2, 0.9));             // tube strands published
        layers[4] = bar(px, 4u, enabled, vec3<f32>(0.4, 0.9, 1.0));                  // enabled definitions packed
        layers[5] = bar(px, 5u, u.definition_count, vec3<f32>(0.5, 0.5, 0.9));       // definition rows considered
        layers[6] = bar(px, 6u, total_rows, vec3<f32>(0.8, 0.8, 0.8));               // rows in the definition buffer
        layers[7] = bar(px, 7u, nonzero_rows, vec3<f32>(1.0, 0.5, 0.5));             // ... holding any data
        layers[8] = bar(px, 8u, select(0u, first_row, first_row != 0xffffffffu), vec3<f32>(0.6, 1.0, 0.6)); // first such row's index
        layers[9] = bar(px, 9u, definition_words[first_base], vec3<f32>(1.0, 1.0, 1.0));       // word 0: id (expect 1)
        layers[10] = bar(px, 10u, definition_words[first_base + 1u], vec3<f32>(1.0, 1.0, 1.0)); // word 1: enabled (expect 1)
        layers[11] = bar(px, 11u, definition_words[first_base + 2u], vec3<f32>(1.0, 1.0, 1.0)); // word 2: mode (0 = 2D, 1 = 3D)
        layers[12] = bar(px, 12u, definition_words[first_base + 3u], vec3<f32>(1.0, 1.0, 1.0)); // word 3: bundle count (expect 1)
        for (var k = 0u; k < 13u; k++) {
            if (layers[k].a > 0.0) { color = vec4<f32>(mix(color.rgb, layers[k].rgb, layers[k].a), max(color.a, 0.9)); }
        }
    }

    // The first strands of each list: a cross at both ends and a straight
    // screen-space line (ribbon yellow, tube magenta), whatever the geometry does.
    for (var i = 0u; i < min(u.ribbon_count, 16u); i++) {
        let s = ribbon_strand(i).span;
        let a = project(s.start);
        let b = project(s.end);
        if (cross_hit(px, a) || cross_hit(px, b)) { color = vec4<f32>(1.0, 0.6, 0.1, 1.0); }
        if (a.visible && b.visible && segment_distance(px, a.px, b.px) < 1.5) {
            color = vec4<f32>(1.0, 1.0, 0.0, 1.0);
        }
    }
    for (var i = 0u; i < min(u.tube_count, 16u); i++) {
        let s = tube_strand(i).span;
        let a = project(s.start);
        let b = project(s.end);
        if (cross_hit(px, a) || cross_hit(px, b)) { color = vec4<f32>(1.0, 0.2, 0.9, 1.0); }
        if (a.visible && b.visible && segment_distance(px, a.px, b.px) < 1.5) {
            color = vec4<f32>(1.0, 0.0, 1.0, 1.0);
        }
    }
    return vec4<f32>(helio_scene_color(color.rgb, camera.view_info.z), color.a);
}

// The cable's colour as the scene colour holds it.
fn surface(in: VertexOut) -> vec4<f32> {
    let shaded = shade(in);
    return vec4<f32>(helio_scene_color(shaded.rgb, camera.view_info.z), shaded.a);
}

fn shade(in: VertexOut) -> vec4<f32> {
    if (HELIO_VIEW_CLIP && helio_view_clipped(camera.view_info.y, camera.clip_plane, in.world)) { discard; }
    if ((u.flags & FLAG_SOLID) != 0u) { return vec4<f32>(1.0, 0.0, 1.0, 1.0); }
    var texel = vec4<f32>(1.0);
    if (in.texture_index != 0xffffffffu) {
        texel = sample_cable_texture(in.texture_index, in.uv);
    }
    let lit = texel * in.color;
    // Opaque geometry that writes depth: a see-through texel (a tiled texture's
    // alpha, a thin cable edge) is cut out at the definition's cutoff, not
    // blended over the depth.
    if (lit.a < in.alpha_cutoff) { discard; }
    return lit;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return surface(in);
}

struct ColorAndMotion {
    @location(0) color: vec4<f32>,
    @location(1) motion: vec4<f32>,
};

// In a frame with motion vectors: a cable over a wall has its own, not the
// wall's.
@fragment
fn fs_motion(in: VertexOut) -> ColorAndMotion {
    var out: ColorAndMotion;
    out.color = surface(in);
    out.motion = gbuffer_motion(
        camera.proj, camera.view, in.clip.xy, in.clip.z, in.world, in.before, u.viewport, u.moving);
    return out;
}

// The feedback pass's fragment (`CableRenderPass::feedback`): the cable's strand
// again at a fraction of the resolution, into no target, noting the image it
// reads (level 0, as `sample_cable_texture` reads it). A cable is opaque scene
// geometry tested against the scene's depth, so it is visible where it is the
// frame's nearest surface: the guard (`texture_feedback.wgsl`) compares with the
// frame's depth, which at the feedback slot does not yet hold the cables
// (they draw after the lighting), so a cable behind another cable still
// notes. The guard goes first, in uniform control flow (it takes a derivative).
// A tint under the cutoff is cut out whatever the image holds (`fs_main`).
@fragment
fn fs_feedback(in: VertexOut) {
    if !texture_feedback_visible(in.clip) { discard; }
    if in.texture_index != 0xffffffffu && in.color.a >= in.alpha_cutoff {
        _ = sample_cable_texture(in.texture_index, in.uv);
    }
}
