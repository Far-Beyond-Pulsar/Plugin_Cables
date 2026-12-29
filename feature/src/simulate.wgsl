// The cables' motion: each cable is a chain of `LINKS` rigid links between its
// two connectors, stepped with extended position based dynamics (Macklin et
// al., "XPBD", 2016). One thread moves one cable. The links are solved
// together (their system is tridiagonal), so a cable is as stiff with sixteen
// links as with one and needs no iteration count.
//
// The links are as long as those of the authored sag's parabola between
// points evenly spread along the span. Equal weights hang from equally spaced
// points as exactly that parabola, so a settled cable is the authored shape.

//!use frame_wind

struct SimUniforms {
    origin_shift: vec3<f32>,
    step: f32,
    time: f32,
    steps: u32,
    span_count: u32,
    definition_count: u32,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> definition_words: array<u32>;
@group(0) @binding(2) var<storage, read> spans: array<Span>;
@group(0) @binding(3) var<storage, read_write> state: array<vec4<u32>>;
// Each cable's definition row (`cables_resolve.wgsl`).
@group(0) @binding(4) var<storage, read> span_definitions: array<u32>;
@group(0) @binding(5) var<uniform> frame_wind: FrameWind;

// @common

const GRAVITY: f32 = 9.81;
// How fast a swing dies out, per second.
const DAMPING: f32 = 1.5;
// How fast the droop follows the authored one, per second: a cable reset to a
// straight span lets out its sag, and an edited sag is not a snap.
const DROOP_RATE: f32 = 6.0;
// Air pushes with the square of its speed: at 10 m/s as hard as a cable of
// strength 1 is heavy.
const PUSH: f32 = 0.01;
// The links' give, relative to a point's weight over one step: enough to keep
// a taut chain's system solvable in single precision, too little to see.
const COMPLIANCE: f32 = 1e-5;
// Links are solved to this share of their length, in at most so many rounds.
const TOLERANCE: f32 = 1e-3;
const MAX_ROUNDS: u32 = 8u;
// An end further than this in one frame, and than the span is long, was
// placed there: the cable starts at rest instead of whipping after it.
const JUMP: f32 = 2.0;

var<private> x: array<vec3<f32>, POINTS>;
var<private> v: array<vec3<f32>, POINTS>;
var<private> rest: array<f32, LINKS>;
// The level's wind on each point, at the start of the frame and at its end.
var<private> pushed: array<array<vec3<f32>, 2>, POINTS>;

// Point `t` of the way along a span drooping by `sag` in the middle.
fn hanging(chord: vec3<f32>, sag: f32, t: f32) -> vec3<f32> {
    return chord * t - vec3<f32>(0.0, sag * 4.0 * t * (1.0 - t), 0.0);
}

fn along(i: u32) -> f32 {
    return f32(i) / f32(LINKS);
}

fn measure_links(chord: vec3<f32>, sag: f32) {
    for (var i = 0u; i < LINKS; i++) {
        rest[i] = distance(hanging(chord, sag, along(i)), hanging(chord, sag, along(i + 1u)));
    }
}

fn push_of(wind: vec3<f32>) -> vec3<f32> {
    return wind * (length(wind) * PUSH);
}

// Moves the free points so that every link has its length. `force` holds what
// each link has pulled with this step already. Answers how far the worst link
// was off its length before, as a share of it.
fn solve_links(force: ptr<function, array<f32, LINKS>>) -> f32 {
    var worst = 0.0;
    var direction: array<vec3<f32>, LINKS>;
    // The eliminated system: the upper diagonal and the right side.
    var upper: array<f32, LINKS>;
    var pull: array<f32, LINKS>;
    for (var i = 0u; i < LINKS; i++) {
        let link = x[i + 1u] - x[i];
        let extent = max(length(link), 1e-6);
        direction[i] = link / extent;
        worst = max(worst, abs(extent - rest[i]) / max(rest[i], 1e-6));
        // The ends are held: they have no part in it.
        let near = select(1.0, 0.0, i == 0u);
        let far = select(1.0, 0.0, i == LINKS - 1u);
        var diagonal = near + far + COMPLIANCE;
        var side = rest[i] - extent - COMPLIANCE * (*force)[i];
        if i > 0u {
            let lower = -dot(direction[i - 1u], direction[i]);
            diagonal -= lower * upper[i - 1u];
            side -= lower * pull[i - 1u];
        }
        // The next link shares this one's far point.
        if i + 1u < LINKS {
            let next = x[i + 2u] - x[i + 1u];
            upper[i] = -dot(direction[i], next / max(length(next), 1e-6)) / diagonal;
        }
        pull[i] = side / diagonal;
    }
    for (var k = 1u; k < LINKS; k++) {
        let i = LINKS - 1u - k;
        pull[i] -= upper[i] * pull[i + 1u];
    }
    for (var i = 0u; i < LINKS; i++) {
        (*force)[i] += pull[i];
        if i > 0u { x[i] -= direction[i] * pull[i]; }
        if i + 1u < LINKS { x[i + 1u] += direction[i] * pull[i]; }
    }
    return worst;
}

@compute @workgroup_size(32)
fn simulate(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x >= u.span_count { return; }
    let span = spans[invocation.x];
    let d = span_definitions[invocation.x];
    if d == 0xffffffffu { return; }
    let base = span.slot * STATE_VECS;
    let chord = span.end - span.start;
    let extent = length(chord);
    let authored = clamp(fword(definition_words[d + 6u]), 0.0, 1.0);
    let revision = definition_words[d + 12u];

    let head = state[base];
    let tail = state[base + 1u];
    var droop = fword(state[base + 2u].w);
    // How far each end moved in the world since the last run.
    var start_moved = span.start - (bitcast<vec3<f32>>(head.xyz) + u.origin_shift);
    var end_moved = span.end - (bitcast<vec3<f32>>(tail.xyz) + u.origin_shift);

    let fresh = head.w != span.epoch;
    let placed = max(length(start_moved), length(end_moved)) > max(JUMP, extent);
    let reset = !fresh && tail.w != revision;
    if fresh || placed || reset {
        droop = select(authored, 0.0, reset);
        start_moved = vec3<f32>(0.0);
        end_moved = vec3<f32>(0.0);
        for (var i = 0u; i < POINTS; i++) {
            x[i] = hanging(chord, droop * extent, along(i));
            v[i] = vec3<f32>(0.0);
            state[base + STATE_DRAWN + i] = vec4<u32>(bitcast<vec3<u32>>(x[i]), 0u);
        }
    } else {
        for (var i = 0u; i < POINTS; i++) {
            let held = state[base + STATE_POSITIONS + i];
            state[base + STATE_DRAWN + i] = held;
            // From where `start` is now, the point still where it was.
            x[i] = bitcast<vec3<f32>>(held.xyz) - start_moved;
            v[i] = bitcast<vec3<f32>>(state[base + STATE_VELOCITIES + i].xyz);
            if u.steps == 0u { x[i] += mix(start_moved, end_moved, along(i)); }
        }
    }

    // A cable's own wind only swings it to and fro. The level's leans it over,
    // and each part of it more while a gust passes there.
    let own = bitcast<vec3<f32>>(vec3<u32>(
        definition_words[d + 8u], definition_words[d + 9u], definition_words[d + 10u]));
    let has_own = any(own != vec3<f32>(0.0));
    let strength = max(fword(definition_words[d + 7u]), 0.0) * GRAVITY;
    let gust_speed = max(fword(definition_words[d + 11u]), 0.0);
    if !has_own && strength > 0.0 && u.steps > 0u {
        for (var i = 1u; i < LINKS; i++) {
            let air = wind_air(frame_wind, span.start + x[i]);
            pushed[i] = array(push_of(air.velocity_before), push_of(air.velocity));
        }
    }
    let keep = exp(-DAMPING * u.step);
    for (var s = 0u; s < u.steps; s++) {
        // What is left of the frame after this step.
        let left = f32(u.steps - 1u - s);
        let gust_at = (u.time - left * u.step) * gust_speed + f32(revision) * 0.37;
        droop += (authored - droop) * (1.0 - exp(-DROOP_RATE * u.step));
        measure_links(chord, droop * extent);
        var before = x;
        for (var i = 1u; i < LINKS; i++) {
            let level = mix(pushed[i][1], pushed[i][0], left / f32(u.steps));
            let wind = select(level, own * sin(gust_at + along(i) * 7.0), has_own);
            let push = wind * strength - vec3<f32>(0.0, GRAVITY, 0.0);
            v[i] = (v[i] + push * u.step) * keep;
            x[i] += v[i] * u.step;
        }
        // The ends arrive where the frame has them with its last step.
        x[0] = -start_moved * (left / f32(u.steps));
        x[LINKS] = chord - end_moved * (left / f32(u.steps));
        var force: array<f32, LINKS>;
        // Lengths are not linear in the positions: a calm cable is done
        // after one round, one torn about after a few.
        for (var round = 0u; round < MAX_ROUNDS; round++) {
            if solve_links(&force) < TOLERANCE { break; }
        }
        for (var i = 0u; i < POINTS; i++) { v[i] = (x[i] - before[i]) / u.step; }
    }

    state[base] = vec4<u32>(bitcast<vec3<u32>>(span.start), span.epoch);
    state[base + 1u] = vec4<u32>(bitcast<vec3<u32>>(span.end), revision);
    state[base + 2u] = vec4<u32>(bitcast<vec3<u32>>(start_moved), bitcast<u32>(droop));
    for (var i = 0u; i < POINTS; i++) {
        state[base + STATE_POSITIONS + i] = vec4<u32>(bitcast<vec3<u32>>(x[i]), 0u);
        state[base + STATE_VELOCITIES + i] = vec4<u32>(bitcast<vec3<u32>>(v[i]), 0u);
    }
}
