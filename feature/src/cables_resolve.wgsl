// Finds each cable's definition row once, when the cables' IDs or the packed
// rows change (`CableSimulatePass`). The simulation and the drawing read one
// word per cable instead of searching the rows.

struct ResolveUniforms {
    span_count: u32,
    definition_count: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> u: ResolveUniforms;
@group(0) @binding(1) var<storage, read> definition_words: array<u32>;
@group(0) @binding(2) var<storage, read> spans: array<Span>;
// The first word of each cable's definition row, or 0xffffffff.
@group(0) @binding(3) var<storage, read_write> span_definitions: array<u32>;

// @common

// The packed definition row of `id` (the join keeps enabled definitions in the
// leading rows), or 0xffffffff.
fn find_definition(id: u32) -> u32 {
    for (var k = 0u; k < u.definition_count; k++) {
        let d = k * DEFINITION_WORDS;
        if (definition_words[d] == id && definition_words[d + 1u] != 0u) {
            return d;
        }
    }
    return 0xffffffffu;
}

@compute @workgroup_size(64)
fn resolve_spans(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < u.span_count) {
        span_definitions[gid.x] = find_definition(spans[gid.x].id);
    }
}
