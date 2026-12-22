// What the simulation (`simulate.wgsl`) keeps of a cable and the drawing
// (`cables.wgsl`) reads.

// One cable (`SpanRow` in `strands.rs`): its ends in the frame's space.
struct Span {
    start: vec3<f32>,
    slot: u32,
    end: vec3<f32>,
    // Names its definition row.
    id: u32,
    epoch: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

// A slot of the state, in words of four (`STATE_VECS`):
//   0: the end `start` when last run (xyz), the epoch of the cable in it (w)
//   1: the end `end` when last run (xyz), the definition's reset revision (w)
//   2: how far `start` moved in the last run (xyz), the droop it has now (w)
//   STATE_POSITIONS + i:  point i, from the end `start`
//   STATE_VELOCITIES + i: its velocity in the world
//   STATE_DRAWN + i:      where the frame before drew it, from the end `start`
//                         of that frame
// Points are kept from an end, so a cable at rest needs no run when the
// frame's origin follows the camera. Integers and floats share the words, so
// they are held as integers: a float store may flush a small integer to zero.
