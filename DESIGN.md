# Cables plugin design

## Ownership and data flow

`pulsar.cables` owns the definition and connector component classes, the ID
pairing, the definition GPU rows and the render feature.

- **Definitions** (`CableComponent`) are SceneDB source rows
  (`cable_definition_sources`, `#[gpu]` fields mirrored on edit). A source row
  sits at its owning object's scene slot, so the plugin's scene join packs
  the enabled ones into the leading rows of `cable_definitions`, as every
  kind's `*_sources` column is joined. The scene texture slot of the tile
  texture is written into the row by the mirror dispatch, because the slot
  belongs to the scene's texture store.
- **Connectors** (`CableConnectorComponent`) have no GPU rows. A connector is
  an ID and the position of its object.
- **Pairing** is CPU work, when something changed, the way portals pair by Link ID.
  `CableSync` is a space producer (one per renderer): following SceneDB's
  change journals, not walking the world each frame, it reads the
  enabled connectors and definitions, pairs every two connectors that share
  the ID of an enabled definition, and publishes the frame's `CableSpans`
  (`cables_api::CABLE_SPANS`). It replaces the payload only when it changed.
  A connector ID with no definition, a duplicated definition and a crowded ID
  are logged once as warnings and drawn as nothing or as the first.
- **Motion** is `CableSimulatePass`, once a frame at `Slot::Prepare`, whatever
  views draw the frame. It is the one owner of where a cable is: when the
  payload changes it writes the rows of the spans and strand lists that differ,
  moves every cable on the GPU and publishes `CableStrands` (buffers and counts)
  for the drawing passes. It also finds each cable's definition row, once
  (`cables_resolve.wgsl`), when the cables' IDs or the packed rows change. The
  simulation and every drawing pass read that word; nothing searches the rows
  per step or per vertex.
- **Drawing** is `CableRenderPass`, in `Slot::Lighting` before the sky's
  composite: one instanced draw of the ribbons and one of the tubes (one
  instance per bundle lane), generated in the vertex stage along the curve
  through the simulated points, and one indexed draw per mesh cables are made
  of. The texture feedback pass draws the same strands.

## Cables made of a mesh

The meshes own mesh files, their loading and the geometry pools. A cable names a
`.mesh` with a path type of its own (`CableMeshPath`, as the physics collider and
the sprite animator name theirs), so nothing here links the meshes' component crate.
`CableMeshHost`, a render host part, puts what the cables name on their entities as
`helio_mesh_api::OwnedGeometryWants`: the contract stored foliage already draws
meshes without an object through. The meshes' host holds the mesh in the shared
pools and answers with an `OwnedMesh` (its index range, base vertex and box).
`CableSync` sizes it to the cable and publishes it in the span as a `CableMesh`; a
span without one is a round tube, which is all a game without the meshes plugin has.

- The mesh is swept, not instanced rigidly: each vertex is placed at its own point
  of the curve, in the frame the tube is built in, by a rotation (never a mirror
  image). Neighbouring copies share the plane they meet in, so a closed section has
  no seams.
- A cable holds the whole number of copies closest to the mesh's proportions
  over the length of its sag, at most 4,096, each stretched to its share.
- One draw per mesh, whatever cables it is on, with one 32-byte row per copy. The
  rows are rebuilt with the strand lists (when the payload changes, not per frame)
  and only those that differ are written.
- The cable's color, texture and cut-out apply, on the mesh's texture coordinates.
  The mesh's materials do not: cables light themselves and have no G-buffer.
- Triangles are the mesh's own at any distance: there is no level of detail for it,
  and a strand is not culled when out of view, as with tubes.

## Simulation

A cable is a chain of 16 links between its connectors, one thread per cable,
stepped with XPBD. A frame is split into equal steps of at most 1/120 s and at
most eight of them; below 15 frames a second cables fall behind the clock.
Each step the links are solved together (their system is tridiagonal), in as
many rounds as the lengths need: one for a calm cable, up to eight.

- The links are as long as those of the parabola the authored sag describes
  between points evenly spread along the span. Equal weights at equal spacing
  hang as exactly that parabola, so a settled cable is the authored shape
  (measured within 0.02% of the span, 0.6% for a sag of zero, where the
  solver's give shows).
- Wind is an acceleration, so a slack cable swings wide and a taut one barely
  moves. A cable's own wind swings it to and fro: at strength 1 the strongest
  gust weighs as much as the cable. One without a wind direction hangs in the
  frame's wind (`helio_frame_api::wind`), which leans it over: at strength 1 a
  wind of 10 m/s weighs as much as the cable, and twice the speed pushes four
  times as hard. Each point is pushed by the air where it is, so a gust that
  crosses a row of cables swings one after another, with the grass below them.
  The game's side only says whether the level's wind blows at all, which
  decides whether a cable may come to rest; another wind pairs nothing again.
- State is kept per cable (`CableKey`, the two connectors) in a slot of one GPU
  buffer, 864 bytes, which doubles and carries its content over. A slot's epoch
  keeps a new cable from starting with a removed one's motion. A rebuilt graph
  takes the state from the one it replaces.
- Points are held relative to the first connector. A cable at rest needs no
  work when the frame's origin follows the camera.
- `reset_revision` (`CableComponent::reset_simulation`: the properties panel's
  Reset button, or a script) starts a cable from a straight span; it lets its
  sag out again over about half a second. An edited sag eases the same way.
- An end that moves further in one frame than 2 m and than the span is long was
  placed, not moved: the cable starts at rest there.
- Without wind the simulation stops eight seconds after the last thing that
  disturbed a cable (a moved end, an edited definition), and costs nothing.
  With the scene's clock stopped, ends that move carry their cable along.

## The frame's depth

Cables are opaque scene geometry that lights itself: tested against the depth
and written into it, cut out below the definition's **Alpha Cutoff** rather than
blended. Soft, blended cables would need a pass of their own without depth
writes; there is none. What follows from being in the depth (#1781):

- They draw before the sky's composite and before every overlay, so aerial
  perspective, clouds, fog, water, particles, transparents and the lens see
  them, and so do captures (a mirror's clip plane cuts them).
- The depth pyramid that culling reads is last frame's depth and is reused
  while the camera, the scene and the frame's depth signature hold. The
  simulation folds a value into that signature that changes with every run.
- They write motion vectors where the frame has them, so the temporal resolve
  and motion blur do not take the background's.
- They have no G-buffer normals or material. Nothing that runs after them reads
  those; the passes that do (lighting, ambient occlusion, reflections, the
  history guides) run before them and see the surfaces behind.

## AAA comparison and scale

Another engine's Cable Component steps a Verlet chain on the CPU, one component at a
time, with iterated distance constraints, and draws it as a dynamic mesh.
Offline and in-game hair and rope use XPBD with small steps, or a direct solve
for chains, whose stiffness does not depend on iterations. This one does the
latter on the GPU for every cable in one dispatch: 4,096 cables are 128
workgroups. It has no collision with the scene and no attached bodies.

A cable pair is inherently `n(n-1)/2` for an ID with `n` connectors. The
producer bounds that (64 connectors per ID, 4,096 spans per frame) and the
draw bounds instances (65,536 per list, copies of meshes included), warning when
it drops any. A still scene costs the CPU empty change journals (and one load per
cable that asks for a mesh) and the GPU no upload of cable rows. A moved end
costs its own spans: the producer patches them (copying the span list once) and
the simulate pass compares the lists with what it last wrote and writes the
records that differ. Pairing again (O(cables + connectors + pairs)) happens when
a cable or connector is written, attached, hidden or reparented, a mesh is
answered, the frame's origin moves, or a journal overflows. GPU work scales with
drawn strands, segments and pixels; the simulation with cables that are not at
rest. The lists grow by doubling, never per
frame.

## Implementation shape

- `api`: the definition row ABI, the `CABLE_DEFINITIONS` buffer contract and
  the `CableSpans` payload and its contract.
- `component`: the authored classes, the definition source row and mirror,
  the definition join (`row_derivation`), `CableSync` and the cables' meshes
  (`mesh.rs`).
- `feature`: `strands.rs` (slots, sleep, records: CPU only, tested without a
  GPU), `simulate.rs` and `simulate.wgsl`, `render.rs` and `cables.wgsl`, what
  the two shaders share (`strand_state.wgsl`), and the cable debug views (Cable
  Diagnostics, Cable Solid). `gpu_tests.rs` runs both passes in a graph and
  reads the state and the targets back.
- root: all plugin-gated registrations (component classes, render feature,
  scene rows, the space producer, the mesh host, texture binding) and, with `editor`, the
  Reset button.
