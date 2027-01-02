# Cables

Hang cables between two or more points. They sag, sway in the wind and swing when their ends move. A cable is drawn as a flat 2D ribbon, as a round 3D tube with bundled strands, or from a mesh of your own.

## Getting started

1. Add a **CableComponent** to an object. It describes how the cable looks and moves. Give it an ID other than zero.
2. Add a **CableConnectorComponent** with the same ID to each of two or more objects. These are the ends.

Connectors whose ID has no enabled cable draw nothing, and the log says so once.

## What you need

Pulsar. The plugin comes with the engine and is on by default, so there is nothing to install. A project can turn it off in its `Pulsar.toml`:

```toml
[plugins]
"pulsar.cables" = false
```

- To make a 3D cable from a mesh, also the Meshes plugin.

## How cables behave

A cable is a `CableComponent` (appearance and simulation, one nonzero ID) and
two or more `CableConnectorComponent`s with the same ID. Each frame the plugin
pairs the connectors that share an ID, as portals pair by Link ID (`n`
connectors make `n * (n - 1) / 2` cables), and the feature draws each pair as
a camera-facing ribbon (2D) or a round tube with bundle lanes (3D). Cables are
simulated on the GPU: they hang in their authored sag, swing after connectors
that move, sway in the wind and stop costing anything once at rest. An ID with connectors but no enabled
definition is logged once as a warning.

Debug views (Cables category): *Cable Diagnostics* shows what each stage
found (definition rows, texture table, strands published) and projects every
cable end; *Cable Solid* paints the geometry flat magenta.

`reset_simulation()` (the **Reset** button in the properties panel, or the script
method of that name) pulls a cable straight and lets it fall back into its sag.

A 3D cable can be made of a mesh instead of the round tube: set **Mesh** to a
`.mesh` and **Mesh Axis** to the axis it was modelled along. Copies of it are laid
end to end and bent along the cable, as many as keep closest to the mesh's own
proportions, as wide as the tube would be (`radius`), in the cable's color and
texture. A link of a chain, one braid of a rope or a length of square duct all work;
give the mesh vertices along its length where it has to bend smoothly. Without the
meshes plugin, and until the mesh is loaded, the cable is the round tube.

## For developers

`pulsar.cables` is linked by `plugins/installed`. It contributes authored
cable/connector components, the cable definition GPU rows, a per-frame
connector pairing, and a Helio render-graph feature. The design and ownership
boundary is recorded in [DESIGN.md](DESIGN.md).
