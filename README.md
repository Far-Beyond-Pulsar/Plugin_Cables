# Cables plugin

`pulsar.cables` is linked by `plugins/installed`. It contributes authored
cable/connector components, the cable definition GPU rows, a per-frame
connector pairing, and a Helio render-graph feature. The design and ownership
boundary is recorded in [DESIGN.md](DESIGN.md).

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

A 3D profile mesh (referenced through the meshes plugin's api crate, so a game
without meshes still links cables) remains to be done.
