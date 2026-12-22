//! Where the cable shader declares the texture-demand buffer and the feedback
//! guard's inputs: the feedback pass's group puts them
//! (`MaterialBindingConfig::demand_binding`, `feedback_depth_binding`,
//! `feedback_params_binding` after the table's own bindings), and the drawing
//! pass, whose program is the same source through
//! `helio_mats::without_texture_demand`, declares none (a shader with a storage
//! write has side effects, which switches off early depth rejection). Both
//! programs validate in both binding tiers (`render.rs`'s tests, which compose
//! the real programs).

use helio_mats::{MaterialBindingConfig, MaterialBindingMode, declared_demand_binding};

fn binding_of(source: &str, name: &str) -> Option<u32> {
    let line = source.lines().find(|line| line.contains(name))?;
    let open = line.find("@binding(")? + "@binding(".len();
    line[open..][..line[open..].find(')')?].trim().parse().ok()
}

#[test]
fn cables_declares_the_feedback_bindings_where_the_layout_binds_them() {
    let source = include_str!("../src/cables.wgsl");
    let bindless = MaterialBindingConfig {
        mode: MaterialBindingMode::BindingArray,
        max_textures: 4,
    };
    let expanded = MaterialBindingConfig {
        mode: MaterialBindingMode::Expanded,
        max_textures: 4,
    };
    let written = bindless.lower_scene_texture_table(source);
    // As written (the binding-array form).
    assert_eq!(
        declared_demand_binding(&written),
        Some((1, bindless.demand_binding(0)))
    );
    assert_eq!(
        binding_of(&written, "var texture_feedback_depth:"),
        Some(bindless.feedback_depth_binding(0))
    );
    assert_eq!(
        binding_of(&written, "var<storage, read> texture_feedback:"),
        Some(bindless.feedback_params_binding(0))
    );
    // Lowered for the expanded table, the declarations move with the layout.
    let lowered = expanded.lower_scene_texture_table(source);
    assert_eq!(
        declared_demand_binding(&lowered),
        Some((1, expanded.demand_binding(0)))
    );
    assert_eq!(
        binding_of(&lowered, "var texture_feedback_depth:"),
        Some(expanded.feedback_depth_binding(0))
    );
    assert_eq!(
        binding_of(&lowered, "var<storage, read> texture_feedback:"),
        Some(expanded.feedback_params_binding(0))
    );
}

#[test]
fn the_drawing_program_declares_nothing_to_record_with() {
    let program = helio_mats::without_texture_demand(include_str!("../src/cables.wgsl"));
    assert_eq!(declared_demand_binding(&program), None);
    assert!(!program.contains("var texture_feedback_depth:"));
    assert!(!program.contains("var<storage, read> texture_feedback:"));
    assert!(!program.contains("atomic<u32>"));
}
