//! The properties panel's editor of [`SimulationReset`]: a button that starts
//! the cable's simulation over, undoable as any edit.

use cables_component::SimulationReset;
use gpui::{prelude::*, *};
use pulsar_reflection::{
    BoundPropertyEditor, PropertyEditorArgs, PropertyEditorFactory, PropertyWriteBack,
};
use ui::Sizable as _;
use ui::button::Button;

struct ResetEditor {
    label: String,
    id: SharedString,
    value: SimulationReset,
    write_back: PropertyWriteBack,
}

impl Render for ResetEditor {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let control = Button::new(self.id.clone())
            .label(rust_i18n::t!("Cables.Reset.Button").to_string())
            .tooltip(rust_i18n::t!("Cables.Reset.Tooltip").to_string())
            .outline()
            .xsmall()
            .on_click(cx.listener(|this, _, window, cx| {
                this.value = this.value.next();
                (this.write_back)(Box::new(this.value), window, cx);
            }));
        pulsar_reflection::prims::editor_row(&self.label, control, cx)
    }
}

fn reset_editor(
    args: &PropertyEditorArgs<'_>,
    _window: &mut Window,
    cx: &mut App,
) -> BoundPropertyEditor {
    let editor = ResetEditor {
        label: args.display_name.to_owned(),
        id: format!("cable-reset-{}-{}", args.id_prefix, args.prop_name).into(),
        value: args
            .current_value
            .downcast_ref::<SimulationReset>()
            .copied()
            .unwrap_or_default(),
        write_back: args.write_back.clone(),
    };
    let entity = cx.new(|_| editor);
    BoundPropertyEditor::new(
        entity,
        |editor: &mut ResetEditor, value: &SimulationReset, _window, _cx| editor.value = *value,
    )
}

pulsar_reflection::inventory::submit! {
    pulsar_reflection::UiPropertyEditorHint {
        type_id: std::any::TypeId::of::<SimulationReset>(),
        fn_ptr: pulsar_reflection::erase_property_editor_fn_ptr(
            reset_editor as PropertyEditorFactory
        ),
    }
}
