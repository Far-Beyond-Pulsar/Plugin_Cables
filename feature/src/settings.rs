//! The cables' host settings, described once (as `helio_settings` describes
//! the renderer's).

use helio_settings::{Choice, Group, Resolved, choice, pick};
use helio_settings::{following, quality_preset};

const QUALITIES: &[Choice] = &[
    choice("low", "Low"),
    choice("medium", "Medium"),
    choice("high", "High"),
    choice("ultra", "Ultra"),
];

/// The cables' quality and limit. A host lists it with its other settings
/// groups.
pub static CABLES: Group = Group {
    key: "cables",
    title: "Cables",
    description: "How finely cables are drawn, and how many",
    settings: &[
        following(
            quality_preset!(Text: "low", "medium", "high", "ultra"),
            pick(
                "quality",
                "Cable Smoothness",
                "Quality",
                QUALITIES,
                "high",
                "Segments along each strand and sides around each tube: Low 16 and 6, Medium 24 \
             and 8, High 32 and 12, Ultra 48 and 16. Vertex cost rises with both",
            ),
        ),
        pick(
            "max_strands",
            "Max Strands",
            "Limits",
            &[
                choice("16384", "16k"),
                choice("65536", "64k"),
                choice("262144", "256k"),
            ],
            "65536",
            "Most ribbon strands, most tube strands and most copies of meshes along cables, \
             drawn at once; a bundle counts one a lane. Past it the rest are not drawn",
        ),
    ],
};

/// The cables' settings in a graph build ([`CABLES`] describes them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CableSettings {
    /// Segments along each strand.
    pub segments: u32,
    /// Sides around each tube.
    pub tube_sides: u32,
    /// Most strands in each of the ribbon and tube lists, and most copies
    /// of meshes along cables.
    pub max_strands: usize,
}

impl Default for CableSettings {
    fn default() -> Self {
        Self {
            segments: 32,
            tube_sides: 12,
            max_strands: 65_536,
        }
    }
}

impl CableSettings {
    /// The settings `settings` (of [`CABLES`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &CABLES));
        let (segments, tube_sides) = match settings.text("quality") {
            "low" => (16, 6),
            "medium" => (24, 8),
            "ultra" => (48, 16),
            _ => (32, 12),
        };
        Self {
            segments,
            tube_sides,
            max_strands: settings
                .text("max_strands")
                .parse()
                .unwrap_or(Self::default().max_strands),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Kind, Value};

    #[test]
    fn host_defaults_are_the_default_settings() {
        assert_eq!(
            CableSettings::from_settings(&CABLES.defaults()),
            CableSettings::default()
        );
    }

    #[test]
    fn every_other_choice_changes_what_is_drawn() {
        for setting in CABLES.settings {
            let Kind::Choice(options) = setting.kind else {
                panic!("`{}` is a choice", setting.key);
            };
            for option in options {
                if setting.default == Value::Text(option.value.into()) {
                    continue;
                }
                let settings = CABLES
                    .resolve(|key| (key == setting.key).then(|| Value::Text(option.value.into())));
                assert_ne!(
                    CableSettings::from_settings(&settings),
                    CableSettings::default(),
                    "`{}` = {} reaches nothing",
                    setting.key,
                    option.value
                );
            }
        }
    }
}
