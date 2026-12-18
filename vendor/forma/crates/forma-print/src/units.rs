//! Deterministic meters-to-millimeters unit detection and scaling bridge.

use crate::PrintError;
use forma_core::math::{Aabb, Vec3};
use forma_core::{PolyMesh, Scene, Unit};
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum UnitMode {
    #[default]
    Auto,
    Meters,
    Millimeters,
}

impl UnitMode {
    pub fn parse(s: &str) -> Result<Self, PrintError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "m" | "meter" | "meters" => Ok(Self::Meters),
            "mm" | "millimeter" | "millimeters" => Ok(Self::Millimeters),
            other => Err(PrintError::InvalidUnit(format!(
                "unknown unit '{other}' (use m, mm, or auto)"
            ))),
        }
    }
}

impl fmt::Display for UnitMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Meters => f.write_str("m"),
            Self::Millimeters => f.write_str("mm"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnitScale {
    pub source_unit: String,
    pub scale_to_mm: f64,
    pub inferred: bool,
    pub warnings: Vec<String>,
}

pub fn resolve_unit_scale(
    mode: UnitMode,
    explicit_scale: Option<f64>,
    is_forma_source: bool,
    aabb: &Aabb,
) -> Result<UnitScale, PrintError> {
    let mut scale = resolve_input_unit(
        mode,
        explicit_scale,
        is_forma_source.then_some(Unit::Meter),
        aabb,
    )?;
    if is_forma_source && mode == UnitMode::Auto && explicit_scale.is_none() {
        scale.inferred = true;
    }
    Ok(scale)
}

pub(crate) fn resolve_input_unit(
    mode: UnitMode,
    explicit_scale: Option<f64>,
    source_unit: Option<Unit>,
    aabb: &Aabb,
) -> Result<UnitScale, PrintError> {
    let is_empty_sentinel = aabb.min == Vec3::splat(f64::INFINITY)
        && aabb.max == Vec3::splat(f64::NEG_INFINITY);
    if !is_empty_sentinel && (!aabb.min.is_finite() || !aabb.max.is_finite()) {
        return Err(PrintError::InvalidMesh(
            "mesh AABB contains non-finite coordinates".into(),
        ));
    }
    let valid_aabb = aabb.is_valid();
    let sz = aabb.size();
    let max_dim = sz.x.max(sz.y).max(sz.z);
    let mut warnings = Vec::new();

    if let Some(scale) = explicit_scale {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(PrintError::InvalidUnit(format!(
                "scale must be finite and > 0, got {scale}"
            )));
        }
        if !is_empty_sentinel && (!(aabb.min * scale).is_finite() || !(aabb.max * scale).is_finite()) {
            return Err(PrintError::InvalidMesh(
                "mesh coordinates overflow finite f64 range when scaled to mm".into(),
            ));
        }
        if mode != UnitMode::Auto {
            warnings.push(format!(
                "explicit --scale={scale} overrides --unit {mode}"
            ));
        }
        return Ok(UnitScale {
            source_unit: "custom".into(),
            scale_to_mm: scale,
            inferred: false,
            warnings,
        });
    }

    let known_unit = match mode {
        UnitMode::Auto => source_unit,
        UnitMode::Meters => Some(Unit::Meter),
        UnitMode::Millimeters => Some(Unit::Millimeter),
    };
    let unit = match known_unit {
        Some(unit) => {
            if unit == Unit::Meter && valid_aabb && max_dim > 5.0 {
                warnings.push(format!(
                    "input max dimension {max_dim:.3} m exceeds 5.0 m; verify units"
                ));
            }
            unit
        }
        None if !valid_aabb => {
            warnings
                .push("mesh has empty or invalid AABB; defaulting unit to mm (scale=1.0)".into());
            Unit::Millimeter
        }
        None if max_dim >= 2.0 => Unit::Millimeter,
        None => {
            warnings.push(format!(
                "mesh max dimension {max_dim:.4} < 2.0; auto-inferred meters (scaling 1000x to mm); pass --unit mm for sub-2mm parts"
            ));
            Unit::Meter
        }
    };
    let resolved = UnitScale {
        source_unit: unit.symbol().into(),
        scale_to_mm: unit.meters_per_unit() * 1000.0,
        inferred: known_unit.is_none(),
        warnings,
    };
    if valid_aabb && !(max_dim * resolved.scale_to_mm).is_finite() {
        return Err(PrintError::InvalidMesh(
            "mesh dimensions overflow finite f64 range when scaled to mm".into(),
        ));
    }
    if !is_empty_sentinel
        && (!(aabb.min * resolved.scale_to_mm).is_finite()
            || !(aabb.max * resolved.scale_to_mm).is_finite())
    {
        return Err(PrintError::InvalidMesh(
            "mesh coordinates overflow finite f64 range when scaled to mm".into(),
        ));
    }

    Ok(resolved)
}

pub fn scale_mesh_to_mm(mesh: &PolyMesh, scale_to_mm: f64) -> PolyMesh {
    let mut out = mesh.clone();
    if scale_to_mm.is_finite() && scale_to_mm > 0.0 && (scale_to_mm - 1.0).abs() > 1e-12 {
        out.scale(Vec3::splat(scale_to_mm));
    }
    out
}

pub fn scale_scene_to_mm(scene: &Scene, scale_to_mm: f64) -> Scene {
    if !scale_to_mm.is_finite() || scale_to_mm <= 0.0 {
        return scene.clone();
    }
    let mut scaled = if (scale_to_mm - 1.0).abs() <= 1e-12 {
        scene.clone()
    } else {
        scene.map_world_vertices(|point| point * scale_to_mm)
    };
    scaled.unit = Unit::Millimeter;
    scaled
}

pub fn scene_aabb(scene: &Scene) -> Aabb {
    let mut acc = Aabb::empty();
    for node in scene.placed_nodes() {
        let bb = node.world_mesh().aabb();
        if bb.is_valid() {
            acc.include(bb.min);
            acc.include(bb.max);
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::primitives::make_box;

    #[test]
    fn test_unit_mode_parse_and_display() {
        assert_eq!(UnitMode::parse("auto").unwrap(), UnitMode::Auto);
        assert_eq!(UnitMode::parse("M").unwrap(), UnitMode::Meters);
        assert_eq!(UnitMode::parse("meters").unwrap(), UnitMode::Meters);
        assert_eq!(UnitMode::parse("mm").unwrap(), UnitMode::Millimeters);
        assert_eq!(UnitMode::parse("millimeter").unwrap(), UnitMode::Millimeters);
        assert!(UnitMode::parse("inch").is_err());
        assert_eq!(UnitMode::Auto.to_string(), "auto");
        assert_eq!(UnitMode::Meters.to_string(), "m");
        assert_eq!(UnitMode::Millimeters.to_string(), "mm");
    }

    #[test]
    fn test_resolve_unit_scale_rules() {
        let m_box = Aabb {
            min: Vec3::new(-0.02, -0.02, 0.0),
            max: Vec3::new(0.02, 0.02, 0.04),
        };
        let r = resolve_unit_scale(UnitMode::Auto, None, true, &m_box).unwrap();
        assert_eq!(r.scale_to_mm, 1000.0);
        assert_eq!(r.source_unit, "m");
        assert!(r.inferred);
        assert!(r.warnings.is_empty());

        let big_forma = Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(20.0, 20.0, 20.0),
        };
        let r_big = resolve_unit_scale(UnitMode::Auto, None, true, &big_forma).unwrap();
        assert_eq!(r_big.scale_to_mm, 1000.0);
        assert!(!r_big.warnings.is_empty());

        let stl_mm = Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(40.0, 30.0, 10.0),
        };
        let r_stl_mm = resolve_unit_scale(UnitMode::Auto, None, false, &stl_mm).unwrap();
        assert_eq!(r_stl_mm.scale_to_mm, 1.0);
        assert_eq!(r_stl_mm.source_unit, "mm");
        assert!(r_stl_mm.warnings.is_empty());

        let stl_m = Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(0.1, 0.05, 0.02),
        };
        let r_stl_m = resolve_unit_scale(UnitMode::Auto, None, false, &stl_m).unwrap();
        assert_eq!(r_stl_m.scale_to_mm, 1000.0);
        assert_eq!(r_stl_m.source_unit, "m");
        assert!(!r_stl_m.warnings.is_empty());

        let r_override = resolve_unit_scale(UnitMode::Meters, Some(25.4), false, &stl_mm).unwrap();
        assert_eq!(r_override.scale_to_mm, 25.4);
        assert_eq!(r_override.source_unit, "custom");
        assert!(!r_override.inferred);
        assert_eq!(r_override.warnings.len(), 1);

        assert!(resolve_unit_scale(UnitMode::Auto, Some(0.0), false, &stl_mm).is_err());
        assert!(resolve_unit_scale(UnitMode::Auto, Some(-1.0), false, &stl_mm).is_err());
        assert!(resolve_unit_scale(UnitMode::Auto, Some(f64::NAN), false, &stl_mm).is_err());

        let empty = Aabb::empty();
        let r_empty = resolve_unit_scale(UnitMode::Auto, None, false, &empty).unwrap();
        assert_eq!(r_empty.scale_to_mm, 1.0);
        assert!(!r_empty.warnings.is_empty());
    }

    #[test]
    fn test_scale_scene_preserves_last_part_and_non_manifold() {
        let mut scene = Scene::new();
        scene.strict_manifold = false;

        let alpha = make_box(0.04, 0.04, 0.02, 1);
        let mut open_zeta = make_box(0.02, 0.02, 0.02, 2);
        open_zeta.faces.pop(); // make non-manifold
        let mut mid = PolyMesh::new();
        let v0 = mid.add_vert(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mid.add_vert(Vec3::new(0.01, 0.0, 0.0));
        let v2 = mid.add_vert(Vec3::new(0.0, 0.01, 0.0));
        mid.add_face(vec![v0, v1, v2], 3, None);

        // Insert in non-alphabetical order so last_part_name() is "alpha", not "zeta"
        scene.set_part("zeta", open_zeta).unwrap();
        scene.set_part("mid", mid).unwrap();
        scene.set_part("alpha", alpha).unwrap();
        scene.strict_manifold = true;
        assert_eq!(scene.last_part_name(), Some("alpha"));

        let scaled = scale_scene_to_mm(&scene, 1000.0);
        assert_eq!(scaled.last_part_name(), Some("alpha"));
        assert!(scaled.strict_manifold);
        assert_eq!(scaled.part_names(), vec!["alpha", "mid", "zeta"]);

        let bb_alpha = scaled.get_part("alpha").unwrap().aabb();
        assert!((bb_alpha.size().x - 40.0).abs() < 1e-9);
        let bb_zeta = scaled.get_part("zeta").unwrap().aabb();
        assert!((bb_zeta.size().z - 20.0).abs() < 1e-9);

        let full_bb = scene_aabb(&scaled);
        assert!((full_bb.size().x - 40.0).abs() < 1e-9);
    }

    #[test]
    fn test_nan_and_corrupted_inf_aabb_rejected() {
        let nan_max = Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(f64::NAN, 10.0, 10.0),
        };
        assert!(matches!(
            resolve_unit_scale(UnitMode::Auto, None, false, &nan_max),
            Err(PrintError::InvalidMesh(_))
        ));

        let nan_min = Aabb {
            min: Vec3::new(f64::NAN, 0.0, 0.0),
            max: Vec3::new(10.0, 10.0, 10.0),
        };
        assert!(matches!(
            resolve_unit_scale(UnitMode::Auto, None, false, &nan_min),
            Err(PrintError::InvalidMesh(_))
        ));

        let bad_inf = Aabb {
            min: Vec3::new(f64::INFINITY, 0.0, 0.0),
            max: Vec3::new(10.0, 10.0, 10.0),
        };
        assert!(matches!(
            resolve_unit_scale(UnitMode::Auto, None, false, &bad_inf),
            Err(PrintError::InvalidMesh(_))
        ));

        let empty = Aabb::empty();
        let ok_empty = resolve_unit_scale(UnitMode::Auto, None, false, &empty).unwrap();
        assert_eq!(ok_empty.scale_to_mm, 1.0);

        let huge = Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(1e308, 1e308, 0.0),
        };
        assert!(matches!(
            resolve_unit_scale(UnitMode::Meters, None, false, &huge),
            Err(PrintError::InvalidMesh(_))
        ));
        assert!(matches!(
            resolve_unit_scale(UnitMode::Auto, Some(1000.0), false, &huge),
            Err(PrintError::InvalidMesh(_))
        ));
    }
}
