//! 4-view diagnostic DFM heatmap material mapping and PNG rendering.

use crate::dfm::{DfmReport, FaceSeverity};
use crate::PrintError;
use forma_core::render::render_quad_png_bytes;
use forma_core::{Material, PolyMesh, Scene};

/// 5-slot diagnostic severity palette mapped 1-to-1 from [`FaceSeverity`] (`0..=4`)
/// onto `PolyMesh::materials` and `Face::mat_id`.
pub struct HeatmapPalette;

impl HeatmapPalette {
    pub const OK_NAME: &'static str = "dfm_ok";
    pub const BED_CONTACT_NAME: &'static str = "dfm_bed_contact";
    pub const BRIDGE_NAME: &'static str = "dfm_bridge";
    pub const WARNING_NAME: &'static str = "dfm_warning";
    pub const CRITICAL_NAME: &'static str = "dfm_critical";

    /// Neutral sage green (`Ok`, slot 0).
    pub const OK_COLOR: [f32; 4] = [0.52, 0.76, 0.56, 1.0];
    /// Cyan/blue (`BedContact`, slot 1).
    pub const BED_CONTACT_COLOR: [f32; 4] = [0.18, 0.66, 0.92, 1.0];
    /// Yellow/amber (`Bridge`, slot 2).
    pub const BRIDGE_COLOR: [f32; 4] = [0.95, 0.82, 0.18, 1.0];
    /// Orange (`Warning`, slot 3).
    pub const WARNING_COLOR: [f32; 4] = [0.96, 0.50, 0.10, 1.0];
    /// Red (`Critical`, slot 4).
    pub const CRITICAL_COLOR: [f32; 4] = [0.90, 0.14, 0.14, 1.0];

    /// Return the RGBA linear diagnostic color for a [`FaceSeverity`].
    #[inline]
    pub const fn color_for(severity: FaceSeverity) -> [f32; 4] {
        match severity {
            FaceSeverity::Ok => Self::OK_COLOR,
            FaceSeverity::BedContact => Self::BED_CONTACT_COLOR,
            FaceSeverity::Bridge => Self::BRIDGE_COLOR,
            FaceSeverity::Warning => Self::WARNING_COLOR,
            FaceSeverity::Critical => Self::CRITICAL_COLOR,
        }
    }

    /// Return the material name for a [`FaceSeverity`].
    #[inline]
    pub const fn name_for(severity: FaceSeverity) -> &'static str {
        match severity {
            FaceSeverity::Ok => Self::OK_NAME,
            FaceSeverity::BedContact => Self::BED_CONTACT_NAME,
            FaceSeverity::Bridge => Self::BRIDGE_NAME,
            FaceSeverity::Warning => Self::WARNING_NAME,
            FaceSeverity::Critical => Self::CRITICAL_NAME,
        }
    }

    /// Build the ordered 5-slot `PolyMesh` material table (`0..=4`).
    pub fn materials() -> Vec<Material> {
        [
            FaceSeverity::Ok,
            FaceSeverity::BedContact,
            FaceSeverity::Bridge,
            FaceSeverity::Warning,
            FaceSeverity::Critical,
        ]
        .into_iter()
        .map(|sev| Material {
            name: Self::name_for(sev).into(),
            color: Self::color_for(sev),
            metallic: 0.05,
            roughness: 0.65,
            ..Default::default()
        })
        .collect()
    }
}

/// Clone `mesh`, replace its material table with the 5-slot DFM severity palette,
/// and assign each face's `mat_id` from `face_severities` (defaulting trailing
/// faces to `FaceSeverity::Ok` if `face_severities` is shorter).
pub fn build_heatmap_mesh(mesh: &PolyMesh, face_severities: &[FaceSeverity]) -> PolyMesh {
    let mut out = mesh.clone();
    out.materials = HeatmapPalette::materials();
    for (fi, face) in out.faces.iter_mut().enumerate() {
        let sev = face_severities.get(fi).copied().unwrap_or(FaceSeverity::Ok);
        face.mat_id = sev as u16;
    }
    out
}

/// Merge all parts of `scene` and placed instances in deterministic scene order using
/// `PolyMesh::append_mesh`, matching [`crate::dfm::audit_scene`]'s face order.
/// (Unlike `Scene::merged_mesh(None)`, which only returns the last part.)
pub fn merge_scene_for_heatmap(scene: &Scene) -> PolyMesh {
    let mut merged = PolyMesh::new();
    for node in scene.placed_nodes() {
        merged.append_mesh(&node.world_mesh());
    }
    merged
}

/// Merge `scene` in `audit_scene` order and apply the 5-slot DFM severity palette.
pub fn build_heatmap_scene_mesh(scene: &Scene, face_severities: &[FaceSeverity]) -> PolyMesh {
    let merged = merge_scene_for_heatmap(scene);
    build_heatmap_mesh(&merged, face_severities)
}

fn validate_mesh_for_render(mesh: &PolyMesh) -> crate::Result<()> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err(PrintError::InvalidMesh(
            "cannot render heatmap of empty mesh".into(),
        ));
    }
    if mesh.verts.iter().any(|v| !v.is_finite()) {
        return Err(PrintError::InvalidMesh(
            "mesh contains non-finite vertex coordinates".into(),
        ));
    }
    if mesh
        .faces
        .iter()
        .any(|f| f.verts.iter().any(|&vi| vi >= mesh.verts.len()))
    {
        return Err(PrintError::InvalidMesh(
            "mesh contains out-of-bounds vertex index".into(),
        ));
    }
    Ok(())
}

/// Render a 2x2 diagnostic heatmap PNG (`Front`, `Right`, `Top`, `Iso`).
///
/// `size` is the total square image side in pixels (`size > 0`); nonzero sizes are
/// clamped to `[128, 2048]` by `forma_core::render::render_quad_png_bytes`
/// (e.g. `512` renders four `256x256` quadrants).
pub fn render_heatmap_png(
    mesh: &PolyMesh,
    face_severities: &[FaceSeverity],
    size: usize,
) -> crate::Result<Vec<u8>> {
    if size == 0 {
        return Err(PrintError::Render("heatmap PNG size must be > 0".into()));
    }
    validate_mesh_for_render(mesh)?;
    if face_severities.len() != mesh.faces.len() {
        return Err(PrintError::Render(format!(
            "face_severities length ({}) does not match mesh face count ({})",
            face_severities.len(),
            mesh.faces.len()
        )));
    }
    let diag = build_heatmap_mesh(mesh, face_severities);
    render_quad_png_bytes(&diag, size).map_err(PrintError::Render)
}

/// Convenience wrapper rendering a [`DfmReport`] heatmap for a single [`PolyMesh`].
pub fn render_report_heatmap_png(
    mesh: &PolyMesh,
    report: &DfmReport,
    size: usize,
) -> crate::Result<Vec<u8>> {
    render_heatmap_png(mesh, &report.face_severities, size)
}

/// Convenience wrapper rendering a [`DfmReport`] heatmap for a multi-part [`Scene`].
pub fn render_scene_heatmap_png(
    scene: &Scene,
    report: &DfmReport,
    size: usize,
) -> crate::Result<Vec<u8>> {
    let merged = merge_scene_for_heatmap(scene);
    render_heatmap_png(&merged, &report.face_severities, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfm::{audit_mesh, audit_scene, DfmOptions};
    use crate::profiles::{get_material, get_printer};
    use forma_core::math::Vec3;
    use forma_core::primitives::make_box;

    fn parse_png_ihdr(png: &[u8]) -> (u32, u32, u8, u8) {
        assert!(png.len() >= 33, "PNG too short: {} bytes", png.len());
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
        assert_eq!(&png[12..16], b"IHDR", "first chunk is not IHDR");
        let w = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
        let h = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
        let bit_depth = png[24];
        let color_type = png[25];
        (w, h, bit_depth, color_type)
    }

    #[test]
    fn test_heatmap_mesh_5_slot_palette() {
        let mut b = make_box(20.0, 20.0, 20.0, 1);
        b.assign_material(
            Material {
                name: "user_custom".into(),
                color: [0.1, 0.2, 0.3, 1.0],
                metallic: 0.9,
                roughness: 0.1,
                ..Default::default()
            },
            None,
        );
        let sevs = vec![
            FaceSeverity::Ok,
            FaceSeverity::BedContact,
            FaceSeverity::Bridge,
            FaceSeverity::Warning,
            FaceSeverity::Critical,
            FaceSeverity::Ok,
        ];
        let diag = build_heatmap_mesh(&b, &sevs);
        assert_eq!(diag.materials.len(), 5);
        assert_eq!(diag.materials[0].name, "dfm_ok");
        assert_eq!(diag.materials[1].name, "dfm_bed_contact");
        assert_eq!(diag.materials[2].name, "dfm_bridge");
        assert_eq!(diag.materials[3].name, "dfm_warning");
        assert_eq!(diag.materials[4].name, "dfm_critical");

        // Verify distinct RGB channel dominance
        let ok = diag.materials[0].color;
        assert!(ok[1] > ok[0] && ok[1] > ok[2]);
        let bed = diag.materials[1].color;
        assert!(bed[2] > bed[1] && bed[1] > bed[0]);
        let bridge = diag.materials[2].color;
        assert!(bridge[0] > 0.8 && bridge[1] > 0.7 && bridge[2] < 0.3);
        let warn = diag.materials[3].color;
        assert!(warn[0] > warn[1] && warn[1] > warn[2]);
        let crit = diag.materials[4].color;
        assert!(crit[0] > 0.8 && crit[1] < 0.25 && crit[2] < 0.25);

        for (i, sev) in sevs.iter().enumerate() {
            assert_eq!(diag.faces[i].mat_id, *sev as u16);
        }
    }

    fn decode_png_rgb_pixels(png: &[u8]) -> (u32, u32, Vec<[u8; 3]>) {
        let (w, h, bit_depth, color_type) = parse_png_ihdr(png);
        assert_eq!(bit_depth, 8);
        assert_eq!(color_type, 2);
        let mut pos = 8usize;
        let mut idat = Vec::new();
        while pos + 12 <= png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let ctype = &png[pos + 4..pos + 8];
            let data = &png[pos + 8..pos + 8 + len];
            if ctype == b"IDAT" {
                idat.extend_from_slice(data);
            } else if ctype == b"IEND" {
                break;
            }
            pos += 12 + len;
        }
        // Strip 2-byte zlib header + 4-byte Adler-32 trailer and inflate raw RFC-1951 stream
        let raw = crate::export_3mf::tests::inflate_rfc1951(&idat[2..idat.len() - 4]);
        let row_bytes = (w as usize) * 3;
        let stride = 1 + row_bytes;
        assert_eq!(raw.len(), (h as usize) * stride);
        let mut pixels = Vec::with_capacity((w as usize) * (h as usize));
        let mut prev_row = vec![0u8; row_bytes];
        for y in 0..(h as usize) {
            let ftype = raw[y * stride];
            let row_in = &raw[y * stride + 1..(y + 1) * stride];
            let mut row = vec![0u8; row_bytes];
            match ftype {
                0 => row.copy_from_slice(row_in),
                1 => {
                    for x in 0..row_bytes {
                        let left = if x >= 3 { row[x - 3] } else { 0 };
                        row[x] = row_in[x].wrapping_add(left);
                    }
                }
                2 => {
                    for x in 0..row_bytes {
                        row[x] = row_in[x].wrapping_add(prev_row[x]);
                    }
                }
                other => panic!("unexpected PNG filter type {other}"),
            }
            for px in row.chunks_exact(3) {
                pixels.push([px[0], px[1], px[2]]);
            }
            prev_row = row;
        }
        (w, h, pixels)
    }

    #[test]
    fn test_render_heatmap_png_valid_and_color_check() {
        let mut box_mesh = make_box(30.0, 30.0, 30.0, 1);
        box_mesh.translate(Vec3::new(0.0, 0.0, 15.0));
        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();
        let report = audit_mesh(&box_mesh, printer, mat, &DfmOptions::default());

        let png = render_report_heatmap_png(&box_mesh, &report, 256).unwrap();
        let (w, h, bit_depth, color_type) = parse_png_ihdr(&png);
        assert_eq!((w, h), (256, 256));
        assert_eq!(bit_depth, 8);
        assert_eq!(color_type, 2);
        assert!(png.len() > 500);

        // Critical-colored mesh must render red-dominant pixels in the PNG framebuffer
        let all_ok = vec![FaceSeverity::Ok; box_mesh.faces.len()];
        let all_crit = vec![FaceSeverity::Critical; box_mesh.faces.len()];
        let png_ok = render_heatmap_png(&box_mesh, &all_ok, 128).unwrap();
        let png_crit = render_heatmap_png(&box_mesh, &all_crit, 128).unwrap();
        assert_ne!(png_ok, png_crit);

        let (_, _, ok_px) = decode_png_rgb_pixels(&png_ok);
        let (_, _, crit_px) = decode_png_rgb_pixels(&png_crit);
        assert!(
            crit_px
                .iter()
                .any(|&[r, g, b]| r > g.saturating_add(40) && r > b.saturating_add(40)),
            "expected red-dominant pixels in Critical heatmap PNG"
        );
        assert!(
            ok_px
                .iter()
                .any(|&[r, g, b]| g > r.saturating_add(15) && g > b.saturating_add(15)),
            "expected green-dominant pixels in Ok heatmap PNG"
        );
    }

    #[test]
    fn test_render_heatmap_error_guards() {
        let empty = PolyMesh::new();
        assert!(matches!(
            render_heatmap_png(&empty, &[], 256),
            Err(PrintError::InvalidMesh(_))
        ));

        let box_mesh = make_box(10.0, 10.0, 10.0, 1);
        let sevs = vec![FaceSeverity::Ok; box_mesh.faces.len()];
        assert!(matches!(
            render_heatmap_png(&box_mesh, &sevs, 0),
            Err(PrintError::Render(_))
        ));

        assert!(matches!(
            render_heatmap_png(&box_mesh, &[FaceSeverity::Ok], 256),
            Err(PrintError::Render(_))
        ));

        let mut nan_mesh = box_mesh.clone();
        nan_mesh.verts[0].x = f64::NAN;
        assert!(matches!(
            render_heatmap_png(&nan_mesh, &sevs, 256),
            Err(PrintError::InvalidMesh(_))
        ));

        let mut oob_mesh = box_mesh;
        oob_mesh.add_face(vec![0, 1, 999], 2, None);
        let sevs_oob = vec![FaceSeverity::Ok; oob_mesh.faces.len()];
        assert!(matches!(
            render_heatmap_png(&oob_mesh, &sevs_oob, 256),
            Err(PrintError::InvalidMesh(_))
        ));
    }

    #[test]
    fn test_render_scene_heatmap_png() {
        let mut scene = Scene::new();
        let mut a = make_box(20.0, 20.0, 20.0, 1);
        a.translate(Vec3::new(-20.0, 0.0, 10.0));
        let mut b = make_box(20.0, 20.0, 20.0, 2);
        b.translate(Vec3::new(20.0, 0.0, 10.0));
        // Insert in reverse alphabetical order to confirm audit_scene sorting match
        scene.set_part("zeta", b).unwrap();
        scene.set_part("alpha", a).unwrap();

        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();
        let report = audit_scene(&scene, printer, mat, &DfmOptions::default());

        let merged = merge_scene_for_heatmap(&scene);
        assert_eq!(merged.faces.len(), report.face_severities.len());
        assert_eq!(merged.faces.len(), 12);

        let png = render_scene_heatmap_png(&scene, &report, 256).unwrap();
        let (w, h, _, _) = parse_png_ihdr(&png);
        assert_eq!((w, h), (256, 256));
    }
}
