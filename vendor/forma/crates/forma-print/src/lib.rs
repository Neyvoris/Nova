//! forma-print: Pure-Rust 3D printing DFM audit, unit bridging, orientation,
//! diagnostic heatmap, slicer-ready .3mf / .step export, CLI, and opt-in MCP.

pub mod bvh;
pub mod dfm;
pub mod export_3mf;
pub mod heatmap;
pub mod mcp;
pub mod orient;
pub mod profiles;
pub mod units;

pub use bvh::{BvhTri, ClosestPointHit, RayHit, TriBvh};
pub use dfm::{
    audit_mesh, audit_scene, DfmCheckStatus, DfmIssue, DfmOptions, DfmReport, FaceSeverity,
    PrintStats,
};
pub use export_3mf::{
    export_3mf_bytes, export_3mf_scene_bytes, export_step_mm_bytes, export_step_scaled_mm_bytes,
    Export3mfOptions,
};
pub use heatmap::{
    build_heatmap_mesh, build_heatmap_scene_mesh, merge_scene_for_heatmap, render_heatmap_png,
    render_report_heatmap_png, render_scene_heatmap_png, HeatmapPalette,
};
pub use orient::{auto_orient, OrientCandidate, OrientResult};
pub use profiles::{
    default_material_for_printer, get_heat_insert, get_material, get_printer, list_heat_inserts,
    list_materials, list_printers, ExclusionZone, HeatInsertSpec, Kinematics, MaterialProfile,
    PrinterProfile, PurgeModel, Tech,
};
pub use units::{
    resolve_unit_scale, scale_mesh_to_mm, scale_scene_to_mm, scene_aabb, UnitMode, UnitScale,
};

use forma_core::export::{
    export_mesh_bytes, write_glb_bytes_with_unit, write_scene_glb_bytes_with_options,
};
use forma_core::import::import_mesh_bytes_with_opts;
use forma_core::math::{Aabb, Vec3};
use forma_core::{PolyMesh, Scene, Unit};
use forma_lang::{eval_script, Dialect};
use std::io::Read;
use std::path::Path;

pub const DEFAULT_PRINTER_ID: &str = "bambu_p1s";

#[derive(Debug, thiserror::Error)]
pub enum PrintError {
    #[error("unknown printer profile '{0}'")]
    UnknownPrinter(String),
    #[error("unknown material profile '{0}'")]
    UnknownMaterial(String),
    #[error("unknown heat-set insert spec '{0}'")]
    UnknownHeatInsert(String),
    #[error("invalid unit or scale: {0}")]
    InvalidUnit(String),
    #[error("invalid or empty mesh: {0}")]
    InvalidMesh(String),
    #[error("render error: {0}")]
    Render(String),
    #[error("export error: {0}")]
    Export(String),
    #[error("scene error: {0}")]
    Scene(#[from] forma_core::SceneError),
    #[error("forma-lang evaluation error: {0}")]
    Lang(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, PrintError>;

#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "public API enum with two distinct input representations; boxing would be a breaking change"
)]
pub enum LoadedGeometry {
    Mesh(PolyMesh),
    Scene(Scene),
}

#[derive(Debug, Clone)]
pub struct LoadedInput {
    pub source_label: String,
    pub is_forma_source: bool,
    /// Physical coordinate unit for imported meshes, when supplied by the format.
    pub mesh_unit: Option<Unit>,
    pub geometry: LoadedGeometry,
}

pub fn parse_tech(s: &str) -> Result<Tech> {
    match s.trim().to_ascii_lowercase().as_str() {
        "fdm" => Ok(Tech::Fdm),
        "sla" | "msla" => Ok(Tech::Msla),
        "sls" => Ok(Tech::Sls),
        other => Err(PrintError::InvalidUnit(format!(
            "unknown tech '{other}' (use fdm, sla, msla, or sls)"
        ))),
    }
}

#[inline]
fn apply_mat3(r: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
        r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
        r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
    )
}

fn compute_orient_shift(
    merged: &PolyMesh,
    rot: &[[f64; 3]; 3],
    printer: &PrinterProfile,
    opts: &DfmOptions,
) -> Vec3 {
    let orig_bb = merged.aabb();
    let mut rot_bb = Aabb::empty();
    for &v in &merged.verts {
        rot_bb.include(apply_mat3(rot, v));
    }
    let dz = -rot_bb.min.z;
    let rot_center = rot_bb.center();
    let (dx, dy) = if opts.plate_center_xy {
        (
            printer.usable_origin_offset_mm[0] + 0.5 * printer.build_volume_mm[0] - rot_center.x,
            printer.usable_origin_offset_mm[1] + 0.5 * printer.build_volume_mm[1] - rot_center.y,
        )
    } else {
        let oc = orig_bb.center();
        let mut dx = oc.x - rot_center.x;
        let mut dy = oc.y - rot_center.y;
        if orig_bb.min.x >= 0.0 && rot_bb.min.x + dx < 0.0 {
            dx = -rot_bb.min.x;
        }
        if orig_bb.min.y >= 0.0 && rot_bb.min.y + dy < 0.0 {
            dy = -rot_bb.min.y;
        }
        (dx, dy)
    };
    Vec3::new(dx, dy, dz)
}

impl LoadedInput {
    pub fn aabb(&self) -> Aabb {
        match &self.geometry {
            LoadedGeometry::Mesh(m) => m.aabb(),
            LoadedGeometry::Scene(s) => scene_aabb(s),
        }
    }

    pub fn part_count(&self) -> usize {
        match &self.geometry {
            LoadedGeometry::Mesh(_) => 1,
            LoadedGeometry::Scene(s) => s.placed_nodes().count(),
        }
    }

    pub fn resolve_units_and_scale(
        &self,
        mode: UnitMode,
        scale_multiplier: Option<f64>,
    ) -> Result<UnitScale> {
        if let Some(mult) = scale_multiplier {
            if !mult.is_finite() || mult <= 0.0 {
                return Err(PrintError::InvalidUnit(format!(
                    "scale must be finite and > 0, got {mult}"
                )));
            }
        }
        let source_unit = match &self.geometry {
            LoadedGeometry::Scene(scene) => Some(scene.unit),
            LoadedGeometry::Mesh(_) => self.mesh_unit,
        };
        let bb = self.aabb();
        let mut unit = units::resolve_input_unit(mode, None, source_unit, &bb)?;
        if let Some(mult) = scale_multiplier {
            let combined = unit.scale_to_mm * mult;
            if !combined.is_finite() || combined <= 0.0 {
                return Err(PrintError::InvalidUnit(format!(
                    "combined unit scale must be finite and > 0, got {combined}"
                )));
            }
            let is_empty_sentinel = bb.min == Vec3::splat(f64::INFINITY)
                && bb.max == Vec3::splat(f64::NEG_INFINITY);
            if !is_empty_sentinel
                && (!(bb.min * combined).is_finite() || !(bb.max * combined).is_finite())
            {
                return Err(PrintError::InvalidMesh(
                    "mesh coordinates overflow finite f64 range when scaled to mm".into(),
                ));
            }
            unit.scale_to_mm = combined;
            if (mult - 1.0).abs() > 1e-12 {
                unit.warnings.push(format!(
                    "applied --scale={mult} multiplier (effective scale_to_mm={combined})"
                ));
            }
        }
        Ok(unit)
    }

    pub fn scaled_to_mm(&self, scale_to_mm: f64) -> Self {
        let geometry = match &self.geometry {
            LoadedGeometry::Mesh(m) => LoadedGeometry::Mesh(scale_mesh_to_mm(m, scale_to_mm)),
            LoadedGeometry::Scene(s) => LoadedGeometry::Scene(scale_scene_to_mm(s, scale_to_mm)),
        };
        Self {
            source_label: self.source_label.clone(),
            is_forma_source: self.is_forma_source,
            mesh_unit: Some(Unit::Millimeter),
            geometry,
        }
    }

    pub fn try_scaled_to_mm(&self, scale_to_mm: f64) -> Result<Self> {
        if !scale_to_mm.is_finite() || scale_to_mm <= 0.0 {
            return Err(PrintError::InvalidUnit(format!(
                "scale must be finite and > 0, got {scale_to_mm}"
            )));
        }
        let scaled = self.scaled_to_mm(scale_to_mm);
        let all_finite = match &scaled.geometry {
            LoadedGeometry::Mesh(m) => m.verts.iter().all(|v| v.is_finite()),
            LoadedGeometry::Scene(s) => s.placed_nodes().all(|node| {
                node.world_mesh().verts.iter().all(|v| v.is_finite())
            }),
        };
        if !all_finite {
            return Err(PrintError::InvalidMesh(
                "mesh coordinates overflow finite f64 range when scaled to mm".into(),
            ));
        }
        Ok(scaled)
    }

    pub fn to_merged_mesh(&self) -> PolyMesh {
        match &self.geometry {
            LoadedGeometry::Mesh(m) => m.clone(),
            LoadedGeometry::Scene(s) => merge_scene_for_heatmap(s),
        }
    }

    pub fn audit(
        &self,
        printer: &PrinterProfile,
        material: &MaterialProfile,
        opts: &DfmOptions,
    ) -> DfmReport {
        match &self.geometry {
            LoadedGeometry::Mesh(m) => audit_mesh(m, printer, material, opts),
            LoadedGeometry::Scene(s) => audit_scene(s, printer, material, opts),
        }
    }

    pub fn render_heatmap_png(&self, report: &DfmReport, size: usize) -> Result<Vec<u8>> {
        match &self.geometry {
            LoadedGeometry::Mesh(m) => render_report_heatmap_png(m, report, size),
            LoadedGeometry::Scene(s) => render_scene_heatmap_png(s, report, size),
        }
    }

    pub fn export_3mf(
        &self,
        printer: &PrinterProfile,
        material: &MaterialProfile,
        opts: &Export3mfOptions,
    ) -> Result<Vec<u8>> {
        match &self.geometry {
            LoadedGeometry::Mesh(m) => export_3mf_bytes(m, printer, material, opts),
            LoadedGeometry::Scene(s) => export_3mf_scene_bytes(s, printer, material, opts),
        }
    }

    /// Auto-orient already-mm geometry, rigidly transforming all parts in a
    /// multi-part `Scene` identically so inter-part clearances and `.3mf`
    /// multi-part structure are preserved.
    pub fn auto_orient_mm(
        &self,
        printer: &PrinterProfile,
        material: &MaterialProfile,
        opts: &DfmOptions,
    ) -> Result<(LoadedInput, OrientResult)> {
        match &self.geometry {
            LoadedGeometry::Mesh(m) => {
                let res = auto_orient(m, printer, material, opts)?;
                let oriented = LoadedInput {
                    source_label: self.source_label.clone(),
                    is_forma_source: self.is_forma_source,
                    mesh_unit: Some(Unit::Millimeter),
                    geometry: LoadedGeometry::Mesh(res.mesh.clone()),
                };
                Ok((oriented, res))
            }
            LoadedGeometry::Scene(s) => {
                let merged = merge_scene_for_heatmap(s);
                let mut res = auto_orient(&merged, printer, material, opts)?;
                let shift = compute_orient_shift(&merged, &res.best.rotation_matrix, printer, opts);
                let oriented_scene = s.map_world_vertices(|point| {
                    apply_mat3(&res.best.rotation_matrix, point) + shift
                });
                if oriented_scene.part_names().len() >= 2 {
                    res.report = audit_scene(&oriented_scene, printer, material, opts);
                }
                let oriented = LoadedInput {
                    source_label: self.source_label.clone(),
                    is_forma_source: self.is_forma_source,
                    mesh_unit: Some(Unit::Millimeter),
                    geometry: LoadedGeometry::Scene(oriented_scene),
                };
                Ok((oriented, res))
            }
        }
    }

    /// Export already-mm geometry to `.3mf`, `.step`/`.stp`, `.stl`, `.obj`, or `.glb`.
    pub fn export_to_format_bytes(
        &self,
        ext: &str,
        printer: &PrinterProfile,
        material: &MaterialProfile,
        opts_3mf: &Export3mfOptions,
    ) -> Result<Vec<u8>> {
        let ext_low = ext.trim_start_matches('.').to_ascii_lowercase();
        match ext_low.as_str() {
            "3mf" => self.export_3mf(printer, material, opts_3mf),
            "step" | "stp" => export_step_mm_bytes(&self.to_merged_mesh()),
            "stl" | "obj" => export_mesh_bytes(&self.to_merged_mesh(), &ext_low).map_err(PrintError::Export),
            "glb" => match &self.geometry {
                LoadedGeometry::Scene(s) if s.placed_nodes().nth(1).is_some() => {
                    let nodes: Vec<_> = s.placed_nodes().collect();
                    write_scene_glb_bytes_with_options(&nodes, Unit::Millimeter, Default::default())
                        .map_err(PrintError::Export)
                }
                _ => write_glb_bytes_with_unit(&self.to_merged_mesh(), true, Unit::Millimeter)
                    .map_err(PrintError::Export),
            },
            "" => Err(PrintError::Export(
                "unsupported output format '<none>' (supported: .3mf, .step, .stl, .obj, .glb)"
                    .into(),
            )),
            other => Err(PrintError::Export(format!(
                "unsupported output format '.{other}' (supported: .3mf, .step, .stl, .obj, .glb)"
            ))),
        }
    }
}

pub fn load_forma_script(src: &str, label: &str) -> Result<LoadedInput> {
    let mut scene = Scene::new();
    scene.strict_manifold = false;
    eval_script(&mut scene, Dialect::Pipe, src).map_err(PrintError::Lang)?;
    if scene.placed_nodes().next().is_none() {
        return Err(PrintError::InvalidMesh(
            "forma script produced no parts".into(),
        ));
    }
    Ok(LoadedInput {
        source_label: label.into(),
        is_forma_source: true,
        mesh_unit: None,
        geometry: LoadedGeometry::Scene(scene),
    })
}

fn glb_opt_u64_usize(obj: &serde_json::Value, key: &str, default: u64) -> Result<usize> {
    match obj.get(key) {
        None | Some(serde_json::Value::Null) => usize::try_from(default)
            .map_err(|_| PrintError::InvalidMesh(format!("GLB '{key}' exceeds platform usize"))),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                PrintError::InvalidMesh(format!("GLB '{key}' must be a non-negative integer"))
            })?;
            usize::try_from(n).map_err(|_| {
                PrintError::InvalidMesh(format!("GLB '{key}' exceeds platform usize"))
            })
        }
    }
}

fn validate_glb_bytes(bytes: &[u8]) -> Result<()> {
    const MAX_IMPORT_BYTES: usize = 32 * 1024 * 1024;
    if bytes.len() < 20 {
        return Err(PrintError::InvalidMesh("GLB too short".into()));
    }
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(PrintError::InvalidMesh(format!(
            "GLB exceeds max size ({MAX_IMPORT_BYTES} bytes)"
        )));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != 0x4654_6C67 {
        return Err(PrintError::InvalidMesh(
            "GLB invalid magic header (expected 'glTF')".into(),
        ));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(PrintError::InvalidMesh(format!(
            "unsupported GLB version {version} (expected 2)"
        )));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len < 12 || total_len > bytes.len() {
        return Err(PrintError::InvalidMesh(format!(
            "GLB declared length {total_len} out of bounds (actual {} bytes)",
            bytes.len()
        )));
    }

    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;
    while let Some(hdr_end) = off.checked_add(8) {
        if hdr_end > bytes.len() {
            break;
        }
        let clen =
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                as usize;
        let ctype =
            u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        let end = hdr_end
            .checked_add(clen)
            .ok_or_else(|| PrintError::InvalidMesh("GLB chunk length overflow".into()))?;
        if end > bytes.len() {
            return Err(PrintError::InvalidMesh("GLB chunk length out of bounds".into()));
        }
        let chunk = &bytes[hdr_end..end];
        if ctype == 0x4E4F_534A {
            json_slice = Some(chunk);
        } else if ctype == 0x004E_4942 {
            bin_slice = Some(chunk);
        }
        off = end;
    }

    let json_bytes =
        json_slice.ok_or_else(|| PrintError::InvalidMesh("GLB missing JSON chunk".into()))?;
    let bin = bin_slice.ok_or_else(|| PrintError::InvalidMesh("GLB missing BIN chunk".into()))?;
    let gltf: serde_json::Value = serde_json::from_slice(json_bytes)
        .map_err(|e| PrintError::InvalidMesh(format!("GLB JSON parse: {e}")))?;

    let accessors = gltf
        .get("accessors")
        .and_then(|v| v.as_array())
        .ok_or_else(|| PrintError::InvalidMesh("GLB missing accessors".into()))?;
    let buffer_views = gltf
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .ok_or_else(|| PrintError::InvalidMesh("GLB missing bufferViews".into()))?;
    let meshes_arr = gltf
        .get("meshes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| PrintError::InvalidMesh("GLB missing meshes".into()))?;

    if let Some(nodes) = gltf.get("nodes").and_then(|v| v.as_array()) {
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let active_scene_idx = gltf
            .get("scene")
            .and_then(|v| v.as_u64())
            .and_then(|x| usize::try_from(x).ok())
            .unwrap_or(0);
        if let Some(root_nodes) = gltf
            .get("scenes")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.get(active_scene_idx).or_else(|| arr.first()))
            .and_then(|sc| sc.get("nodes"))
            .and_then(|v| v.as_array())
        {
            for rn in root_nodes.iter().rev() {
                if let Some(ri) = rn.as_u64().and_then(|x| usize::try_from(x).ok()) {
                    if ri < nodes.len() {
                        stack.push((ri, 0));
                    }
                }
            }
        }
        if stack.is_empty() {
            let mut has_parent = vec![false; nodes.len()];
            for n in nodes {
                if let Some(ch) = n.get("children").and_then(|v| v.as_array()) {
                    for c in ch {
                        if let Some(ci) = c.as_u64().and_then(|x| usize::try_from(x).ok()) {
                            if ci < has_parent.len() {
                                has_parent[ci] = true;
                            }
                        }
                    }
                }
            }
            for (i, &hp) in has_parent.iter().enumerate() {
                if !hp {
                    stack.push((i, 0));
                }
            }
        }
        let mut visits = 0usize;
        while let Some((ni, depth)) = stack.pop() {
            if depth > 64 || ni >= nodes.len() {
                continue;
            }
            visits += 1;
            if visits > 100_000 {
                return Err(PrintError::InvalidMesh(
                    "GLB node hierarchy exceeds visit budget".into(),
                ));
            }
            if let Some(ch) = nodes[ni].get("children").and_then(|v| v.as_array()) {
                for c in ch {
                    if let Some(ci) = c.as_u64().and_then(|x| usize::try_from(x).ok()) {
                        stack.push((ci, depth + 1));
                    }
                }
            }
        }
    }

    for mobj in meshes_arr {
        let Some(prims) = mobj.get("primitives").and_then(|v| v.as_array()) else {
            continue;
        };
        for prim in prims {
            let mode = glb_opt_u64_usize(prim, "mode", 4)?;
            if mode != 4 {
                continue;
            }
            if let Some(pos_acc_val) = prim.get("attributes").and_then(|a| a.get("POSITION")) {
                let pos_acc_i = pos_acc_val
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| PrintError::InvalidMesh("GLB POSITION accessor invalid".into()))?;
                let pos_acc = accessors
                    .get(pos_acc_i)
                    .ok_or_else(|| PrintError::InvalidMesh("GLB POSITION accessor OOB".into()))?;
                let pos_bv_i = pos_acc
                    .get("bufferView")
                    .and_then(|v| v.as_u64())
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| {
                        PrintError::InvalidMesh("GLB POSITION missing bufferView".into())
                    })?;
                let pos_bv = buffer_views.get(pos_bv_i).ok_or_else(|| {
                    PrintError::InvalidMesh("GLB POSITION bufferView OOB".into())
                })?;
                let pos_count = glb_opt_u64_usize(pos_acc, "count", 0)?;
                if pos_count == 0 {
                    return Err(PrintError::InvalidMesh(
                        "GLB POSITION buffer slice out of bounds".into(),
                    ));
                }
                let bv_off = glb_opt_u64_usize(pos_bv, "byteOffset", 0)?;
                let acc_off = glb_opt_u64_usize(pos_acc, "byteOffset", 0)?;
                let pos_off = bv_off
                    .checked_add(acc_off)
                    .ok_or_else(|| PrintError::InvalidMesh("GLB POSITION offset overflow".into()))?;
                let pos_stride = glb_opt_u64_usize(pos_bv, "byteStride", 12)?;
                if pos_stride < 12 {
                    return Err(PrintError::InvalidMesh(
                        "GLB POSITION buffer slice out of bounds".into(),
                    ));
                }
                let pos_end = (pos_count - 1)
                    .checked_mul(pos_stride)
                    .and_then(|v| v.checked_add(12))
                    .and_then(|v| pos_off.checked_add(v))
                    .ok_or_else(|| {
                        PrintError::InvalidMesh("GLB POSITION buffer bounds overflow".into())
                    })?;
                if pos_end > bin.len() {
                    return Err(PrintError::InvalidMesh(
                        "GLB POSITION buffer slice out of bounds".into(),
                    ));
                }
            } else {
                continue;
            }

            if let Some(idx_acc_val) = prim.get("indices").filter(|v| !v.is_null()) {
                let idx_acc_i = idx_acc_val
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| PrintError::InvalidMesh("GLB indices accessor invalid".into()))?;
                let idx_acc = accessors
                    .get(idx_acc_i)
                    .ok_or_else(|| PrintError::InvalidMesh("GLB indices accessor OOB".into()))?;
                let idx_bv_i = idx_acc
                    .get("bufferView")
                    .and_then(|v| v.as_u64())
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| {
                        PrintError::InvalidMesh("GLB indices missing bufferView".into())
                    })?;
                let idx_bv = buffer_views
                    .get(idx_bv_i)
                    .ok_or_else(|| PrintError::InvalidMesh("GLB indices bufferView OOB".into()))?;
                let count = glb_opt_u64_usize(idx_acc, "count", 0)?;
                let ctype = idx_acc
                    .get("componentType")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(5123);
                let elem_sz = match ctype {
                    5121 => 1usize,
                    5123 => 2usize,
                    5125 => 4usize,
                    other => {
                        return Err(PrintError::InvalidMesh(format!(
                            "GLB unsupported index componentType {other}"
                        )));
                    }
                };
                let bv_off = glb_opt_u64_usize(idx_bv, "byteOffset", 0)?;
                let acc_off = glb_opt_u64_usize(idx_acc, "byteOffset", 0)?;
                let ioff = bv_off
                    .checked_add(acc_off)
                    .ok_or_else(|| PrintError::InvalidMesh("GLB indices offset overflow".into()))?;
                let idx_end = count
                    .checked_mul(elem_sz)
                    .and_then(|v| ioff.checked_add(v))
                    .ok_or_else(|| {
                        PrintError::InvalidMesh("GLB indices buffer bounds overflow".into())
                    })?;
                if idx_end > bin.len() {
                    return Err(PrintError::InvalidMesh(
                        "GLB indices buffer out of bounds".into(),
                    ));
                }
            }
        }
    }

    Ok(())
}

fn validate_obj_bytes(bytes: &[u8]) -> Result<()> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| PrintError::InvalidMesh(format!("OBJ invalid UTF-8: {e}")))?;
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let mut parts = l.split_whitespace();
        if parts.next() == Some("f") {
            for tok in parts {
                let idx_str = tok.split('/').next().unwrap_or("");
                if idx_str.is_empty() {
                    continue;
                }
                let raw_idx: isize = idx_str.parse().map_err(|e| {
                    PrintError::InvalidMesh(format!("OBJ face index '{tok}': {e}"))
                })?;
                if raw_idx == isize::MIN {
                    return Err(PrintError::InvalidMesh(format!(
                        "OBJ negative vertex index {raw_idx} out of range"
                    )));
                }
            }
        }
    }
    Ok(())
}

pub fn load_mesh_bytes(bytes: &[u8], ext: &str, label: &str) -> Result<LoadedInput> {
    let ext_low = ext.trim_start_matches('.').to_ascii_lowercase();
    if ext_low == "glb" {
        validate_glb_bytes(bytes)?;
    } else if ext_low == "obj" {
        validate_obj_bytes(bytes)?;
    }
    let mesh = import_mesh_bytes_with_opts(bytes, ext, None).map_err(PrintError::InvalidMesh)?;
    Ok(LoadedInput {
        source_label: label.into(),
        is_forma_source: false,
        mesh_unit: (ext_low == "glb").then_some(Unit::Meter),
        geometry: LoadedGeometry::Mesh(mesh),
    })
}

fn looks_like_binary_stl(buf: &[u8]) -> bool {
    if buf.len() < 84 {
        return false;
    }
    let tri_count = u32::from_le_bytes([buf[80], buf[81], buf[82], buf[83]]) as usize;
    tri_count > 0 && 84usize.saturating_add(tri_count.saturating_mul(50)) == buf.len()
}

fn looks_like_ascii_stl(text: &str) -> bool {
    let trimmed = text.trim_start();
    let mut lines = trimmed.lines();
    let first_line = lines.next().unwrap_or("");
    let Some(first_word) = first_line.split_whitespace().next() else {
        return false;
    };
    if !first_word.eq_ignore_ascii_case("solid") {
        return false;
    }
    if first_line.contains('=') || first_line.contains('|') {
        return false;
    }
    lines.any(|line| {
        let l = line.trim_start();
        let mut ws = l.split_whitespace();
        ws.next()
            .is_some_and(|w| w.eq_ignore_ascii_case("facet"))
            && !l.contains('=')
    })
}

fn looks_like_obj(text: &str) -> bool {
    let mut has_v = false;
    let mut has_f = false;
    for line in text.lines() {
        let no_comment = line.split('#').next().unwrap_or("");
        let l = no_comment.trim();
        if l.is_empty() {
            continue;
        }
        let Some(tag) = l.split_whitespace().next() else {
            continue;
        };
        let rest = l.strip_prefix(tag).unwrap_or("").trim_start();
        if rest.is_empty() {
            return false;
        }
        match tag {
            "v" | "vn" | "vt" | "vp" | "f" | "l" | "p" => {
                if rest.contains('=') || rest.contains('|') || rest.contains('(') {
                    return false;
                }
                if tag == "v" {
                    has_v = true;
                } else if tag == "f" {
                    has_f = true;
                }
            }
            "o" | "g" | "s" | "mtllib" | "usemtl" => {
                if rest.starts_with('=') || rest.contains('|') {
                    return false;
                }
            }
            _ => return false,
        }
    }
    has_v || has_f
}

fn looks_like_file_path(input: &str) -> bool {
    let trimmed = input.trim();
    if trimmed.is_empty()
        || trimmed.contains('\n')
        || trimmed.contains('\r')
        || trimmed.contains('#')
        || trimmed.contains('|')
    {
        return false;
    }
    if let Some(ext) = Path::new(trimmed).extension().and_then(|s| s.to_str()) {
        if matches!(
            ext.to_ascii_lowercase().as_str(),
            "forma" | "stl" | "obj" | "glb" | "3mf" | "step" | "stp"
        ) {
            return true;
        }
    }
    if trimmed.starts_with('/')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with("~/")
    {
        return true;
    }
    trimmed.contains('/') && !trimmed.contains('(') && !trimmed.contains('=')
}

pub fn load_input_path(path_or_stdin: &str) -> Result<LoadedInput> {
    if path_or_stdin == "-" {
        let mut buf = Vec::new();
        std::io::stdin().read_to_end(&mut buf)?;
        if buf.is_empty() {
            return Err(PrintError::InvalidMesh("stdin input is empty".into()));
        }
        if buf.starts_with(b"glTF") {
            return load_mesh_bytes(&buf, "glb", "stdin");
        }
        if buf.contains(&0) || looks_like_binary_stl(&buf) {
            return load_mesh_bytes(&buf, "stl", "stdin");
        }
        if let Ok(text) = std::str::from_utf8(&buf) {
            if looks_like_ascii_stl(text) {
                return load_mesh_bytes(&buf, "stl", "stdin");
            }
            if looks_like_obj(text) {
                return load_mesh_bytes(&buf, "obj", "stdin");
            }
            return load_forma_script(text, "stdin");
        }
        return load_mesh_bytes(&buf, "stl", "stdin");
    }

    let path = Path::new(path_or_stdin);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("forma_part");

    match ext.as_str() {
        "forma" => {
            let src = std::fs::read_to_string(path)?;
            load_forma_script(&src, stem)
        }
        "stl" | "obj" | "glb" => {
            let bytes = std::fs::read(path)?;
            load_mesh_bytes(&bytes, &ext, stem)
        }
        _ => {
            if !path.exists() {
                std::fs::metadata(path)?;
            }
            Err(PrintError::Export(format!(
                "unsupported input format '{path_or_stdin}' (supported: .forma, .stl, .obj, .glb)"
            )))
        }
    }
}

pub fn load_input_or_inline(input: &str) -> Result<LoadedInput> {
    if input == "-" {
        return Err(PrintError::InvalidMesh(
            "stdin '-' is not supported in MCP mode".into(),
        ));
    }
    if input.trim().is_empty() {
        return Err(PrintError::InvalidMesh("empty input".into()));
    }
    let path = Path::new(input);
    if path.is_file() || looks_like_file_path(input) {
        return load_input_path(input);
    }
    if input.contains('\n')
        || input.contains('=')
        || input.contains('|')
        || input.contains('(')
    {
        return load_forma_script(input, "inline");
    }
    load_input_path(input)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_glb(json_str: &str, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = json_str.as_bytes().to_vec();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin_bytes);
        out
    }

    #[test]
    fn test_glb_overflow_prevalidator_rejects_crafted_offsets_and_counts() {
        let bin = vec![0u8; 36];

        // 1. Overflowing POSITION accessor byteOffset (u64 near u64::MAX)
        let bad_offset_json = r#"{
            "asset":{"version":"2.0"},
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","byteOffset":18446744073709551610}],
            "bufferViews":[{"buffer":0,"byteOffset":10,"byteLength":36}]
        }"#;
        let glb_off = build_glb(bad_offset_json, &bin);
        assert!(matches!(
            load_mesh_bytes(&glb_off, "glb", "bad_off"),
            Err(PrintError::InvalidMesh(_))
        ));

        // 2. Overflowing indices accessor count (1 << 62 with componentType=5125 -> 4 bytes)
        let bad_count_json = r#"{
            "asset":{"version":"2.0"},
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":0,"componentType":5125,"count":4611686018427387904,"type":"SCALAR"}
            ],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}]
        }"#;
        let glb_cnt = build_glb(bad_count_json, &bin);
        assert!(matches!(
            load_mesh_bytes(&glb_cnt, "glb", "bad_cnt"),
            Err(PrintError::InvalidMesh(_))
        ));
    }

    #[test]
    fn test_stdin_sniffing_uppercase_solid_and_obj_inline_comments() {
        assert!(looks_like_ascii_stl(
            "SOLID cube\n  FACET normal 0 0 1\n    outer loop\n      vertex 0 0 0\n      vertex 1 0 0\n      vertex 0 1 0\n    endloop\n  endfacet\nENDSOLID cube\n"
        ));
        assert!(!looks_like_ascii_stl("solid = box(1,1,1)\nfacet = 1"));

        assert!(looks_like_obj(
            "v 0 0 0 # pt (0,0,0)\nv 10 0 0 # x=10\nv 0 10 0 # y=10\nf 1 2 3\n"
        ));
        assert!(!looks_like_obj("v = box(0.02, 0.02, 0.02, z0=0)\nv"));
    }

    #[test]
    fn test_obj_isize_min_negative_index_rejected_without_panic() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf -9223372036854775808 2 3\n";
        assert!(matches!(
            load_mesh_bytes(obj, "obj", "bad_obj"),
            Err(PrintError::InvalidMesh(_))
        ));
    }

    #[test]
    fn test_try_scaled_to_mm_rejects_overflow() {
        let mut m = PolyMesh::new();
        let v0 = m.add_vert(Vec3::new(0.0, 0.0, 0.0));
        let v1 = m.add_vert(Vec3::new(1e308, 0.0, 0.0));
        let v2 = m.add_vert(Vec3::new(0.0, 1e308, 0.0));
        m.add_face(vec![v0, v1, v2], 0, None);
        let loaded = LoadedInput {
            source_label: "huge".into(),
            is_forma_source: false,
            mesh_unit: None,
            geometry: LoadedGeometry::Mesh(m),
        };
        assert!(matches!(
            loaded.try_scaled_to_mm(1000.0),
            Err(PrintError::InvalidMesh(_))
        ));
        assert!(matches!(
            loaded.resolve_units_and_scale(UnitMode::Meters, None),
            Err(PrintError::InvalidMesh(_))
        ));
    }
}
