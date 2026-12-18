//! Pure-Rust Design for Manufacturing (DFM) audit covering 9 physical printability
//! checks with per-face severity classification (`FaceSeverity`).

use crate::bvh::TriBvh;
use crate::profiles::{MaterialProfile, PrinterProfile, Tech};
use forma_core::math::{Aabb, Vec3};
use forma_core::mesh::{edge_key, EdgeAdjacency};
use forma_core::spatial::clearance;
use forma_core::{MeshInvariants, PolyMesh, Scene};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum FaceSeverity {
    Ok = 0,
    BedContact = 1,
    Bridge = 2,
    Warning = 3,
    Critical = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DfmCheckStatus {
    Pass,
    Warn,
    Fail,
    Skipped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmOptions {
    pub layer_height_mm: Option<f64>,
    pub nozzle_mm: Option<f64>,
    pub overhang_deg: Option<f64>,
    pub min_wall_mm: Option<f64>,
    pub min_clearance_mm: Option<f64>,
    pub max_bridge_mm: Option<f64>,
    pub infill_ratio: f64,
    pub wall_loops: u8,
    pub skip_wall_thickness: bool,
    pub plate_center_xy: bool,
    pub slice_step_mm: Option<f64>,
}

impl Default for DfmOptions {
    fn default() -> Self {
        Self {
            layer_height_mm: None,
            nozzle_mm: None,
            overhang_deg: None,
            min_wall_mm: None,
            min_clearance_mm: None,
            max_bridge_mm: None,
            infill_ratio: 0.15,
            wall_loops: 2,
            skip_wall_thickness: false,
            plate_center_xy: true,
            slice_step_mm: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmIssue {
    pub check: String,
    pub severity: FaceSeverity,
    pub message: String,
    pub count: usize,
    pub affected_faces: Vec<usize>,
    pub location_mm: Option<[f64; 3]>,
    pub measured_value: Option<f64>,
    pub threshold_value: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrintStats {
    pub volume_mm3: f64,
    pub volume_cm3: f64,
    pub surface_area_mm2: f64,
    pub bbox_min_mm: [f64; 3],
    pub bbox_max_mm: [f64; 3],
    pub size_mm: [f64; 3],
    pub com_mm: [f64; 3],
    pub bed_contact_area_mm2: f64,
    pub height_to_width_ratio: f64,
    pub overhang_face_count: usize,
    pub overhang_area_mm2: f64,
    pub bridge_face_count: usize,
    pub unsupported_ceiling_count: usize,
    pub thin_wall_face_count: usize,
    pub min_wall_measured_mm: Option<f64>,
    pub floating_island_count: usize,
    pub ams_swap_count: usize,
    pub unique_materials: usize,
    pub part_mass_g: f64,
    pub purge_mass_g: f64,
    pub total_mass_g: f64,
    pub print_time_min: f64,
    pub swap_time_min: f64,
    pub total_time_min: f64,
    pub min_part_clearance_mm: Option<f64>,
}

impl Default for PrintStats {
    fn default() -> Self {
        Self {
            volume_mm3: 0.0,
            volume_cm3: 0.0,
            surface_area_mm2: 0.0,
            bbox_min_mm: [0.0; 3],
            bbox_max_mm: [0.0; 3],
            size_mm: [0.0; 3],
            com_mm: [0.0; 3],
            bed_contact_area_mm2: 0.0,
            height_to_width_ratio: 0.0,
            overhang_face_count: 0,
            overhang_area_mm2: 0.0,
            bridge_face_count: 0,
            unsupported_ceiling_count: 0,
            thin_wall_face_count: 0,
            min_wall_measured_mm: None,
            floating_island_count: 0,
            ams_swap_count: 0,
            unique_materials: 0,
            part_mass_g: 0.0,
            purge_mass_g: 0.0,
            total_mass_g: 0.0,
            print_time_min: 0.0,
            swap_time_min: 0.0,
            total_time_min: 0.0,
            min_part_clearance_mm: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmReport {
    pub printable: bool,
    pub printer_id: String,
    pub material_id: String,
    pub checks: BTreeMap<String, DfmCheckStatus>,
    pub issues: Vec<DfmIssue>,
    pub stats: PrintStats,
    pub face_severities: Vec<FaceSeverity>,
}

#[inline]
fn bump(sevs: &mut [FaceSeverity], fi: usize, cand: FaceSeverity) {
    if fi < sevs.len() && cand > sevs[fi] {
        sevs[fi] = cand;
    }
}

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

pub fn audit_mesh(
    mesh: &PolyMesh,
    printer: &PrinterProfile,
    material: &MaterialProfile,
    options: &DfmOptions,
) -> DfmReport {
    let mut checks = BTreeMap::new();
    let mut issues = Vec::new();
    let mut stats = PrintStats::default();
    let mut face_severities = vec![FaceSeverity::Ok; mesh.faces.len()];

    let has_oob_index = mesh
        .faces
        .iter()
        .any(|f| f.verts.iter().any(|&vi| vi >= mesh.verts.len()));
    if mesh.verts.is_empty()
        || mesh.faces.is_empty()
        || mesh.verts.iter().any(|v| !v.is_finite())
        || has_oob_index
    {
        face_severities.fill(FaceSeverity::Critical);
        checks.insert("watertight".into(), DfmCheckStatus::Fail);
        for key in [
            "build_volume",
            "overhangs",
            "floating_islands",
            "bridges",
            "wall_thickness",
            "bed_adhesion",
            "clearance",
            "material_and_swaps",
        ] {
            checks.insert(key.into(), DfmCheckStatus::Skipped);
        }
        issues.push(DfmIssue {
            check: "watertight".into(),
            severity: FaceSeverity::Critical,
            message: "mesh is empty, contains non-finite vertex coordinates, or has out-of-bounds vertex indices".into(),
            count: mesh.faces.len().max(1),
            affected_faces: Vec::new(),
            location_mm: None,
            measured_value: None,
            threshold_value: None,
        });
        return DfmReport {
            printable: false,
            printer_id: printer.id.into(),
            material_id: material.id.into(),
            checks,
            issues,
            stats,
            face_severities,
        };
    }

    let layer_h = options
        .layer_height_mm
        .unwrap_or(printer.default_layer_height_mm)
        .max(0.01);
    let nozzle_mm = options
        .nozzle_mm
        .unwrap_or(printer.default_nozzle_mm)
        .max(0.01);

    let inv = MeshInvariants::compute(mesh);
    let adj = mesh.build_adjacency();
    let n_faces = mesh.faces.len();

    let mut face_normals = Vec::with_capacity(n_faces);
    let mut face_areas = Vec::with_capacity(n_faces);
    let mut face_z_bounds = Vec::with_capacity(n_faces);
    let mut face_aabbs = Vec::with_capacity(n_faces);
    for fi in 0..n_faces {
        face_normals.push(mesh.face_normal(fi));
        face_areas.push(mesh.face_area(fi));
        let mut f_bb = Aabb::empty();
        for &vi in &mesh.faces[fi].verts {
            if vi < mesh.verts.len() {
                f_bb.include(mesh.verts[vi]);
            }
        }
        let z_pair = if f_bb.is_valid() {
            (f_bb.min.z, f_bb.max.z)
        } else {
            (0.0, 0.0)
        };
        face_z_bounds.push(z_pair);
        face_aabbs.push(f_bb);
    }

    stats.volume_mm3 = finite_or_zero(inv.volume);
    stats.volume_cm3 = stats.volume_mm3 * 1e-3;
    stats.surface_area_mm2 = finite_or_zero(inv.surface_area);
    stats.bbox_min_mm = inv.bbox_min;
    stats.bbox_max_mm = inv.bbox_max;
    stats.size_mm = inv.size;

    // -------------------------------------------------------------------------
    // Check 1: Watertight & Manifold
    // -------------------------------------------------------------------------
    let is_watertight_ok = inv.watertight
        && inv.consistent_winding
        && inv.non_manifold_edges == 0
        && inv.boundary_edges == 0
        && inv.nan_verts == 0
        && !inv.has_negligible_volume();
    if is_watertight_ok {
        checks.insert("watertight".into(), DfmCheckStatus::Pass);
    } else {
        let mut bad_faces = BTreeSet::new();
        for inc in adj.edge_faces.values() {
            if inc.len() != 2 {
                for &fi in inc {
                    bad_faces.insert(fi);
                }
            }
        }
        for (&(u, v), &cnt) in &adj.directed_counts {
            if cnt > 1 || !adj.directed_counts.contains_key(&(v, u)) {
                let ek = if u < v { (u, v) } else { (v, u) };
                if let Some(inc) = adj.edge_faces.get(&ek) {
                    for &fi in inc {
                        bad_faces.insert(fi);
                    }
                }
            }
        }
        for (fi, f) in mesh.faces.iter().enumerate() {
            if f.verts
                .iter()
                .any(|&vi| vi >= mesh.verts.len() || !mesh.verts[vi].is_finite())
            {
                bad_faces.insert(fi);
            }
        }
        if bad_faces.is_empty() && inv.has_negligible_volume() {
            for fi in 0..n_faces {
                bad_faces.insert(fi);
            }
        }
        for &fi in &bad_faces {
            bump(&mut face_severities, fi, FaceSeverity::Critical);
        }
        let affected: Vec<usize> = bad_faces.into_iter().collect();
        checks.insert("watertight".into(), DfmCheckStatus::Fail);
        issues.push(DfmIssue {
            check: "watertight".into(),
            severity: FaceSeverity::Critical,
            message: format!(
                "mesh is not a valid watertight solid (B={}, NM={}, consistent_winding={}, nan_verts={}, signed_vol={:.3} mm^3)",
                inv.boundary_edges,
                inv.non_manifold_edges,
                inv.consistent_winding,
                inv.nan_verts,
                inv.signed_volume
            ),
            count: affected.len().max(1),
            affected_faces: affected,
            location_mm: None,
            measured_value: Some(inv.signed_volume),
            threshold_value: None,
        });
    }

    // -------------------------------------------------------------------------
    // Check 2: Build Volume & Exclusion Zones
    // -------------------------------------------------------------------------
    let usable_ox = printer.usable_origin_offset_mm[0];
    let usable_oy = printer.usable_origin_offset_mm[1];
    let usable_cx = usable_ox + 0.5 * printer.build_volume_mm[0];
    let usable_cy = usable_oy + 0.5 * printer.build_volume_mm[1];

    let (dx, dy) = if options.plate_center_xy {
        (
            usable_cx - 0.5 * (inv.bbox_min[0] + inv.bbox_max[0]),
            usable_cy - 0.5 * (inv.bbox_min[1] + inv.bbox_max[1]),
        )
    } else {
        let dx = if inv.bbox_min[0] >= 0.0 {
            0.0
        } else {
            usable_cx - 0.5 * (inv.bbox_min[0] + inv.bbox_max[0])
        };
        let dy = if inv.bbox_min[1] >= 0.0 {
            0.0
        } else {
            usable_cy - 0.5 * (inv.bbox_min[1] + inv.bbox_max[1])
        };
        (dx, dy)
    };
    let dz = -inv.bbox_min[2];

    let sx = inv.size[0];
    let sy = inv.size[1];
    let sz = inv.size[2];
    let bx = printer.build_volume_mm[0];
    let by = printer.build_volume_mm[1];
    let bz = printer.build_volume_mm[2];

    let eps_fit = 1e-4;
    let dims_fit = sx <= bx + eps_fit && sy <= by + eps_fit && sz <= bz + eps_fit;
    let mut oob_faces = BTreeSet::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for &vi in &f.verts {
            if vi >= mesh.verts.len() {
                continue;
            }
            let p = mesh.verts[vi];
            let px = p.x + dx;
            let py = p.y + dy;
            let pz = p.z + dz;
            if px < usable_ox - eps_fit
                || px > usable_ox + bx + eps_fit
                || py < usable_oy - eps_fit
                || py > usable_oy + by + eps_fit
                || pz < -eps_fit
                || pz > bz + eps_fit
            {
                oob_faces.insert(fi);
                break;
            }
        }
    }

    let mut build_vol_failed = false;
    if !dims_fit || !oob_faces.is_empty() {
        build_vol_failed = true;
        for &fi in &oob_faces {
            bump(&mut face_severities, fi, FaceSeverity::Critical);
        }
        let rot_hint = if (sx > bx || sy > by) && sy <= bx + eps_fit && sx <= by + eps_fit && sz <= bz + eps_fit {
            " (fits if rotated 90 deg around Z)"
        } else {
            ""
        };
        let affected: Vec<usize> = oob_faces.into_iter().collect();
        issues.push(DfmIssue {
            check: "build_volume".into(),
            severity: FaceSeverity::Critical,
            message: format!(
                "part dimensions [{:.2} x {:.2} x {:.2}] mm exceed usable build volume [{:.2} x {:.2} x {:.2}] mm on {}{}",
                sx, sy, sz, bx, by, bz, printer.id, rot_hint
            ),
            count: affected.len().max(1),
            affected_faces: affected,
            location_mm: None,
            measured_value: Some(sx.max(sy).max(sz)),
            threshold_value: Some(bx.min(by).min(bz)),
        });
    }

    let shift = Vec3::new(dx, dy, dz);
    for ez in printer.exclusion_zones {
        let mut hit_faces = Vec::new();
        let pad = 1e-4;
        let ez_zmax = ez
            .z_max_mm
            .unwrap_or((inv.bbox_max[2] + dz + 1.0).max(bz + 1.0))
            - pad;
        let ez_box = Aabb {
            min: Vec3::new(ez.x_min_mm + pad, ez.y_min_mm + pad, ez.z_min_mm + pad),
            max: Vec3::new(ez.x_max_mm - pad, ez.y_max_mm - pad, ez_zmax),
        };
        if !ez_box.is_valid() {
            continue;
        }
        for (fi, f_bb) in face_aabbs.iter().enumerate() {
            if !f_bb.is_valid() {
                continue;
            }
            let fx0 = f_bb.min.x + dx;
            let fx1 = f_bb.max.x + dx;
            let fy0 = f_bb.min.y + dy;
            let fy1 = f_bb.max.y + dy;
            let fz0 = f_bb.min.z + dz;
            let fz1 = f_bb.max.z + dz;
            if fx1 <= ez_box.min.x
                || fx0 >= ez_box.max.x
                || fy1 <= ez_box.min.y
                || fy0 >= ez_box.max.y
                || fz1 <= ez_box.min.z
                || fz0 >= ez_box.max.z
            {
                continue;
            }
            let overlaps = mesh.triangulate_face(fi).into_iter().any(|[ia, ib, ic]| {
                ia < mesh.verts.len()
                    && ib < mesh.verts.len()
                    && ic < mesh.verts.len()
                    && tri_overlaps_aabb(
                        mesh.verts[ia] + shift,
                        mesh.verts[ib] + shift,
                        mesh.verts[ic] + shift,
                        &ez_box,
                    )
            });
            if overlaps {
                bump(&mut face_severities, fi, FaceSeverity::Critical);
                hit_faces.push(fi);
            }
        }
        if !hit_faces.is_empty() {
            build_vol_failed = true;
            issues.push(DfmIssue {
                check: "build_volume".into(),
                severity: FaceSeverity::Critical,
                message: format!(
                    "part overlaps printer exclusion zone '{}' ({})",
                    ez.name, ez.reason
                ),
                count: hit_faces.len(),
                affected_faces: hit_faces,
                location_mm: Some([
                    0.5 * (ez.x_min_mm + ez.x_max_mm),
                    0.5 * (ez.y_min_mm + ez.y_max_mm),
                    ez.z_min_mm,
                ]),
                measured_value: None,
                threshold_value: None,
            });
        }
    }

    checks.insert(
        "build_volume".into(),
        if build_vol_failed {
            DfmCheckStatus::Fail
        } else {
            DfmCheckStatus::Pass
        },
    );

    // -------------------------------------------------------------------------
    // Check 7 (early pass for bed faces): Bed Adhesion & Tipping Stability
    // -------------------------------------------------------------------------
    let bed_eval = evaluate_part_bed_adhesion(mesh, &inv, layer_h, &face_normals, &face_areas, &face_z_bounds);
    let z_min = bed_eval.z_min;
    let bed_tol = bed_eval.bed_tol;
    let is_bed_face = bed_eval.is_bed_face;
    let bed_area = bed_eval.bed_area;
    let com = bed_eval.com;
    let h_to_w = bed_eval.h_to_w;
    let com_inside = bed_eval.com_inside;

    for (fi, &is_bed) in is_bed_face.iter().enumerate() {
        if is_bed {
            bump(&mut face_severities, fi, FaceSeverity::BedContact);
        }
    }

    stats.com_mm = com.to_array();
    stats.bed_contact_area_mm2 = finite_or_zero(bed_area);
    stats.height_to_width_ratio = finite_or_zero(h_to_w);

    let mut bed_status = DfmCheckStatus::Pass;

    if printer.tech == Tech::Fdm && !com_inside {
        bed_status = DfmCheckStatus::Fail;
        issues.push(DfmIssue {
            check: "bed_adhesion".into(),
            severity: FaceSeverity::Critical,
            message: format!(
                "center of mass ({:.2}, {:.2}, {:.2}) mm projects outside bed contact footprint — part will tip",
                com.x, com.y, com.z
            ),
            count: 1,
            affected_faces: (0..n_faces).filter(|&fi| is_bed_face[fi]).collect(),
            location_mm: Some(com.to_array()),
            measured_value: Some(bed_area),
            threshold_value: None,
        });
    }

    if printer.tech == Tech::Fdm {
        if bed_area < 4.0 {
            bed_status = DfmCheckStatus::Fail;
            let bed_faces: Vec<usize> = (0..n_faces).filter(|&fi| is_bed_face[fi]).collect();
            for &fi in &bed_faces {
                bump(&mut face_severities, fi, FaceSeverity::Critical);
            }
            issues.push(DfmIssue {
                check: "bed_adhesion".into(),
                severity: FaceSeverity::Critical,
                message: format!(
                    "bed contact area is {:.2} mm^2 (< 4.0 mm^2; point/edge contact requires re-orientation or raft)",
                    bed_area
                ),
                count: bed_faces.len().max(1),
                affected_faces: bed_faces,
                location_mm: Some([com.x, com.y, z_min]),
                measured_value: Some(bed_area),
                threshold_value: Some(4.0),
            });
        } else if bed_area < 100.0 {
            if bed_status == DfmCheckStatus::Pass {
                bed_status = DfmCheckStatus::Warn;
            }
            issues.push(DfmIssue {
                check: "bed_adhesion".into(),
                severity: FaceSeverity::Warning,
                message: format!(
                    "low bed contact area ({:.2} mm^2 < 100.0 mm^2); consider brim or re-orientation",
                    bed_area
                ),
                count: 1,
                affected_faces: (0..n_faces).filter(|&fi| is_bed_face[fi]).collect(),
                location_mm: Some([com.x, com.y, z_min]),
                measured_value: Some(bed_area),
                threshold_value: Some(100.0),
            });
        }

        let max_aspect = if matches!(printer.kinematics, crate::profiles::Kinematics::Bedslinger) {
            3.0
        } else {
            4.0
        };
        if h_to_w > max_aspect {
            if bed_status == DfmCheckStatus::Pass {
                bed_status = DfmCheckStatus::Warn;
            }
            issues.push(DfmIssue {
                check: "bed_adhesion".into(),
                severity: FaceSeverity::Warning,
                message: format!(
                    "tall/slender height-to-width ratio {:.2} exceeds {:.1} ({:?}); risk of wobble or bed detachment",
                    h_to_w, max_aspect, printer.kinematics
                ),
                count: 1,
                affected_faces: Vec::new(),
                location_mm: Some(com.to_array()),
                measured_value: Some(h_to_w),
                threshold_value: Some(max_aspect),
            });
        }
    }
    checks.insert("bed_adhesion".into(), bed_status);

    // -------------------------------------------------------------------------
    // Check 5: Bridge Spans vs Unsupported Ceilings
    // -------------------------------------------------------------------------
    let max_bridge_mm = options
        .max_bridge_mm
        .unwrap_or_else(|| printer.max_bridge_mm.min(material.max_bridge_mm));

    let mut is_ceiling_face = vec![false; n_faces];
    let mut is_bridge_face = vec![false; n_faces];
    for fi in 0..n_faces {
        if !is_bed_face[fi] && face_normals[fi].z < -0.98 && face_z_bounds[fi].0 > z_min + bed_tol {
            is_ceiling_face[fi] = true;
        }
    }

    let mut visited_ceiling = vec![false; n_faces];
    let mut bridge_count = 0usize;
    let mut unsupported_ceiling_count = 0usize;
    let mut bridge_status = DfmCheckStatus::Pass;

    for start_fi in 0..n_faces {
        if !is_ceiling_face[start_fi] || visited_ceiling[start_fi] {
            continue;
        }
        // BFS connected coplanar ceiling faces
        let mut cluster = Vec::new();
        let mut queue = vec![start_fi];
        visited_ceiling[start_fi] = true;
        let z_ref = mesh.face_centroid(start_fi).z;

        while let Some(cur) = queue.pop() {
            cluster.push(cur);
            let verts = &mesh.faces[cur].verts;
            for i in 0..verts.len() {
                let u = verts[i];
                let v = verts[(i + 1) % verts.len()];
                let ek = if u < v { (u, v) } else { (v, u) };
                if let Some(inc) = adj.edge_faces.get(&ek) {
                    for &nf in inc {
                        if nf != cur
                            && is_ceiling_face[nf]
                            && !visited_ceiling[nf]
                            && (mesh.face_centroid(nf).z - z_ref).abs() <= 0.1
                        {
                            visited_ceiling[nf] = true;
                            queue.push(nf);
                        }
                    }
                }
            }
        }

        let cluster_set: BTreeSet<usize> = cluster.iter().copied().collect();
        let cluster_area: f64 = cluster.iter().map(|&fi| face_areas[fi]).sum();
        if cluster_area < 1e-4 {
            continue;
        }
        let z_c = cluster.iter().map(|&fi| mesh.face_centroid(fi).z).sum::<f64>()
            / (cluster.len() as f64);

        // Classify boundary edges of cluster
        let mut support_edges: Vec<(usize, usize)> = Vec::new();
        let mut unsupported_edges: Vec<(usize, usize)> = Vec::new();
        let mut all_boundary_verts: BTreeSet<usize> = BTreeSet::new();
        let mut unsupported_verts: BTreeSet<usize> = BTreeSet::new();

        for &fi in &cluster {
            let verts = &mesh.faces[fi].verts;
            for i in 0..verts.len() {
                let u = verts[i];
                let v = verts[(i + 1) % verts.len()];
                let ek = if u < v { (u, v) } else { (v, u) };
                let Some(inc) = adj.edge_faces.get(&ek) else {
                    continue;
                };
                let in_cluster = inc.iter().filter(|f| cluster_set.contains(f)).count();
                if in_cluster != 1 {
                    continue;
                }
                all_boundary_verts.insert(u);
                all_boundary_verts.insert(v);

                let downward_supported = inc.iter().any(|&adj_f| {
                    !cluster_set.contains(&adj_f)
                        && edge_is_downward_supported_by_face(
                            mesh,
                            adj_f,
                            face_normals[adj_f],
                            u,
                            v,
                            z_c,
                            layer_h,
                        )
                });
                if downward_supported {
                    support_edges.push((u, v));
                } else {
                    unsupported_edges.push((u, v));
                    unsupported_verts.insert(u);
                    unsupported_verts.insert(v);
                }
            }
        }

        if printer.tech == Tech::Sls {
            for &fi in &cluster {
                is_bridge_face[fi] = true;
                bump(&mut face_severities, fi, FaceSeverity::Bridge);
            }
            bridge_count += cluster.len();
            continue;
        }

        let chains = build_edge_chains(&support_edges);

        // Determine whether this is an unsupported ceiling/cantilever or a bridge with a span
        let mut is_unsupported = false;
        let mut span_mm = 0.0f64;

        if chains.is_empty() {
            is_unsupported = true;
        } else if chains.len() == 1 {
            let (ref chain_verts, is_closed) = chains[0];
            if is_closed && unsupported_verts.is_empty() {
                let pts_2d: Vec<(f64, f64)> = all_boundary_verts
                    .iter()
                    .filter_map(|&vi| mesh.verts.get(vi).map(|p| (p.x, p.y)))
                    .collect();
                let hull_c = convex_hull_2d(&pts_2d);
                span_mm = if hull_c.len() >= 3 {
                    min_hull_caliper_width(&hull_c)
                } else {
                    0.0
                };
            } else if is_closed {
                is_unsupported = true;
            } else {
                // Single open chain: check if support vertices are collinear or if any free corner lies outside support hull
                let c_pts: Vec<(f64, f64)> = chain_verts
                    .iter()
                    .filter_map(|&vi| mesh.verts.get(vi).map(|p| (p.x, p.y)))
                    .collect();
                let support_hull = convex_hull_2d(&c_pts);
                let free_corner_outside_hull = support_hull.len() < 3
                    || hull_area_2d(&support_hull) < 1e-6
                    || unsupported_verts.iter().any(|&vi| {
                        mesh.verts.get(vi).is_some_and(|p| {
                            !point_in_convex_hull_2d((p.x, p.y), &support_hull, 0.5 * nozzle_mm)
                        })
                    });
                if is_nearly_collinear_2d(&c_pts, 0.5) || free_corner_outside_hull {
                    is_unsupported = true;
                } else {
                    // Multi-sided open U-shaped alcove: measure max excursion and open chord gap
                    let max_d = unsupported_verts
                        .iter()
                        .filter_map(|&vi| mesh.verts.get(vi))
                        .map(|p| min_dist_to_points_2d((p.x, p.y), &c_pts))
                        .fold(0.0f64, f64::max);
                    let chord_gap = match (c_pts.first(), c_pts.last()) {
                        (Some(a), Some(b)) => (b.0 - a.0).hypot(b.1 - a.1),
                        _ => 0.0,
                    };
                    span_mm = (2.0 * max_d).max(chord_gap);
                }
            }
        } else {
            // 2+ support chains: compute combined support hull, worst gap between chains, and worst unsupported ceiling excursion
            let chain_pts: Vec<Vec<(f64, f64)>> = chains
                .iter()
                .map(|c| {
                    c.0.iter()
                        .filter_map(|&vi| mesh.verts.get(vi).map(|p| (p.x, p.y)))
                        .collect()
                })
                .collect();
            let all_support_pts: Vec<(f64, f64)> =
                chain_pts.iter().flat_map(|c| c.iter().copied()).collect();
            let combined_hull = convex_hull_2d(&all_support_pts);
            let free_corner_outside_hull = !unsupported_verts.is_empty()
                && (combined_hull.len() < 3
                    || hull_area_2d(&combined_hull) < 1e-6
                    || unsupported_verts.iter().any(|&vi| {
                        mesh.verts.get(vi).is_some_and(|p| {
                            !point_in_convex_hull_2d((p.x, p.y), &combined_hull, 0.5 * nozzle_mm)
                        })
                    }));
            if free_corner_outside_hull {
                is_unsupported = true;
            }
            let mut max_chain_gap = 0.0f64;
            for i in 0..chain_pts.len() {
                let mut nearest_from_i = f64::INFINITY;
                for j in 0..chain_pts.len() {
                    if i == j {
                        continue;
                    }
                    let d = chain_gap_2d(&chain_pts[i], &chain_pts[j]);
                    if d < nearest_from_i {
                        nearest_from_i = d;
                    }
                }
                if nearest_from_i.is_finite() && nearest_from_i > max_chain_gap {
                    max_chain_gap = nearest_from_i;
                }
            }

            let mut max_ceiling_dist = 0.0f64;
            let dist_to_chains = |q: (f64, f64)| -> f64 {
                chain_pts
                    .iter()
                    .map(|c| min_pt_to_polyline_2d(q, c))
                    .fold(f64::INFINITY, f64::min)
            };
            for &(u, v) in &unsupported_edges {
                if u >= mesh.verts.len() || v >= mesh.verts.len() {
                    continue;
                }
                let pa = (mesh.verts[u].x, mesh.verts[u].y);
                let pb = (mesh.verts[v].x, mesh.verts[v].y);
                let elen = (pb.0 - pa.0).hypot(pb.1 - pa.1);
                let segs = if elen > 2.0 {
                    (elen / 2.0).ceil().clamp(2.0, 16.0) as usize
                } else {
                    2usize
                };
                for s in 0..=segs {
                    let t = s as f64 / segs as f64;
                    let q = (pa.0 + t * (pb.0 - pa.0), pa.1 + t * (pb.1 - pa.1));
                    let d = dist_to_chains(q);
                    if d.is_finite() && d > max_ceiling_dist {
                        max_ceiling_dist = d;
                    }
                }
            }
            for &fi in &cluster {
                for [ia, ib, ic] in mesh.triangulate_face(fi) {
                    if ia >= mesh.verts.len() || ib >= mesh.verts.len() || ic >= mesh.verts.len() {
                        continue;
                    }
                    let c3 = (mesh.verts[ia] + mesh.verts[ib] + mesh.verts[ic]) * (1.0 / 3.0);
                    let d = dist_to_chains((c3.x, c3.y));
                    if d.is_finite() && d > max_ceiling_dist {
                        max_ceiling_dist = d;
                    }
                }
            }
            span_mm = max_chain_gap.max(2.0 * max_ceiling_dist);
        }

        if is_unsupported {
            let sev = if cluster_area > 4.0 * nozzle_mm * nozzle_mm {
                FaceSeverity::Critical
            } else {
                FaceSeverity::Warning
            };
            for &fi in &cluster {
                bump(&mut face_severities, fi, sev);
            }
            unsupported_ceiling_count += cluster.len();
            if sev == FaceSeverity::Critical {
                bridge_status = DfmCheckStatus::Fail;
            } else if bridge_status == DfmCheckStatus::Pass {
                bridge_status = DfmCheckStatus::Warn;
            }
            let c_pt = mesh.face_centroid(cluster[0]);
            issues.push(DfmIssue {
                check: "bridges".into(),
                severity: sev,
                message: format!(
                    "unsupported downward ceiling / cantilever at z={:.2} mm (area {:.2} mm^2) requires supports",
                    z_c, cluster_area
                ),
                count: cluster.len(),
                affected_faces: cluster,
                location_mm: Some(c_pt.to_array()),
                measured_value: Some(cluster_area),
                threshold_value: Some(0.0),
            });
        } else if span_mm <= max_bridge_mm + 1e-4 {
            for &fi in &cluster {
                is_bridge_face[fi] = true;
                bump(&mut face_severities, fi, FaceSeverity::Bridge);
            }
            bridge_count += cluster.len();
        } else {
            let sev = if span_mm > 1.5 * max_bridge_mm || printer.tech == Tech::Msla {
                FaceSeverity::Critical
            } else {
                FaceSeverity::Warning
            };
            for &fi in &cluster {
                bump(&mut face_severities, fi, sev);
            }
            if sev == FaceSeverity::Critical {
                bridge_status = DfmCheckStatus::Fail;
            } else if bridge_status == DfmCheckStatus::Pass {
                bridge_status = DfmCheckStatus::Warn;
            }
            let c_pt = mesh.face_centroid(cluster[0]);
            issues.push(DfmIssue {
                check: "bridges".into(),
                severity: sev,
                message: format!(
                    "bridge span {:.2} mm exceeds safe limit {:.2} mm at z={:.2} mm",
                    span_mm, max_bridge_mm, z_c
                ),
                count: cluster.len(),
                affected_faces: cluster,
                location_mm: Some(c_pt.to_array()),
                measured_value: Some(span_mm),
                threshold_value: Some(max_bridge_mm),
            });
        }
    }
    stats.bridge_face_count = bridge_count;
    stats.unsupported_ceiling_count = unsupported_ceiling_count;
    checks.insert("bridges".into(), bridge_status);

    // -------------------------------------------------------------------------
    // Check 3: Overhang Angles
    // -------------------------------------------------------------------------
    let limit_deg = options
        .overhang_deg
        .unwrap_or_else(|| printer.default_overhang_deg.min(material.max_overhang_deg));

    if printer.tech == Tech::Sls || limit_deg >= 89.9 {
        checks.insert("overhangs".into(), DfmCheckStatus::Pass);
    } else {
        let nz_warn = -limit_deg.to_radians().sin();
        let nz_crit = -(limit_deg + 15.0).min(85.0).to_radians().sin();

        let mut oh_faces = Vec::new();
        let mut oh_area = 0.0f64;
        let mut oh_crit_area = 0.0f64;
        let mut worst_nz = 0.0f64;

        for fi in 0..n_faces {
            if is_bed_face[fi] || is_bridge_face[fi] || is_ceiling_face[fi] {
                continue;
            }
            let nz = face_normals[fi].z;
            if nz < nz_warn {
                let area = face_areas[fi];
                oh_faces.push(fi);
                oh_area += area;
                if nz < worst_nz {
                    worst_nz = nz;
                }
                if nz < nz_crit {
                    oh_crit_area += area;
                    bump(&mut face_severities, fi, FaceSeverity::Critical);
                } else {
                    bump(&mut face_severities, fi, FaceSeverity::Warning);
                }
            }
        }

        stats.overhang_face_count = oh_faces.len();
        stats.overhang_area_mm2 = finite_or_zero(oh_area);

        let min_sig_area = (layer_h * nozzle_mm).min(1.0);
        if oh_faces.is_empty() || (oh_area < 1.0 && oh_area < min_sig_area) {
            checks.insert("overhangs".into(), DfmCheckStatus::Pass);
        } else if oh_crit_area >= 4.0 {
            let worst_deg = (-worst_nz).clamp(-1.0, 1.0).asin().to_degrees();
            checks.insert("overhangs".into(), DfmCheckStatus::Fail);
            issues.push(DfmIssue {
                check: "overhangs".into(),
                severity: FaceSeverity::Critical,
                message: format!(
                    "severe overhangs up to {:.1} deg from vertical (limit {:.1} deg, {:.2} mm^2 across {} faces)",
                    worst_deg,
                    limit_deg,
                    oh_area,
                    oh_faces.len()
                ),
                count: oh_faces.len(),
                affected_faces: oh_faces,
                location_mm: None,
                measured_value: Some(worst_deg),
                threshold_value: Some(limit_deg),
            });
        } else {
            let worst_deg = (-worst_nz).clamp(-1.0, 1.0).asin().to_degrees();
            checks.insert("overhangs".into(), DfmCheckStatus::Warn);
            issues.push(DfmIssue {
                check: "overhangs".into(),
                severity: FaceSeverity::Warning,
                message: format!(
                    "moderate overhangs up to {:.1} deg from vertical (limit {:.1} deg, {:.2} mm^2)",
                    worst_deg, limit_deg, oh_area
                ),
                count: oh_faces.len(),
                affected_faces: oh_faces,
                location_mm: None,
                measured_value: Some(worst_deg),
                threshold_value: Some(limit_deg),
            });
        }
    }

    // -------------------------------------------------------------------------
    // Check 4: Floating Islands (Prong A Vertex-Plateau DSU + Prong B 2D Slice Contours)
    // -------------------------------------------------------------------------
    if printer.tech == Tech::Sls {
        checks.insert("floating_islands".into(), DfmCheckStatus::Pass);
    } else {
        let mut island_faces = BTreeSet::new();
        let mut island_locations: Vec<[f64; 3]> = Vec::new();
        let mut plateau_z_levels: Vec<f64> = Vec::new();

        // Prong A: Vertex-Plateau Local Z-Minima
        let n_verts = mesh.verts.len();
        let mut dsu: Vec<usize> = (0..n_verts).collect();
        for &(u, v) in adj.edge_faces.keys() {
            if u < n_verts
                && v < n_verts
                && (mesh.verts[u].z - mesh.verts[v].z).abs() <= 1e-4
            {
                dsu_union(&mut dsu, u, v);
            }
        }
        let mut plateau_verts: HashMap<usize, Vec<usize>> = HashMap::new();
        for vi in 0..n_verts {
            let root = dsu_find(&mut dsu, vi);
            plateau_verts.entry(root).or_default().push(vi);
        }

        // Build vertex->neighbors adjacency from edge keys
        let mut vert_neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
        for &(u, v) in adj.edge_faces.keys() {
            if u < n_verts && v < n_verts {
                vert_neighbors[u].push(v);
                vert_neighbors[v].push(u);
            }
        }
        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
        for (fi, f) in mesh.faces.iter().enumerate() {
            for &vi in &f.verts {
                if vi < n_verts {
                    vert_faces[vi].push(fi);
                }
            }
        }

        for p_verts in plateau_verts.values() {
            let z_p = p_verts
                .iter()
                .map(|&vi| mesh.verts[vi].z)
                .fold(f64::INFINITY, f64::min);
            if z_p <= z_min + bed_tol {
                continue;
            }
            let root_p = dsu_find(&mut dsu, p_verts[0]);
            let mut has_lower_neighbor = false;
            for &vi in p_verts {
                for &nb in &vert_neighbors[vi] {
                    if dsu_find(&mut dsu, nb) != root_p && mesh.verts[nb].z < z_p - 1e-4 {
                        has_lower_neighbor = true;
                        break;
                    }
                }
                if has_lower_neighbor {
                    break;
                }
            }
            let mut has_downward_face = false;
            for &vi in p_verts {
                for &fi in &vert_faces[vi] {
                    if face_normals[fi].z < -1e-3 {
                        has_downward_face = true;
                        break;
                    }
                }
                if has_downward_face {
                    break;
                }
            }
            if !has_lower_neighbor && has_downward_face {
                plateau_z_levels.push(z_p);
                let mut sum_x = 0.0;
                let mut sum_y = 0.0;
                for &vi in p_verts {
                    sum_x += mesh.verts[vi].x;
                    sum_y += mesh.verts[vi].y;
                    for &fi in &vert_faces[vi] {
                        island_faces.insert(fi);
                    }
                }
                let inv_len = 1.0 / (p_verts.len() as f64);
                island_locations.push([sum_x * inv_len, sum_y * inv_len, z_p]);
            }
        }

        // Prong B: Custom 2D Slice-Contour Extractor & Winding-Number XY Overlap
        let z_max = inv.bbox_max[2];
        if sz > layer_h * 0.5 {
            let mut z_sched = Vec::new();
            let dz_step = options
                .slice_step_mm
                .unwrap_or_else(|| (sz / 48.0).clamp(layer_h * 2.0, 2.5))
                .max(0.05);
            z_sched.push(z_min + 0.25 * layer_h);
            let mut z_cur = z_min + dz_step;
            while z_cur < z_max - 1e-4 && z_sched.len() < 96 {
                z_sched.push(z_cur);
                z_cur += dz_step;
            }
            for &zp in &plateau_z_levels {
                let z_above = zp + 0.25 * layer_h;
                if z_above > z_min + 1e-4 && z_above < z_max - 1e-4 {
                    z_sched.push(z_above);
                }
            }
            for fi in 0..n_faces {
                if face_normals[fi].z.abs() > 0.98 {
                    let z_above = face_z_bounds[fi].0 + 0.25 * layer_h;
                    if z_above > z_min + 1e-4 && z_above < z_max - 1e-4 {
                        z_sched.push(z_above);
                    }
                }
            }
            z_sched.sort_by(|a, b| a.total_cmp(b));
            let mut dedup_z: Vec<f64> = Vec::with_capacity(z_sched.len());
            for z in z_sched {
                if dedup_z.last().is_none_or(|&prev| (z - prev).abs() > 1e-3) {
                    dedup_z.push(z);
                }
                if dedup_z.len() >= 128 {
                    break;
                }
            }

            let support_tol = (0.5 * nozzle_mm).max(0.15);
            let mut prev_z = dedup_z.first().copied().unwrap_or(z_min);
            let mut prev_loops: Vec<SliceLoop> = if let Some(&z0) = dedup_z.first() {
                extract_slice_loops(mesh, z0)
            } else {
                Vec::new()
            };

            for &zk in dedup_z.iter().skip(1) {
                let cur_loops = extract_slice_loops(mesh, zk);
                let mut refine_loops_cache: Option<Vec<SliceLoop>> = None;
                for lp in &cur_loops {
                    if lp.is_hole || lp.pts.len() < 3 {
                        continue;
                    }
                    if !is_loop_supported_by_prev(lp, &cur_loops, &prev_loops, support_tol) {
                        let supported_at_layer = if zk - prev_z > layer_h + 1e-6 {
                            let z_ref = (zk - layer_h).max(z_min + 0.25 * layer_h);
                            let ref_loops = refine_loops_cache
                                .get_or_insert_with(|| extract_slice_loops(mesh, z_ref));
                            is_loop_supported_by_prev(lp, &cur_loops, ref_loops, support_tol)
                        } else {
                            false
                        };
                        if !supported_at_layer {
                            for &fi in &lp.face_indices {
                                island_faces.insert(fi);
                            }
                            if let Some(p0) = lp.pts.first() {
                                island_locations.push([p0.0, p0.1, zk]);
                            }
                        }
                    }
                }
                prev_loops = cur_loops;
                prev_z = zk;
            }
        }

        if island_faces.is_empty() {
            checks.insert("floating_islands".into(), DfmCheckStatus::Pass);
        } else {
            for &fi in &island_faces {
                bump(&mut face_severities, fi, FaceSeverity::Critical);
            }
            let island_count = island_locations.len().max(1);
            stats.floating_island_count = island_count;
            let loc = island_locations.first().copied();
            let affected: Vec<usize> = island_faces.into_iter().collect();
            checks.insert("floating_islands".into(), DfmCheckStatus::Fail);
            issues.push(DfmIssue {
                check: "floating_islands".into(),
                severity: FaceSeverity::Critical,
                message: format!(
                    "detected {} floating island region(s) disconnected from underlying layers/bed",
                    island_count
                ),
                count: island_count,
                affected_faces: affected,
                location_mm: loc,
                measured_value: Some(island_count as f64),
                threshold_value: Some(0.0),
            });
        }
    }

    // -------------------------------------------------------------------------
    // Check 6: Minimum Wall Thickness (5-Ray Cone BVH)
    // -------------------------------------------------------------------------
    let min_wall = options
        .min_wall_mm
        .unwrap_or_else(|| printer.min_wall_mm.max(material.min_wall_mm));

    if options.skip_wall_thickness {
        checks.insert("wall_thickness".into(), DfmCheckStatus::Skipped);
    } else {
        let bvh = TriBvh::build(mesh);
        let cone_angle = 12.0f64.to_radians();
        let cos_a = cone_angle.cos();
        let sin_a = cone_angle.sin();
        let cos_20 = 20.0f64.to_radians().cos();
        let edge_margin = 1.05 * min_wall;
        let large_face_area_thresh = (4.0 * min_wall).powi(2);
        let mut extra_sample_budget = 4096usize;

        let (patches, face_to_patch) =
            build_planar_patches(mesh, &adj, &face_normals, &face_areas);

        let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); mesh.verts.len()];
        for (fi, f) in mesh.faces.iter().enumerate() {
            for &vi in &f.verts {
                if vi < mesh.verts.len() {
                    vert_faces[vi].push(fi);
                }
            }
        }
        let mut vert_neighbors: Vec<Vec<(usize, f64)>> = vec![Vec::new(); mesh.verts.len()];
        for &(u, v) in adj.edge_faces.keys() {
            if u < mesh.verts.len() && v < mesh.verts.len() && u != v {
                let len = (mesh.verts[v] - mesh.verts[u]).len();
                if len.is_finite() {
                    vert_neighbors[u].push((v, len));
                    vert_neighbors[v].push((u, len));
                }
            }
        }

        let mut t_face_min = vec![f64::INFINITY; n_faces];
        let mut sample_pts: Vec<(Vec3, usize)> = Vec::with_capacity(32);

        for (patch_idx, patch) in patches.iter().enumerate() {
            let n_out = patch.normal;
            if !n_out.is_finite() || n_out.len_sq() < 0.5 || patch.area < 1e-6 {
                continue;
            }
            let inward = -n_out;
            let (u, v) = ortho_basis(inward);
            let dirs = [
                inward,
                (inward * cos_a + u * sin_a).normalized(),
                (inward * cos_a - u * sin_a).normalized(),
                (inward * cos_a + v * sin_a).normalized(),
                (inward * cos_a - v * sin_a).normalized(),
            ];

            let patch_tris = collect_patch_triangles(mesh, patch);
            if patch_tris.is_empty() {
                continue;
            }

            sample_pts.clear();

            // Tier A: Primary interior sample + interior grid samples (respecting edge_margin)
            let primary_sample = if patch.faces.len() == 1
                && mesh.faces[patch.faces[0]].verts.len() <= 4
            {
                let fi = patch.faces[0];
                (mesh.face_centroid(fi), fi)
            } else {
                let mut best_d = -1.0f64;
                let mut best_area2 = -1.0f64;
                let mut best = None;
                for tri in &patch_tris {
                    let c3 = (tri.va + tri.vb + tri.vc) * (1.0 / 3.0);
                    let c2 = (
                        (tri.a2.0 + tri.b2.0 + tri.c2.0) / 3.0,
                        (tri.a2.1 + tri.b2.1 + tri.c2.1) / 3.0,
                    );
                    let d_bnd = min_dist_to_patch_boundary_2d(c2, &patch.boundary_edges);
                    let key_d = d_bnd.min(edge_margin);
                    if key_d > best_d + 1e-9
                        || ((key_d - best_d).abs() <= 1e-9 && tri.area2 > best_area2)
                    {
                        best_d = key_d;
                        best_area2 = tri.area2;
                        best = Some((c3, tri.face_idx));
                    }
                }
                best.unwrap_or_else(|| {
                    let fi = patch.faces[0];
                    (mesh.face_centroid(fi), fi)
                })
            };
            push_unique_sample(&mut sample_pts, primary_sample.0, primary_sample.1);

            if patch.area > large_face_area_thresh && extra_sample_budget > 0 {
                let added = collect_patch_interior_samples(
                    patch,
                    &patch_tris,
                    min_wall,
                    extra_sample_budget.min(25),
                    &mut sample_pts,
                );
                extra_sample_budget = extra_sample_budget.saturating_sub(added);
            }

            // Tier B: Narrow-region or <= 20 deg convex edge per-face centroid fallback
            for &fi in &patch.faces {
                if face_areas[fi] < 1e-6 {
                    continue;
                }
                let c3 = mesh.face_centroid(fi);
                let d_vec = c3 - patch.origin;
                let c2 = (d_vec.dot(patch.u_axis), d_vec.dot(patch.v_axis));
                let Some((nearest_be, d_bnd)) =
                    nearest_patch_boundary_edge_2d(c2, &patch.boundary_edges)
                else {
                    continue;
                };
                if d_bnd < edge_margin {
                    let is_razor_convex = nearest_be.adj_face.is_some_and(|af| {
                        is_convex_boundary_edge(mesh, n_out, nearest_be, face_normals[af])
                            && n_out.dot(face_normals[af]) <= -cos_20
                    });
                    if is_razor_convex
                        || local_patch_width_2d(patch, c2, nearest_be, d_bnd) < 2.0 * min_wall
                    {
                        push_unique_sample(&mut sample_pts, c3, fi);
                    }
                }
            }

            // Tier C: Explicit < 20 deg convex razor-edge & narrow-cap blunt-razor inward probe
            for be in &patch.boundary_edges {
                let Some(af) = be.adj_face else {
                    continue;
                };
                if !is_convex_boundary_edge(mesh, n_out, be, face_normals[af]) {
                    continue;
                }
                let direct_razor = n_out.dot(face_normals[af]) <= -cos_20;
                let blunt_razor = !direct_razor
                    && is_blunt_razor_boundary_edge(
                        mesh,
                        &patches,
                        patch_idx,
                        be,
                        n_out,
                        min_wall,
                        cos_20,
                    );
                if !direct_razor && !blunt_razor {
                    continue;
                }
                let ex = be.b2.0 - be.a2.0;
                let ey = be.b2.1 - be.a2.1;
                let elen = ex.hypot(ey);
                if elen < 1e-9 {
                    continue;
                }
                let mid2 = (0.5 * (be.a2.0 + be.b2.0), 0.5 * (be.a2.1 + be.b2.1));
                let inward2 = (-ey / elen, ex / elen);
                let probe_ds = if blunt_razor {
                    [0.15 * min_wall, 0.5 * min_wall]
                } else {
                    [0.5 * min_wall, 0.15 * min_wall]
                };
                for probe_d in probe_ds {
                    let q = (mid2.0 + inward2.0 * probe_d, mid2.1 + inward2.1 * probe_d);
                    if let Some((pt3, owner_fi)) = find_pt_in_patch_tris(q, &patch_tris) {
                        push_unique_sample(&mut sample_pts, pt3, owner_fi);
                        break;
                    }
                }
            }

            // Tier D: Acute/opposing-face boundary vertex tip probes (catches < 20 deg pointed cones, pyramids & wide/chisel spearheads)
            collect_patch_vertex_tip_samples(
                mesh,
                patch_idx,
                patch,
                &patch_tris,
                &vert_faces,
                &vert_neighbors,
                &face_to_patch,
                &face_normals,
                cos_20,
                min_wall,
                32,
                &mut sample_pts,
            );

            for &(origin, owner_fi) in &sample_pts {
                for dir in dirs {
                    if let Some(hit) = bvh.raycast_min_t(origin, dir, 1e-7, Some(owner_fi)) {
                        if hit.face_idx < n_faces && face_to_patch[hit.face_idx] == patch_idx {
                            continue;
                        }
                        if dir.dot(hit.normal) <= 0.25 || n_out.dot(hit.normal) >= -0.25 {
                            continue;
                        }
                        if hit.t < min_wall
                            && is_watertight_ok
                            && inv.signed_volume > 0.0
                            && n_out.dot(hit.normal) > -cos_20
                            && (is_convex_corner_self_hit(
                                mesh,
                                &patches,
                                &face_to_patch,
                                patch_idx,
                                origin,
                                &hit,
                                min_wall,
                            ) || is_convex_apex_self_hit(
                                mesh,
                                &patches,
                                &face_to_patch,
                                patch_idx,
                                origin,
                                &hit,
                                min_wall,
                            ))
                        {
                            continue;
                        }
                        if hit.t < t_face_min[owner_fi] {
                            t_face_min[owner_fi] = hit.t;
                        }
                    }
                }
            }
        }

        let mut thin_crit_faces = Vec::new();
        let mut thin_warn_faces = Vec::new();
        let mut min_wall_measured = f64::INFINITY;

        for (fi, &t_face_min) in t_face_min.iter().enumerate() {
            if t_face_min.is_finite() {
                if t_face_min < min_wall_measured {
                    min_wall_measured = t_face_min;
                }
                if t_face_min < min_wall {
                    if t_face_min < 0.5 * min_wall {
                        bump(&mut face_severities, fi, FaceSeverity::Critical);
                        thin_crit_faces.push(fi);
                    } else {
                        bump(&mut face_severities, fi, FaceSeverity::Warning);
                        thin_warn_faces.push(fi);
                    }
                }
            }
        }

        stats.min_wall_measured_mm = if min_wall_measured.is_finite() {
            Some(min_wall_measured)
        } else {
            None
        };
        let total_thin = thin_crit_faces.len() + thin_warn_faces.len();
        stats.thin_wall_face_count = total_thin;

        if total_thin == 0 {
            checks.insert("wall_thickness".into(), DfmCheckStatus::Pass);
        } else if !thin_crit_faces.is_empty() {
            checks.insert("wall_thickness".into(), DfmCheckStatus::Fail);
            let mut all_thin = thin_crit_faces;
            all_thin.extend(thin_warn_faces);
            issues.push(DfmIssue {
                check: "wall_thickness".into(),
                severity: FaceSeverity::Critical,
                message: format!(
                    "critically thin walls detected: min {:.3} mm < {:.2} mm limit ({} faces)",
                    stats.min_wall_measured_mm.unwrap_or(0.0),
                    min_wall,
                    all_thin.len()
                ),
                count: all_thin.len(),
                affected_faces: all_thin,
                location_mm: None,
                measured_value: stats.min_wall_measured_mm,
                threshold_value: Some(min_wall),
            });
        } else {
            checks.insert("wall_thickness".into(), DfmCheckStatus::Warn);
            issues.push(DfmIssue {
                check: "wall_thickness".into(),
                severity: FaceSeverity::Warning,
                message: format!(
                    "thin walls detected: min {:.3} mm < {:.2} mm recommended ({} faces)",
                    stats.min_wall_measured_mm.unwrap_or(0.0),
                    min_wall,
                    thin_warn_faces.len()
                ),
                count: thin_warn_faces.len(),
                affected_faces: thin_warn_faces,
                location_mm: None,
                measured_value: stats.min_wall_measured_mm,
                threshold_value: Some(min_wall),
            });
        }
    }

    // -------------------------------------------------------------------------
    // Check 8: Clearance (single mesh -> Pass)
    // -------------------------------------------------------------------------
    checks.insert("clearance".into(), DfmCheckStatus::Pass);

    // -------------------------------------------------------------------------
    // Check 9: Material Compatibility & AMS/MMU Swaps / Purge / Mass / Time
    // -------------------------------------------------------------------------
    let mut mat_status = DfmCheckStatus::Pass;
    let mut used_mats = BTreeSet::new();
    for f in &mesh.faces {
        used_mats.insert(f.mat_id);
    }
    let unique_mats = used_mats.len().max(1);
    stats.unique_materials = unique_mats;

    if material.tech != printer.tech {
        mat_status = DfmCheckStatus::Fail;
        issues.push(DfmIssue {
            check: "material_and_swaps".into(),
            severity: FaceSeverity::Critical,
            message: format!(
                "material '{}' ({:?}) is incompatible with printer '{}' ({:?})",
                material.id, material.tech, printer.id, printer.tech
            ),
            count: 1,
            affected_faces: Vec::new(),
            location_mm: None,
            measured_value: None,
            threshold_value: None,
        });
    }
    if material.requires_enclosure && !printer.enclosed {
        if mat_status == DfmCheckStatus::Pass {
            mat_status = DfmCheckStatus::Warn;
        }
        issues.push(DfmIssue {
            check: "material_and_swaps".into(),
            severity: FaceSeverity::Warning,
            message: format!(
                "material '{}' requires an enclosed chamber to prevent warping ('{}' is open-frame)",
                material.id, printer.id
            ),
            count: 1,
            affected_faces: Vec::new(),
            location_mm: None,
            measured_value: None,
            threshold_value: None,
        });
    }
    if material.requires_hardened_nozzle && !printer.hardened_nozzle {
        if mat_status == DfmCheckStatus::Pass {
            mat_status = DfmCheckStatus::Warn;
        }
        issues.push(DfmIssue {
            check: "material_and_swaps".into(),
            severity: FaceSeverity::Warning,
            message: format!(
                "abrasive material '{}' requires a hardened nozzle ('{}' ships with stock brass/stainless)",
                material.id, printer.id
            ),
            count: 1,
            affected_faces: Vec::new(),
            location_mm: None,
            measured_value: None,
            threshold_value: None,
        });
    }
    if unique_mats > printer.multi_material_slots as usize {
        let sev = if printer.tech == Tech::Fdm {
            if mat_status == DfmCheckStatus::Pass {
                mat_status = DfmCheckStatus::Warn;
            }
            FaceSeverity::Warning
        } else {
            mat_status = DfmCheckStatus::Fail;
            FaceSeverity::Critical
        };
        issues.push(DfmIssue {
            check: "material_and_swaps".into(),
            severity: sev,
            message: format!(
                "mesh uses {} materials, exceeding {} multi-material slot(s) on '{}'",
                unique_mats, printer.multi_material_slots, printer.id
            ),
            count: unique_mats,
            affected_faces: Vec::new(),
            location_mm: None,
            measured_value: Some(unique_mats as f64),
            threshold_value: Some(printer.multi_material_slots as f64),
        });
    }

    // Z-layer band swap count
    let num_layers = ((sz / layer_h).ceil() as usize).clamp(1, 50_000);
    let eff_layer_h = if num_layers == 50_000 && sz > 0.0 {
        sz / 50_000.0
    } else {
        layer_h
    };
    let mut layer_mats: Vec<Vec<u16>> = vec![Vec::new(); num_layers];
    for (fi, f) in mesh.faces.iter().enumerate() {
        let (fz0, fz1) = face_z_bounds[fi];
        let l0 = (((fz0 - z_min) / eff_layer_h).floor() as isize).clamp(0, (num_layers - 1) as isize)
            as usize;
        let l1 = (((fz1 - z_min) / eff_layer_h).floor() as isize).clamp(0, (num_layers - 1) as isize)
            as usize;
        for lm in &mut layer_mats[l0..=l1] {
            if !lm.contains(&f.mat_id) {
                lm.push(f.mat_id);
            }
        }
    }

    let mut swaps = 0usize;
    let mut active_mat: Option<u16> = None;
    for lm in &mut layer_mats {
        if lm.is_empty() {
            continue;
        }
        lm.sort_unstable();
        let k = lm.len();
        match active_mat {
            None => {
                swaps += k - 1;
                active_mat = lm.last().copied();
            }
            Some(cur) => {
                if lm.contains(&cur) {
                    if k > 1 {
                        swaps += k - 1;
                        // Prefer ending on another material in this layer
                        active_mat = lm.iter().copied().find(|&m| m != cur).or(Some(cur));
                    }
                } else {
                    swaps += k;
                    active_mat = lm.last().copied();
                }
            }
        }
    }
    stats.ams_swap_count = swaps;

    let (purge_vol_per_swap, swap_time_s) = if unique_mats <= 1 || !printer.purge.supported {
        (0.0, 0.0)
    } else if printer.toolheads >= unique_mats as u16 {
        (printer.purge.purge_volume_mm3_per_swap, printer.purge.swap_time_s)
    } else if printer.toolheads > 1 {
        // Multi-nozzle machine forced to use AMS for >toolheads colors
        (450.0, 55.0)
    } else {
        (printer.purge.purge_volume_mm3_per_swap, printer.purge.swap_time_s)
    };

    let purge_mass_g = swaps as f64 * purge_vol_per_swap * 1e-3 * material.density_g_cm3;
    let shell_vol = (inv.surface_area * (options.wall_loops.max(1) as f64 * nozzle_mm)).min(inv.volume);
    let extruded_vol = if printer.tech == Tech::Fdm {
        shell_vol + (inv.volume - shell_vol).max(0.0) * options.infill_ratio.clamp(0.05, 1.0)
    } else {
        inv.volume
    };
    let part_mass_g = extruded_vol * 1e-3 * material.density_g_cm3;
    let print_time_min = match printer.tech {
        Tech::Fdm => {
            extruded_vol / (material.max_volumetric_flow_mm3_s.max(1.0) * 0.65) / 60.0
                + (num_layers as f64) * 1.2 / 60.0
        }
        Tech::Msla => (num_layers as f64) * 3.5 / 60.0,
        Tech::Sls => (num_layers as f64) * 8.0 / 60.0,
    };
    let swap_time_min = (swaps as f64) * swap_time_s / 60.0;

    stats.part_mass_g = finite_or_zero(part_mass_g);
    stats.purge_mass_g = finite_or_zero(purge_mass_g);
    stats.total_mass_g = finite_or_zero(part_mass_g + purge_mass_g);
    stats.print_time_min = finite_or_zero(print_time_min);
    stats.swap_time_min = finite_or_zero(swap_time_min);
    stats.total_time_min = finite_or_zero(print_time_min + swap_time_min);

    if purge_mass_g > 0.5 * part_mass_g && swaps > 10 {
        if mat_status == DfmCheckStatus::Pass {
            mat_status = DfmCheckStatus::Warn;
        }
        issues.push(DfmIssue {
            check: "material_and_swaps".into(),
            severity: FaceSeverity::Warning,
            message: format!(
                "high AMS/MMU purge waste: {:.1} g purge for {:.1} g part across {} swaps",
                purge_mass_g, part_mass_g, swaps
            ),
            count: swaps,
            affected_faces: Vec::new(),
            location_mm: None,
            measured_value: Some(purge_mass_g),
            threshold_value: Some(0.5 * part_mass_g),
        });
    }
    checks.insert("material_and_swaps".into(), mat_status);

    let printable = !issues.iter().any(|iss| iss.severity == FaceSeverity::Critical);

    DfmReport {
        printable,
        printer_id: printer.id.into(),
        material_id: material.id.into(),
        checks,
        issues,
        stats,
        face_severities,
    }
}

pub fn audit_scene(
    scene: &Scene,
    printer: &PrinterProfile,
    material: &MaterialProfile,
    options: &DfmOptions,
) -> DfmReport {
    let raw_parts: Vec<_> = scene
        .placed_nodes()
        .map(|node| (node.name, node.world_mesh()))
        .collect();
    if raw_parts.is_empty() {
        return audit_mesh(&PolyMesh::new(), printer, material, options);
    }

    let has_invalid_part = raw_parts.iter().any(|(_, part)| {
        part.verts.iter().any(|v| !v.is_finite())
            || part
                .faces
                .iter()
                .any(|f| f.verts.iter().any(|&vi| vi >= part.verts.len()))
    });
    if has_invalid_part {
        let total_faces: usize = raw_parts.iter().map(|(_, p)| p.faces.len()).sum();
        let mut checks = BTreeMap::new();
        checks.insert("watertight".into(), DfmCheckStatus::Fail);
        for key in [
            "build_volume",
            "overhangs",
            "floating_islands",
            "bridges",
            "wall_thickness",
            "bed_adhesion",
            "clearance",
            "material_and_swaps",
        ] {
            checks.insert(key.into(), DfmCheckStatus::Skipped);
        }
        return DfmReport {
            printable: false,
            printer_id: printer.id.into(),
            material_id: material.id.into(),
            checks,
            issues: vec![DfmIssue {
                check: "watertight".into(),
                severity: FaceSeverity::Critical,
                message: "scene contains non-finite vertex coordinates or out-of-bounds vertex indices".into(),
                count: total_faces.max(1),
                affected_faces: Vec::new(),
                location_mm: None,
                measured_value: None,
                threshold_value: None,
            }],
            stats: PrintStats::default(),
            face_severities: vec![FaceSeverity::Critical; total_faces],
        };
    }

    let mut empty_part_names: Vec<String> = Vec::new();
    let mut merged = PolyMesh::new();
    let mut parts: Vec<(&str, &PolyMesh, std::ops::Range<usize>, Aabb)> =
        Vec::with_capacity(raw_parts.len());
    for &(name, ref part) in &raw_parts {
        if part.verts.is_empty() || part.faces.is_empty() {
            empty_part_names.push(name.to_owned());
            continue;
        }
        let start = merged.faces.len();
        merged.append_mesh(part);
        let end = merged.faces.len();
        parts.push((name, part, start..end, part.aabb()));
    }

    let mut report = audit_mesh(&merged, printer, material, options);
    if !empty_part_names.is_empty() {
        report.checks.insert("watertight".into(), DfmCheckStatus::Fail);
        report.issues.push(DfmIssue {
            check: "watertight".into(),
            severity: FaceSeverity::Critical,
            message: format!(
                "scene contains empty part(s) with no vertices or faces: {}",
                empty_part_names.join(", ")
            ),
            count: empty_part_names.len(),
            affected_faces: Vec::new(),
            location_mm: None,
            measured_value: None,
            threshold_value: None,
        });
        if parts.len() < 2 {
            report.checks.insert("clearance".into(), DfmCheckStatus::Skipped);
        }
        report.printable = false;
    }
    if parts.len() < 2 {
        return report;
    }

    let min_clearance = options
        .min_clearance_mm
        .unwrap_or_else(|| printer.min_clearance_mm.max(material.min_clearance_mm));

    let mut min_dist_seen = f64::INFINITY;
    let mut clearance_status = DfmCheckStatus::Pass;

    for i in 0..parts.len() {
        for j in (i + 1)..parts.len() {
            let (ref name_a, part_a, ref range_a, ref bb_a) = parts[i];
            let (ref name_b, part_b, ref range_b, ref bb_b) = parts[j];
            if !bb_a.is_valid() || !bb_b.is_valid() {
                continue;
            }
            let gx = (bb_a.min.x - bb_b.max.x).max(bb_b.min.x - bb_a.max.x).max(0.0);
            let gy = (bb_a.min.y - bb_b.max.y).max(bb_b.min.y - bb_a.max.y).max(0.0);
            let gz = (bb_a.min.z - bb_b.max.z).max(bb_b.min.z - bb_a.max.z).max(0.0);
            let aabb_dist = (gx * gx + gy * gy + gz * gz).sqrt();
            if aabb_dist > min_clearance + 1.0 && aabb_dist > min_dist_seen {
                continue;
            }

            let rep = clearance(part_a, part_b);
            if rep.min_distance < min_dist_seen {
                min_dist_seen = rep.min_distance;
            }

            if rep.intersecting {
                clearance_status = DfmCheckStatus::Fail;
                let mut affected = Vec::new();
                collect_overlapping_faces(part_a, range_a.start, bb_b, 0.5, &mut affected);
                collect_overlapping_faces(part_b, range_b.start, bb_a, 0.5, &mut affected);
                for &fi in &affected {
                    bump(&mut report.face_severities, fi, FaceSeverity::Critical);
                }
                report.issues.push(DfmIssue {
                    check: "clearance".into(),
                    severity: FaceSeverity::Critical,
                    message: format!(
                        "parts '{}' and '{}' intersect (collision)",
                        name_a, name_b
                    ),
                    count: affected.len().max(1),
                    affected_faces: affected,
                    location_mm: Some(rep.closest_a),
                    measured_value: Some(0.0),
                    threshold_value: Some(min_clearance),
                });
            } else if rep.min_distance < min_clearance {
                let sev = if rep.min_distance < 0.5 * min_clearance {
                    clearance_status = DfmCheckStatus::Fail;
                    FaceSeverity::Critical
                } else {
                    if clearance_status == DfmCheckStatus::Pass {
                        clearance_status = DfmCheckStatus::Warn;
                    }
                    FaceSeverity::Warning
                };
                let pad = min_clearance + 0.5;
                let mut affected = Vec::new();
                collect_overlapping_faces(part_a, range_a.start, bb_b, pad, &mut affected);
                collect_overlapping_faces(part_b, range_b.start, bb_a, pad, &mut affected);
                for &fi in &affected {
                    bump(&mut report.face_severities, fi, sev);
                }
                report.issues.push(DfmIssue {
                    check: "clearance".into(),
                    severity: sev,
                    message: format!(
                        "clearance between '{}' and '{}' is {:.3} mm (< {:.2} mm limit)",
                        name_a, name_b, rep.min_distance, min_clearance
                    ),
                    count: affected.len().max(1),
                    affected_faces: affected,
                    location_mm: Some(rep.closest_a),
                    measured_value: Some(rep.min_distance),
                    threshold_value: Some(min_clearance),
                });
            }
        }
    }

    report.stats.min_part_clearance_mm = if min_dist_seen.is_finite() {
        Some(min_dist_seen)
    } else {
        None
    };
    report.checks.insert("clearance".into(), clearance_status);

    // Per-part FDM bed adhesion & CoM stability check so one wide part cannot mask another tipping part
    if printer.tech == Tech::Fdm {
        let layer_h = options
            .layer_height_mm
            .unwrap_or(printer.default_layer_height_mm)
            .max(0.01);
        let max_aspect = if matches!(printer.kinematics, crate::profiles::Kinematics::Bedslinger) {
            3.0
        } else {
            4.0
        };
        let mut scene_bed_status = report
            .checks
            .get("bed_adhesion")
            .copied()
            .unwrap_or(DfmCheckStatus::Pass);

        for (name_i, part_i, range_i, _) in &parts {
            if part_i.verts.is_empty()
                || part_i.faces.is_empty()
                || part_i.verts.iter().any(|v| !v.is_finite())
                || part_i
                    .faces
                    .iter()
                    .any(|f| f.verts.iter().any(|&vi| vi >= part_i.verts.len()))
            {
                continue;
            }
            let part_inv = MeshInvariants::compute(part_i);
            let pn_faces = part_i.faces.len();
            let mut p_normals = Vec::with_capacity(pn_faces);
            let mut p_areas = Vec::with_capacity(pn_faces);
            let mut p_z_bounds = Vec::with_capacity(pn_faces);
            for fi in 0..pn_faces {
                p_normals.push(part_i.face_normal(fi));
                p_areas.push(part_i.face_area(fi));
                let mut f_bb = Aabb::empty();
                for &vi in &part_i.faces[fi].verts {
                    if vi < part_i.verts.len() {
                        f_bb.include(part_i.verts[vi]);
                    }
                }
                let zp = if f_bb.is_valid() {
                    (f_bb.min.z, f_bb.max.z)
                } else {
                    (0.0, 0.0)
                };
                p_z_bounds.push(zp);
            }
            let peval = evaluate_part_bed_adhesion(
                part_i,
                &part_inv,
                layer_h,
                &p_normals,
                &p_areas,
                &p_z_bounds,
            );
            let part_bed_faces: Vec<usize> = (0..pn_faces)
                .filter(|&fi| peval.is_bed_face[fi])
                .map(|fi| range_i.start + fi)
                .collect();

            if !peval.com_inside {
                scene_bed_status = DfmCheckStatus::Fail;
                for &fi in &part_bed_faces {
                    bump(&mut report.face_severities, fi, FaceSeverity::Critical);
                }
                report.issues.push(DfmIssue {
                    check: "bed_adhesion".into(),
                    severity: FaceSeverity::Critical,
                    message: format!(
                        "part '{}' center of mass ({:.2}, {:.2}, {:.2}) mm projects outside its own bed contact footprint — part will tip",
                        name_i, peval.com.x, peval.com.y, peval.com.z
                    ),
                    count: 1,
                    affected_faces: part_bed_faces.clone(),
                    location_mm: Some(peval.com.to_array()),
                    measured_value: Some(peval.bed_area),
                    threshold_value: None,
                });
            }

            if peval.bed_area < 4.0 {
                scene_bed_status = DfmCheckStatus::Fail;
                for &fi in &part_bed_faces {
                    bump(&mut report.face_severities, fi, FaceSeverity::Critical);
                }
                report.issues.push(DfmIssue {
                    check: "bed_adhesion".into(),
                    severity: FaceSeverity::Critical,
                    message: format!(
                        "part '{}' bed contact area is {:.2} mm^2 (< 4.0 mm^2; requires re-orientation or raft)",
                        name_i, peval.bed_area
                    ),
                    count: part_bed_faces.len().max(1),
                    affected_faces: part_bed_faces,
                    location_mm: Some([peval.com.x, peval.com.y, peval.z_min]),
                    measured_value: Some(peval.bed_area),
                    threshold_value: Some(4.0),
                });
            } else if peval.bed_area < 100.0 {
                if scene_bed_status == DfmCheckStatus::Pass {
                    scene_bed_status = DfmCheckStatus::Warn;
                }
                report.issues.push(DfmIssue {
                    check: "bed_adhesion".into(),
                    severity: FaceSeverity::Warning,
                    message: format!(
                        "part '{}' has low bed contact area ({:.2} mm^2 < 100.0 mm^2); consider brim or re-orientation",
                        name_i, peval.bed_area
                    ),
                    count: 1,
                    affected_faces: part_bed_faces,
                    location_mm: Some([peval.com.x, peval.com.y, peval.z_min]),
                    measured_value: Some(peval.bed_area),
                    threshold_value: Some(100.0),
                });
            }

            if peval.h_to_w > max_aspect {
                if scene_bed_status == DfmCheckStatus::Pass {
                    scene_bed_status = DfmCheckStatus::Warn;
                }
                report.issues.push(DfmIssue {
                    check: "bed_adhesion".into(),
                    severity: FaceSeverity::Warning,
                    message: format!(
                        "part '{}' tall/slender height-to-width ratio {:.2} exceeds {:.1} ({:?})",
                        name_i, peval.h_to_w, max_aspect, printer.kinematics
                    ),
                    count: 1,
                    affected_faces: Vec::new(),
                    location_mm: Some(peval.com.to_array()),
                    measured_value: Some(peval.h_to_w),
                    threshold_value: Some(max_aspect),
                });
            }
        }

        report.checks.insert("bed_adhesion".into(), scene_bed_status);
    }

    report.printable = !report
        .issues
        .iter()
        .any(|iss| iss.severity == FaceSeverity::Critical);
    report
}

fn collect_overlapping_faces(
    part: &PolyMesh,
    offset: usize,
    other_bb: &Aabb,
    eps: f64,
    out: &mut Vec<usize>,
) {
    for (local_fi, f) in part.faces.iter().enumerate() {
        let mut f_bb = Aabb::empty();
        for &vi in &f.verts {
            if vi < part.verts.len() {
                f_bb.include(part.verts[vi]);
            }
        }
        if f_bb.is_valid() && f_bb.overlaps(other_bb, eps) {
            out.push(offset + local_fi);
        }
    }
}

// -----------------------------------------------------------------------------
// Geometry Helpers
// -----------------------------------------------------------------------------

struct PartBedEval {
    is_bed_face: Vec<bool>,
    bed_area: f64,
    com: Vec3,
    h_to_w: f64,
    com_inside: bool,
    z_min: f64,
    bed_tol: f64,
}

fn evaluate_part_bed_adhesion(
    mesh: &PolyMesh,
    inv: &MeshInvariants,
    layer_h: f64,
    face_normals: &[Vec3],
    face_areas: &[f64],
    face_z_bounds: &[(f64, f64)],
) -> PartBedEval {
    let n_faces = mesh.faces.len();
    let z_min = inv.bbox_min[2];
    let sz = inv.size[2];
    let bed_tol = (layer_h * 0.5).max(0.05);
    let mut is_bed_face = vec![false; n_faces];
    let mut bed_area = 0.0f64;
    let mut bed_pts_2d: Vec<(f64, f64)> = Vec::new();

    for fi in 0..n_faces {
        if face_normals[fi].z < -0.95 && face_z_bounds[fi].1 <= z_min + bed_tol {
            is_bed_face[fi] = true;
            bed_area += face_areas[fi];
            for &vi in &mesh.faces[fi].verts {
                if vi < mesh.verts.len() {
                    let p = mesh.verts[vi];
                    bed_pts_2d.push((p.x, p.y));
                }
            }
        }
    }
    if bed_pts_2d.is_empty() {
        for v in &mesh.verts {
            if v.z <= z_min + bed_tol {
                bed_pts_2d.push((v.x, v.y));
            }
        }
    }

    let com = compute_volumetric_com(mesh, inv);
    let hull = convex_hull_2d(&bed_pts_2d);
    let min_hull_width = if hull.len() >= 3 {
        min_hull_caliper_width(&hull)
    } else if hull.len() == 2 {
        (hull[1].0 - hull[0].0).hypot(hull[1].1 - hull[0].1)
    } else {
        0.0
    };
    let h_to_w = if min_hull_width > 1e-6 {
        sz / min_hull_width
    } else if sz > 1e-6 {
        9999.0
    } else {
        0.0
    };
    let com_inside = hull.len() >= 3
        && hull_area_2d(&hull) > 1e-6
        && point_in_convex_hull_2d((com.x, com.y), &hull, 1e-3);

    PartBedEval {
        is_bed_face,
        bed_area,
        com,
        h_to_w,
        com_inside,
        z_min,
        bed_tol,
    }
}

fn tri_overlaps_aabb(v0: Vec3, v1: Vec3, v2: Vec3, bb: &Aabb) -> bool {
    let c = (bb.min + bb.max) * 0.5;
    let h = (bb.max - bb.min) * 0.5;
    let p0 = v0 - c;
    let p1 = v1 - c;
    let p2 = v2 - c;

    if p0.x.min(p1.x).min(p2.x) > h.x || p0.x.max(p1.x).max(p2.x) < -h.x {
        return false;
    }
    if p0.y.min(p1.y).min(p2.y) > h.y || p0.y.max(p1.y).max(p2.y) < -h.y {
        return false;
    }
    if p0.z.min(p1.z).min(p2.z) > h.z || p0.z.max(p1.z).max(p2.z) < -h.z {
        return false;
    }

    let edges = [p1 - p0, p2 - p1, p0 - p2];
    for e in edges {
        // axis_X x e = (0, -e.z, e.y)
        let a0 = -p0.y * e.z + p0.z * e.y;
        let a1 = -p1.y * e.z + p1.z * e.y;
        let a2 = -p2.y * e.z + p2.z * e.y;
        let rx = h.y * e.z.abs() + h.z * e.y.abs();
        if a0.min(a1).min(a2) > rx || a0.max(a1).max(a2) < -rx {
            return false;
        }

        // axis_Y x e = (e.z, 0, -e.x)
        let b0 = p0.x * e.z - p0.z * e.x;
        let b1 = p1.x * e.z - p1.z * e.x;
        let b2 = p2.x * e.z - p2.z * e.x;
        let ry = h.x * e.z.abs() + h.z * e.x.abs();
        if b0.min(b1).min(b2) > ry || b0.max(b1).max(b2) < -ry {
            return false;
        }

        // axis_Z x e = (-e.y, e.x, 0)
        let c0 = -p0.x * e.y + p0.y * e.x;
        let c1 = -p1.x * e.y + p1.y * e.x;
        let c2 = -p2.x * e.y + p2.y * e.x;
        let rz = h.x * e.y.abs() + h.y * e.x.abs();
        if c0.min(c1).min(c2) > rz || c0.max(c1).max(c2) < -rz {
            return false;
        }
    }

    let n = edges[0].cross(edges[1]);
    let rn = h.x * n.x.abs() + h.y * n.y.abs() + h.z * n.z.abs();
    n.dot(p0).abs() <= rn
}

fn edge_is_downward_supported_by_face(
    mesh: &PolyMesh,
    adj_f: usize,
    adj_normal: Vec3,
    u: usize,
    v: usize,
    z_c: f64,
    layer_h: f64,
) -> bool {
    let fv = &mesh.faces[adj_f].verts;
    if !fv
        .iter()
        .any(|&vi| vi < mesh.verts.len() && mesh.verts[vi].z < z_c - 0.5 * layer_h)
    {
        return false;
    }
    if !adj_normal.is_finite() || adj_normal.len_sq() < 0.5 || fv.len() < 3 {
        return false;
    }
    let mut edge_ab = None;
    for i in 0..fv.len() {
        let a = fv[i];
        let b = fv[(i + 1) % fv.len()];
        if (a == u && b == v) || (a == v && b == u) {
            edge_ab = Some((a, b));
            break;
        }
    }
    let Some((a, b)) = edge_ab else {
        return false;
    };
    if a >= mesh.verts.len() || b >= mesh.verts.len() {
        return false;
    }
    let e_adj = mesh.verts[b] - mesh.verts[a];
    if e_adj.len_sq() < 1e-12 {
        return false;
    }
    let inward_adj = adj_normal.cross(e_adj).normalized();
    if !inward_adj.is_finite() || inward_adj.z >= -0.1 {
        return false;
    }
    let m = (mesh.verts[a] + mesh.verts[b]) * 0.5;
    let step = (0.5 * layer_h / (-inward_adj.z)).min(2.0 * layer_h);
    let q = m + inward_adj * step;
    let tol = 0.05 * step + 1e-3;
    let tol_sq = tol * tol;
    mesh.triangulate_face(adj_f).into_iter().any(|[ia, ib, ic]| {
        ia < mesh.verts.len()
            && ib < mesh.verts.len()
            && ic < mesh.verts.len()
            && (crate::bvh::closest_pt_on_tri(
                q,
                mesh.verts[ia],
                mesh.verts[ib],
                mesh.verts[ic],
            ) - q)
                .len_sq()
                <= tol_sq
    })
}

fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn dsu_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}

fn compute_volumetric_com(mesh: &PolyMesh, inv: &MeshInvariants) -> Vec3 {
    let p_ref = Vec3::new(
        0.5 * (inv.bbox_min[0] + inv.bbox_max[0]),
        0.5 * (inv.bbox_min[1] + inv.bbox_max[1]),
        0.5 * (inv.bbox_min[2] + inv.bbox_max[2]),
    );
    let mut vol6_sum = 0.0f64;
    let mut com_acc = Vec3::ZERO;
    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            if ia >= mesh.verts.len() || ib >= mesh.verts.len() || ic >= mesh.verts.len() {
                continue;
            }
            let a = mesh.verts[ia] - p_ref;
            let b = mesh.verts[ib] - p_ref;
            let c = mesh.verts[ic] - p_ref;
            let v6 = a.dot(b.cross(c));
            if v6.is_finite() {
                vol6_sum += v6;
                com_acc += (a + b + c) * v6;
            }
        }
    }
    if vol6_sum.abs() > 1e-12 && com_acc.is_finite() {
        p_ref + com_acc / (4.0 * vol6_sum)
    } else {
        p_ref
    }
}

fn cross2(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn convex_hull_2d(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    if pts.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(f64, f64)> = pts
        .iter()
        .copied()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    sorted.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
    if sorted.len() <= 2 {
        return sorted;
    }

    let mut lower = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn hull_area_2d(hull: &[(f64, f64)]) -> f64 {
    if hull.len() < 3 {
        return 0.0;
    }
    let mut a = 0.0;
    for i in 0..hull.len() {
        let p = hull[i];
        let q = hull[(i + 1) % hull.len()];
        a += p.0 * q.1 - q.0 * p.1;
    }
    0.5 * a.abs()
}

fn min_hull_caliper_width(hull: &[(f64, f64)]) -> f64 {
    if hull.len() < 3 {
        return 0.0;
    }
    let mut min_w = f64::INFINITY;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let ex = b.0 - a.0;
        let ey = b.1 - a.1;
        let elen = ex.hypot(ey);
        if elen < 1e-12 {
            continue;
        }
        // Inward/perpendicular unit normal (-ey, ex) / elen
        let nx = -ey / elen;
        let ny = ex / elen;
        let mut max_proj = 0.0f64;
        for &p in hull {
            let proj = ((p.0 - a.0) * nx + (p.1 - a.1) * ny).abs();
            if proj > max_proj {
                max_proj = proj;
            }
        }
        if max_proj < min_w {
            min_w = max_proj;
        }
    }
    if min_w.is_finite() {
        min_w
    } else {
        0.0
    }
}

fn point_in_convex_hull_2d(q: (f64, f64), hull: &[(f64, f64)], tol: f64) -> bool {
    if hull.len() < 3 {
        return false;
    }
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let ex = b.0 - a.0;
        let ey = b.1 - a.1;
        let elen = ex.hypot(ey);
        if elen < 1e-12 {
            continue;
        }
        // CCW hull: interior is on the left, signed distance = cross / elen >= -tol
        let dist = ((b.0 - a.0) * (q.1 - a.1) - (b.1 - a.1) * (q.0 - a.0)) / elen;
        if dist < -tol {
            return false;
        }
    }
    true
}

fn ortho_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_v = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = n.cross(ref_v).normalized();
    let v = n.cross(u).normalized();
    (u, v)
}

struct PatchBoundaryEdge {
    u: usize,
    v: usize,
    a2: (f64, f64),
    b2: (f64, f64),
    adj_face: Option<usize>,
    adj_patch: Option<usize>,
}

struct PlanarPatch {
    faces: Vec<usize>,
    normal: Vec3,
    u_axis: Vec3,
    v_axis: Vec3,
    origin: Vec3,
    area: f64,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    boundary_edges: Vec<PatchBoundaryEdge>,
}

struct PatchTri {
    face_idx: usize,
    va: Vec3,
    vb: Vec3,
    vc: Vec3,
    a2: (f64, f64),
    b2: (f64, f64),
    c2: (f64, f64),
    area2: f64,
}

#[inline]
fn is_clean_manifold_edge(adj: &EdgeAdjacency, u: usize, v: usize) -> bool {
    let ek = edge_key(u, v);
    adj.edge_faces.get(&ek).is_some_and(|inc| inc.len() == 2)
        && adj.directed_counts.get(&(u, v)).copied().unwrap_or(0) == 1
        && adj.directed_counts.get(&(v, u)).copied().unwrap_or(0) == 1
}

#[inline]
fn push_unique_sample(out: &mut Vec<(Vec3, usize)>, pt: Vec3, owner_fi: usize) {
    if !out.iter().any(|&(p, _)| (p - pt).len_sq() <= 1e-12) {
        out.push((pt, owner_fi));
    }
}

fn build_planar_patches(
    mesh: &PolyMesh,
    adj: &EdgeAdjacency,
    face_normals: &[Vec3],
    face_areas: &[f64],
) -> (Vec<PlanarPatch>, Vec<usize>) {
    let n_faces = mesh.faces.len();
    let mut face_to_patch = vec![usize::MAX; n_faces];
    let mut patches: Vec<PlanarPatch> = Vec::new();
    let mut stack = Vec::new();

    for seed in 0..n_faces {
        if face_to_patch[seed] != usize::MAX {
            continue;
        }
        let n0 = face_normals[seed];
        let fv0 = &mesh.faces[seed].verts;
        if face_areas[seed] < 1e-6
            || !n0.is_finite()
            || n0.len_sq() < 0.5
            || fv0.len() < 3
            || fv0.iter().any(|&vi| vi >= mesh.verts.len())
        {
            continue;
        }

        let p0 = mesh.verts[fv0[0]];
        let pid = patches.len();
        face_to_patch[seed] = pid;
        stack.clear();
        stack.push(seed);
        let mut patch_faces = Vec::new();

        while let Some(fi) = stack.pop() {
            patch_faces.push(fi);
            let fv = &mesh.faces[fi].verts;
            for i in 0..fv.len() {
                let u = fv[i];
                let v = fv[(i + 1) % fv.len()];
                if !is_clean_manifold_edge(adj, u, v) {
                    continue;
                }
                let Some(nb) = adj.edge_faces[&edge_key(u, v)]
                    .iter()
                    .copied()
                    .find(|&f| f != fi)
                else {
                    continue;
                };
                if face_to_patch[nb] != usize::MAX {
                    continue;
                }
                let nf = face_normals[nb];
                if face_areas[nb] < 1e-6 || !nf.is_finite() || nf.len_sq() < 0.5 {
                    continue;
                }
                if n0.dot(nf) < 0.999 {
                    continue;
                }
                let nb_verts = &mesh.faces[nb].verts;
                if nb_verts.len() < 3
                    || nb_verts.iter().any(|&vi| {
                        vi >= mesh.verts.len() || (mesh.verts[vi] - p0).dot(n0).abs() > 1e-3
                    })
                {
                    continue;
                }
                face_to_patch[nb] = pid;
                stack.push(nb);
            }
        }

        patch_faces.sort_unstable();
        let (u_axis, v_axis) = ortho_basis(n0);
        let proj2 = |p: Vec3| -> (f64, f64) {
            let d = p - p0;
            (d.dot(u_axis), d.dot(v_axis))
        };

        let mut area = 0.0;
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        let mut boundary_edges = Vec::new();

        for &fi in &patch_faces {
            area += face_areas[fi];
            let fv = &mesh.faces[fi].verts;
            for i in 0..fv.len() {
                let u = fv[i];
                let v = fv[(i + 1) % fv.len()];
                let q = proj2(mesh.verts[u]);
                u_min = u_min.min(q.0);
                u_max = u_max.max(q.0);
                v_min = v_min.min(q.1);
                v_max = v_max.max(q.1);

                if is_clean_manifold_edge(adj, u, v) {
                    let nb = adj.edge_faces[&edge_key(u, v)]
                        .iter()
                        .copied()
                        .find(|&f| f != fi);
                    if nb.is_some_and(|n| face_to_patch[n] == pid) {
                        continue;
                    }
                    boundary_edges.push(PatchBoundaryEdge {
                        u,
                        v,
                        a2: q,
                        b2: proj2(mesh.verts[v]),
                        adj_face: nb,
                        adj_patch: None,
                    });
                } else {
                    boundary_edges.push(PatchBoundaryEdge {
                        u,
                        v,
                        a2: q,
                        b2: proj2(mesh.verts[v]),
                        adj_face: None,
                        adj_patch: None,
                    });
                }
            }
        }

        patches.push(PlanarPatch {
            faces: patch_faces,
            normal: n0,
            u_axis,
            v_axis,
            origin: p0,
            area,
            u_min,
            u_max,
            v_min,
            v_max,
            boundary_edges,
        });
    }

    for patch in &mut patches {
        for be in &mut patch.boundary_edges {
            if let Some(af) = be.adj_face {
                let ap = face_to_patch[af];
                if ap != usize::MAX {
                    be.adj_patch = Some(ap);
                }
            }
        }
    }

    (patches, face_to_patch)
}

fn collect_patch_triangles(mesh: &PolyMesh, patch: &PlanarPatch) -> Vec<PatchTri> {
    let mut tris = Vec::with_capacity(patch.faces.len());
    let proj2 = |p: Vec3| -> (f64, f64) {
        let d = p - patch.origin;
        (d.dot(patch.u_axis), d.dot(patch.v_axis))
    };
    for &fi in &patch.faces {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            if ia >= mesh.verts.len() || ib >= mesh.verts.len() || ic >= mesh.verts.len() {
                continue;
            }
            let va = mesh.verts[ia];
            let vb = mesh.verts[ib];
            let vc = mesh.verts[ic];
            let a2 = proj2(va);
            let b2 = proj2(vb);
            let c2 = proj2(vc);
            let area2 = ((b2.0 - a2.0) * (c2.1 - a2.1) - (b2.1 - a2.1) * (c2.0 - a2.0)).abs();
            if area2 < 1e-12 {
                continue;
            }
            tris.push(PatchTri {
                face_idx: fi,
                va,
                vb,
                vc,
                a2,
                b2,
                c2,
                area2,
            });
        }
    }
    tris
}

fn find_pt_in_patch_tris(q: (f64, f64), tris: &[PatchTri]) -> Option<(Vec3, usize)> {
    for tri in tris {
        let denom = (tri.b2.1 - tri.c2.1) * (tri.a2.0 - tri.c2.0)
            + (tri.c2.0 - tri.b2.0) * (tri.a2.1 - tri.c2.1);
        if denom.abs() < 1e-12 {
            continue;
        }
        let l0 = ((tri.b2.1 - tri.c2.1) * (q.0 - tri.c2.0)
            + (tri.c2.0 - tri.b2.0) * (q.1 - tri.c2.1))
            / denom;
        let l1 = ((tri.c2.1 - tri.a2.1) * (q.0 - tri.c2.0)
            + (tri.a2.0 - tri.c2.0) * (q.1 - tri.c2.1))
            / denom;
        let l2 = 1.0 - l0 - l1;
        if l0 >= -1e-9 && l1 >= -1e-9 && l2 >= -1e-9 {
            return Some((tri.va * l0 + tri.vb * l1 + tri.vc * l2, tri.face_idx));
        }
    }
    None
}

fn min_dist_to_patch_boundary_2d(q: (f64, f64), boundary_edges: &[PatchBoundaryEdge]) -> f64 {
    let mut best = f64::INFINITY;
    for be in boundary_edges {
        let d = dist_pt_seg_2d(q, be.a2, be.b2);
        if d < best {
            best = d;
        }
    }
    best
}

fn nearest_patch_boundary_edge_2d(
    q: (f64, f64),
    boundary_edges: &[PatchBoundaryEdge],
) -> Option<(&PatchBoundaryEdge, f64)> {
    let mut best_d = f64::INFINITY;
    let mut best_be = None;
    for be in boundary_edges {
        let d = dist_pt_seg_2d(q, be.a2, be.b2);
        if d < best_d {
            best_d = d;
            best_be = Some(be);
        }
    }
    best_be.map(|be| (be, best_d))
}

fn collect_patch_interior_samples(
    patch: &PlanarPatch,
    patch_tris: &[PatchTri],
    min_wall: f64,
    max_added: usize,
    out: &mut Vec<(Vec3, usize)>,
) -> usize {
    if max_added == 0 {
        return 0;
    }
    let su = patch.u_max - patch.u_min;
    let sv = patch.v_max - patch.v_min;
    if su < 1e-4 || sv < 1e-4 {
        return 0;
    }

    let ku = if su < 3.0 * min_wall {
        1usize
    } else {
        ((su / (4.0 * min_wall)).ceil() as usize).clamp(2, 5)
    };
    let kv = if sv < 3.0 * min_wall {
        1usize
    } else {
        ((sv / (4.0 * min_wall)).ceil() as usize).clamp(2, 5)
    };

    let edge_margin = 1.05 * min_wall;
    let mut added = 0usize;

    for iu in 1..=ku {
        let qu = patch.u_min + su * (iu as f64 / (ku + 1) as f64);
        for iv in 1..=kv {
            if added >= max_added {
                return added;
            }
            let qv = patch.v_min + sv * (iv as f64 / (kv + 1) as f64);
            let q = (qu, qv);

            if patch
                .boundary_edges
                .iter()
                .any(|be| dist_pt_seg_2d(q, be.a2, be.b2) < edge_margin)
            {
                continue;
            }

            if let Some((pt3, owner_fi)) = find_pt_in_patch_tris(q, patch_tris) {
                let before = out.len();
                push_unique_sample(out, pt3, owner_fi);
                if out.len() > before {
                    added += 1;
                }
            }
        }
    }
    added
}

#[inline]
fn is_convex_boundary_edge(
    mesh: &PolyMesh,
    n_out: Vec3,
    be: &PatchBoundaryEdge,
    adj_normal: Vec3,
) -> bool {
    let e_vec = mesh.verts[be.v] - mesh.verts[be.u];
    let elen = e_vec.len();
    if elen < 1e-9 {
        return false;
    }
    let e_dir = e_vec / elen;
    e_dir.cross(n_out).dot(adj_normal) > 1e-6
}

fn dist_pt_seg_3d(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = b - a;
    let l2 = ab.len_sq();
    if l2 < 1e-12 {
        return (p - a).len();
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    (p - (a + ab * t)).len()
}

fn ray_seg_2d(o: (f64, f64), d: (f64, f64), a: (f64, f64), b: (f64, f64)) -> Option<f64> {
    let sx = b.0 - a.0;
    let sy = b.1 - a.1;
    let denom = d.0 * sy - d.1 * sx;
    if denom.abs() < 1e-12 {
        return None;
    }
    let qx = a.0 - o.0;
    let qy = a.1 - o.1;
    let t = (qx * sy - qy * sx) / denom;
    let s = (qx * d.1 - qy * d.0) / denom;
    if t > 1e-6 && (-1e-7..=1.0 + 1e-7).contains(&s) {
        Some(t)
    } else {
        None
    }
}

fn local_patch_width_2d(
    patch: &PlanarPatch,
    c2: (f64, f64),
    nearest_be: &PatchBoundaryEdge,
    d_bnd: f64,
) -> f64 {
    let ex = nearest_be.b2.0 - nearest_be.a2.0;
    let ey = nearest_be.b2.1 - nearest_be.a2.1;
    let elen = ex.hypot(ey);
    if elen < 1e-9 {
        return 0.0;
    }
    let tx = ex / elen;
    let ty = ey / elen;
    let inward = (-ty, tx);
    let tang_pos = (tx, ty);
    let tang_neg = (-tx, -ty);

    let mut t_in = f64::INFINITY;
    let mut t_pos = f64::INFINITY;
    let mut t_neg = f64::INFINITY;

    for be in &patch.boundary_edges {
        if let Some(t) = ray_seg_2d(c2, inward, be.a2, be.b2) {
            t_in = t_in.min(t);
        }
        if let Some(t) = ray_seg_2d(c2, tang_pos, be.a2, be.b2) {
            t_pos = t_pos.min(t);
        }
        if let Some(t) = ray_seg_2d(c2, tang_neg, be.a2, be.b2) {
            t_neg = t_neg.min(t);
        }
    }

    let w_normal = if t_in.is_finite() {
        d_bnd + t_in
    } else {
        f64::INFINITY
    };
    let w_along = if t_pos.is_finite() && t_neg.is_finite() {
        t_pos + t_neg
    } else {
        f64::INFINITY
    };
    w_normal.min(w_along)
}

fn patch_inward_span_2d(patch: &PlanarPatch, p2: (f64, f64), be: &PatchBoundaryEdge) -> f64 {
    let ex = be.b2.0 - be.a2.0;
    let ey = be.b2.1 - be.a2.1;
    let elen = ex.hypot(ey);
    if elen < 1e-9 {
        return 0.0;
    }
    let inward2 = (-ey / elen, ex / elen);
    let start_ek = edge_key(be.u, be.v);
    let mut best = f64::INFINITY;
    for other in &patch.boundary_edges {
        if edge_key(other.u, other.v) == start_ek {
            continue;
        }
        if let Some(t) = ray_seg_2d(p2, inward2, other.a2, other.b2) {
            best = best.min(t);
        }
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

fn hit_patch_inward_span(
    mesh: &PolyMesh,
    patches: &[PlanarPatch],
    hit_patch_idx: usize,
    be: &PatchBoundaryEdge,
    p_edge: Vec3,
    e_dir: Vec3,
    min_wall: f64,
) -> f64 {
    let hit_patch = &patches[hit_patch_idx];
    let inward_3d = hit_patch.normal.cross(-e_dir);
    let in_len = inward_3d.len();
    if in_len < 1e-9 {
        return 0.0;
    }
    let inward_3d = inward_3d / in_len;
    let d2 = (
        inward_3d.dot(hit_patch.u_axis),
        inward_3d.dot(hit_patch.v_axis),
    );
    let d2_len = d2.0.hypot(d2.1);
    if d2_len < 1e-9 {
        return 0.0;
    }
    let inward2 = (d2.0 / d2_len, d2.1 / d2_len);
    let dp = p_edge - hit_patch.origin;
    let p2 = (dp.dot(hit_patch.u_axis), dp.dot(hit_patch.v_axis));

    let bfs_radius = 4.0 * min_wall;
    let mut visited = BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();
    visited.insert(hit_patch_idx);
    queue.push_back(hit_patch_idx);

    let mut best = f64::INFINITY;
    let start_ek = edge_key(be.u, be.v);

    while let Some(cur_pid) = queue.pop_front() {
        let cur = &patches[cur_pid];
        for hbe in &cur.boundary_edges {
            let ek = edge_key(hbe.u, hbe.v);
            if ek == start_ek {
                continue;
            }
            if let Some(ap) = hbe.adj_patch {
                if hit_patch.normal.dot(patches[ap].normal) >= 0.866 {
                    if !visited.contains(&ap)
                        && dist_pt_seg_3d(p_edge, mesh.verts[hbe.u], mesh.verts[hbe.v])
                            <= bfs_radius
                    {
                        visited.insert(ap);
                        queue.push_back(ap);
                    }
                    continue;
                }
            }
            let va = mesh.verts[hbe.u] - hit_patch.origin;
            let vb = mesh.verts[hbe.v] - hit_patch.origin;
            let a2 = (va.dot(hit_patch.u_axis), va.dot(hit_patch.v_axis));
            let b2 = (vb.dot(hit_patch.u_axis), vb.dot(hit_patch.v_axis));
            if let Some(t) = ray_seg_2d(p2, inward2, a2, b2) {
                best = best.min(t);
            }
        }
    }

    if best.is_finite() {
        best
    } else {
        bfs_radius
    }
}

fn is_convex_corner_self_hit(
    mesh: &PolyMesh,
    patches: &[PlanarPatch],
    face_to_patch: &[usize],
    patch_idx: usize,
    origin: Vec3,
    hit: &crate::bvh::RayHit,
    min_wall: f64,
) -> bool {
    let Some(&hit_patch_idx) = face_to_patch.get(hit.face_idx) else {
        return false;
    };
    if hit_patch_idx == usize::MAX || hit_patch_idx == patch_idx {
        return false;
    }
    let patch = &patches[patch_idx];
    let hit_patch = &patches[hit_patch_idx];
    let max_edge_dist = 3.0 * min_wall;
    let min_span = 2.0 * min_wall;

    for be in &patch.boundary_edges {
        if be.adj_patch != Some(hit_patch_idx) || be.adj_face.is_none() {
            continue;
        }
        let va = mesh.verts[be.u];
        let vb = mesh.verts[be.v];
        let e_vec = vb - va;
        let e_len_sq = e_vec.len_sq();
        if e_len_sq < 1e-12 {
            continue;
        }
        let e_dir = e_vec / e_len_sq.sqrt();
        if e_dir.cross(patch.normal).dot(hit_patch.normal) <= 1e-6 {
            continue;
        }
        if dist_pt_seg_3d(origin, va, vb) > max_edge_dist
            || dist_pt_seg_3d(hit.point, va, vb) > max_edge_dist
        {
            continue;
        }

        let t_seg = ((origin - va).dot(e_vec) / e_len_sq).clamp(0.05, 0.95);
        let p_edge = va + e_vec * t_seg;
        let dp_patch = p_edge - patch.origin;
        let p2_patch = (
            dp_patch.dot(patch.u_axis),
            dp_patch.dot(patch.v_axis),
        );
        let span_patch = patch_inward_span_2d(patch, p2_patch, be);
        if span_patch < min_span {
            continue;
        }
        let span_hit =
            hit_patch_inward_span(mesh, patches, hit_patch_idx, be, p_edge, e_dir, min_wall);
        if span_hit >= min_span {
            return true;
        }
    }

    false
}

fn closest_pt_on_seg_3d(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let l2 = ab.len_sq();
    if l2 < 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    a + ab * t
}

fn is_acute_3_sided_needle(normals: &[Vec3], sin_half_limit: f64) -> bool {
    if normals.len() < 3 {
        return false;
    }
    for i in 0..normals.len() {
        let n0 = normals[i];
        if !n0.is_finite() || n0.len_sq() < 0.5 {
            continue;
        }
        for j in (i + 1)..normals.len() {
            let n1 = normals[j];
            if !n1.is_finite() || n1.len_sq() < 0.5 || n0.dot(n1) > 0.99 {
                continue;
            }
            for &n2 in &normals[(j + 1)..] {
                if !n2.is_finite() || n2.len_sq() < 0.5 {
                    continue;
                }
                let cross = (n1 - n0).cross(n2 - n0);
                let c_len = cross.len();
                if !c_len.is_finite() || c_len < 1e-6 {
                    continue;
                }
                let axis = cross / c_len;
                if n0.dot(axis).abs() > sin_half_limit {
                    continue;
                }
                let (u, v) = ortho_basis(axis);
                let p0 = (n0.dot(u), n0.dot(v));
                let p1 = (n1.dot(u), n1.dot(v));
                let p2 = (n2.dot(u), n2.dot(v));
                let c0 = p0.0 * p1.1 - p0.1 * p1.0;
                let c1 = p1.0 * p2.1 - p1.1 * p2.0;
                let c2 = p2.0 * p0.1 - p2.1 * p0.0;
                if (c0 > 1e-6 && c1 > 1e-6 && c2 > 1e-6)
                    || (c0 < -1e-6 && c1 < -1e-6 && c2 < -1e-6)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn is_blunt_razor_boundary_edge(
    mesh: &PolyMesh,
    patches: &[PlanarPatch],
    patch_idx: usize,
    be: &PatchBoundaryEdge,
    n_out: Vec3,
    min_wall: f64,
    cos_20: f64,
) -> bool {
    let Some(ap) = be.adj_patch else {
        return false;
    };
    if ap == patch_idx {
        return false;
    }
    let cap = &patches[ap];
    let mid3 = (mesh.verts[be.u] + mesh.verts[be.v]) * 0.5;
    let ek_start = edge_key(be.u, be.v);
    let Some(cap_be) = cap
        .boundary_edges
        .iter()
        .find(|cbe| edge_key(cbe.u, cbe.v) == ek_start)
    else {
        return false;
    };
    let dp = mid3 - cap.origin;
    let p2_cap = (dp.dot(cap.u_axis), dp.dot(cap.v_axis));
    let cap_span = patch_inward_span_2d(cap, p2_cap, cap_be);
    let max_cap_span = 1.5 * min_wall;
    if cap_span >= max_cap_span {
        return false;
    }

    let edge_len = (mesh.verts[be.v] - mesh.verts[be.u]).len();
    let mut nearby_normals = vec![n_out];
    let mut visited = BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();
    visited.insert(patch_idx);
    visited.insert(ap);
    queue.push_back(ap);

    while let Some(cur_pid) = queue.pop_front() {
        let cur = &patches[cur_pid];
        for cbe in &cur.boundary_edges {
            let Some(opp_p) = cbe.adj_patch else {
                continue;
            };
            if opp_p == patch_idx || visited.contains(&opp_p) {
                continue;
            }
            let va = mesh.verts[cbe.u];
            let vb = mesh.verts[cbe.v];
            let closest = closest_pt_on_seg_3d(mid3, va, vb);
            if (closest - mid3).len() > max_cap_span {
                continue;
            }
            let opp_n = patches[opp_p].normal;
            if (closest - mid3).dot(-n_out) > 0.0 {
                if n_out.dot(opp_n) <= -cos_20 {
                    return true;
                }
                if n_out.dot(opp_n) < -0.25
                    && !nearby_normals.iter().any(|&existing| existing.dot(opp_n) > 0.995)
                {
                    nearby_normals.push(opp_n);
                }
            }
            if visited.len() < 16 {
                visited.insert(opp_p);
                queue.push_back(opp_p);
            }
        }
    }
    edge_len < 2.0 * min_wall && is_acute_3_sided_needle(&nearby_normals, 10.0f64.to_radians().sin())
}

struct BoundaryVertexStub {
    vert: usize,
    is_out: bool,
    dir: (f64, f64),
    pos2: (f64, f64),
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal DFM geometry helper passing precomputed mesh adjacency tables"
)]
fn has_opposing_vert_or_ridge_face(
    mesh: &PolyMesh,
    patch_idx: usize,
    patch_normal: Vec3,
    v_idx: usize,
    vert_faces: &[Vec<usize>],
    vert_neighbors: &[Vec<(usize, f64)>],
    face_to_patch: &[usize],
    face_normals: &[Vec3],
    cos_20: f64,
    min_wall: f64,
) -> bool {
    let is_opp_face = |f_opp: usize| -> bool {
        let opp_p = face_to_patch.get(f_opp).copied().unwrap_or(usize::MAX);
        opp_p != usize::MAX
            && opp_p != patch_idx
            && patch_normal.dot(face_normals[f_opp]) <= -cos_20
    };

    if vert_faces
        .get(v_idx)
        .is_some_and(|inc| inc.iter().any(|&f_opp| is_opp_face(f_opp)))
    {
        return true;
    }

    let sin_10 = 10.0f64.to_radians().sin();
    let mut apex_normals = vec![patch_normal];
    if let Some(inc) = vert_faces.get(v_idx) {
        for &f_opp in inc {
            let opp_p = face_to_patch.get(f_opp).copied().unwrap_or(usize::MAX);
            if opp_p != usize::MAX && opp_p != patch_idx {
                let fnrm = face_normals[f_opp];
                if fnrm.is_finite()
                    && fnrm.len_sq() >= 0.5
                    && patch_normal.dot(fnrm) < -0.25
                    && !apex_normals.iter().any(|&n| n.dot(fnrm) > 0.995)
                {
                    apex_normals.push(fnrm);
                }
            }
        }
    }
    if is_acute_3_sided_needle(&apex_normals, sin_10) {
        return true;
    }

    let max_dist = 1.5 * min_wall;
    if max_dist <= 0.0 || !max_dist.is_finite() || v_idx >= mesh.verts.len() {
        return false;
    }

    let v_start = mesh.verts[v_idx];
    let inward = -patch_normal;
    const MAX_VISITED: usize = 64;
    let mut best: Vec<(usize, f64)> = Vec::with_capacity(16);
    best.push((v_idx, 0.0));
    let mut expanded = [false; MAX_VISITED];

    loop {
        let mut pick_idx = None;
        let mut pick_dist = f64::INFINITY;
        for (idx, &(_, d)) in best.iter().enumerate() {
            if !expanded[idx] && d < pick_dist {
                pick_dist = d;
                pick_idx = Some(idx);
            }
        }
        let Some(cur_slot) = pick_idx else {
            break;
        };
        expanded[cur_slot] = true;
        let cur_v = best[cur_slot].0;

        if cur_v != v_idx
            && (mesh.verts[cur_v] - v_start).dot(inward) > 0.0
            && vert_faces
                .get(cur_v)
                .is_some_and(|inc| inc.iter().any(|&f_opp| is_opp_face(f_opp)))
        {
            return true;
        }

        if let Some(nbrs) = vert_neighbors.get(cur_v) {
            for &(nb, edge_len) in nbrs {
                let nd = pick_dist + edge_len;
                if nd > max_dist + 1e-9 {
                    continue;
                }
                if let Some(existing) = best.iter_mut().find(|(v, _)| *v == nb) {
                    if nd < existing.1 {
                        existing.1 = nd;
                    }
                } else if best.len() < MAX_VISITED {
                    best.push((nb, nd));
                }
            }
        }
    }

    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal DFM geometry helper passing precomputed mesh adjacency tables"
)]
fn collect_patch_vertex_tip_samples(
    mesh: &PolyMesh,
    patch_idx: usize,
    patch: &PlanarPatch,
    patch_tris: &[PatchTri],
    vert_faces: &[Vec<usize>],
    vert_neighbors: &[Vec<(usize, f64)>],
    face_to_patch: &[usize],
    face_normals: &[Vec3],
    cos_20: f64,
    min_wall: f64,
    max_added: usize,
    out: &mut Vec<(Vec3, usize)>,
) {
    if patch.boundary_edges.is_empty() || max_added == 0 {
        return;
    }
    let mut stubs: Vec<BoundaryVertexStub> =
        Vec::with_capacity(patch.boundary_edges.len() * 2);
    for be in &patch.boundary_edges {
        let ex = be.b2.0 - be.a2.0;
        let ey = be.b2.1 - be.a2.1;
        let elen = ex.hypot(ey);
        if elen < 1e-9 {
            continue;
        }
        let dir = (ex / elen, ey / elen);
        stubs.push(BoundaryVertexStub {
            vert: be.u,
            is_out: true,
            dir,
            pos2: be.a2,
        });
        stubs.push(BoundaryVertexStub {
            vert: be.v,
            is_out: false,
            dir: (-dir.0, -dir.1),
            pos2: be.b2,
        });
    }
    stubs.sort_unstable_by_key(|s| s.vert);

    let mut added = 0usize;
    let mut i = 0usize;
    while i < stubs.len() && added < max_added {
        let v_idx = stubs[i].vert;
        let mut j = i + 1;
        while j < stubs.len() && stubs[j].vert == v_idx {
            j += 1;
        }
        if j - i == 2 && stubs[i].is_out != stubs[i + 1].is_out {
            let (d_out, v2) = if stubs[i].is_out {
                (stubs[i].dir, stubs[i].pos2)
            } else {
                (stubs[i + 1].dir, stubs[i + 1].pos2)
            };
            let d_in = if stubs[i].is_out {
                stubs[i + 1].dir
            } else {
                stubs[i].dir
            };
            let cross = d_out.0 * d_in.1 - d_out.1 * d_in.0;
            let dot = d_out.0 * d_in.0 + d_out.1 * d_in.1;
            if cross > 1e-6 {
                let has_opposing_vert_face = dot <= 0.5
                    && has_opposing_vert_or_ridge_face(
                        mesh,
                        patch_idx,
                        patch.normal,
                        v_idx,
                        vert_faces,
                        vert_neighbors,
                        face_to_patch,
                        face_normals,
                        cos_20,
                        min_wall,
                    );
                if dot > 0.5 || has_opposing_vert_face {
                    let bx = d_out.0 + d_in.0;
                    let by = d_out.1 + d_in.1;
                    let blen = bx.hypot(by);
                    if blen > 1e-6 {
                        let bisector = (bx / blen, by / blen);
                        for probe_d in [0.15 * min_wall, 0.5 * min_wall] {
                            let q = (v2.0 + bisector.0 * probe_d, v2.1 + bisector.1 * probe_d);
                            if let Some((pt3, owner_fi)) = find_pt_in_patch_tris(q, patch_tris) {
                                let before = out.len();
                                push_unique_sample(out, pt3, owner_fi);
                                if out.len() > before {
                                    added += 1;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
        i = j;
    }
}

fn patch_extent_from_point(
    mesh: &PolyMesh,
    patches: &[PlanarPatch],
    start_patch_idx: usize,
    apex: Vec3,
    min_wall: f64,
) -> f64 {
    let start_n = patches[start_patch_idx].normal;
    let bfs_radius = 4.0 * min_wall;
    let mut visited = BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();
    visited.insert(start_patch_idx);
    queue.push_back(start_patch_idx);
    let mut max_d = 0.0f64;

    while let Some(pid) = queue.pop_front() {
        let p = &patches[pid];
        for be in &p.boundary_edges {
            let va = mesh.verts[be.u];
            let vb = mesh.verts[be.v];
            max_d = max_d.max((va - apex).len()).max((vb - apex).len());
            if max_d >= 2.0 * min_wall {
                return max_d;
            }
            if let Some(ap) = be.adj_patch {
                if !visited.contains(&ap)
                    && start_n.dot(patches[ap].normal) >= 0.866
                    && dist_pt_seg_3d(apex, va, vb) <= bfs_radius
                    && visited.len() < 64
                {
                    visited.insert(ap);
                    queue.push_back(ap);
                }
            }
        }
    }
    max_d
}

fn is_convex_apex_self_hit(
    mesh: &PolyMesh,
    patches: &[PlanarPatch],
    face_to_patch: &[usize],
    patch_idx: usize,
    origin: Vec3,
    hit: &crate::bvh::RayHit,
    min_wall: f64,
) -> bool {
    let Some(&hit_patch_idx) = face_to_patch.get(hit.face_idx) else {
        return false;
    };
    if hit_patch_idx == usize::MAX || hit_patch_idx == patch_idx {
        return false;
    }
    let patch = &patches[patch_idx];
    let hit_patch = &patches[hit_patch_idx];
    let delta = hit.point - origin;
    if delta.dot(patch.normal) >= -1e-6 || delta.dot(hit.normal) <= 1e-6 {
        return false;
    }

    let max_apex_dist = 3.0 * min_wall;
    let min_span = 2.0 * min_wall;

    // If patch and hit_patch share a boundary edge near the hit, is_convex_corner_self_hit
    // already evaluated whether both flanks meet the >= 2 * min_wall inward span requirement.
    if patch.boundary_edges.iter().any(|be| {
        be.adj_patch == Some(hit_patch_idx)
            && dist_pt_seg_3d(origin, mesh.verts[be.u], mesh.verts[be.v]) <= max_apex_dist
            && dist_pt_seg_3d(hit.point, mesh.verts[be.u], mesh.verts[be.v]) <= max_apex_dist
    }) {
        return false;
    }

    for be in &patch.boundary_edges {
        let v_idx = be.u;
        let v_pos = mesh.verts[v_idx];
        if (origin - v_pos).len() > max_apex_dist || (hit.point - v_pos).len() > max_apex_dist {
            continue;
        }
        let shared = hit_patch.boundary_edges.iter().any(|hbe| {
            hbe.u == v_idx || (mesh.verts[hbe.u] - v_pos).len_sq() < 1e-8
        });
        if !shared {
            continue;
        }
        if patch_extent_from_point(mesh, patches, patch_idx, v_pos, min_wall) >= min_span
            && patch_extent_from_point(mesh, patches, hit_patch_idx, v_pos, min_wall) >= min_span
        {
            return true;
        }
    }

    false
}

// -----------------------------------------------------------------------------
// Bridge Chain Helpers
// -----------------------------------------------------------------------------

fn build_edge_chains(edges: &[(usize, usize)]) -> Vec<(Vec<usize>, bool)> {
    if edges.is_empty() {
        return Vec::new();
    }
    let mut adj: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (ei, &(u, v)) in edges.iter().enumerate() {
        adj.entry(u).or_default().push((v, ei));
        adj.entry(v).or_default().push((u, ei));
    }
    let mut used = vec![false; edges.len()];
    let mut chains = Vec::new();

    // Walk open chains starting from degree-1 endpoints first
    let mut starts: Vec<usize> = adj
        .iter()
        .filter(|(_, nbrs)| nbrs.len() == 1)
        .map(|(&v, _)| v)
        .collect();
    starts.sort_unstable();

    for s in starts {
        let mut chain_verts = vec![s];
        let mut cur = s;
        loop {
            let mut next = None;
            if let Some(nbrs) = adj.get(&cur) {
                for &(nb, ei) in nbrs {
                    if !used[ei] {
                        used[ei] = true;
                        next = Some(nb);
                        break;
                    }
                }
            }
            if let Some(nb) = next {
                chain_verts.push(nb);
                cur = nb;
            } else {
                break;
            }
        }
        if chain_verts.len() >= 2 {
            let is_closed = chain_verts.first() == chain_verts.last() && chain_verts.len() >= 4;
            chains.push((chain_verts, is_closed));
        }
    }

    // Remaining closed loops or components
    let mut all_verts: Vec<usize> = adj.keys().copied().collect();
    all_verts.sort_unstable();
    for s in all_verts {
        let has_unused = adj
            .get(&s)
            .is_some_and(|nbrs| nbrs.iter().any(|&(_, ei)| !used[ei]));
        if !has_unused {
            continue;
        }
        let mut chain_verts = vec![s];
        let mut cur = s;
        loop {
            let mut next = None;
            if let Some(nbrs) = adj.get(&cur) {
                for &(nb, ei) in nbrs {
                    if !used[ei] {
                        used[ei] = true;
                        next = Some(nb);
                        break;
                    }
                }
            }
            if let Some(nb) = next {
                chain_verts.push(nb);
                cur = nb;
                if cur == s {
                    break;
                }
            } else {
                break;
            }
        }
        if chain_verts.len() >= 2 {
            let is_closed = chain_verts.first() == chain_verts.last() && chain_verts.len() >= 4;
            chains.push((chain_verts, is_closed));
        }
    }

    chains
}

fn is_nearly_collinear_2d(pts: &[(f64, f64)], tol: f64) -> bool {
    if pts.len() <= 2 {
        return true;
    }
    let a = pts[0];
    let mut b = pts[pts.len() - 1];
    let mut max_d2 = (b.0 - a.0).powi(2) + (b.1 - a.1).powi(2);
    for &p in pts {
        let d2 = (p.0 - a.0).powi(2) + (p.1 - a.1).powi(2);
        if d2 > max_d2 {
            max_d2 = d2;
            b = p;
        }
    }
    let len = max_d2.sqrt();
    if len < 1e-6 {
        return true;
    }
    for &p in pts {
        let dist = ((b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)).abs() / len;
        if dist > tol {
            return false;
        }
    }
    true
}

fn min_dist_to_points_2d(p: (f64, f64), pts: &[(f64, f64)]) -> f64 {
    let mut best = f64::INFINITY;
    for &q in pts {
        let d = (p.0 - q.0).hypot(p.1 - q.1);
        if d < best {
            best = d;
        }
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

fn min_pt_to_polyline_2d(p: (f64, f64), poly: &[(f64, f64)]) -> f64 {
    if poly.is_empty() {
        return f64::INFINITY;
    }
    if poly.len() == 1 {
        return (p.0 - poly[0].0).hypot(p.1 - poly[0].1);
    }
    let mut best = f64::INFINITY;
    for i in 0..(poly.len() - 1) {
        let d = dist_pt_seg_2d(p, poly[i], poly[i + 1]);
        if d < best {
            best = d;
        }
    }
    best
}

fn chain_gap_2d(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return f64::INFINITY;
    }
    // Symmetric minimum distance between polylines A and B
    let mut min_d = f64::INFINITY;
    for &p in a {
        min_d = min_d.min(min_pt_to_polyline_2d(p, b));
    }
    for &p in b {
        min_d = min_d.min(min_pt_to_polyline_2d(p, a));
    }
    min_d
}

fn dist_pt_seg_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let l2 = vx * vx + vy * vy;
    if l2 < 1e-12 {
        return (p.0 - a.0).hypot(p.1 - a.1);
    }
    let t = (((p.0 - a.0) * vx + (p.1 - a.1) * vy) / l2).clamp(0.0, 1.0);
    let qx = a.0 + t * vx;
    let qy = a.1 + t * vy;
    (p.0 - qx).hypot(p.1 - qy)
}

// -----------------------------------------------------------------------------
// 2D Slice Contour Extraction & Winding-Number Support Check
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SliceSeg {
    p0: (f64, f64),
    p1: (f64, f64),
    face_idx: usize,
}

#[derive(Clone)]
struct SliceLoop {
    pts: Vec<(f64, f64)>,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    is_hole: bool,
    face_indices: Vec<usize>,
}

fn extract_slice_loops(mesh: &PolyMesh, z: f64) -> Vec<SliceLoop> {
    let mut segs: Vec<SliceSeg> = Vec::new();
    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            if ia >= mesh.verts.len() || ib >= mesh.verts.len() || ic >= mesh.verts.len() {
                continue;
            }
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let d = [v[0].z - z, v[1].z - z, v[2].z - z];
            let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
            let cnt = above.iter().filter(|&&b| b).count();
            if cnt == 0 || cnt == 3 {
                continue;
            }
            let mut pts = [(0.0, 0.0); 2];
            let mut k = 0usize;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if above[i] != above[j] {
                    let t = d[i] / (d[i] - d[j]);
                    let p = v[i].lerp(v[j], t);
                    if k < 2 {
                        pts[k] = (p.x, p.y);
                        k += 1;
                    }
                }
            }
            if k == 2 {
                let len = (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1);
                if len > 1e-8 {
                    let n = (v[1] - v[0]).cross(v[2] - v[0]);
                    let dx = pts[1].0 - pts[0].0;
                    let dy = pts[1].1 - pts[0].1;
                    let (p0, p1) = if dy * n.x - dx * n.y >= 0.0 {
                        (pts[0], pts[1])
                    } else {
                        (pts[1], pts[0])
                    };
                    segs.push(SliceSeg {
                        p0,
                        p1,
                        face_idx: fi,
                    });
                }
            }
        }
    }

    if segs.is_empty() {
        return Vec::new();
    }

    #[inline]
    fn qkey(p: (f64, f64)) -> (i64, i64) {
        ((p.0 * 1e4).round() as i64, (p.1 * 1e4).round() as i64)
    }

    let mut start_map: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(segs.len());
    for (idx, s) in segs.iter().enumerate() {
        start_map.entry(qkey(s.p0)).or_default().push(idx);
    }

    let mut used = vec![false; segs.len()];
    let mut loops = Vec::new();

    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let origin = segs[start].p0;
        let mut cur = segs[start].p1;
        let mut pts = vec![origin, cur];
        let mut face_set = BTreeSet::new();
        face_set.insert(segs[start].face_idx);

        for _ in 0..segs.len() {
            if (cur.0 - origin.0).powi(2) + (cur.1 - origin.1).powi(2) < 1e-8 {
                break;
            }
            let mut next_idx = None;
            let mut best_d2 = 1e-6;
            let (qx, qy) = qkey(cur);
            for ox in -1..=1 {
                for oy in -1..=1 {
                    if let Some(cands) =
                        start_map.get(&(qx.saturating_add(ox), qy.saturating_add(oy)))
                    {
                        for &j in cands {
                            if used[j] {
                                continue;
                            }
                            let d2 =
                                (segs[j].p0.0 - cur.0).powi(2) + (segs[j].p0.1 - cur.1).powi(2);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                next_idx = Some(j);
                            }
                        }
                    }
                }
            }
            if next_idx.is_none() {
                let mut fb_d2 = 1e-4;
                for (j, seg) in segs.iter().enumerate() {
                    if used[j] {
                        continue;
                    }
                    let d2 = (seg.p0.0 - cur.0).powi(2) + (seg.p0.1 - cur.1).powi(2);
                    if d2 < fb_d2 {
                        fb_d2 = d2;
                        next_idx = Some(j);
                    }
                }
            }
            if let Some(ni) = next_idx {
                used[ni] = true;
                cur = segs[ni].p1;
                pts.push(cur);
                face_set.insert(segs[ni].face_idx);
            } else {
                break;
            }
        }

        if pts.len() >= 3
            && pts.last().is_some_and(|last| {
                (last.0 - pts[0].0).powi(2) + (last.1 - pts[0].1).powi(2) < 1e-6
            })
        {
            pts.pop();
        }
        if pts.len() < 3 {
            continue;
        }

        let mut area2 = 0.0f64;
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            area2 += a.0 * b.1 - b.0 * a.1;
            min_x = min_x.min(a.0);
            min_y = min_y.min(a.1);
            max_x = max_x.max(a.0);
            max_y = max_y.max(a.1);
        }
        let area = 0.5 * area2;
        if area.abs() <= 1e-5 {
            continue;
        }
        loops.push(SliceLoop {
            pts,
            min_x,
            min_y,
            max_x,
            max_y,
            is_hole: area < 0.0,
            face_indices: face_set.into_iter().collect(),
        });
    }

    loops
}

#[inline]
fn is_left(a: (f64, f64), b: (f64, f64), q: (f64, f64)) -> f64 {
    (b.0 - a.0) * (q.1 - a.1) - (q.0 - a.0) * (b.1 - a.1)
}

fn winding_number_loop(q: (f64, f64), lp: &SliceLoop) -> i32 {
    if q.0 < lp.min_x - 1e-6
        || q.0 > lp.max_x + 1e-6
        || q.1 < lp.min_y - 1e-6
        || q.1 > lp.max_y + 1e-6
    {
        return 0;
    }
    let mut wn = 0i32;
    let n = lp.pts.len();
    for i in 0..n {
        let a = lp.pts[i];
        let b = lp.pts[(i + 1) % n];
        if a.1 <= q.1 {
            if b.1 > q.1 && is_left(a, b, q) > 0.0 {
                wn += 1;
            }
        } else if b.1 <= q.1 && is_left(a, b, q) < 0.0 {
            wn -= 1;
        }
    }
    wn
}

fn point_in_slice_solid(q: (f64, f64), prev_loops: &[SliceLoop]) -> bool {
    let mut w_sum = 0i32;
    for lp in prev_loops {
        w_sum += winding_number_loop(q, lp);
    }
    w_sum > 0
}

fn interior_point_of_loop(lp: &SliceLoop) -> Option<(f64, f64)> {
    let y_mid = 0.5 * (lp.min_y + lp.max_y);
    let mut xs = Vec::new();
    let n = lp.pts.len();
    for i in 0..n {
        let a = lp.pts[i];
        let b = lp.pts[(i + 1) % n];
        if (a.1 <= y_mid && b.1 > y_mid) || (b.1 <= y_mid && a.1 > y_mid) {
            let t = (y_mid - a.1) / (b.1 - a.1);
            xs.push(a.0 + t * (b.0 - a.0));
        }
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    if xs.len() >= 2 {
        Some((0.5 * (xs[0] + xs[1]), y_mid))
    } else {
        let cx = lp.pts.iter().map(|p| p.0).sum::<f64>() / (n as f64);
        let cy = lp.pts.iter().map(|p| p.1).sum::<f64>() / (n as f64);
        Some((cx, cy))
    }
}

fn segs_intersect_2d(
    a: (f64, f64),
    b: (f64, f64),
    c: (f64, f64),
    d: (f64, f64),
) -> bool {
    let ab_max_x = a.0.max(b.0);
    let ab_min_x = a.0.min(b.0);
    let cd_max_x = c.0.max(d.0);
    let cd_min_x = c.0.min(d.0);
    if ab_max_x < cd_min_x - 1e-6 || cd_max_x < ab_min_x - 1e-6 {
        return false;
    }
    let ab_max_y = a.1.max(b.1);
    let ab_min_y = a.1.min(b.1);
    let cd_max_y = c.1.max(d.1);
    let cd_min_y = c.1.min(d.1);
    if ab_max_y < cd_min_y - 1e-6 || cd_max_y < ab_min_y - 1e-6 {
        return false;
    }
    let d1 = is_left(c, d, a);
    let d2 = is_left(c, d, b);
    let d3 = is_left(a, b, c);
    let d4 = is_left(a, b, d);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

fn is_loop_supported_by_prev(
    lp: &SliceLoop,
    cur_loops: &[SliceLoop],
    prev_loops: &[SliceLoop],
    support_tol: f64,
) -> bool {
    let mut aabb_overlap_prev = Vec::new();
    for (idx, prev) in prev_loops.iter().enumerate() {
        if !prev.is_hole
            && lp.max_x >= prev.min_x - support_tol
            && lp.min_x <= prev.max_x + support_tol
            && lp.max_y >= prev.min_y - support_tol
            && lp.min_y <= prev.max_y + support_tol
        {
            aabb_overlap_prev.push(idx);
        }
    }
    if aabb_overlap_prev.is_empty() {
        return false;
    }

    // Sample up to 32 vertices + 1 scanline interior point
    let step = (lp.pts.len() / 32).max(1);
    let mut samples: Vec<(f64, f64)> = lp.pts.iter().step_by(step).copied().collect();
    if let Some(ip) = interior_point_of_loop(lp) {
        samples.push(ip);
    }

    for &q in &samples {
        if point_in_slice_solid(q, prev_loops) {
            return true;
        }
        for &pi in &aabb_overlap_prev {
            let prev = &prev_loops[pi];
            for i in 0..prev.pts.len() {
                let a = prev.pts[i];
                let b = prev.pts[(i + 1) % prev.pts.len()];
                if dist_pt_seg_2d(q, a, b) <= support_tol {
                    return true;
                }
            }
        }
    }

    // Check whether any solid point of prev_loops supports lp from underneath (covers wide flanges & hollow flanged pipes)
    for &pi in &aabb_overlap_prev {
        let prev = &prev_loops[pi];
        let p_step = (prev.pts.len() / 32).max(1);
        let mut p_samples: Vec<(f64, f64)> = prev.pts.iter().step_by(p_step).copied().collect();
        if let Some(ip) = interior_point_of_loop(prev) {
            if point_in_slice_solid(ip, prev_loops) {
                p_samples.push(ip);
            }
        }
        for &q in &p_samples {
            if winding_number_loop(q, lp) > 0 && point_in_slice_solid(q, cur_loops) {
                return true;
            }
        }
    }

    // Check crossing edges (thin crossing ribs)
    for &pi in &aabb_overlap_prev {
        let prev = &prev_loops[pi];
        for i in 0..lp.pts.len() {
            let a = lp.pts[i];
            let b = lp.pts[(i + 1) % lp.pts.len()];
            for j in 0..prev.pts.len() {
                let c = prev.pts[j];
                let d = prev.pts[(j + 1) % prev.pts.len()];
                if segs_intersect_2d(a, b, c, d) {
                    return true;
                }
            }
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::{get_material, get_printer};
    use forma_core::boolean::{boolean_op, BoolOp};
    use forma_core::curves::make_extrude_2d_with_holes;
    use forma_core::ops::shell_solid;
    use forma_core::primitives::{make_box, make_cone, make_cylinder, make_extrude_2d};

    #[test]
    fn test_clean_box_passes_all_checks() {
        let mut box_m = make_box(40.0, 40.0, 20.0, 1);
        box_m.translate(Vec3::new(0.0, 0.0, 10.0));
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        let rep = audit_mesh(&box_m, p1s, pla, &DfmOptions::default());
        assert!(rep.printable, "issues: {:?}", rep.issues);
        assert_eq!(rep.face_severities.len(), box_m.faces.len());
        assert_eq!(rep.checks["watertight"], DfmCheckStatus::Pass);
        assert_eq!(rep.checks["build_volume"], DfmCheckStatus::Pass);
        assert_eq!(rep.checks["overhangs"], DfmCheckStatus::Pass);
        assert_eq!(rep.checks["floating_islands"], DfmCheckStatus::Pass);
        assert_eq!(rep.checks["bridges"], DfmCheckStatus::Pass);
        assert_eq!(rep.checks["wall_thickness"], DfmCheckStatus::Pass);
        assert_eq!(rep.checks["bed_adhesion"], DfmCheckStatus::Pass);
        assert_eq!(rep.stats.thin_wall_face_count, 0);
        assert!((rep.stats.bed_contact_area_mm2 - 1600.0).abs() < 1e-4);
        assert!(rep.face_severities.contains(&FaceSeverity::BedContact));
    }

    #[test]
    fn test_open_non_watertight_mesh_fails_only_boundary_faces() {
        let mut m = make_box(30.0, 30.0, 20.0, 1);
        m.faces.pop(); // remove one side face
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();
        let rep = audit_mesh(&m, p1s, pla, &DfmOptions::default());
        assert!(!rep.printable);
        assert_eq!(rep.checks["watertight"], DfmCheckStatus::Fail);
        // Bottom face (index 1 in make_box) has boundary edge? Actually 4 faces share edges with popped face,
        // while the opposite face (index 4 in make_box, left/front depending on popped) has NO boundary edges!
        let ok_count = rep
            .face_severities
            .iter()
            .filter(|&&s| s != FaceSeverity::Critical)
            .count();
        assert!(ok_count >= 1, "only boundary faces should be Critical");
    }

    #[test]
    fn test_build_volume_and_exclusion_zones() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let a1_mini = get_printer("bambu_a1_mini").unwrap();
        let h2d_dual = get_printer("bambu_h2d_dual").unwrap();
        let pla = get_material("PLA").unwrap();

        let big = make_box(300.0, 300.0, 50.0, 1);
        let rep_mini = audit_mesh(&big, a1_mini, pla, &DfmOptions::default());
        assert!(!rep_mini.printable);
        assert_eq!(rep_mini.checks["build_volume"], DfmCheckStatus::Fail);

        // 250x250 centered on 256x256 P1S spans x: 3..253, y: 3..253 -> hits front-left 18x28 cutter zone!
        let hit_cutter = make_box(250.0, 250.0, 20.0, 1);
        let rep_cutter = audit_mesh(&hit_cutter, p1s, pla, &DfmOptions::default());
        assert!(!rep_cutter.printable);
        assert_eq!(rep_cutter.checks["build_volume"], DfmCheckStatus::Fail);
        assert!(rep_cutter
            .issues
            .iter()
            .any(|i| i.message.contains("exclusion zone")));

        // 280x280 centered in H2D dual (300x320 usable with [25, 0] offset) -> x: 35..315, clears both 0..25 and 325..350
        let ok_h2d = make_box(280.0, 280.0, 20.0, 1);
        let rep_h2d_ok = audit_mesh(&ok_h2d, h2d_dual, pla, &DfmOptions::default());
        assert_eq!(rep_h2d_ok.checks["build_volume"], DfmCheckStatus::Pass);

        let bad_h2d = make_box(310.0, 280.0, 20.0, 1);
        let rep_h2d_bad = audit_mesh(&bad_h2d, h2d_dual, pla, &DfmOptions::default());
        assert_eq!(rep_h2d_bad.checks["build_volume"], DfmCheckStatus::Fail);
    }

    #[test]
    fn test_overhangs_sine_convention_and_sls_skip() {
        let a1 = get_printer("bambu_a1").unwrap(); // 45 deg
        let mk4s = get_printer("prusa_mk4s").unwrap(); // 55 deg
        let fuse = get_printer("formlabs_fuse_1p").unwrap(); // SLS 90 deg
        let pla = get_material("PLA").unwrap(); // 50 deg -> effective min(45, 50) = 45 on A1, min(55, 50) = 50 on MK4S
        let pa12 = get_material("SLS_PA12").unwrap();

        // Inverted frustum flaring out by 70 deg from vertical: dr = h * tan(70 deg)
        let h = 20.0;
        let r_bot = 10.0;
        let r_top = r_bot + h * 70.0f64.to_radians().tan();
        let steep = make_cone(r_bot, r_top, h, 32, 1);

        let rep_a1 = audit_mesh(&steep, a1, pla, &DfmOptions::default());
        assert_eq!(rep_a1.checks["overhangs"], DfmCheckStatus::Fail);
        assert!(rep_a1.stats.overhang_area_mm2 > 100.0);

        // Gentle 35 deg flare passes A1 (45 deg limit)
        let r_top_gentle = r_bot + h * 35.0f64.to_radians().tan();
        let gentle = make_cone(r_bot, r_top_gentle, h, 32, 1);
        let rep_gentle = audit_mesh(&gentle, a1, pla, &DfmOptions::default());
        assert_eq!(rep_gentle.checks["overhangs"], DfmCheckStatus::Pass);

        // 48 deg flare fails A1 (45 deg) but passes MK4S with explicit 55 deg printer limit
        let r_top_48 = r_bot + h * 48.0f64.to_radians().tan();
        let mid_cone = make_cone(r_bot, r_top_48, h, 32, 1);
        let opts_55 = DfmOptions {
            overhang_deg: Some(55.0),
            ..Default::default()
        };
        assert_eq!(
            audit_mesh(&mid_cone, mk4s, pla, &opts_55).checks["overhangs"],
            DfmCheckStatus::Pass
        );

        // SLS skips overhang limits
        let rep_sls = audit_mesh(&steep, fuse, pa12, &DfmOptions::default());
        assert_eq!(rep_sls.checks["overhangs"], DfmCheckStatus::Pass);
    }

    #[test]
    fn test_floating_islands_and_nested_hole_detection() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        // 1. Disconnected floating box above grounded box
        let mut grounded = make_box(40.0, 40.0, 20.0, 1);
        grounded.translate(Vec3::new(0.0, 0.0, 10.0));
        let mut floating = make_box(12.0, 12.0, 10.0, 2);
        floating.translate(Vec3::new(0.0, 0.0, 30.0)); // z: 25..35, detached
        let mut combined = grounded.clone();
        combined.append_mesh(&floating);
        let rep1 = audit_mesh(&combined, p1s, pla, &DfmOptions::default());
        assert!(!rep1.printable);
        assert_eq!(rep1.checks["floating_islands"], DfmCheckStatus::Fail);
        assert!(rep1.stats.floating_island_count >= 1);

        // 2. Floating cylinder INSIDE a hollow grounded tube's bore (must NOT be fooled by outer AABB!)
        let outer_tube = make_extrude_2d_with_holes(
            &[
                (-20.0, -20.0),
                (20.0, -20.0),
                (20.0, 20.0),
                (-20.0, 20.0),
            ],
            &[vec![
                (-10.0, -10.0),
                (10.0, -10.0),
                (10.0, 10.0),
                (-10.0, 10.0),
            ]],
            0.0,
            30.0,
            1,
        )
        .unwrap();
        let mut inner_float = make_cylinder(4.0, 10.0, 16, 2);
        inner_float.translate(Vec3::new(0.0, 0.0, 20.0)); // z: 15..25 inside the bore!
        let mut nested = outer_tube;
        nested.append_mesh(&inner_float);
        let rep2 = audit_mesh(&nested, p1s, pla, &DfmOptions::default());
        assert!(!rep2.printable);
        assert_eq!(rep2.checks["floating_islands"], DfmCheckStatus::Fail);

        // 3. Downward-pointing cone tip suspended above bed
        let mut base = make_box(40.0, 40.0, 5.0, 1);
        base.translate(Vec3::new(0.0, 0.0, 2.5));
        let mut inv_cone = make_cone(0.0, 8.0, 10.0, 16, 2);
        inv_cone.translate(Vec3::new(0.0, 0.0, 15.0)); // tip at z=10
        let mut with_tip = base;
        with_tip.append_mesh(&inv_cone);
        let rep3 = audit_mesh(&with_tip, p1s, pla, &DfmOptions::default());
        assert_eq!(rep3.checks["floating_islands"], DfmCheckStatus::Fail);
    }

    #[test]
    fn test_bridge_vs_unsupported_ceiling_and_cantilever() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap(); // max_bridge = 22 mm on P1S
        let form4 = get_printer("formlabs_form_4").unwrap();
        let resin = get_material("RESIN_STD").unwrap(); // max_bridge = 2.5 mm

        // Build a 12 mm U-arch: two 6x10x15 pillars at x=-9..-3 and x=3..9? Wait: gap 12 mm -> x=-12..-6 and x=6..12
        let make_u_arch = |gap: f64| -> PolyMesh {
            let pw = 6.0;
            let pd = 10.0;
            let ph = 15.0;
            let mut p1 = make_box(pw, pd, ph, 1);
            p1.translate(Vec3::new(-(gap * 0.5 + pw * 0.5), 0.0, ph * 0.5));
            let mut p2 = make_box(pw, pd, ph, 2);
            p2.translate(Vec3::new(gap * 0.5 + pw * 0.5, 0.0, ph * 0.5));
            let mut top = make_box(gap + 2.0 * pw, pd, 5.0, 3);
            top.translate(Vec3::new(0.0, 0.0, ph + 2.5));
            let u1 = boolean_op(&p1, &p2, BoolOp::Union, None, 4).unwrap();
            boolean_op(&u1, &top, BoolOp::Union, None, 5).unwrap()
        };

        let arch_12 = make_u_arch(12.0);
        let rep_12 = audit_mesh(&arch_12, p1s, pla, &DfmOptions::default());
        assert!(rep_12.printable, "12mm bridge should pass PLA: {:?}", rep_12.issues);
        assert_eq!(rep_12.checks["bridges"], DfmCheckStatus::Pass);
        assert!(rep_12.stats.bridge_face_count > 0);

        // Same 12 mm bridge fails on Form 4 resin (2.5 mm limit)
        let rep_12_resin = audit_mesh(&arch_12, form4, resin, &DfmOptions::default());
        assert_eq!(rep_12_resin.checks["bridges"], DfmCheckStatus::Fail);

        // 40 mm bridge fails on P1S PLA (22 mm limit)
        let arch_40 = make_u_arch(40.0);
        let rep_40 = audit_mesh(&arch_40, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_40.checks["bridges"], DfmCheckStatus::Fail);

        // Single-sided cantilever lip
        let mut col = make_box(15.0, 20.0, 25.0, 1);
        col.translate(Vec3::new(0.0, 0.0, 12.5));
        let mut lip = make_box(12.0, 20.0, 4.0, 2);
        lip.translate(Vec3::new(13.5, 0.0, 23.0)); // sticks out 12 mm on +X side only
        let canti = boolean_op(&col, &lip, BoolOp::Union, None, 3).unwrap();
        let rep_canti = audit_mesh(&canti, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_canti.checks["bridges"], DfmCheckStatus::Fail);
        assert!(rep_canti.stats.unsupported_ceiling_count > 0);
    }

    #[test]
    fn test_wall_thickness_and_90_deg_corner_guard() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        // Shelled box with 0.35 mm wall (< 0.5 * 0.84 = 0.42 mm -> Critical)
        let mut b = make_box(20.0, 20.0, 20.0, 1);
        b.translate(Vec3::new(0.0, 0.0, 10.0));
        let shelled = shell_solid(&b, 0.35, true, 2).unwrap();
        let rep_thin = audit_mesh(&shelled, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_thin.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert_eq!(rep_thin.checks["floating_islands"], DfmCheckStatus::Pass);
        assert!(rep_thin.stats.thin_wall_face_count > 0);
        assert!(rep_thin.stats.min_wall_measured_mm.unwrap() < 0.5);

        // Skipping wall thickness leaves check Skipped
        let opts = DfmOptions {
            skip_wall_thickness: true,
            ..Default::default()
        };
        let rep_skip = audit_mesh(&shelled, p1s, pla, &opts);
        assert_eq!(rep_skip.checks["wall_thickness"], DfmCheckStatus::Skipped);
    }

    #[test]
    fn test_bed_adhesion_slender_tower_and_tipping_com() {
        let a1 = get_printer("bambu_a1").unwrap(); // bedslinger -> H/W > 3.0 warn
        let pla = get_material("PLA").unwrap();

        let mut tower = make_box(10.0, 10.0, 80.0, 1);
        tower.translate(Vec3::new(0.0, 0.0, 40.0));
        let rep_tower = audit_mesh(&tower, a1, pla, &DfmOptions::default());
        assert_eq!(rep_tower.checks["bed_adhesion"], DfmCheckStatus::Warn);
        assert!((rep_tower.stats.height_to_width_ratio - 8.0).abs() < 1e-3);

        // Skewed L-shape whose CoM projects outside its 10x10 mm foot
        let mut foot = make_box(10.0, 10.0, 10.0, 1);
        foot.translate(Vec3::new(0.0, 0.0, 5.0));
        let mut arm = make_box(60.0, 10.0, 10.0, 2);
        arm.translate(Vec3::new(25.0, 0.0, 15.0)); // x: -5..55 -> CoM well past x=5!
        let tip_l = boolean_op(&foot, &arm, BoolOp::Union, None, 3).unwrap();
        let rep_tip = audit_mesh(&tip_l, a1, pla, &DfmOptions::default());
        assert!(!rep_tip.printable);
        assert_eq!(rep_tip.checks["bed_adhesion"], DfmCheckStatus::Fail);
    }

    #[test]
    fn test_audit_scene_multi_part_clearance() {
        let fuse = get_printer("formlabs_fuse_1p").unwrap(); // min_clearance = 0.50 mm
        let pa12 = get_material("SLS_PA12").unwrap();

        let mut scene_tight = Scene::new();
        let mut a = make_box(20.0, 20.0, 20.0, 1);
        a.translate(Vec3::new(-10.05, 0.0, 10.0)); // x: -20.05 .. -0.05
        let mut b = make_box(20.0, 20.0, 20.0, 2);
        b.translate(Vec3::new(10.05, 0.0, 10.0)); // x: 0.05 .. 20.05 -> gap 0.10 mm < 0.25 (0.5*0.50)
        scene_tight.set_part("left", a).unwrap();
        scene_tight.set_part("right", b).unwrap();

        let rep_tight = audit_scene(&scene_tight, fuse, pa12, &DfmOptions::default());
        assert!(!rep_tight.printable);
        assert_eq!(rep_tight.checks["clearance"], DfmCheckStatus::Fail);
        assert!((rep_tight.stats.min_part_clearance_mm.unwrap() - 0.10).abs() < 1e-3);

        let mut scene_ok = Scene::new();
        let mut a2 = make_box(20.0, 20.0, 20.0, 1);
        a2.translate(Vec3::new(-10.4, 0.0, 10.0));
        let mut b2 = make_box(20.0, 20.0, 20.0, 2);
        b2.translate(Vec3::new(10.4, 0.0, 10.0)); // gap 0.80 mm >= 0.50 mm
        scene_ok.set_part("left", a2).unwrap();
        scene_ok.set_part("right", b2).unwrap();

        let rep_ok = audit_scene(&scene_ok, fuse, pa12, &DfmOptions::default());
        assert!(rep_ok.printable, "issues: {:?}", rep_ok.issues);
        assert_eq!(rep_ok.checks["clearance"], DfmCheckStatus::Pass);
        assert!((rep_ok.stats.min_part_clearance_mm.unwrap() - 0.80).abs() < 1e-3);
    }

    #[test]
    fn test_ams_swaps_and_purge_mass_comparison() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let xl = get_printer("prusa_xl").unwrap();
        let pla = get_material("PLA").unwrap();

        // Build a 2-color mesh with alternating mat_id=0 and mat_id=1 across stacked bands
        let mut m = make_box(20.0, 20.0, 5.0, 1);
        m.translate(Vec3::new(0.0, 0.0, 2.5));
        for band in 1..6 {
            let mut b = make_box(20.0, 20.0, 5.0, band + 1);
            b.translate(Vec3::new(0.0, 0.0, 2.5 + (band as f64) * 5.0));
            let mat = (band % 2) as u16;
            for f in &mut b.faces {
                f.mat_id = mat;
            }
            m.append_mesh(&b);
        }
        // Ensure at least 2 materials exist in palette
        if m.materials.len() < 2 {
            m.materials.resize_with(2, Default::default);
        }

        let rep_p1s = audit_mesh(&m, p1s, pla, &DfmOptions::default());
        let rep_xl = audit_mesh(&m, xl, pla, &DfmOptions::default());
        assert_eq!(rep_p1s.stats.unique_materials, 2);
        assert!(rep_p1s.stats.ams_swap_count >= 5);
        assert!(rep_p1s.stats.purge_mass_g > rep_xl.stats.purge_mass_g * 5.0);

        // Also test incompatible material (PLA on MSLA)
        let mars = get_printer("elegoo_mars_5_ultra").unwrap();
        let rep_bad = audit_mesh(&m, mars, pla, &DfmOptions::default());
        assert!(!rep_bad.printable);
        assert_eq!(rep_bad.checks["material_and_swaps"], DfmCheckStatus::Fail);
    }

    #[test]
    fn test_collinear_bed_hull_safety() {
        // Construct a wedge whose lowest Z vertices form a single line (2 vertices) -> no panic, finite stats
        let mut m = PolyMesh::new();
        let v0 = m.add_vert(Vec3::new(-10.0, 0.0, 0.0));
        let v1 = m.add_vert(Vec3::new(10.0, 0.0, 0.0));
        let v2 = m.add_vert(Vec3::new(-10.0, -5.0, 20.0));
        let v3 = m.add_vert(Vec3::new(10.0, -5.0, 20.0));
        let v4 = m.add_vert(Vec3::new(-10.0, 5.0, 20.0));
        let v5 = m.add_vert(Vec3::new(10.0, 5.0, 20.0));
        m.add_face(vec![v0, v1, v3, v2], 1, None);
        m.add_face(vec![v1, v0, v4, v5], 1, None);
        m.add_face(vec![v2, v3, v5, v4], 1, None);
        m.add_face(vec![v0, v2, v4], 1, None);
        m.add_face(vec![v1, v5, v3], 1, None);
        m.ensure_outward_winding();

        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();
        let rep = audit_mesh(&m, p1s, pla, &DfmOptions::default());
        assert!(!rep.printable);
        assert_eq!(rep.checks["bed_adhesion"], DfmCheckStatus::Fail);
        assert!(rep.stats.height_to_width_ratio.is_finite());
    }

    #[test]
    fn test_closed_hollow_box_ceiling_bridge() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        let mut outer = make_box(16.0, 30.0, 20.0, 1);
        outer.translate(Vec3::new(0.0, 0.0, 10.0));
        // Closed hollow box with 2 mm walls -> 12x26 inner cavity -> closed perimeter support -> min caliper width 12 <= 22 mm
        let hollow = shell_solid(&outer, 2.0, false, 2).unwrap();
        let rep = audit_mesh(&hollow, p1s, pla, &DfmOptions::default());
        assert!(rep.printable, "closed 12mm ceiling should bridge cleanly: {:?}", rep.issues);
        assert_eq!(rep.checks["bridges"], DfmCheckStatus::Pass);
        assert!(rep.stats.bridge_face_count > 0);
    }

    #[test]
    fn test_intersecting_parts_clearance_fail() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        let mut scene = Scene::new();
        let mut a = make_box(20.0, 20.0, 20.0, 1);
        a.translate(Vec3::new(0.0, 0.0, 10.0));
        let mut b = make_box(20.0, 20.0, 20.0, 2);
        b.translate(Vec3::new(10.0, 0.0, 10.0)); // overlaps by 10 mm
        scene.set_part("a", a).unwrap();
        scene.set_part("b", b).unwrap();

        let rep = audit_scene(&scene, p1s, pla, &DfmOptions::default());
        assert!(!rep.printable);
        assert_eq!(rep.checks["clearance"], DfmCheckStatus::Fail);
        assert_eq!(rep.stats.min_part_clearance_mm, Some(0.0));
    }

    #[test]
    fn test_forma_lang_meters_to_mm_audit_and_json_roundtrip() {
        use crate::units::{resolve_unit_scale, scale_scene_to_mm, scene_aabb, UnitMode};
        use forma_lang::{eval_script, Dialect};

        let mut scene = Scene::new();
        eval_script(
            &mut scene,
            Dialect::Pipe,
            "bracket = box(0.04, 0.04, 0.02) | align(z, min, 0) | cut(cyl(0.006, 0.05))",
        )
        .unwrap();
        let unit = resolve_unit_scale(UnitMode::Auto, None, true, &scene_aabb(&scene)).unwrap();
        assert_eq!(unit.scale_to_mm, 1000.0);
        let mm_scene = scale_scene_to_mm(&scene, unit.scale_to_mm);

        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();
        let rep = audit_scene(&mm_scene, p1s, pla, &DfmOptions::default());
        assert!(rep.printable, "bracket issues: {:?}", rep.issues);
        assert!((rep.stats.size_mm[0] - 40.0).abs() < 1e-3);
        assert!((rep.stats.size_mm[2] - 20.0).abs() < 1e-3);

        let json = serde_json::to_string(&rep).unwrap();
        let roundtrip: DfmReport = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip.printer_id, "bambu_p1s");
        assert!(roundtrip.printable);
        assert!(roundtrip.stats.volume_mm3 > 0.0 && roundtrip.stats.volume_mm3.is_finite());
        assert!(roundtrip.stats.height_to_width_ratio.is_finite());
    }

    #[test]
    fn test_annular_flange_and_hollow_pipe_flange_dfm() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        // 1. Solid stem (r=3, z=0..10) + mushroom cap (r=10, z=10..15)
        let mut stem = make_cylinder(3.0, 10.0, 32, 1);
        stem.translate(Vec3::new(0.0, 0.0, 5.0));
        let mut cap = make_cylinder(10.0, 5.0, 32, 2);
        cap.translate(Vec3::new(0.0, 0.0, 12.5));
        let mushroom = boolean_op(&stem, &cap, BoolOp::Union, None, 3).unwrap();
        let rep_mush = audit_mesh(&mushroom, p1s, pla, &DfmOptions::default());
        assert!(!rep_mush.printable);
        assert_eq!(rep_mush.checks["bridges"], DfmCheckStatus::Fail);
        assert!(rep_mush.stats.unsupported_ceiling_count > 0);

        // 2. Hollow pipe (r_in=2, r_out=3, z=0..10) with outward flange (r_in=2, r_out=10, z=10..15)
        let mut bore = make_cylinder(2.0, 20.0, 32, 4);
        bore.translate(Vec3::new(0.0, 0.0, 7.5));
        let hollow_flange = boolean_op(&mushroom, &bore, BoolOp::Difference, None, 5).unwrap();
        let rep_pipe = audit_mesh(&hollow_flange, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep_pipe.checks["floating_islands"],
            DfmCheckStatus::Pass,
            "connected hollow flanged pipe must not trigger false floating island: {:?}",
            rep_pipe.issues
        );
        assert_eq!(rep_pipe.checks["bridges"], DfmCheckStatus::Fail);
        assert!(rep_pipe.stats.unsupported_ceiling_count > 0);
    }

    #[test]
    fn test_l_corner_cantilever_fails_while_u_alcove_bridges() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        // L-shaped two-wall corner cantilever: 20x20 roof supported on x=0..4 and y=0..4 only
        let mut wx = make_box(4.0, 20.0, 15.0, 1);
        wx.translate(Vec3::new(2.0, 10.0, 7.5));
        let mut wy = make_box(20.0, 4.0, 15.0, 2);
        wy.translate(Vec3::new(10.0, 2.0, 7.5));
        let walls = boolean_op(&wx, &wy, BoolOp::Union, None, 3).unwrap();
        let mut roof = make_box(20.0, 20.0, 4.0, 4);
        roof.translate(Vec3::new(10.0, 10.0, 17.0));
        let l_canti = boolean_op(&walls, &roof, BoolOp::Union, None, 5).unwrap();
        let rep_l = audit_mesh(&l_canti, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_l.checks["bridges"], DfmCheckStatus::Fail);
        assert!(rep_l.stats.unsupported_ceiling_count > 0);

        // 3-sided U-shaped alcove helper (open on +Y side)
        let make_u_alcove = |gap_x: f64| -> PolyMesh {
            let wt = 4.0;
            let depth = 10.0;
            let h = 15.0;
            let total_x = gap_x + 2.0 * wt;
            let mut left = make_box(wt, depth + wt, h, 1);
            left.translate(Vec3::new(-(gap_x * 0.5 + wt * 0.5), 0.5 * (depth + wt), h * 0.5));
            let mut right = make_box(wt, depth + wt, h, 2);
            right.translate(Vec3::new(gap_x * 0.5 + wt * 0.5, 0.5 * (depth + wt), h * 0.5));
            let mut back = make_box(total_x, wt, h, 3);
            back.translate(Vec3::new(0.0, wt * 0.5, h * 0.5));
            let u1 = boolean_op(&left, &right, BoolOp::Union, None, 4).unwrap();
            let u2 = boolean_op(&u1, &back, BoolOp::Union, None, 5).unwrap();
            let mut top = make_box(total_x, depth + wt, 4.0, 6);
            top.translate(Vec3::new(0.0, 0.5 * (depth + wt), h + 2.0));
            boolean_op(&u2, &top, BoolOp::Union, None, 7).unwrap()
        };

        let alcove_10 = make_u_alcove(10.0);
        let rep_u10 = audit_mesh(&alcove_10, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep_u10.checks["bridges"],
            DfmCheckStatus::Pass,
            "10mm U-alcove should bridge: {:?}",
            rep_u10.issues
        );
        assert!(rep_u10.stats.bridge_face_count > 0);

        let alcove_40 = make_u_alcove(40.0);
        let rep_u40 = audit_mesh(&alcove_40, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_u40.checks["bridges"], DfmCheckStatus::Fail);
    }

    #[test]
    fn test_extruded_2d_e_arch_and_multi_pillar_bridges() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        // 1. Extruded 2D E-arch rotated upright: 4 mm opening + 40 mm opening
        let profile = vec![
            (0.0, 0.0),
            (4.0, 0.0),
            (4.0, 15.0),
            (8.0, 15.0),
            (8.0, 0.0),
            (12.0, 0.0),
            (12.0, 15.0),
            (52.0, 15.0),
            (52.0, 0.0),
            (56.0, 0.0),
            (56.0, 20.0),
            (0.0, 20.0),
        ];
        let mut e_arch = make_extrude_2d(&profile, 0.0, 10.0, 1).unwrap();
        for v in &mut e_arch.verts {
            *v = Vec3::new(v.x, -v.z, v.y);
        }
        let rep_e = audit_mesh(&e_arch, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_e.checks["bridges"], DfmCheckStatus::Fail);
        let bridge_meas = rep_e
            .issues
            .iter()
            .filter(|i| i.check == "bridges")
            .filter_map(|i| i.measured_value)
            .fold(0.0f64, f64::max);
        assert!(bridge_meas > 35.0, "expected ~40mm span, got {bridge_meas}");

        // Helper for multi-pillar deck: pillars at given (x_center, width)
        let make_deck = |pillars: &[(f64, f64)]| -> PolyMesh {
            let ph = 15.0;
            let pd = 10.0;
            let mut acc: Option<PolyMesh> = None;
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            for (idx, &(cx, w)) in pillars.iter().enumerate() {
                min_x = min_x.min(cx - 0.5 * w);
                max_x = max_x.max(cx + 0.5 * w);
                let mut p = make_box(w, pd, ph, (idx + 1) as u32);
                p.translate(Vec3::new(cx, 0.0, ph * 0.5));
                acc = Some(match acc {
                    None => p,
                    Some(prev) => boolean_op(&prev, &p, BoolOp::Union, None, 10).unwrap(),
                });
            }
            let mut top = make_box(max_x - min_x, pd, 4.0, 20);
            top.translate(Vec3::new(0.5 * (min_x + max_x), 0.0, ph + 2.0));
            boolean_op(&acc.unwrap(), &top, BoolOp::Union, None, 21).unwrap()
        };

        // 2. 3-pillar wide deck (4 mm + 40 mm gaps) -> Fail
        let deck_3_wide = make_deck(&[(-22.0, 4.0), (-14.0, 4.0), (30.0, 4.0)]);
        assert_eq!(
            audit_mesh(&deck_3_wide, p1s, pla, &DfmOptions::default()).checks["bridges"],
            DfmCheckStatus::Fail
        );

        // 3. 4-pillar twin-pier bridge (4 mm + 40 mm + 4 mm gaps) -> Fail
        let deck_4_twin = make_deck(&[(-28.0, 4.0), (-20.0, 4.0), (20.0, 4.0), (28.0, 4.0)]);
        assert_eq!(
            audit_mesh(&deck_4_twin, p1s, pla, &DfmOptions::default()).checks["bridges"],
            DfmCheckStatus::Fail
        );

        // 4. 3-pillar equal-span deck (12 mm + 12 mm gaps) -> Pass
        let deck_3_ok = make_deck(&[(-16.0, 4.0), (0.0, 4.0), (16.0, 4.0)]);
        let rep_ok = audit_mesh(&deck_3_ok, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep_ok.checks["bridges"],
            DfmCheckStatus::Pass,
            "12mm+12mm equal-span deck should pass: {:?}",
            rep_ok.issues
        );
    }

    #[test]
    fn test_concave_l_shape_clears_p1s_cutter_zone() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        // 250x250x20 concave L-shape with front-left (-125..0, -125..0) omitted
        let outer = vec![
            (0.0, -125.0),
            (125.0, -125.0),
            (125.0, 125.0),
            (-125.0, 125.0),
            (-125.0, 0.0),
            (0.0, 0.0),
        ];
        let l_mesh = make_extrude_2d(&outer, 0.0, 20.0, 1).unwrap();
        let rep = audit_mesh(&l_mesh, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep.checks["build_volume"],
            DfmCheckStatus::Pass,
            "concave L-shape outside cutter box must pass: {:?}",
            rep.issues
        );
        assert!(rep.printable, "issues: {:?}", rep.issues);
    }

    #[test]
    fn test_audit_scene_per_part_tipping_not_masked() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        let mut foot = make_box(10.0, 10.0, 10.0, 1);
        foot.translate(Vec3::new(0.0, 0.0, 5.0));
        let mut arm = make_box(60.0, 10.0, 10.0, 2);
        arm.translate(Vec3::new(25.0, 0.0, 15.0));
        let mut tipper = boolean_op(&foot, &arm, BoolOp::Union, None, 3).unwrap();
        tipper.translate(Vec3::new(-50.0, 0.0, 0.0));

        let mut anchor = make_box(40.0, 40.0, 20.0, 4);
        anchor.translate(Vec3::new(50.0, 0.0, 10.0));

        let mut scene = Scene::new();
        scene.set_part("tipping_bracket", tipper).unwrap();
        scene.set_part("wide_anchor", anchor).unwrap();

        let rep = audit_scene(&scene, p1s, pla, &DfmOptions::default());
        assert!(!rep.printable);
        assert_eq!(rep.checks["bed_adhesion"], DfmCheckStatus::Fail);
        assert!(
            rep.issues
                .iter()
                .any(|i| i.check == "bed_adhesion" && i.message.contains("tipping_bracket")),
            "expected issue citing tipping_bracket, got {:?}",
            rep.issues
        );
    }

    #[test]
    fn test_audit_scene_plate_center_false_h2d_dual() {
        let h2d_dual = get_printer("bambu_h2d_dual").unwrap();
        let pla = get_material("PLA").unwrap();
        let opts = DfmOptions {
            plate_center_xy: false,
            ..Default::default()
        };

        // 1. Positive-quadrant parts inside usable [25..325, 0..320] -> Pass
        let mut ok_scene = Scene::new();
        let mut a = make_box(40.0, 40.0, 20.0, 1);
        a.translate(Vec3::new(55.0, 40.0, 10.0)); // x: 35..75, y: 20..60
        let mut b = make_box(40.0, 40.0, 20.0, 2);
        b.translate(Vec3::new(285.0, 260.0, 10.0)); // x: 265..305, y: 240..280
        ok_scene.set_part("left_ok", a).unwrap();
        ok_scene.set_part("right_ok", b).unwrap();
        let rep_ok = audit_scene(&ok_scene, h2d_dual, pla, &opts);
        assert_eq!(
            rep_ok.checks["build_volume"],
            DfmCheckStatus::Pass,
            "issues: {:?}",
            rep_ok.issues
        );

        // 2. Part placed in left nozzle exclusion zone x=5..20 -> Fail
        let mut bad_scene = Scene::new();
        let mut c = make_box(15.0, 40.0, 20.0, 1);
        c.translate(Vec3::new(12.5, 40.0, 10.0)); // x: 5..20
        let mut d = make_box(40.0, 40.0, 20.0, 2);
        d.translate(Vec3::new(285.0, 40.0, 10.0));
        bad_scene.set_part("in_ez", c).unwrap();
        bad_scene.set_part("ok", d).unwrap();
        let rep_bad = audit_scene(&bad_scene, h2d_dual, pla, &opts);
        assert_eq!(rep_bad.checks["build_volume"], DfmCheckStatus::Fail);
        assert!(rep_bad
            .issues
            .iter()
            .any(|i| i.message.contains("left_nozzle_only_zone")));

        // 3. Asymmetric negative-X, positive-Y scene (x=-20..+240, y=20..60) -> centered on X, fits [25..325]
        let mut asym_scene = Scene::new();
        let mut e = make_box(40.0, 40.0, 20.0, 1);
        e.translate(Vec3::new(0.0, 40.0, 10.0)); // x: -20..+20
        let mut f = make_box(40.0, 40.0, 20.0, 2);
        f.translate(Vec3::new(220.0, 40.0, 10.0)); // x: 200..240
        asym_scene.set_part("neg_x", e).unwrap();
        asym_scene.set_part("pos_x", f).unwrap();
        let rep_asym = audit_scene(&asym_scene, h2d_dual, pla, &opts);
        assert_eq!(
            rep_asym.checks["build_volume"],
            DfmCheckStatus::Pass,
            "asymmetric scene should center X cleanly: {:?}",
            rep_asym.issues
        );
    }

    #[test]
    fn test_sls_exempt_from_bed_adhesion_tipping() {
        let fuse = get_printer("formlabs_fuse_1p").unwrap();
        let pa12 = get_material("SLS_PA12").unwrap();
        let a1 = get_printer("bambu_a1").unwrap();
        let pla = get_material("PLA").unwrap();

        let mut foot = make_box(10.0, 10.0, 10.0, 1);
        foot.translate(Vec3::new(0.0, 0.0, 5.0));
        let mut arm = make_box(60.0, 10.0, 10.0, 2);
        arm.translate(Vec3::new(25.0, 0.0, 15.0));
        let tip_l = boolean_op(&foot, &arm, BoolOp::Union, None, 3).unwrap();

        // FDM still fails tipping
        assert_eq!(
            audit_mesh(&tip_l, a1, pla, &DfmOptions::default()).checks["bed_adhesion"],
            DfmCheckStatus::Fail
        );

        // SLS powder bed is exempt from bed_adhesion tipping
        let rep_sls = audit_mesh(&tip_l, fuse, pa12, &DfmOptions::default());
        assert!(rep_sls.printable, "SLS issues: {:?}", rep_sls.issues);
        assert_eq!(rep_sls.checks["bed_adhesion"], DfmCheckStatus::Pass);
        assert!(!rep_sls.issues.iter().any(|i| i.check == "bed_adhesion"));
    }

    #[test]
    fn test_tall_thin_angled_wall_no_false_island() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        // 120 mm tall, 1.0 mm horizontal width, ~35 deg angled continuous wall (dz_step = 2.5 mm)
        let wall_35 = vec![(0.0, 0.0), (1.0, 0.0), (85.0, 120.0), (84.0, 120.0)];
        let mut m35 = make_extrude_2d(&wall_35, 0.0, 20.0, 1).unwrap();
        for v in &mut m35.verts {
            *v = Vec3::new(v.x, -v.z, v.y);
        }
        let rep35 = audit_mesh(&m35, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep35.checks["floating_islands"],
            DfmCheckStatus::Pass,
            "35-deg tall thin continuous wall should not trigger false island: {:?}",
            rep35.issues
        );
        assert_eq!(rep35.stats.floating_island_count, 0);

        // 80 mm tall, 0.85 mm width, 45 deg angled continuous wall
        let wall_45 = vec![(0.0, 0.0), (0.85, 0.0), (80.85, 80.0), (80.0, 80.0)];
        let mut m45 = make_extrude_2d(&wall_45, 0.0, 20.0, 1).unwrap();
        for v in &mut m45.verts {
            *v = Vec3::new(v.x, -v.z, v.y);
        }
        let rep45 = audit_mesh(&m45, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep45.checks["floating_islands"],
            DfmCheckStatus::Pass,
            "45-deg tall thin continuous wall should not trigger false island: {:?}",
            rep45.issues
        );
        assert_eq!(rep45.stats.floating_island_count, 0);
    }

    #[test]
    fn test_oob_vertex_index_returns_fail_without_panic() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        let mut m = PolyMesh::new();
        m.add_vert(Vec3::new(0.0, 0.0, 0.0));
        m.add_vert(Vec3::new(10.0, 0.0, 0.0));
        m.add_vert(Vec3::new(0.0, 10.0, 0.0));
        m.add_face(vec![0, 1, 99], 1, None);

        let rep = audit_mesh(&m, p1s, pla, &DfmOptions::default());
        assert!(!rep.printable);
        assert_eq!(rep.checks["watertight"], DfmCheckStatus::Fail);
        assert_eq!(rep.face_severities, vec![FaceSeverity::Critical]);
    }

    #[test]
    fn test_razor_thin_wall_and_off_centroid_thin_region() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        // Case A: 0.005 mm razor-thin wall on 200x200 plate (eps_offset would have skipped it)
        let mut razor = make_box(0.005, 200.0, 200.0, 1);
        razor.translate(Vec3::new(0.0, 0.0, 100.0));
        let rep_razor = audit_mesh(&razor, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_razor.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_razor.stats.min_wall_measured_mm.unwrap() < 0.01);

        // Case B: 100x100x10 plate with off-centroid 20x20x9.6 pocket at (25, 25) leaving 0.4 mm floor
        let mut plate = make_box(100.0, 100.0, 10.0, 1);
        plate.translate(Vec3::new(0.0, 0.0, 5.0));
        let mut pocket = make_box(20.0, 20.0, 9.6, 2);
        pocket.translate(Vec3::new(25.0, 25.0, 5.2)); // z: 0.4 .. 10.0
        let pocketed = boolean_op(&plate, &pocket, BoolOp::Difference, None, 3).unwrap();
        let fi_bot = (0..pocketed.faces.len())
            .find(|&fi| {
                pocketed.face_normal(fi).z < -0.95 && pocketed.face_centroid(fi).z < 0.01
            })
            .expect("expected single bottom face at z=0");
        let rep_pocket = audit_mesh(&pocketed, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_pocket.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_pocket.stats.min_wall_measured_mm.unwrap() < 0.5);
        assert_eq!(rep_pocket.face_severities[fi_bot], FaceSeverity::Critical);

        // Case C: Solid 90-deg box and 35-deg flared cone pass wall_thickness with 0 thin faces
        let mut solid_box = make_box(100.0, 100.0, 20.0, 1);
        solid_box.translate(Vec3::new(0.0, 0.0, 10.0));
        let rep_solid = audit_mesh(&solid_box, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_solid.checks["wall_thickness"], DfmCheckStatus::Pass);
        assert_eq!(rep_solid.stats.thin_wall_face_count, 0);

        let r_top_gentle = 10.0 + 20.0 * 35.0f64.to_radians().tan();
        let gentle_cone = make_cone(10.0, r_top_gentle, 20.0, 32, 1);
        let rep_cone = audit_mesh(&gentle_cone, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_cone.checks["wall_thickness"], DfmCheckStatus::Pass);
        assert_eq!(rep_cone.stats.thin_wall_face_count, 0);
    }

    #[test]
    fn test_stl_reimported_cones_chamfers_and_slivers_wall_thickness() {
        use crate::orient::auto_orient;
        use crate::units::scale_mesh_to_mm;
        use forma_core::export::export_mesh_bytes;
        use forma_core::import::import_mesh_bytes;
        use forma_lang::{eval_script, Dialect};

        let x1c = get_printer("bambu_x1c").unwrap();
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        let stl_roundtrip = |m: &PolyMesh| -> PolyMesh {
            let bytes = export_mesh_bytes(m, "stl").expect("export stl");
            import_mesh_bytes(&bytes, "stl").expect("reimport stl")
        };

        // (a) overhang_cone (r=10->40, h=20) -> auto_orient -> STL export -> re-import -> Pass
        let overhang_cone = make_cone(10.0, 40.0, 20.0, 32, 1);
        let ori = auto_orient(&overhang_cone, x1c, pla, &DfmOptions::default()).unwrap();
        assert!(ori.rotated_from_input);
        let cone_stl = stl_roundtrip(&ori.mesh);
        let rep_cone_stl = audit_mesh(&cone_stl, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_cone_stl.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "oriented cone STL should pass wall_thickness: {:?}",
            rep_cone_stl.issues
        );
        assert_eq!(rep_cone_stl.stats.thin_wall_face_count, 0);
        assert!(rep_cone_stl.stats.min_wall_measured_mm.unwrap() > 1.0);

        // (b) gentle_cone (35 deg), 33.7 deg cone (r=16->4, h=8), and 45 deg cone exported to STL -> Pass
        let r_top_gentle = 10.0 + 20.0 * 35.0f64.to_radians().tan();
        let gentle_stl = stl_roundtrip(&make_cone(10.0, r_top_gentle, 20.0, 32, 1));
        let rep_gentle = audit_mesh(&gentle_stl, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep_gentle.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "gentle_cone STL failed: {:?}",
            rep_gentle.issues
        );
        assert_eq!(rep_gentle.stats.thin_wall_face_count, 0);

        let cone_33_stl = stl_roundtrip(&make_cone(16.0, 4.0, 8.0, 32, 1));
        let rep_33 = audit_mesh(&cone_33_stl, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep_33.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "33.7-deg cone STL failed: {:?}",
            rep_33.issues
        );
        assert_eq!(rep_33.stats.thin_wall_face_count, 0);

        let cone_45_stl = stl_roundtrip(&make_cone(20.0, 5.0, 15.0, 32, 1));
        let rep_45 = audit_mesh(&cone_45_stl, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep_45.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "45-deg cone STL failed: {:?}",
            rep_45.issues
        );
        assert_eq!(rep_45.stats.thin_wall_face_count, 0);

        // (c) functional_bracket.forma (PolyMesh & STL round-trip) -> Fail (< 0.05 mm sliver)
        let bracket_script = "\
bracket = box(0.060, 0.040, 0.006, z0=0)
  | add(box(0.060, 0.006, 0.030, at=(0, -0.017, 0), z0=0.004))
  | add(box(0.006, 0.024, 0.020, at=(0, -0.005, 0), z0=0.004))
  | cut(cyl(0.0022, 0.020, at=[(-0.022, 0.010, 0), (0.022, 0.010, 0), (-0.022, -0.004, 0), (0.022, -0.004, 0)]))
  | cut(cyl(0.005, 0.020, axis=y, at=(0, -0.017, 0.020)))
  | mat(\"petg_black\", color=(0.15, 0.15, 0.17))";
        let mut sc = Scene::new();
        eval_script(&mut sc, Dialect::Pipe, bracket_script).expect("eval bracket");
        let bracket_mm = scale_mesh_to_mm(sc.get_part("bracket").unwrap(), 1000.0);
        let rep_bracket = audit_mesh(&bracket_mm, x1c, pla, &DfmOptions::default());
        assert_eq!(rep_bracket.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_bracket.stats.min_wall_measured_mm.unwrap() < 0.05);

        let bracket_stl = stl_roundtrip(&bracket_mm);
        let rep_bracket_stl = audit_mesh(&bracket_stl, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_bracket_stl.checks["wall_thickness"],
            DfmCheckStatus::Fail
        );
        assert!(rep_bracket_stl.stats.min_wall_measured_mm.unwrap() < 0.05);

        // (d) 15-deg razor blade STL, 0.4 mm flush tab STL, shell(0.35) STL, pocket(0.4) STL, box(0.005) STL -> all Fail
        let half_w = 20.0 * 7.5f64.to_radians().tan();
        let razor_blade = make_extrude_2d(&[(-half_w, 0.0), (half_w, 0.0), (0.0, 20.0)], 0.0, 20.0, 1).unwrap();
        let razor_blade_stl = stl_roundtrip(&razor_blade);
        let rep_blade = audit_mesh(&razor_blade_stl, p1s, pla, &DfmOptions::default());
        assert_eq!(
            rep_blade.checks["wall_thickness"],
            DfmCheckStatus::Fail,
            "15-deg razor blade STL should fail wall_thickness"
        );
        assert!(rep_blade.stats.min_wall_measured_mm.unwrap() < 0.42);

        let mut base_plate = make_box(40.0, 40.0, 20.0, 1);
        base_plate.translate(Vec3::new(0.0, 0.0, 10.0));
        let mut flush_tab = make_box(0.4, 20.0, 10.0, 2);
        flush_tab.translate(Vec3::new(0.0, 0.0, 25.0));
        let tabbed = boolean_op(&base_plate, &flush_tab, BoolOp::Union, None, 3).unwrap();
        let tab_stl = stl_roundtrip(&tabbed);
        let rep_tab = audit_mesh(&tab_stl, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_tab.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_tab.stats.min_wall_measured_mm.unwrap() < 0.45);

        let mut shell_src = make_box(20.0, 20.0, 20.0, 1);
        shell_src.translate(Vec3::new(0.0, 0.0, 10.0));
        let shelled_stl = stl_roundtrip(&shell_solid(&shell_src, 0.35, true, 2).unwrap());
        let rep_shell = audit_mesh(&shelled_stl, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_shell.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_shell.stats.min_wall_measured_mm.unwrap() < 0.42);

        let mut plate = make_box(100.0, 100.0, 10.0, 1);
        plate.translate(Vec3::new(0.0, 0.0, 5.0));
        let mut pocket = make_box(20.0, 20.0, 9.6, 2);
        pocket.translate(Vec3::new(25.0, 25.0, 5.2));
        let pocket_stl = stl_roundtrip(&boolean_op(&plate, &pocket, BoolOp::Difference, None, 3).unwrap());
        let rep_pocket_stl = audit_mesh(&pocket_stl, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_pocket_stl.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_pocket_stl.stats.min_wall_measured_mm.unwrap() < 0.45);

        let mut razor_box = make_box(0.005, 40.0, 40.0, 1);
        razor_box.translate(Vec3::new(0.0, 0.0, 20.0));
        let razor_box_stl = stl_roundtrip(&razor_box);
        let rep_razor_box = audit_mesh(&razor_box_stl, p1s, pla, &DfmOptions::default());
        assert_eq!(rep_razor_box.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_razor_box.stats.min_wall_measured_mm.unwrap() < 0.01);

        // (e) 36.87-deg V-groove block: valid orientation passes, while flip_winding() fails watertight AND wall_thickness
        let mut v_groove = make_extrude_2d(
            &[
                (0.0, 0.0),
                (20.0, 0.0),
                (20.0, 20.0),
                (10.4, 20.0),
                (10.0, 18.8),
                (9.6, 20.0),
                (0.0, 20.0),
            ],
            0.0,
            20.0,
            1,
        )
        .unwrap();
        let rep_groove_ok = audit_mesh(&v_groove, x1c, pla, &DfmOptions::default());
        assert_eq!(rep_groove_ok.checks["watertight"], DfmCheckStatus::Pass);
        assert_eq!(rep_groove_ok.checks["wall_thickness"], DfmCheckStatus::Pass);

        v_groove.flip_winding();
        let rep_inv = audit_mesh(&v_groove, x1c, pla, &DfmOptions::default());
        assert_eq!(rep_inv.checks["watertight"], DfmCheckStatus::Fail);
        assert_eq!(rep_inv.checks["wall_thickness"], DfmCheckStatus::Fail);
    }

    #[test]
    fn test_blunt_razor_wedges_pointed_cones_pyramids_and_small_chamfers() {
        use forma_core::export::export_mesh_bytes;
        use forma_core::import::import_mesh_bytes;
        use forma_lang::{eval_script, Dialect};

        let x1c = get_printer("bambu_x1c").unwrap();
        let pla = get_material("PLA").unwrap();

        let stl_roundtrip = |m: &PolyMesh| -> PolyMesh {
            let bytes = export_mesh_bytes(m, "stl").expect("export stl");
            import_mesh_bytes(&bytes, "stl").expect("reimport stl")
        };

        // 1. Blunt < 20 deg wedges (0.1 mm, 0.2 mm, 0.5 mm flat tips on 15 deg & 19 deg)
        for deg in [15.0f64, 19.0] {
            for tip in [0.1f64, 0.2, 0.5] {
                let h = 19.25;
                let half_base = 0.5 * tip + h * (deg * 0.5).to_radians().tan();
                let half_tip = 0.5 * tip;
                let mut wedge = make_extrude_2d(
                    &[
                        (-half_base, 0.0),
                        (half_base, 0.0),
                        (half_tip, h),
                        (-half_tip, h),
                    ],
                    0.0,
                    20.0,
                    1,
                )
                .unwrap();
                for v in &mut wedge.verts {
                    *v = Vec3::new(v.x, -v.z, v.y);
                }
                let wedge_stl = stl_roundtrip(&wedge);
                let rep = audit_mesh(&wedge_stl, x1c, pla, &DfmOptions::default());
                let expected = if tip < 0.42 {
                    DfmCheckStatus::Fail
                } else {
                    DfmCheckStatus::Warn
                };
                assert_eq!(
                    rep.checks["wall_thickness"], expected,
                    "blunt {deg} deg / {tip} mm wedge STL: {:?}",
                    rep.issues
                );
                assert!(
                    rep.stats.min_wall_measured_mm.unwrap() < tip + 0.1,
                    "blunt {deg} deg / {tip} mm measured {:?}",
                    rep.stats.min_wall_measured_mm
                );
                assert!(rep.stats.thin_wall_face_count > 0);
            }
        }

        // 2. Pointed < 20 deg cone (11.4 deg apex) & pyramid (15.2 deg apex) -> Fail
        let pointed_11 = stl_roundtrip(&make_cone(2.0, 0.0, 20.0, 32, 1));
        let rep_11 = audit_mesh(&pointed_11, x1c, pla, &DfmOptions::default());
        assert_eq!(rep_11.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_11.stats.min_wall_measured_mm.unwrap() < 0.2);

        let pyramid_15 = stl_roundtrip(&make_cone(2.828, 0.0, 15.0, 4, 1));
        let rep_pyr = audit_mesh(&pyramid_15, x1c, pla, &DfmOptions::default());
        assert_eq!(rep_pyr.checks["wall_thickness"], DfmCheckStatus::Fail);
        assert!(rep_pyr.stats.min_wall_measured_mm.unwrap() < 0.2);

        // 3. Broad solid cones (33.7 deg pointed, 40->10, 16->4 at 32/128/256 segs) -> Pass
        let pointed_33 = stl_roundtrip(&make_cone(10.0, 0.0, 15.0, 32, 1));
        let rep_33 = audit_mesh(&pointed_33, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_33.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "33.7 deg solid cone should pass: {:?}",
            rep_33.issues
        );
        assert_eq!(rep_33.stats.thin_wall_face_count, 0);

        for segs in [32usize, 128, 256] {
            let c = make_cone(8.0, 2.0, 8.0, segs, 1);
            let rep_c = audit_mesh(&c, x1c, pla, &DfmOptions::default());
            assert_eq!(
                rep_c.checks["wall_thickness"],
                DfmCheckStatus::Pass,
                "cone 16->4 h8 ({segs} segs) should pass: {:?}",
                rep_c.issues
            );
            assert_eq!(rep_c.stats.thin_wall_face_count, 0);
        }

        // 4. Small 0.2 mm & 0.5 mm 45 deg chamfers on a 40x40x20 solid block -> Pass
        for bevel_mm in [0.2f64, 0.5] {
            let script = format!(
                "b = box(40, 40, 20) | align(z, min, 0) | bevel(top_rim, {bevel_mm})"
            );
            let mut sc = Scene::new();
            eval_script(&mut sc, Dialect::Pipe, &script).expect("eval chamfer");
            let m = stl_roundtrip(sc.get_part("b").unwrap());
            let rep_ch = audit_mesh(&m, x1c, pla, &DfmOptions::default());
            assert_eq!(
                rep_ch.checks["wall_thickness"],
                DfmCheckStatus::Pass,
                "{bevel_mm}mm 45-deg chamfer on 40x40x20 block should pass: {:?}",
                rep_ch.issues
            );
            assert_eq!(rep_ch.stats.thin_wall_face_count, 0);
        }
    }

    #[test]
    fn test_wide_planform_spearheads_fail_while_broad_pyramid_passes() {
        use forma_core::export::export_mesh_bytes;
        use forma_core::import::import_mesh_bytes;

        let x1c = get_printer("bambu_x1c").unwrap();
        let pla = get_material("PLA").unwrap();

        let make_rect_pyramid = |hx: f64, hy: f64, h: f64| -> PolyMesh {
            let mut m = PolyMesh::new();
            let v0 = m.add_vert(Vec3::new(-hx, -hy, 0.0));
            let v1 = m.add_vert(Vec3::new(hx, -hy, 0.0));
            let v2 = m.add_vert(Vec3::new(hx, hy, 0.0));
            let v3 = m.add_vert(Vec3::new(-hx, hy, 0.0));
            let apex = m.add_vert(Vec3::new(0.0, 0.0, h));
            m.add_face(vec![v0, v3, v2, v1], 1, None); // bottom (-Z)
            m.add_face(vec![v0, v1, apex], 1, None); // -Y
            m.add_face(vec![v1, v2, apex], 1, None); // +X
            m.add_face(vec![v2, v3, apex], 1, None); // +Y
            m.add_face(vec![v3, v0, apex], 1, None); // -X
            m.ensure_outward_winding();
            m
        };

        let stl_roundtrip = |m: &PolyMesh| -> PolyMesh {
            let bytes = export_mesh_bytes(m, "stl").expect("export stl");
            import_mesh_bytes(&bytes, "stl").expect("reimport stl")
        };

        // Wide-planform >= 60 deg spearheads with < 20 deg (14.8 deg) X-thickness taper -> Fail
        for (label, hy) in [
            ("spearhead_14.8deg_x_61deg_y", 11.8f64),
            ("spearhead_14.8deg_x_74deg_y", 15.0f64),
            ("spearhead_14.8deg_x_112deg_y", 30.0f64),
        ] {
            let pyr = make_rect_pyramid(2.6, hy, 20.0);
            for (kind, m) in [("polymesh", pyr.clone()), ("stl", stl_roundtrip(&pyr))] {
                let rep = audit_mesh(&m, x1c, pla, &DfmOptions::default());
                assert_eq!(
                    rep.checks["wall_thickness"],
                    DfmCheckStatus::Fail,
                    "{label} ({kind}) should fail wall_thickness: {:?}",
                    rep.issues
                );
                assert!(
                    rep.stats.min_wall_measured_mm.unwrap() < 0.25,
                    "{label} ({kind}) expected < 0.25 mm, got {:?}",
                    rep.stats.min_wall_measured_mm
                );
                assert!(
                    rep.stats.thin_wall_face_count >= 2,
                    "{label} ({kind}) expected >= 2 thin faces"
                );
            }
        }

        // Broad wide-planform pyramid (53.1 deg X-taper, 73.7 deg Y-planform) -> Pass
        let broad_pyr = stl_roundtrip(&make_rect_pyramid(10.0, 15.0, 20.0));
        let rep_broad = audit_mesh(&broad_pyr, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_broad.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "broad 53.1 deg rectangular pyramid should pass: {:?}",
            rep_broad.issues
        );
        assert_eq!(rep_broad.stats.thin_wall_face_count, 0);

        // Thin solid frustum cone_40_38_h1.33 -> Pass
        let cone_h133 = make_cone(20.0, 19.0, 1.33, 32, 1);
        let rep_h133 = audit_mesh(&cone_h133, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_h133.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "cone_40_38_h1.33 solid should pass: {:?}",
            rep_h133.issues
        );
        assert_eq!(rep_h133.stats.thin_wall_face_count, 0);
    }

    #[test]
    fn test_wide_planform_chisel_and_rounded_spearheads_fail() {
        use forma_core::export::export_mesh_bytes;
        use forma_core::import::import_mesh_bytes;

        let x1c = get_printer("bambu_x1c").unwrap();
        let pla = get_material("PLA").unwrap();
        let fuse = get_printer("formlabs_fuse_1p").unwrap();
        let pa12 = get_material("SLS_PA12").unwrap();

        let make_chisel_spearhead = |hx: f64, hy: f64, tip_w: f64, h: f64| -> PolyMesh {
            let tip_hx = 0.5 * tip_w;
            let mut m = PolyMesh::new();
            let v0 = m.add_vert(Vec3::new(-hx, -hy, 0.0));
            let v1 = m.add_vert(Vec3::new(hx, -hy, 0.0));
            let v2 = m.add_vert(Vec3::new(hx, hy, 0.0));
            let v3 = m.add_vert(Vec3::new(-hx, hy, 0.0));
            let tl = m.add_vert(Vec3::new(-tip_hx, 0.0, h));
            let tr = m.add_vert(Vec3::new(tip_hx, 0.0, h));
            m.add_face(vec![v0, v3, v2, v1], 1, None); // bottom (-Z)
            m.add_face(vec![v1, v2, tr], 1, None); // +X
            m.add_face(vec![v3, v0, tl], 1, None); // -X
            m.add_face(vec![v0, v1, tr, tl], 1, None); // -Y
            m.add_face(vec![v2, v3, tl, tr], 1, None); // +Y
            m.ensure_outward_winding();
            m
        };

        let make_rounded_chisel_spearhead = |hx: f64, hy: f64, tip_w: f64, h: f64| -> PolyMesh {
            let tip_hx = 0.5 * tip_w;
            let mut m = PolyMesh::new();
            let v0 = m.add_vert(Vec3::new(-hx, -hy, 0.0));
            let v1 = m.add_vert(Vec3::new(hx, -hy, 0.0));
            let v2 = m.add_vert(Vec3::new(hx, hy, 0.0));
            let v3 = m.add_vert(Vec3::new(-hx, hy, 0.0));
            let t0 = m.add_vert(Vec3::new(tip_hx, 0.0, h));
            let t1 = m.add_vert(Vec3::new(tip_hx / 3.0, 0.0, h + 0.045));
            let t2 = m.add_vert(Vec3::new(-tip_hx / 3.0, 0.0, h + 0.045));
            let t3 = m.add_vert(Vec3::new(-tip_hx, 0.0, h));
            m.add_face(vec![v0, v3, v2, v1], 1, None); // bottom (-Z)
            m.add_face(vec![v1, v2, t0], 1, None); // +X
            m.add_face(vec![v3, v0, t3], 1, None); // -X
            m.add_face(vec![v0, v1, t0], 1, None); // -Y cap fan
            m.add_face(vec![v0, t0, t1], 1, None);
            m.add_face(vec![v0, t1, t2], 1, None);
            m.add_face(vec![v0, t2, t3], 1, None);
            m.add_face(vec![v2, v3, t3], 1, None); // +Y cap fan
            m.add_face(vec![v2, t3, t2], 1, None);
            m.add_face(vec![v2, t2, t1], 1, None);
            m.add_face(vec![v2, t1, t0], 1, None);
            m.ensure_outward_winding();
            m
        };

        let stl_roundtrip = |m: &PolyMesh| -> PolyMesh {
            let bytes = export_mesh_bytes(m, "stl").expect("export stl");
            import_mesh_bytes(&bytes, "stl").expect("reimport stl")
        };

        for (label, hy, tip_w) in [
            ("chisel_74y_tip_0.001mm", 15.0f64, 0.001f64),
            ("chisel_74y_tip_0.2mm", 15.0f64, 0.2f64),
            ("chisel_74y_tip_0.35mm", 15.0f64, 0.35f64),
            ("chisel_112degY_tip_0.2mm", 30.0f64, 0.2f64),
        ] {
            let chisel = make_chisel_spearhead(2.6, hy, tip_w, 20.0);
            for (kind, m) in [("polymesh", chisel.clone()), ("stl", stl_roundtrip(&chisel))] {
                let rep = audit_mesh(&m, x1c, pla, &DfmOptions::default());
                assert_eq!(
                    rep.checks["wall_thickness"],
                    DfmCheckStatus::Fail,
                    "{label} ({kind}) should fail wall_thickness: {:?}",
                    rep.issues
                );
                assert!(
                    rep.stats.min_wall_measured_mm.unwrap() < 0.42,
                    "{label} ({kind}) expected < 0.42 mm, got {:?}",
                    rep.stats.min_wall_measured_mm
                );
                assert!(rep.stats.thin_wall_face_count >= 2);
            }
        }

        let rounded = make_rounded_chisel_spearhead(2.6, 15.0, 0.2, 20.0);
        for (kind, m) in [("polymesh", rounded.clone()), ("stl", stl_roundtrip(&rounded))] {
            let rep = audit_mesh(&m, x1c, pla, &DfmOptions::default());
            assert_eq!(
                rep.checks["wall_thickness"],
                DfmCheckStatus::Fail,
                "rounded_chisel_spearhead_0.2mm ({kind}) should fail wall_thickness: {:?}",
                rep.issues
            );
            assert!(rep.stats.min_wall_measured_mm.unwrap() < 0.42);
            assert!(rep.stats.thin_wall_face_count >= 2);
        }

        // SLS_PA12 on 0.1 mm chisel spearhead -> Fail
        let chisel_sls = stl_roundtrip(&make_chisel_spearhead(2.6, 15.0, 0.1, 20.0));
        let rep_sls = audit_mesh(&chisel_sls, fuse, pa12, &DfmOptions::default());
        assert_eq!(
            rep_sls.checks["wall_thickness"],
            DfmCheckStatus::Fail,
            "chisel_74y_0.1mm_SLS should fail wall_thickness: {:?}",
            rep_sls.issues
        );
        assert!(rep_sls.stats.min_wall_measured_mm.unwrap() < 0.335);

        // Broad 53.1-deg X-taper chisel pyramid (10 mm half-width, 0.2 mm ridge) -> Pass
        let broad_chisel = stl_roundtrip(&make_chisel_spearhead(10.0, 15.0, 0.2, 20.0));
        let rep_broad = audit_mesh(&broad_chisel, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_broad.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "broad 53.1-deg chisel pyramid should pass: {:?}",
            rep_broad.issues
        );
        assert_eq!(rep_broad.stats.thin_wall_face_count, 0);
    }

    #[test]
    fn test_audit_scene_oob_nan_and_empty_part_safety() {
        let p1s = get_printer("bambu_p1s").unwrap();
        let pla = get_material("PLA").unwrap();

        let mut valid_a = make_box(20.0, 20.0, 20.0, 1);
        valid_a.translate(Vec3::new(-20.0, 0.0, 10.0));
        let mut valid_b = make_box(20.0, 20.0, 20.0, 2);
        valid_b.translate(Vec3::new(20.0, 0.0, 10.0));

        // 1. OOB vertex index in scene part must not panic and must preserve clearance = Skipped
        let mut oob_a = valid_a.clone();
        oob_a.add_face(vec![0, 9999], 1, None);
        let mut scene_oob = Scene::new();
        scene_oob.strict_manifold = false;
        scene_oob.set_part("a", oob_a).unwrap();
        scene_oob.set_part("b", valid_b.clone()).unwrap();
        let rep_oob = audit_scene(&scene_oob, p1s, pla, &DfmOptions::default());
        assert!(!rep_oob.printable);
        assert_eq!(rep_oob.checks["watertight"], DfmCheckStatus::Fail);
        assert_eq!(rep_oob.checks["clearance"], DfmCheckStatus::Skipped);
        assert_eq!(rep_oob.checks["bed_adhesion"], DfmCheckStatus::Skipped);

        // 2. NaN vertex in scene part preserves clearance = Skipped (never overwrites with Fail)
        let mut nan_a = valid_a.clone();
        nan_a.verts[0].x = f64::NAN;
        let mut scene_nan = Scene::new();
        scene_nan.strict_manifold = false;
        scene_nan.set_part("a", nan_a).unwrap();
        scene_nan.set_part("b", valid_b).unwrap();
        let rep_nan = audit_scene(&scene_nan, p1s, pla, &DfmOptions::default());
        assert!(!rep_nan.printable);
        assert_eq!(rep_nan.checks["watertight"], DfmCheckStatus::Fail);
        assert_eq!(rep_nan.checks["clearance"], DfmCheckStatus::Skipped);
        assert_eq!(rep_nan.checks["bed_adhesion"], DfmCheckStatus::Skipped);

        // 3. Empty part in multi-part scene must fail watertight (printable = false), not silently pass
        let mut scene_empty = Scene::new();
        scene_empty.strict_manifold = false;
        scene_empty.set_part("a", valid_a).unwrap();
        scene_empty.set_part("b", PolyMesh::new()).unwrap();
        let rep_empty = audit_scene(&scene_empty, p1s, pla, &DfmOptions::default());
        assert!(!rep_empty.printable);
        assert_eq!(rep_empty.checks["watertight"], DfmCheckStatus::Fail);
        assert_eq!(rep_empty.checks["clearance"], DfmCheckStatus::Skipped);
        assert!(
            rep_empty
                .issues
                .iter()
                .any(|i| i.check == "watertight" && i.message.contains("'b'") || i.message.contains("empty")),
            "expected descriptive empty-part issue, got {:?}",
            rep_empty.issues
        );
    }

    #[test]
    fn test_two_pillar_plus_cantilever_fails_bridges() {
        use forma_lang::{eval_script, Dialect};

        let x1c = get_printer("bambu_x1c").unwrap();
        let pla = get_material("PLA").unwrap();

        let script = "\
p = box(0.010, 0.020, 0.020, at=(0.005, 0.010, 0.010))
  | add(box(0.010, 0.010, 0.020, at=(0.025, 0.010, 0.010)))
  | add(box(0.040, 0.020, 0.005, at=(0.020, 0.010, 0.0225)))";
        let mut sc = Scene::new();
        eval_script(&mut sc, Dialect::Pipe, script).unwrap();
        let mm = crate::units::scale_mesh_to_mm(sc.get_part("p").unwrap(), 1000.0);
        let rep = audit_mesh(&mm, x1c, pla, &DfmOptions::default());
        assert!(!rep.printable);
        assert_eq!(
            rep.checks["bridges"],
            DfmCheckStatus::Fail,
            "2-pillar + 10mm cantilever must fail bridges: {:?}",
            rep.issues
        );
        assert!(rep.stats.unsupported_ceiling_count > 0);
    }

    #[test]
    fn test_three_sided_sharp_needle_fails_while_broad_pyramid_passes() {
        use forma_core::export::export_mesh_bytes;
        use forma_core::import::import_mesh_bytes;

        let x1c = get_printer("bambu_x1c").unwrap();
        let pla = get_material("PLA").unwrap();

        // Sharp 3-sided needle (r_bot=5mm, r_top=0.1mm, h=40mm -> 0.2mm tip) -> Fail (both PolyMesh and STL)
        let needle = make_cone(5.0, 0.1, 40.0, 3, 1);
        let needle_stl = import_mesh_bytes(&export_mesh_bytes(&needle, "stl").unwrap(), "stl").unwrap();
        for (kind, m) in [("polymesh", needle), ("stl", needle_stl)] {
            let rep = audit_mesh(&m, x1c, pla, &DfmOptions::default());
            assert_eq!(
                rep.checks["wall_thickness"],
                DfmCheckStatus::Fail,
                "3-sided needle ({kind}) should fail wall_thickness: {:?}",
                rep.issues
            );
            assert!(
                rep.stats.min_wall_measured_mm.unwrap() < 0.42,
                "3-sided needle ({kind}) expected < 0.42 mm, got {:?}",
                rep.stats.min_wall_measured_mm
            );
            assert!(rep.stats.thin_wall_face_count > 0);
        }

        // Pointed 3-sided needle (r_top=0) -> Fail
        let pointed_needle = make_cone(5.0, 0.0, 40.0, 3, 1);
        let rep_pointed = audit_mesh(&pointed_needle, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_pointed.checks["wall_thickness"],
            DfmCheckStatus::Fail,
            "pointed 3-sided needle should fail wall_thickness: {:?}",
            rep_pointed.issues
        );

        // Broad 3-sided frustum (r_bot=20mm, r_top=5mm, h=20mm) -> Pass
        let broad_frustum = make_cone(20.0, 5.0, 20.0, 3, 1);
        let rep_broad_f = audit_mesh(&broad_frustum, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_broad_f.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "broad 3-sided frustum should pass: {:?}",
            rep_broad_f.issues
        );
        assert_eq!(rep_broad_f.stats.thin_wall_face_count, 0);

        // Broad 3-sided pointed pyramid (r_bot=20mm, r_top=0, h=15mm) -> Pass
        let broad_pyr = make_cone(20.0, 0.0, 15.0, 3, 1);
        let rep_broad_p = audit_mesh(&broad_pyr, x1c, pla, &DfmOptions::default());
        assert_eq!(
            rep_broad_p.checks["wall_thickness"],
            DfmCheckStatus::Pass,
            "broad 3-sided pyramid should pass: {:?}",
            rep_broad_p.issues
        );
        assert_eq!(rep_broad_p.stats.thin_wall_face_count, 0);
    }
}
