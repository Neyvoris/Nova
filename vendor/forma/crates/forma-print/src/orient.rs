//! Pure-Rust print orientation solver using canonical axes, spherical-quantized
//! planar face clusters, 3D incremental convex hull facets, and fast DFM scoring.

use crate::dfm::{audit_mesh, DfmCheckStatus, DfmOptions, DfmReport, FaceSeverity};
use crate::profiles::{Kinematics, MaterialProfile, PrinterProfile, Tech};
use crate::PrintError;
use forma_core::math::{Aabb, Vec3};
use forma_core::PolyMesh;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A single evaluated candidate orientation in [`OrientResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrientCandidate {
    pub index: usize,
    pub source: String,
    pub down_direction: [f64; 3],
    pub z_yaw_deg: f64,
    pub rotation_deg: [f64; 3],
    pub rotation_matrix: [[f64; 3]; 3],
    pub score: f64,
    pub printable_fast: bool,
    pub build_volume_ok: bool,
    pub bed_adhesion_ok: bool,
    pub critical_count: usize,
    pub warning_count: usize,
    pub floating_island_count: usize,
    pub unsupported_ceiling_count: usize,
    pub overhang_area_mm2: f64,
    pub support_volume_proxy_mm3: f64,
    pub bed_contact_area_mm2: f64,
    pub height_to_width_ratio: f64,
    pub z_height_mm: f64,
    pub ams_swap_count: usize,
    pub purge_mass_g: f64,
}

/// Output of [`auto_orient`], containing the bed-aligned optimal mesh, its full
/// DFM report, the winning candidate, and all evaluated candidates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrientResult {
    pub mesh: PolyMesh,
    pub report: DfmReport,
    pub best: OrientCandidate,
    pub rotated_from_input: bool,
    pub candidates_evaluated: usize,
    pub candidates: Vec<OrientCandidate>,
}

fn validate_mesh(mesh: &PolyMesh) -> crate::Result<()> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err(PrintError::InvalidMesh(
            "cannot auto-orient empty mesh".into(),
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

/// Build proper rotation matrix (`det = +1`) aligning unit `down_dir` to `-Z`.
fn rotation_align_to_neg_z(down_dir: Vec3) -> [[f64; 3]; 3] {
    let u = down_dir.normalized();
    if u.len_sq() < 0.5 || !u.is_finite() {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let t = Vec3::new(0.0, 0.0, -1.0);
    let c = u.dot(t).clamp(-1.0, 1.0);
    if c > 1.0 - 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    if c < -1.0 + 1e-12 {
        // 180 deg around X preserves det = +1 and maps +Z -> -Z.
        return [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    }
    let v = u.cross(t);
    let k = (1.0 - c) / v.len_sq();
    let rot_col = |e: Vec3| -> Vec3 {
        let ve = v.cross(e);
        e + ve + v.cross(ve) * k
    };
    let cx = rot_col(Vec3::X);
    let cy = rot_col(Vec3::Y);
    let cz = rot_col(Vec3::Z);
    [
        [cx.x, cy.x, cz.x],
        [cx.y, cy.y, cz.y],
        [cx.z, cy.z, cz.z],
    ]
}

fn rotate_mat_z_deg(r: &[[f64; 3]; 3], yaw_deg: f64) -> [[f64; 3]; 3] {
    if yaw_deg.abs() <= 1e-12 {
        return *r;
    }
    let rad = yaw_deg.to_radians();
    let col = |j: usize| Vec3::new(r[0][j], r[1][j], r[2][j]).rotate_z(rad);
    let c0 = col(0);
    let c1 = col(1);
    let c2 = col(2);
    [
        [c0.x, c1.x, c2.x],
        [c0.y, c1.y, c2.y],
        [c0.z, c1.z, c2.z],
    ]
}

/// Extract intrinsic/extrinsic Euler XYZ angles matching `Vec3::rotate_euler_xyz_deg`
/// (`R = Rz(gamma) * Ry(beta) * Rx(alpha)`).
fn matrix_to_euler_xyz_deg(r: &[[f64; 3]; 3]) -> [f64; 3] {
    let beta = (-r[2][0]).clamp(-1.0, 1.0).asin();
    let cos_b = beta.cos();
    let (alpha, gamma) = if cos_b.abs() > 1e-8 {
        (r[2][1].atan2(r[2][2]), r[1][0].atan2(r[0][0]))
    } else {
        let a = if r[2][0] < 0.0 {
            r[0][1].atan2(r[1][1])
        } else {
            (-r[0][1]).atan2(r[1][1])
        };
        (a, 0.0)
    };
    [
        clean_neg_zero(alpha.to_degrees()),
        clean_neg_zero(beta.to_degrees()),
        clean_neg_zero(gamma.to_degrees()),
    ]
}

#[inline]
fn clean_neg_zero(v: f64) -> f64 {
    if v.abs() < 1e-9 {
        0.0
    } else {
        v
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

fn transform_and_align_mesh(
    mesh: &PolyMesh,
    rot: &[[f64; 3]; 3],
    orig_bb: &Aabb,
    printer: &PrinterProfile,
    options: &DfmOptions,
) -> PolyMesh {
    let mut out = mesh.clone();
    for v in &mut out.verts {
        *v = apply_mat3(rot, *v);
    }
    let bb = out.aabb();
    let dz = -bb.min.z;
    let rot_center = bb.center();
    let (dx, dy) = if options.plate_center_xy {
        (
            printer.usable_origin_offset_mm[0] + 0.5 * printer.build_volume_mm[0] - rot_center.x,
            printer.usable_origin_offset_mm[1] + 0.5 * printer.build_volume_mm[1] - rot_center.y,
        )
    } else {
        let oc = orig_bb.center();
        let mut dx = oc.x - rot_center.x;
        let mut dy = oc.y - rot_center.y;
        if orig_bb.min.x >= 0.0 && bb.min.x + dx < 0.0 {
            dx = -bb.min.x;
        }
        if orig_bb.min.y >= 0.0 && bb.min.y + dy < 0.0 {
            dy = -bb.min.y;
        }
        (dx, dy)
    };
    out.translate(Vec3::new(dx, dy, dz));
    out
}

#[inline]
fn cross2d(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

#[inline]
fn norm_deg_360(deg: f64) -> f64 {
    let r = deg.rem_euclid(360.0);
    if (360.0 - r).abs() < 1e-9 || r.abs() < 1e-9 {
        0.0
    } else {
        r
    }
}

#[inline]
fn angle_diff_mod360(a: f64, b: f64) -> f64 {
    let d = (a - b).abs().rem_euclid(360.0);
    d.min(360.0 - d)
}

/// Compute a Z-yaw rotation (in degrees `[0, 360)`) that aligns an edge of the
/// 2D minimum-area bounding rectangle (rotating calipers on the 2D convex hull
/// of XY vertices) with the `+X` axis.
fn mbr_xy_yaw_deg(mesh: &PolyMesh) -> Option<f64> {
    let mut pts: Vec<(f64, f64)> = mesh
        .verts
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| (v.x, v.y))
        .collect();
    if pts.len() < 2 {
        return None;
    }

    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in &pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let diag = (max_x - min_x).hypot(max_y - min_y);
    if !diag.is_finite() || diag <= 1e-12 {
        return None;
    }

    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let dedup_tol = 1e-8 * diag.max(1.0);
    let dedup_tol_sq = dedup_tol * dedup_tol;
    let mut uniq: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for p in pts {
        let mut dup = false;
        for &q in uniq.iter().rev() {
            if p.0 - q.0 > dedup_tol {
                break;
            }
            let dx = p.0 - q.0;
            let dy = p.1 - q.1;
            if dx * dx + dy * dy <= dedup_tol_sq {
                dup = true;
                break;
            }
        }
        if !dup {
            uniq.push(p);
        }
    }
    if uniq.len() < 2 {
        return None;
    }
    if uniq.len() == 2 {
        let dx = uniq[1].0 - uniq[0].0;
        let dy = uniq[1].1 - uniq[0].1;
        return Some(norm_deg_360(-dy.atan2(dx).to_degrees()));
    }

    let eps_collinear = 1e-12 * diag * diag;
    let mut lower: Vec<(f64, f64)> = Vec::with_capacity(uniq.len());
    for &p in &uniq {
        while lower.len() >= 2
            && cross2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= eps_collinear
        {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(f64, f64)> = Vec::with_capacity(uniq.len());
    for &p in uniq.iter().rev() {
        while upper.len() >= 2
            && cross2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= eps_collinear
        {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    let hull = lower;
    let m = hull.len();
    if m < 2 {
        return None;
    }
    if m == 2 {
        let dx = hull[1].0 - hull[0].0;
        let dy = hull[1].1 - hull[0].1;
        return Some(norm_deg_360(-dy.atan2(dx).to_degrees()));
    }

    let mut best_area = f64::INFINITY;
    let mut best_yaw = 0.0_f64;

    if m <= 512 {
        for i in 0..m {
            let p0 = hull[i];
            let p1 = hull[(i + 1) % m];
            let ex = p1.0 - p0.0;
            let ey = p1.1 - p0.1;
            let elen = ex.hypot(ey);
            if elen <= 1e-12 * diag {
                continue;
            }
            let ux = ex / elen;
            let uy = ey / elen;
            let vx = -uy;
            let vy = ux;
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &(px, py) in &hull {
                let pu = px * ux + py * uy;
                let pv = px * vx + py * vy;
                min_u = min_u.min(pu);
                max_u = max_u.max(pu);
                min_v = min_v.min(pv);
                max_v = max_v.max(pv);
            }
            let area = (max_u - min_u) * (max_v - min_v);
            if area.is_finite() && area < best_area {
                best_area = area;
                best_yaw = norm_deg_360(-ey.atan2(ex).to_degrees());
            }
        }
    } else {
        let dot = |p: (f64, f64), d: (f64, f64)| p.0 * d.0 + p.1 * d.1;
        let e0x = hull[1].0 - hull[0].0;
        let e0y = hull[1].1 - hull[0].1;
        let e0l = e0x.hypot(e0y).max(1e-15);
        let u0 = (e0x / e0l, e0y / e0l);
        let v0 = (-u0.1, u0.0);

        let mut j_max_u = 0usize;
        let mut j_min_u = 0usize;
        let mut j_max_v = 0usize;
        for (j, &p) in hull.iter().enumerate() {
            if dot(p, u0) > dot(hull[j_max_u], u0) {
                j_max_u = j;
            }
            if dot(p, u0) < dot(hull[j_min_u], u0) {
                j_min_u = j;
            }
            if dot(p, v0) > dot(hull[j_max_v], v0) {
                j_max_v = j;
            }
        }

        for i in 0..m {
            let p0 = hull[i];
            let p1 = hull[(i + 1) % m];
            let ex = p1.0 - p0.0;
            let ey = p1.1 - p0.1;
            let elen = ex.hypot(ey);
            if elen <= 1e-12 * diag {
                continue;
            }
            let u = (ex / elen, ey / elen);
            let v = (-u.1, u.0);

            for _ in 0..m {
                let nxt = (j_max_u + 1) % m;
                if dot(hull[nxt], u) > dot(hull[j_max_u], u) {
                    j_max_u = nxt;
                } else {
                    break;
                }
            }
            for _ in 0..m {
                let nxt = (j_max_v + 1) % m;
                if dot(hull[nxt], v) > dot(hull[j_max_v], v) {
                    j_max_v = nxt;
                } else {
                    break;
                }
            }
            for _ in 0..m {
                let nxt = (j_min_u + 1) % m;
                if dot(hull[nxt], u) < dot(hull[j_min_u], u) {
                    j_min_u = nxt;
                } else {
                    break;
                }
            }

            let width = dot(hull[j_max_u], u) - dot(hull[j_min_u], u);
            let height = dot(hull[j_max_v], v) - dot(p0, v);
            let area = width * height;
            if area.is_finite() && area < best_area {
                best_area = area;
                best_yaw = norm_deg_360(-ey.atan2(ex).to_degrees());
            }
        }
    }

    if best_area.is_finite() {
        Some(best_yaw)
    } else {
        None
    }
}

fn cmp_vec3_desc_normal(a: Vec3, b: Vec3) -> std::cmp::Ordering {
    a.z.total_cmp(&b.z)
        .then_with(|| a.y.total_cmp(&b.y))
        .then_with(|| a.x.total_cmp(&b.x))
}

fn planar_face_cluster_candidates(mesh: &PolyMesh) -> Vec<(String, Vec3)> {
    // Preserve opposite normal signs via signed quantized buckets (never merge n and -n).
    let mut buckets: BTreeMap<(i32, i32, i32), (f64, Vec3)> = BTreeMap::new();
    for fi in 0..mesh.faces.len() {
        let area = mesh.face_area(fi);
        if !area.is_finite() || area < 1e-8 {
            continue;
        }
        let n = mesh.face_normal(fi);
        if !n.is_finite() || n.len_sq() < 0.5 {
            continue;
        }
        let key = (
            (n.x * 24.0).round() as i32,
            (n.y * 24.0).round() as i32,
            (n.z * 24.0).round() as i32,
        );
        let entry = buckets.entry(key).or_insert((0.0, Vec3::ZERO));
        entry.0 += area;
        entry.1 += n * area;
    }

    let mut cells: Vec<(f64, Vec3)> = buckets
        .into_values()
        .filter_map(|(area, wsum)| {
            let dir = wsum.normalized();
            if area > 1e-8 && dir.len_sq() > 0.5 {
                Some((area, dir))
            } else {
                None
            }
        })
        .collect();

    cells.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| cmp_vec3_desc_normal(a.1, b.1))
    });

    let cos_cluster = 8.0_f64.to_radians().cos();
    let mut clusters: Vec<(f64, Vec3)> = Vec::new();
    for (area, dir) in cells {
        let mut merged = false;
        for cl in &mut clusters {
            let cl_dir = cl.1.normalized();
            if cl_dir.dot(dir) >= cos_cluster {
                cl.0 += area;
                cl.1 += dir * area;
                merged = true;
                break;
            }
        }
        if !merged {
            clusters.push((area, dir * area));
        }
    }

    clusters.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| cmp_vec3_desc_normal(a.1.normalized(), b.1.normalized()))
    });

    clusters
        .into_iter()
        .take(16)
        .enumerate()
        .filter_map(|(idx, (_, wsum))| {
            let d = wsum.normalized();
            if d.len_sq() > 0.5 {
                Some((format!("face_cluster_{idx}"), d))
            } else {
                None
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct HullFace {
    verts: [usize; 3],
    normal: Vec3,
    area: f64,
}

fn make_hull_face(pts: &[Vec3], a: usize, b: usize, c: usize, interior: Vec3) -> Option<HullFace> {
    let va = pts[a];
    let vb = pts[b];
    let vc = pts[c];
    let cross = (vb - va).cross(vc - va);
    let len = cross.len();
    if !len.is_finite() || len <= 1e-12 {
        return None;
    }
    let mut n = cross / len;
    let mut verts = [a, b, c];
    if (interior - va).dot(n) > 0.0 {
        verts.swap(1, 2);
        n = -n;
    }
    Some(HullFace {
        verts,
        normal: n,
        area: 0.5 * len,
    })
}

fn collect_hull_points(mesh: &PolyMesh, diag: f64) -> Vec<Vec3> {
    let dedup_tol = (1e-6 * diag.max(1.0)).max(1e-6);
    let dedup_tol_sq = dedup_tol * dedup_tol;

    let raw: Vec<Vec3> = if mesh.verts.len() > 512 {
        let mut dirs = vec![
            Vec3::X,
            -Vec3::X,
            Vec3::Y,
            -Vec3::Y,
            Vec3::Z,
            -Vec3::Z,
        ];
        let n_fib = 256usize;
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        for i in 0..n_fib {
            let y = 1.0 - (i as f64 / (n_fib - 1) as f64) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * (i as f64);
            dirs.push(Vec3::new(theta.cos() * r, y, theta.sin() * r));
        }
        let mut chosen = Vec::with_capacity(dirs.len());
        for d in dirs {
            let mut best_p = mesh.verts[0];
            let mut best_dot = f64::NEG_INFINITY;
            for &v in &mesh.verts {
                let p = v.dot(d);
                if p > best_dot {
                    best_dot = p;
                    best_p = v;
                }
            }
            chosen.push(best_p);
        }
        chosen
    } else {
        mesh.verts.clone()
    };

    let mut sorted = raw;
    sorted.sort_by(|a, b| {
        a.x.total_cmp(&b.x)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.z.total_cmp(&b.z))
    });

    let mut unique: Vec<Vec3> = Vec::with_capacity(sorted.len());
    for p in sorted {
        if !p.is_finite() {
            continue;
        }
        let mut duplicate = false;
        for q in unique.iter().rev() {
            if p.x - q.x > dedup_tol {
                break;
            }
            if (p - *q).len_sq() <= dedup_tol_sq {
                duplicate = true;
                break;
            }
        }
        if !duplicate {
            unique.push(p);
        }
    }
    unique
}

fn convex_hull_facet_candidates(mesh: &PolyMesh) -> Vec<(String, Vec3)> {
    let bb = mesh.aabb();
    let diag = bb.size().len().max(1e-6);
    let pts = collect_hull_points(mesh, diag);
    if pts.len() < 3 {
        return Vec::new();
    }

    // Step 1: pick maximally separated pair (p0, p1)
    let i0 = 0usize;
    let mut i1 = 0usize;
    let mut best_d2 = 0.0f64;
    for (i, &p) in pts.iter().enumerate() {
        let d2 = (p - pts[i0]).len_sq();
        if d2 > best_d2 {
            best_d2 = d2;
            i1 = i;
        }
    }
    if best_d2 <= (1e-6 * diag).powi(2) {
        return Vec::new();
    }

    // Step 2: pick point maximizing triangle area with (p0, p1)
    let e01 = pts[i1] - pts[i0];
    let mut i2 = i0;
    let mut best_area2 = 0.0f64;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let a2 = e01.cross(p - pts[i0]).len_sq();
        if a2 > best_area2 {
            best_area2 = a2;
            i2 = i;
        }
    }
    let plane_cross = e01.cross(pts[i2] - pts[i0]);
    let plane_len = plane_cross.len();
    if plane_len <= 1e-9 * diag * diag {
        return Vec::new();
    }
    let plane_n = plane_cross / plane_len;

    // Step 3: pick point farthest from plane (p0, p1, p2)
    let mut i3 = i0;
    let mut best_h = 0.0f64;
    for (i, &p) in pts.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let h = (p - pts[i0]).dot(plane_n).abs();
        if h > best_h {
            best_h = h;
            i3 = i;
        }
    }
    if best_h <= 1e-6 * diag {
        // 2D coplanar point cloud: emit both plane normals.
        return vec![
            ("hull_coplanar_0".into(), plane_n),
            ("hull_coplanar_1".into(), -plane_n),
        ];
    }

    let interior = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;
    let mut faces = Vec::new();
    for (a, b, c) in [
        (i0, i1, i2),
        (i0, i1, i3),
        (i0, i2, i3),
        (i1, i2, i3),
    ] {
        if let Some(hf) = make_hull_face(&pts, a, b, c, interior) {
            faces.push(hf);
        }
    }
    if faces.len() != 4 {
        return Vec::new();
    }

    let eps = 1e-6 * diag;
    for (pi, &p) in pts.iter().enumerate() {
        if pi == i0 || pi == i1 || pi == i2 || pi == i3 {
            continue;
        }
        let mut visible = vec![false; faces.len()];
        let mut vis_count = 0usize;
        for (fi, f) in faces.iter().enumerate() {
            if (p - pts[f.verts[0]]).dot(f.normal) > eps {
                visible[fi] = true;
                vis_count += 1;
            }
        }
        if vis_count == 0 || vis_count == faces.len() {
            continue;
        }

        // Collect directed boundary edges from visible faces whose partner is NOT visible.
        let mut directed_vis: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (fi, f) in faces.iter().enumerate() {
            if !visible[fi] {
                continue;
            }
            for k in 0..3 {
                let u = f.verts[k];
                let v = f.verts[(k + 1) % 3];
                *directed_vis.entry((u, v)).or_insert(0) += 1;
            }
        }
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for &(u, v) in directed_vis.keys() {
            if !directed_vis.contains_key(&(v, u)) {
                horizon.push((u, v));
            }
        }
        if horizon.len() < 3 {
            continue;
        }

        // Verify simple 1-manifold horizon cycle and non-degenerate new faces before mutating.
        let mut out_deg: BTreeMap<usize, usize> = BTreeMap::new();
        let mut in_deg: BTreeMap<usize, usize> = BTreeMap::new();
        for &(u, v) in &horizon {
            *out_deg.entry(u).or_insert(0) += 1;
            *in_deg.entry(v).or_insert(0) += 1;
        }
        let clean_horizon = out_deg.values().all(|&d| d == 1)
            && in_deg.values().all(|&d| d == 1)
            && out_deg.len() == horizon.len();
        if !clean_horizon {
            continue;
        }

        let mut new_faces = Vec::with_capacity(horizon.len());
        let mut valid_all = true;
        for &(u, v) in &horizon {
            if let Some(hf) = make_hull_face(&pts, u, v, pi, interior) {
                new_faces.push(hf);
            } else {
                valid_all = false;
                break;
            }
        }
        if !valid_all {
            continue;
        }

        let mut next_faces = Vec::with_capacity(faces.len() - vis_count + new_faces.len());
        for (fi, f) in faces.into_iter().enumerate() {
            if !visible[fi] {
                next_faces.push(f);
            }
        }
        next_faces.extend(new_faces);
        faces = next_faces;
    }

    // Group coplanar outward hull facets (within 1 deg) and sum areas.
    let cos_coplanar = 1.0_f64.to_radians().cos();
    let mut grouped: Vec<(f64, Vec3)> = Vec::new();
    for f in faces {
        if f.area <= 1e-9 || !f.normal.is_finite() {
            continue;
        }
        let mut merged = false;
        for g in &mut grouped {
            if g.1.normalized().dot(f.normal) >= cos_coplanar {
                g.0 += f.area;
                g.1 += f.normal * f.area;
                merged = true;
                break;
            }
        }
        if !merged {
            grouped.push((f.area, f.normal * f.area));
        }
    }

    grouped.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| cmp_vec3_desc_normal(a.1.normalized(), b.1.normalized()))
    });

    grouped
        .into_iter()
        .take(12)
        .enumerate()
        .filter_map(|(idx, (_, wsum))| {
            let d = wsum.normalized();
            if d.len_sq() > 0.5 {
                Some((format!("hull_facet_{idx}"), d))
            } else {
                None
            }
        })
        .collect()
}

fn generate_down_directions(mesh: &PolyMesh) -> Vec<(String, Vec3)> {
    let mut raw: Vec<(String, Vec3)> = vec![
        ("current".into(), Vec3::new(0.0, 0.0, -1.0)),
        ("canon_pos_z".into(), Vec3::new(0.0, 0.0, 1.0)),
        ("canon_neg_x".into(), Vec3::new(-1.0, 0.0, 0.0)),
        ("canon_pos_x".into(), Vec3::new(1.0, 0.0, 0.0)),
        ("canon_neg_y".into(), Vec3::new(0.0, -1.0, 0.0)),
        ("canon_pos_y".into(), Vec3::new(0.0, 1.0, 0.0)),
    ];
    raw.extend(planar_face_cluster_candidates(mesh));
    raw.extend(convex_hull_facet_candidates(mesh));

    let cos_dedup = 3.0_f64.to_radians().cos();
    let mut out: Vec<(String, Vec3)> = Vec::with_capacity(24);
    for (src, dir) in raw {
        let u = dir.normalized();
        if !u.is_finite() || u.len_sq() < 0.5 {
            continue;
        }
        if out.iter().any(|(_, existing)| existing.dot(u) >= cos_dedup) {
            continue;
        }
        out.push((src, u));
        if out.len() >= 24 {
            break;
        }
    }
    out
}

fn compute_support_volume_proxy(
    mesh: &PolyMesh,
    report: &DfmReport,
    printer: &PrinterProfile,
    material: &MaterialProfile,
    options: &DfmOptions,
) -> f64 {
    let limit_deg = options
        .overhang_deg
        .unwrap_or_else(|| printer.default_overhang_deg.min(material.max_overhang_deg));
    if printer.tech == Tech::Sls || limit_deg >= 89.9 {
        return 0.0;
    }
    let layer_h = options
        .layer_height_mm
        .unwrap_or(printer.default_layer_height_mm)
        .max(0.01);
    let nz_warn = -limit_deg.to_radians().sin();
    let z_min = report.stats.bbox_min_mm[2];
    let bed_tol = (layer_h * 0.5).max(0.05);

    let mut support_vol = 0.0f64;
    for fi in 0..mesh.faces.len() {
        if report.face_severities.get(fi) == Some(&FaceSeverity::Bridge) {
            continue;
        }
        let n = mesh.face_normal(fi);
        if n.z >= nz_warn {
            continue;
        }
        let f_z_max = mesh.faces[fi]
            .verts
            .iter()
            .filter_map(|&vi| mesh.verts.get(vi).map(|p| p.z))
            .fold(f64::NEG_INFINITY, f64::max);
        if f_z_max <= z_min + bed_tol {
            continue;
        }
        let area = mesh.face_area(fi);
        let centroid = mesh.face_centroid(fi);
        if area.is_finite() && centroid.is_finite() {
            support_vol += area * (-n.z) * (centroid.z - z_min).max(0.0);
        }
    }
    if support_vol.is_finite() {
        support_vol
    } else {
        0.0
    }
}

fn score_candidate(
    mesh: &PolyMesh,
    report: &DfmReport,
    printer: &PrinterProfile,
    material: &MaterialProfile,
    options: &DfmOptions,
) -> (f64, f64, bool, bool, usize, usize) {
    let build_vol_ok = report.checks.get("build_volume") != Some(&DfmCheckStatus::Fail);
    let bed_adhesion_ok = report.checks.get("bed_adhesion") != Some(&DfmCheckStatus::Fail);
    let critical_count = report
        .issues
        .iter()
        .filter(|i| i.severity == FaceSeverity::Critical)
        .count();
    let warning_count = report
        .issues
        .iter()
        .filter(|i| i.severity == FaceSeverity::Warning)
        .count();
    let non_fit_non_bed_criticals = report
        .issues
        .iter()
        .filter(|i| {
            i.severity == FaceSeverity::Critical
                && i.check != "build_volume"
                && i.check != "bed_adhesion"
        })
        .count();

    let support_vol = compute_support_volume_proxy(mesh, report, printer, material, options);

    let max_aspect = if matches!(printer.kinematics, Kinematics::Bedslinger) {
        3.0
    } else {
        4.0
    };
    let aspect_excess = if printer.tech == Tech::Fdm {
        (report.stats.height_to_width_ratio - max_aspect).max(0.0)
    } else {
        0.0
    };
    let low_bed_penalty =
        if printer.tech == Tech::Fdm && report.stats.bed_contact_area_mm2 < 100.0 {
            (100.0 - report.stats.bed_contact_area_mm2) / 100.0
        } else {
            0.0
        };

    let score = if build_vol_ok { 0.0 } else { 1_000_000.0 }
        + if bed_adhesion_ok { 0.0 } else { 500_000.0 }
        + 100_000.0 * (non_fit_non_bed_criticals as f64)
        + 50_000.0 * (report.stats.floating_island_count as f64)
        + 20_000.0 * (report.stats.unsupported_ceiling_count as f64)
        + 10.0 * report.stats.overhang_area_mm2
        + 0.2 * support_vol
        + 500.0 * aspect_excess
        + 200.0 * low_bed_penalty
        - 0.05 * report.stats.bed_contact_area_mm2.min(10_000.0)
        + 0.5 * report.stats.size_mm[2]
        + 2.0 * (report.stats.ams_swap_count as f64)
        + 5.0 * report.stats.purge_mass_g;

    (
        score,
        support_vol,
        build_vol_ok,
        bed_adhesion_ok,
        critical_count,
        warning_count,
    )
}

/// Search candidate orientations and return the bed-aligned mesh, final DFM report,
/// and ranked candidate telemetry.
///
/// Scores candidates using `DfmOptions { skip_wall_thickness: true, ..options }`
/// (since wall thickness is rotation-invariant), then runs a full `audit_mesh`
/// honoring `options.skip_wall_thickness` on the winning orientation.
pub fn auto_orient(
    mesh: &PolyMesh,
    printer: &PrinterProfile,
    material: &MaterialProfile,
    options: &DfmOptions,
) -> crate::Result<OrientResult> {
    validate_mesh(mesh)?;

    let orig_bb = mesh.aabb();
    let dirs = generate_down_directions(mesh);
    let mut fast_opts = options.clone();
    fast_opts.skip_wall_thickness = true;

    let mut candidates = Vec::with_capacity(dirs.len() + 8);
    let mut best_cand: Option<OrientCandidate> = None;
    let mut best_mesh: Option<PolyMesh> = None;

    let mut eval_one = |source: &str,
                        down_dir: Vec3,
                        base_rot: &[[f64; 3]; 3],
                        yaw_deg: f64,
                        compute_mbr: bool|
     -> (bool, Option<f64>) {
        let rot = rotate_mat_z_deg(base_rot, yaw_deg);
        let cand_mesh = transform_and_align_mesh(mesh, &rot, &orig_bb, printer, options);
        let fast_report = audit_mesh(&cand_mesh, printer, material, &fast_opts);
        let (
            score,
            support_vol,
            build_vol_ok,
            bed_adhesion_ok,
            critical_count,
            warning_count,
        ) = score_candidate(&cand_mesh, &fast_report, printer, material, options);

        let mbr_yaw = if compute_mbr && !build_vol_ok {
            mbr_xy_yaw_deg(&cand_mesh)
        } else {
            None
        };

        let idx = candidates.len();
        let cand = OrientCandidate {
            index: idx,
            source: source.into(),
            down_direction: down_dir.to_array(),
            z_yaw_deg: yaw_deg,
            rotation_deg: matrix_to_euler_xyz_deg(&rot),
            rotation_matrix: rot,
            score,
            printable_fast: fast_report.printable,
            build_volume_ok: build_vol_ok,
            bed_adhesion_ok,
            critical_count,
            warning_count,
            floating_island_count: fast_report.stats.floating_island_count,
            unsupported_ceiling_count: fast_report.stats.unsupported_ceiling_count,
            overhang_area_mm2: fast_report.stats.overhang_area_mm2,
            support_volume_proxy_mm3: support_vol,
            bed_contact_area_mm2: fast_report.stats.bed_contact_area_mm2,
            height_to_width_ratio: fast_report.stats.height_to_width_ratio,
            z_height_mm: fast_report.stats.size_mm[2],
            ams_swap_count: fast_report.stats.ams_swap_count,
            purge_mass_g: fast_report.stats.purge_mass_g,
        };

        let is_better = match &best_cand {
            None => true,
            Some(prev) => cand.score + 1e-9 < prev.score,
        };
        if is_better {
            best_cand = Some(cand.clone());
            best_mesh = Some(cand_mesh);
        }
        candidates.push(cand);
        (build_vol_ok, mbr_yaw)
    };

    for (source, down_dir) in dirs {
        let base_rot = rotation_align_to_neg_z(down_dir);
        let (fit_0, mbr_yaw) = eval_one(&source, down_dir, &base_rot, 0.0, true);
        if !fit_0 {
            let yaw_src = format!("{source}_yaw");
            let mut tested_yaws: Vec<f64> = vec![0.0, 90.0, 180.0, 270.0];
            for y in [90.0, 180.0, 270.0] {
                let _ = eval_one(&yaw_src, down_dir, &base_rot, y, false);
            }
            if let Some(yaw_mbr) = mbr_yaw {
                let mbr_src = format!("{source}_mbr");
                for offset in [0.0, 90.0, 180.0, 270.0] {
                    let y = norm_deg_360(yaw_mbr + offset);
                    if tested_yaws
                        .iter()
                        .all(|&t| angle_diff_mod360(y, t) >= 0.05)
                    {
                        tested_yaws.push(y);
                        let _ = eval_one(&mbr_src, down_dir, &base_rot, y, false);
                    }
                }
            }
        }
    }

    let best = best_cand.ok_or_else(|| {
        PrintError::InvalidMesh("no valid orientation candidates generated".into())
    })?;
    let winning_mesh = best_mesh.ok_or_else(|| {
        PrintError::InvalidMesh("missing winning orientation mesh".into())
    })?;
    let rotated_from_input = !(best.source == "current" && best.z_yaw_deg.abs() <= 1e-6);
    let final_report = audit_mesh(&winning_mesh, printer, material, options);

    Ok(OrientResult {
        mesh: winning_mesh,
        report: final_report,
        best,
        rotated_from_input,
        candidates_evaluated: candidates.len(),
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::{get_material, get_printer};
    use forma_core::boolean::{boolean_op, BoolOp};
    use forma_core::primitives::make_box;

    fn make_t_bracket_flange_up() -> PolyMesh {
        // Flange at top (z in [25, 30], 40x40 mm), stem at bottom (z in [0, 25], 12x12 mm)
        let mut flange = make_box(40.0, 40.0, 5.0, 1);
        flange.translate(Vec3::new(0.0, 0.0, 27.5));
        let mut stem = make_box(12.0, 12.0, 25.5, 2);
        stem.translate(Vec3::new(0.0, 0.0, 12.5));
        boolean_op(&flange, &stem, BoolOp::Union, None, 3).expect("T-bracket boolean union")
    }

    fn make_u_arch(span_mm: f64) -> PolyMesh {
        // Two wide-footed pillars supporting a narrower horizontal top bridge bar (span <= 25 mm)
        let pillar_w = 10.0;
        let pillar_h = 12.0;
        let depth = 14.0;
        let bar_h = 6.0;
        let foot_h = 4.0;
        let total_w = span_mm + 2.0 * pillar_w;

        let mut left = make_box(pillar_w, depth, pillar_h + 1.0, 1);
        left.translate(Vec3::new(-(span_mm * 0.5 + pillar_w * 0.5), 0.0, foot_h - 0.5 + pillar_h * 0.5));
        let mut right = make_box(pillar_w, depth, pillar_h + 1.0, 2);
        right.translate(Vec3::new(span_mm * 0.5 + pillar_w * 0.5, 0.0, foot_h - 0.5 + pillar_h * 0.5));
        let mut top = make_box(total_w, depth, bar_h + 0.5, 3);
        top.translate(Vec3::new(0.0, 0.0, foot_h + pillar_h - 0.25 + bar_h * 0.5));
        // Wide bottom feet so upright bed contact >> top bridge area
        let mut foot_l = make_box(16.0, 28.0, foot_h, 6);
        foot_l.translate(Vec3::new(-(span_mm * 0.5 + pillar_w * 0.5), 0.0, foot_h * 0.5));
        let mut foot_r = make_box(16.0, 28.0, foot_h, 7);
        foot_r.translate(Vec3::new(span_mm * 0.5 + pillar_w * 0.5, 0.0, foot_h * 0.5));

        let fl_p = boolean_op(&foot_l, &left, BoolOp::Union, None, 4).expect("left foot+pillar");
        let fr_p = boolean_op(&foot_r, &right, BoolOp::Union, None, 8).expect("right foot+pillar");
        let pillars = boolean_op(&fl_p, &fr_p, BoolOp::Union, None, 9).expect("pillars union");
        boolean_op(&pillars, &top, BoolOp::Union, None, 5).expect("arch union")
    }

    fn make_split_two_color_block() -> PolyMesh {
        // Single watertight 40x40x20 mm manifold block with a seam at x=0:
        // left half faces (x in [-20, 0]) get mat_id=0, right half faces (x in [0, 20]) get mat_id=1.
        let mut m = PolyMesh::new();
        let mat_a = m.add_material(forma_core::Material {
            name: "left_red".into(),
            color: [0.9, 0.2, 0.2, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            ..Default::default()
        });
        let mat_b = m.add_material(forma_core::Material {
            name: "right_blue".into(),
            color: [0.2, 0.4, 0.9, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            ..Default::default()
        });

        // Rings at x = -20 (0..4), x = 0 (4..8), x = +20 (8..12)
        // Each ring: (-y, z=0), (+y, z=0), (+y, z=20), (-y, z=20)
        for x in [-20.0, 0.0, 20.0] {
            m.add_vert(Vec3::new(x, -20.0, 0.0));
            m.add_vert(Vec3::new(x, 20.0, 0.0));
            m.add_vert(Vec3::new(x, 20.0, 20.0));
            m.add_vert(Vec3::new(x, -20.0, 20.0));
        }

        // Left cap (x = -20, normal -X)
        let f = m.add_face(vec![0, 3, 2, 1], 1, None);
        m.faces[f].mat_id = mat_a;
        // Left half 4 sides (0..4 -> 4..8)
        for k in 0..4 {
            let kn = (k + 1) % 4;
            let f = m.add_face(vec![k, kn, 4 + kn, 4 + k], 1, None);
            m.faces[f].mat_id = mat_a;
        }
        // Right half 4 sides (4..8 -> 8..12)
        for k in 0..4 {
            let kn = (k + 1) % 4;
            let f = m.add_face(vec![4 + k, 4 + kn, 8 + kn, 8 + k], 2, None);
            m.faces[f].mat_id = mat_b;
        }
        // Right cap (x = +20, normal +X)
        let f = m.add_face(vec![8, 9, 10, 11], 2, None);
        m.faces[f].mat_id = mat_b;

        m.ensure_outward_winding();
        m
    }

    #[test]
    fn test_rotation_matrix_matches_euler_xyz() {
        for dir in [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(1.0, -2.0, -3.0).normalized(),
        ] {
            for yaw in [0.0, 90.0, 180.0] {
                let r = rotate_mat_z_deg(&rotation_align_to_neg_z(dir), yaw);
                let [rx, ry, rz] = matrix_to_euler_xyz_deg(&r);
                let probe = Vec3::new(1.3, -2.7, 4.1);
                let a = apply_mat3(&r, probe);
                let b = probe.rotate_euler_xyz_deg(rx, ry, rz);
                assert!(
                    (a - b).len() < 1e-9,
                    "Euler mismatch for dir={dir:?}, yaw={yaw}: {a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn test_orient_upside_down_l_bracket() {
        let bracket = make_t_bracket_flange_up();
        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();

        let before = audit_mesh(&bracket, printer, mat, &DfmOptions::default());
        assert!(before.stats.unsupported_ceiling_count > 0);
        assert!(!before.printable);

        let res = auto_orient(&bracket, printer, mat, &DfmOptions::default()).unwrap();
        assert!(res.rotated_from_input);
        assert!((res.report.stats.bbox_min_mm[2]).abs() < 1e-6);
        assert_eq!(res.report.stats.unsupported_ceiling_count, 0);
        assert!(res.report.printable, "issues: {:?}", res.report.issues);
    }

    #[test]
    fn test_orient_tall_tower_lies_flat() {
        let mut tower = make_box(10.0, 10.0, 100.0, 1);
        tower.translate(Vec3::new(0.0, 0.0, 50.0));
        let printer = get_printer("bambu_a1_mini").unwrap();
        let mat = get_material("PLA").unwrap();

        let res = auto_orient(&tower, printer, mat, &DfmOptions::default()).unwrap();
        assert!(res.rotated_from_input);
        assert!(
            (res.report.stats.size_mm[2] - 10.0).abs() < 1e-4,
            "expected Z height ~10 mm, got {}",
            res.report.stats.size_mm[2]
        );
        assert!(res.report.stats.height_to_width_ratio <= 1.1);
        assert_eq!(
            res.report.checks.get("bed_adhesion"),
            Some(&DfmCheckStatus::Pass)
        );
        assert!(res.report.printable);
    }

    #[test]
    fn test_orient_horizontal_bridge_preserved() {
        let arch = make_u_arch(12.0);
        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();

        let res = auto_orient(&arch, printer, mat, &DfmOptions::default()).unwrap();
        assert!(!res.rotated_from_input, "best={:?}", res.best);
        assert!(res.report.printable, "issues: {:?}", res.report.issues);
        assert_eq!(res.report.checks.get("bridges"), Some(&DfmCheckStatus::Pass));
    }

    #[test]
    fn test_orient_multicolor_ams_swap_minimization() {
        let split = make_split_two_color_block();
        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();

        let before = audit_mesh(&split, printer, mat, &DfmOptions::default());
        assert!(before.stats.ams_swap_count >= 50);

        let res = auto_orient(&split, printer, mat, &DfmOptions::default()).unwrap();
        assert!(res.rotated_from_input);
        assert!(
            res.report.stats.ams_swap_count <= 2,
            "expected <= 2 AMS swaps, got {}",
            res.report.stats.ams_swap_count
        );
    }

    #[test]
    fn test_orient_rectangular_bed_z_yaw_fit() {
        // prusa_mk4s build volume is [250, 210, 220]: 220 mm along Y fails 210 mm until Z-yaw 90 deg.
        let mut bar = make_box(30.0, 220.0, 10.0, 1);
        bar.translate(Vec3::new(0.0, 0.0, 5.0));
        let printer = get_printer("prusa_mk4s").unwrap();
        let mat = get_material("PLA").unwrap();

        let before = audit_mesh(&bar, printer, mat, &DfmOptions::default());
        assert_eq!(before.checks.get("build_volume"), Some(&DfmCheckStatus::Fail));

        let res = auto_orient(&bar, printer, mat, &DfmOptions::default()).unwrap();
        assert!(res.rotated_from_input);
        assert_eq!(
            res.report.checks.get("build_volume"),
            Some(&DfmCheckStatus::Pass)
        );
        assert!(res.report.printable);
    }

    #[test]
    fn test_orient_tetrahedron_or_tripod_convex_hull() {
        // Build a regular tetrahedron resting precariously on one sharp vertex (tilted so no face is flat on Z)
        let mut tet = PolyMesh::new();
        let p0 = Vec3::new(0.0, 0.0, 0.0);
        let p1 = Vec3::new(30.0, 0.0, 25.0);
        let p2 = Vec3::new(-15.0, 26.0, 25.0);
        let p3 = Vec3::new(-15.0, -26.0, 25.0);
        let v0 = tet.add_vert(p0);
        let v1 = tet.add_vert(p1);
        let v2 = tet.add_vert(p2);
        let v3 = tet.add_vert(p3);
        tet.add_face(vec![v0, v1, v2], 1, None);
        tet.add_face(vec![v0, v2, v3], 1, None);
        tet.add_face(vec![v0, v3, v1], 1, None);
        tet.add_face(vec![v1, v3, v2], 1, None);
        tet.ensure_outward_winding();
        // Slight tilt so top face isn't aligned with +Z canonical axis either
        tet.rotate_deg(17.0, 11.0, 0.0);

        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();

        let res = auto_orient(&tet, printer, mat, &DfmOptions::default()).unwrap();
        assert!(res.rotated_from_input);
        assert!((res.report.stats.bbox_min_mm[2]).abs() < 1e-6);
        assert!(res.report.stats.bed_contact_area_mm2 > 200.0);
        assert!(res.report.printable, "issues: {:?}", res.report.issues);

        // Also directly test pure-Rust 3D convex hull on a 3-legged tripod whose bottom hull plane is not a mesh face
        let mut tripod = PolyMesh::new();
        let mut leg1 = make_box(6.0, 6.0, 20.0, 1);
        leg1.translate(Vec3::new(20.0, 0.0, 10.0));
        let mut leg2 = make_box(6.0, 6.0, 20.0, 2);
        leg2.translate(Vec3::new(-10.0, 18.0, 10.0));
        let mut leg3 = make_box(6.0, 6.0, 20.0, 3);
        leg3.translate(Vec3::new(-10.0, -18.0, 10.0));
        tripod.append_mesh(&leg1);
        tripod.append_mesh(&leg2);
        tripod.append_mesh(&leg3);
        tripod.rotate_deg(25.0, -15.0, 0.0);

        let hull_dirs = convex_hull_facet_candidates(&tripod);
        assert!(!hull_dirs.is_empty());
        let res_tripod = auto_orient(&tripod, printer, mat, &DfmOptions::default()).unwrap();
        assert!(res_tripod.rotated_from_input);
        assert_eq!(
            res_tripod.report.checks.get("bed_adhesion"),
            Some(&DfmCheckStatus::Pass)
        );
    }

    #[test]
    fn test_orient_final_audit_runs_wall_thickness() {
        // Thin 0.3 mm wall fails FDM min_wall_mm (0.84 mm on bambu_p1s) when skip_wall_thickness=false
        let mut thin = make_box(0.3, 30.0, 20.0, 1);
        thin.translate(Vec3::new(0.0, 0.0, 10.0));
        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();

        let res = auto_orient(&thin, printer, mat, &DfmOptions::default()).unwrap();
        assert_eq!(
            res.report.checks.get("wall_thickness"),
            Some(&DfmCheckStatus::Fail)
        );
        assert!(!res.report.printable);
    }

    #[test]
    fn test_orient_empty_and_corrupt_mesh_no_panic() {
        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();
        let opts = DfmOptions::default();

        let empty = PolyMesh::new();
        assert!(matches!(
            auto_orient(&empty, printer, mat, &opts),
            Err(PrintError::InvalidMesh(_))
        ));

        let mut nan_mesh = make_box(10.0, 10.0, 10.0, 1);
        nan_mesh.verts[0].y = f64::NAN;
        assert!(matches!(
            auto_orient(&nan_mesh, printer, mat, &opts),
            Err(PrintError::InvalidMesh(_))
        ));

        let mut oob_mesh = make_box(10.0, 10.0, 10.0, 1);
        oob_mesh.add_face(vec![0, 1, 999], 2, None);
        assert!(matches!(
            auto_orient(&oob_mesh, printer, mat, &opts),
            Err(PrintError::InvalidMesh(_))
        ));
    }

    #[test]
    fn test_orient_high_poly_cone_tip_down_flips_onto_base() {
        use forma_core::primitives::make_cylinder;
        // High-poly (>512 verts) stepped assembly/cone: wide cylinder base + tapered cone inverted tip-down
        let mut base = make_cylinder(18.0, 10.0, 128, 1);
        base.translate(Vec3::new(0.0, 0.0, 5.0));
        // Tip-down frustum/cone using make_cone (r_bot=2, r_top=18)
        let mut cone = forma_core::primitives::make_cone(18.0, 2.0, 30.0, 128, 2);
        cone.rotate_deg(180.0, 0.0, 0.0); // now r=2 is at bottom (-Z), r=18 wide flat face is at top (+Z)
        cone.rotate_deg(13.0, -9.0, 0.0); // tilt off canonical axes
        assert!(cone.verts.len() > 250);

        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();
        let res = auto_orient(&cone, printer, mat, &DfmOptions::default()).unwrap();
        assert!(res.rotated_from_input);
        assert!(res.report.stats.bed_contact_area_mm2 > 900.0);
        assert!(res.report.printable, "issues: {:?}", res.report.issues);

        // Also exercise >512 vertex Fibonacci hull downsampling with a 128-seg cylinder + 128-seg sphere
        let mut hi_poly = make_cylinder(15.0, 40.0, 128, 1);
        let mut cap = forma_core::primitives::make_sphere(15.0, 32, 16, 2);
        cap.translate(Vec3::new(0.0, 0.0, 20.0));
        hi_poly.append_mesh(&cap);
        assert!(hi_poly.verts.len() > 512);
        let hull_pts = collect_hull_points(&hi_poly, hi_poly.aabb().size().len());
        assert!(hull_pts.len() <= 262);
    }

    #[test]
    fn test_orient_twisted_wide_plate_mbr_xy_fit() {
        // 235 x 195 x 10 mm flat plate rotated off-axis (37, 23, 35) deg:
        // must rotate flat on prusa_mk4s ([250, 210, 220]) using MBR XY yaw instead of standing on edge.
        let mut plate = make_box(235.0, 195.0, 10.0, 1);
        plate.rotate_deg(37.0, 23.0, 35.0);
        let printer = get_printer("prusa_mk4s").unwrap();
        let mat = get_material("PLA").unwrap();

        let res = auto_orient(&plate, printer, mat, &DfmOptions::default()).unwrap();
        assert!(
            res.report.stats.size_mm[2] <= 10.1,
            "expected flat plate z <= 10.1 mm, got {:?}, best={:?}",
            res.report.stats.size_mm,
            res.best
        );
        assert_eq!(
            res.report.checks.get("build_volume"),
            Some(&DfmCheckStatus::Pass)
        );
        assert_eq!(
            res.report.checks.get("bed_adhesion"),
            Some(&DfmCheckStatus::Pass)
        );
        assert!(res.report.printable, "issues: {:?}", res.report.issues);

        // Verify Euler & rotation matrix consistency on the winning candidate
        let probe = Vec3::new(1.5, -2.5, 3.5);
        let by_mat = apply_mat3(&res.best.rotation_matrix, probe);
        let [rx, ry, rz] = res.best.rotation_deg;
        let by_euler = probe.rotate_euler_xyz_deg(rx, ry, rz);
        assert!((by_mat - by_euler).len() < 1e-8);
    }

    #[test]
    fn test_orient_plate_center_false_no_negative_spill() {
        // Box at [0..40, 0..20, 0..10] overlaps bambu_p1s BAMBU_CUTTER_ZONE;
        // with plate_center_xy=false, rotating around orig_bb.center() must not spill into negative XY.
        let mut bar = make_box(40.0, 20.0, 10.0, 1);
        bar.translate(Vec3::new(20.0, 10.0, 5.0));
        let printer = get_printer("bambu_p1s").unwrap();
        let mat = get_material("PLA").unwrap();
        let opts = DfmOptions {
            plate_center_xy: false,
            ..DfmOptions::default()
        };

        let res = auto_orient(&bar, printer, mat, &opts).unwrap();
        let bb = res.mesh.aabb();
        assert!(
            bb.min.x >= -1e-9 && bb.min.y >= -1e-9,
            "unexpected negative XY spill: min={:?}",
            bb.min
        );
        assert!(
            bb.min.z.abs() <= 1e-9,
            "expected z0 == 0.0, got {}",
            bb.min.z
        );
    }

    #[test]
    fn test_mbr_xy_yaw_large_hull_rotating_calipers() {
        // Exercise the >512 hull-vertex 4-caliper branch against a rotated elliptical cylinder
        let mut ell = forma_core::primitives::make_cylinder(50.0, 10.0, 600, 1);
        for v in &mut ell.verts {
            v.y *= 0.4;
        }
        ell.rotate_deg(0.0, 0.0, 33.0);
        let yaw = mbr_xy_yaw_deg(&ell).expect("MBR yaw for >512-vert ellipse");
        let mut aligned = ell.clone();
        aligned.rotate_deg(0.0, 0.0, yaw);
        let bb = aligned.aabb();
        let sx = bb.size().x;
        let sy = bb.size().y;
        assert!(
            (sx.max(sy) - 100.0).abs() < 0.2 && (sx.min(sy) - 40.0).abs() < 0.2,
            "expected aligned ellipse ~[100, 40], got [{sx:.3}, {sy:.3}]"
        );
    }
}
