//! Deterministic geometric feature compiler ("compile at ingest, query compact facts").
//!
//! Extracts compact, machine-verified CAD facts from any `PolyMesh` (including imported
//! `.glb`, `.obj`, and `.stl` meshes) so AI agents can query mounting planes, cylindrical
//! bores/bosses, symmetry, and wall thickness without blind coordinate guesswork.

use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use crate::units::Unit;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

/// A merged coplanar face region (e.g. a flat mounting face, plate top/bottom, or flange wall).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanarRegion {
    pub orientation: String,
    pub normal: [f64; 3],
    pub offset: f64,
    pub area: f64,
    pub centroid: [f64; 3],
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub span: [f64; 3],
    pub face_count: usize,
}

/// A detected cylindrical surface: either an internal `bore` (hole) or external `boss` (shaft).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CylindricalFeature {
    pub kind: String,
    pub axis_label: String,
    pub axis: [f64; 3],
    pub center: [f64; 3],
    pub radius: f64,
    pub diameter: f64,
    pub height: f64,
    pub arc_deg: f64,
    pub face_count: usize,
}

/// Opposite-wall raycast thickness screen (`min`, 1st percentile `p01`, and `median`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WallThicknessReport {
    pub min: f64,
    #[serde(default)]
    pub p01: f64,
    pub median: f64,
    pub samples: usize,
}

/// Compiled geometric fact sheet for a mesh, cached lazily per immutable `CachedPart`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshFeatures {
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size: [f64; 3],
    pub center: [f64; 3],
    pub surface_area: f64,
    pub symmetry: [bool; 3],
    pub wall_thickness: Option<WallThicknessReport>,
    pub planes: Vec<PlanarRegion>,
    pub cylinders: Vec<CylindricalFeature>,
}

impl MeshFeatures {
    /// Format a compact, agent-readable geometric fact sheet (~60–180 tokens).
    pub fn summary(&self, name: &str, unit: Unit) -> String {
        #[inline]
        fn z0(v: f64) -> f64 {
            if v.abs() < 5e-4 { 0.0 } else { v }
        }
        let sym_str = {
            let mut s = String::new();
            if self.symmetry[0] {
                s.push('X');
            }
            if self.symmetry[1] {
                s.push('Y');
            }
            if self.symmetry[2] {
                s.push('Z');
            }
            if s.is_empty() {
                "none".to_string()
            } else {
                s
            }
        };
        let unit_suffix = if unit == Unit::Meter {
            String::new()
        } else {
            format!(" unit={}", unit.symbol())
        };
        let wall_suffix = match &self.wall_thickness {
            Some(w) => format!(
                " wall_min={:.3} wall_p01={:.3} wall_med={:.3}",
                z0(w.min),
                z0(w.p01),
                z0(w.median)
            ),
            None => String::new(),
        };

        let mut lines = Vec::new();
        lines.push(format!(
            "features({name}): size=[{:.3},{:.3},{:.3}] center=[{:.3},{:.3},{:.3}] sym={sym_str}{wall_suffix}{unit_suffix}",
            z0(self.size[0]),
            z0(self.size[1]),
            z0(self.size[2]),
            z0(self.center[0]),
            z0(self.center[1]),
            z0(self.center[2]),
        ));

        if !self.planes.is_empty() {
            let shown = self.planes.len().min(6);
            let extra = if self.planes.len() > shown {
                format!(" (top {shown} of {})", self.planes.len())
            } else {
                String::new()
            };
            lines.push(format!("  planes({}){extra}:", self.planes.len()));
            for p in self.planes.iter().take(shown) {
                let coord_desc = match p.orientation.as_str() {
                    "+z" => format!("z={:.3}", z0(p.offset)),
                    "-z" => format!("z={:.3}", z0(-p.offset)),
                    "+x" => format!("x={:.3}", z0(p.offset)),
                    "-x" => format!("x={:.3}", z0(-p.offset)),
                    "+y" => format!("y={:.3}", z0(p.offset)),
                    "-y" => format!("y={:.3}", z0(-p.offset)),
                    _ => format!(
                        "n=[{:.2},{:.2},{:.2}] d={:.3}",
                        z0(p.normal[0]),
                        z0(p.normal[1]),
                        z0(p.normal[2]),
                        z0(p.offset)
                    ),
                };
                lines.push(format!(
                    "    {} @ {coord_desc} area={:.3} center=[{:.3},{:.3},{:.3}] span=[{:.3},{:.3},{:.3}]",
                    p.orientation,
                    z0(p.area),
                    z0(p.centroid[0]),
                    z0(p.centroid[1]),
                    z0(p.centroid[2]),
                    z0(p.span[0]),
                    z0(p.span[1]),
                    z0(p.span[2]),
                ));
            }
        }

        if !self.cylinders.is_empty() {
            let shown = self.cylinders.len().min(12);
            let extra = if self.cylinders.len() > shown {
                format!(" (top {shown} of {})", self.cylinders.len())
            } else {
                String::new()
            };
            lines.push(format!("  cylinders({}){extra}:", self.cylinders.len()));
            for c in self.cylinders.iter().take(shown) {
                let axis_desc = if c.axis_label == "oblique" {
                    format!("[{:.2},{:.2},{:.2}]", z0(c.axis[0]), z0(c.axis[1]), z0(c.axis[2]))
                } else {
                    c.axis_label.clone()
                };
                lines.push(format!(
                    "    {} axis={axis_desc} r={:.3} d={:.3} h={:.3} center=[{:.3},{:.3},{:.3}] arc={:.0}deg",
                    c.kind,
                    z0(c.radius),
                    z0(c.diameter),
                    z0(c.height),
                    z0(c.center[0]),
                    z0(c.center[1]),
                    z0(c.center[2]),
                    c.arc_deg,
                ));
            }
        }

        lines.join("\n")
    }
}

struct CoplanarPatch {
    faces: Vec<usize>,
    normal: Vec3,
    centroid: Vec3,
    area: f64,
    bbox: Aabb,
}

fn orient_label(n: Vec3) -> String {
    const AXIS_COS: f64 = 0.996; // ~5 degrees
    if n.z >= AXIS_COS {
        "+z".into()
    } else if n.z <= -AXIS_COS {
        "-z".into()
    } else if n.x >= AXIS_COS {
        "+x".into()
    } else if n.x <= -AXIS_COS {
        "-x".into()
    } else if n.y >= AXIS_COS {
        "+y".into()
    } else if n.y <= -AXIS_COS {
        "-y".into()
    } else {
        "oblique".into()
    }
}

fn canonical_axis(a: Vec3) -> Vec3 {
    let u = a.normalized();
    if u.len_sq() < 0.5 {
        return Vec3::Z;
    }
    // Canonical sign: make the largest-magnitude component positive (tie-break Z > Y > X).
    let (ax, ay, az) = (u.x.abs(), u.y.abs(), u.z.abs());
    let sign = if az >= ay && az >= ax {
        if u.z < 0.0 { -1.0 } else { 1.0 }
    } else if ay >= ax {
        if u.y < 0.0 { -1.0 } else { 1.0 }
    } else if u.x < 0.0 {
        -1.0
    } else {
        1.0
    };
    u * sign
}

fn axis_label(a: Vec3) -> String {
    const AXIS_COS: f64 = 0.996;
    if a.z.abs() >= AXIS_COS {
        "+z".into()
    } else if a.x.abs() >= AXIS_COS {
        "+x".into()
    } else if a.y.abs() >= AXIS_COS {
        "+y".into()
    } else {
        "oblique".into()
    }
}

/// Solve 3x3 linear system `m * x = b` via partial pivoting.
fn solve_3x3(mut m: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        let mut best = m[col][col].abs();
        for (r, row) in m.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < 1e-14 {
            return None;
        }
        if pivot != col {
            m.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = m[col][col];
        let pivot_row = m[col];
        for r in (col + 1)..3 {
            let factor = m[r][col] / diag;
            for (dst, &src) in m[r][col..3].iter_mut().zip(&pivot_row[col..3]) {
                *dst -= factor * src;
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum -= m[i][j] * x[j];
        }
        x[i] = sum / m[i][i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Numerically stable Kåsa 2D algebraic circle fit returning `(cx, cy, radius)`.
fn fit_circle_2d(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    if pts.len() < 3 {
        return None;
    }
    let inv_n = 1.0 / (pts.len() as f64);
    let mut mx = 0.0;
    let mut my = 0.0;
    for &(x, y) in pts {
        mx += x;
        my += y;
    }
    mx *= inv_n;
    my *= inv_n;

    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut bx = 0.0;
    let mut by = 0.0;
    let mut b1 = 0.0;
    let n = pts.len() as f64;

    for &(px, py) in pts {
        let x = px - mx;
        let y = py - my;
        let z = x * x + y * y;
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        sx += x;
        sy += y;
        bx += x * z;
        by += y * z;
        b1 += z;
    }

    // Solve [2*sxx 2*sxy sx; 2*sxy 2*syy sy; 2*sx 2*sy n] * [cx', cy', d'] = [bx, by, b1]
    let m = [
        [2.0 * sxx, 2.0 * sxy, sx],
        [2.0 * sxy, 2.0 * syy, sy],
        [2.0 * sx, 2.0 * sy, n],
    ];
    let sol = solve_3x3(m, [bx, by, b1])?;
    let cx_rel = sol[0];
    let cy_rel = sol[1];
    let d_rel = sol[2];
    let r2 = cx_rel * cx_rel + cy_rel * cy_rel + d_rel;
    if !r2.is_finite() || r2 <= 0.0 {
        return None;
    }
    Some((cx_rel + mx, cy_rel + my, r2.sqrt()))
}

fn build_face_adjacency(mesh: &PolyMesh, face_valid: &[bool]) -> Vec<Vec<usize>> {
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if !face_valid[fi] {
            continue;
        }
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            edge_faces.entry(key).or_default().push(fi);
        }
    }
    let mut face_adj: Vec<Vec<usize>> = vec![Vec::new(); mesh.faces.len()];
    for faces in edge_faces.values() {
        for i in 0..faces.len() {
            for j in (i + 1)..faces.len() {
                let a = faces[i];
                let b = faces[j];
                if a != b {
                    face_adj[a].push(b);
                    face_adj[b].push(a);
                }
            }
        }
    }
    for nb in &mut face_adj {
        nb.sort_unstable();
        nb.dedup();
    }
    face_adj
}

fn segment_coplanar_patches(
    mesh: &PolyMesh,
    face_n: &[Vec3],
    face_a: &[f64],
    face_c: &[Vec3],
    face_adj: &[Vec<usize>],
    diag: f64,
) -> (Vec<CoplanarPatch>, Vec<Option<usize>>) {
    let nf = mesh.faces.len();
    let mut patch_of_face: Vec<Option<usize>> = vec![None; nf];
    let mut patches: Vec<CoplanarPatch> = Vec::new();
    let coplanar_cos = 1.5_f64.to_radians().cos();
    let plane_tol = (1e-4 * diag).max(1e-6);

    for seed in 0..nf {
        if patch_of_face[seed].is_some() || face_a[seed] <= 1e-12 || face_n[seed].len_sq() < 0.5 {
            continue;
        }
        let pid = patches.len();
        let n0 = face_n[seed];
        let c0 = face_c[seed];

        let mut queue = VecDeque::new();
        queue.push_back(seed);
        patch_of_face[seed] = Some(pid);

        let mut faces = Vec::new();
        let mut area_sum = 0.0;
        let mut n_acc = Vec3::ZERO;
        let mut c_acc = Vec3::ZERO;
        let mut bb = Aabb::empty();

        while let Some(fi) = queue.pop_front() {
            faces.push(fi);
            let a = face_a[fi];
            area_sum += a;
            n_acc += face_n[fi] * a;
            c_acc += face_c[fi] * a;
            for &vi in &mesh.faces[fi].verts {
                bb.include(mesh.verts[vi]);
            }

            for &nb in &face_adj[fi] {
                if patch_of_face[nb].is_some() || face_a[nb] <= 1e-12 || face_n[nb].len_sq() < 0.5 {
                    continue;
                }
                if n0.dot(face_n[nb]) < coplanar_cos {
                    continue;
                }
                if (face_c[nb] - c0).dot(n0).abs() > plane_tol {
                    continue;
                }
                let verts_on_plane = mesh.faces[nb]
                    .verts
                    .iter()
                    .all(|&vi| (mesh.verts[vi] - c0).dot(n0).abs() <= 2.5 * plane_tol);
                if !verts_on_plane {
                    continue;
                }
                patch_of_face[nb] = Some(pid);
                queue.push_back(nb);
            }
        }

        let normal = if n_acc.len_sq() > 1e-18 {
            n_acc.normalized()
        } else {
            n0
        };
        let centroid = if area_sum > 1e-18 {
            c_acc / area_sum
        } else {
            face_c[seed]
        };
        patches.push(CoplanarPatch {
            faces,
            normal,
            centroid,
            area: area_sum,
            bbox: bb,
        });
    }

    (patches, patch_of_face)
}

fn detect_cylinders(
    mesh: &PolyMesh,
    patches: &[CoplanarPatch],
    patch_of_face: &[Option<usize>],
    face_adj: &[Vec<usize>],
    diag: f64,
) -> (Vec<CylindricalFeature>, Vec<bool>) {
    let np = patches.len();
    let mut patch_adj: Vec<Vec<usize>> = vec![Vec::new(); np];
    for (fi, nbs) in face_adj.iter().enumerate() {
        let Some(pa) = patch_of_face[fi] else { continue };
        for &nb in nbs {
            let Some(pb) = patch_of_face[nb] else { continue };
            if pa != pb {
                patch_adj[pa].push(pb);
            }
        }
    }
    for nbs in &mut patch_adj {
        nbs.sort_unstable();
        nbs.dedup();
    }

    let min_cos = 50.0_f64.to_radians().cos();
    let max_cos = 1.5_f64.to_radians().cos();
    let mut claimed = vec![false; np];
    let mut cylinders = Vec::new();

    for p0 in 0..np {
        if claimed[p0] {
            continue;
        }
        // Find a smooth curved neighbor to establish a candidate cylinder axis.
        let mut seed_axis: Option<Vec3> = None;
        for &q0 in &patch_adj[p0] {
            if claimed[q0] {
                continue;
            }
            let dot = patches[p0].normal.dot(patches[q0].normal);
            if dot >= min_cos && dot <= max_cos {
                let cross = patches[p0].normal.cross(patches[q0].normal);
                if cross.len_sq() > 1e-10 {
                    seed_axis = Some(canonical_axis(cross));
                    break;
                }
            }
        }
        let Some(init_axis) = seed_axis else {
            continue;
        };

        // Grow connected patch cluster whose normals stay perpendicular to `init_axis`
        // and transition smoothly across shared edges.
        let mut cluster_set: HashSet<usize> = HashSet::new();
        let mut cluster: Vec<usize> = Vec::new();
        let mut queue = VecDeque::new();
        cluster_set.insert(p0);
        queue.push_back(p0);

        while let Some(cur) = queue.pop_front() {
            cluster.push(cur);
            for &nb in &patch_adj[cur] {
                if claimed[nb] || cluster_set.contains(&nb) {
                    continue;
                }
                if patches[nb].normal.dot(init_axis).abs() > 0.05 {
                    continue;
                }
                let dot = patches[cur].normal.dot(patches[nb].normal);
                if dot >= min_cos {
                    cluster_set.insert(nb);
                    queue.push_back(nb);
                }
            }
        }

        if cluster.len() < 5 {
            continue;
        }

        // Refine cylinder axis from all smooth internal pairs in the cluster.
        let mut axis_acc = Vec3::ZERO;
        for &a in &cluster {
            for &b in &patch_adj[a] {
                if b > a && cluster_set.contains(&b) {
                    let cross = patches[a].normal.cross(patches[b].normal);
                    if cross.len_sq() > 1e-10 {
                        let aligned = if cross.dot(init_axis) < 0.0 {
                            -cross
                        } else {
                            cross
                        };
                        axis_acc += aligned;
                    }
                }
            }
        }
        let axis = if axis_acc.len_sq() > 1e-12 {
            canonical_axis(axis_acc)
        } else {
            init_axis
        };

        // Re-verify all patches remain perpendicular to the refined axis.
        if cluster.iter().any(|&p| patches[p].normal.dot(axis).abs() > 0.06) {
            continue;
        }

        // Orthonormal 2D basis (u, v) perpendicular to axis.
        let ref_v = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u = ref_v.cross(axis).normalized();
        let v = axis.cross(u);

        // Gather unique vertices in cluster and project to (x, y, t).
        let mut vert_ids: Vec<usize> = Vec::new();
        let mut face_count = 0usize;
        for &pid in &cluster {
            face_count += patches[pid].faces.len();
            for &fi in &patches[pid].faces {
                vert_ids.extend_from_slice(&mesh.faces[fi].verts);
            }
        }
        vert_ids.sort_unstable();
        vert_ids.dedup();
        if vert_ids.len() < 6 {
            continue;
        }

        let mut pts_2d: Vec<(f64, f64)> = Vec::with_capacity(vert_ids.len());
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for &vi in &vert_ids {
            let p = mesh.verts[vi];
            pts_2d.push((p.dot(u), p.dot(v)));
            let t = p.dot(axis);
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
        let height = t_max - t_min;
        if !height.is_finite() || height <= 1e-5 * diag {
            continue;
        }

        let Some((cx, cy, radius)) = fit_circle_2d(&pts_2d) else {
            continue;
        };
        if !radius.is_finite() || radius <= 1e-5 * diag || radius > 100.0 * diag {
            continue;
        }

        // Radial fit verification against all cluster vertices.
        let max_tol = (0.04 * radius).max(1e-4 * diag);
        let rms_tol = (0.02 * radius).max(5e-5 * diag);
        let mut sum_sq = 0.0;
        let mut max_err = 0.0f64;
        for &(x, y) in &pts_2d {
            let err = ((x - cx).hypot(y - cy) - radius).abs();
            max_err = max_err.max(err);
            sum_sq += err * err;
        }
        let rms = (sum_sq / (pts_2d.len() as f64)).sqrt();
        if max_err > max_tol || rms > rms_tol {
            continue;
        }

        // Compute angular sweep around fitted circle center.
        let mut angles: Vec<f64> = cluster
            .iter()
            .map(|&pid| {
                let c = patches[pid].centroid;
                (c.dot(v) - cy).atan2(c.dot(u) - cx)
            })
            .collect();
        angles.sort_by(|a, b| a.total_cmp(b));
        let mut gaps: Vec<f64> = Vec::with_capacity(angles.len());
        for i in 0..angles.len() {
            let gap = if i + 1 < angles.len() {
                angles[i + 1] - angles[i]
            } else {
                std::f64::consts::TAU + angles[0] - angles[i]
            };
            gaps.push(gap.max(0.0));
        }
        gaps.sort_by(|a, b| a.total_cmp(b));
        let max_gap = *gaps.last().unwrap_or(&std::f64::consts::TAU);
        let med_gap = gaps[gaps.len() / 2];
        let is_full_ring = max_gap <= 52.0_f64.to_radians() && max_gap <= (1.6 * med_gap).max(1e-6);
        let arc_deg = if is_full_ring {
            360.0
        } else {
            (360.0 - max_gap.to_degrees() + med_gap.to_degrees()).clamp(0.0, 360.0)
        };
        if arc_deg < 175.0 {
            continue;
        }

        // Guard against equatorial bands on spheres and curved-axis tube slices on tori.
        let smooth_tilt_cos = 25.0_f64.to_radians().cos();
        let mut smooth_tilted_neighbors = 0usize;
        let mut pos_axial_bend = 0usize;
        let mut neg_axial_bend = 0usize;
        for &pid in &cluster {
            let mut has_tilted = false;
            for &nb in &patch_adj[pid] {
                if cluster_set.contains(&nb) {
                    continue;
                }
                let n_ax = patches[nb].normal.dot(axis);
                if n_ax.abs() > 0.06 && patches[pid].normal.dot(patches[nb].normal) >= smooth_tilt_cos {
                    has_tilted = true;
                    let dt = (patches[nb].centroid - patches[pid].centroid).dot(axis);
                    let bend = n_ax * if dt >= 0.0 { 1.0 } else { -1.0 };
                    if bend > 0.06 {
                        pos_axial_bend += 1;
                    } else if bend < -0.06 {
                        neg_axial_bend += 1;
                    }
                }
            }
            if has_tilted {
                smooth_tilted_neighbors += 1;
            }
        }
        // Mixed +/- axial curvature across the ring boundary indicates a curved tube/torus;
        // short bands with mostly smooth tilted neighbors indicate a sphere equator strip.
        if (pos_axial_bend >= 2 && neg_axial_bend >= 2)
            || (smooth_tilted_neighbors * 2 >= cluster.len() && height < 0.35 * radius)
        {
            continue;
        }

        // Classify internal bore vs. external boss from radial normal sign.
        let mut radial_sign = 0.0;
        for &pid in &cluster {
            let p = patches[pid].centroid;
            let dx = p.dot(u) - cx;
            let dy = p.dot(v) - cy;
            let nx = patches[pid].normal.dot(u);
            let ny = patches[pid].normal.dot(v);
            radial_sign += patches[pid].area * (dx * nx + dy * ny);
        }
        let kind = if radial_sign < 0.0 { "bore" } else { "boss" }.to_string();

        let t_mid = 0.5 * (t_min + t_max);
        let center_3d = u * cx + v * cy + axis * t_mid;

        for &pid in &cluster {
            claimed[pid] = true;
        }
        cylinders.push(CylindricalFeature {
            kind,
            axis_label: axis_label(axis),
            axis: axis.to_array(),
            center: center_3d.to_array(),
            radius,
            diameter: 2.0 * radius,
            height,
            arc_deg,
            face_count,
        });
    }

    // Absorb any boolean-split sliver patches lying directly on a detected cylinder surface
    // so stray narrow triangles along a bore/boss seam never leak into `planes`.
    if !cylinders.is_empty() {
        for pid in 0..np {
            if claimed[pid] {
                continue;
            }
            let p = &patches[pid];
            for c in &mut cylinders {
                let axis = Vec3::from_array(c.axis);
                if p.normal.dot(axis).abs() > 0.06 {
                    continue;
                }
                let center = Vec3::from_array(c.center);
                let half_h = 0.5 * c.height + (1e-3 * diag).max(1e-5);
                let r_tol = (0.04 * c.radius).max(1e-4 * diag);
                let on_cyl = p.faces.iter().all(|&fi| {
                    mesh.faces[fi].verts.iter().all(|&vi| {
                        let d = mesh.verts[vi] - center;
                        let t = d.dot(axis);
                        let radial = (d - axis * t).len();
                        t.abs() <= half_h && (radial - c.radius).abs() <= r_tol
                    })
                });
                if !on_cyl {
                    continue;
                }
                let d_c = p.centroid - center;
                let radial_vec = d_c - axis * d_c.dot(axis);
                let sign = radial_vec.dot(p.normal);
                let matches_kind = (c.kind == "bore" && sign < 0.0) || (c.kind == "boss" && sign > 0.0);
                if matches_kind {
                    claimed[pid] = true;
                    c.face_count += p.faces.len();
                    break;
                }
            }
        }
    }

    // Deterministic sort: bores before bosses, then descending radius, then coordinates.
    cylinders.sort_by(|a, b| {
        let ka = if a.kind == "bore" { 0 } else { 1 };
        let kb = if b.kind == "bore" { 0 } else { 1 };
        ka.cmp(&kb)
            .then_with(|| b.radius.total_cmp(&a.radius))
            .then_with(|| a.center[0].total_cmp(&b.center[0]))
            .then_with(|| a.center[1].total_cmp(&b.center[1]))
            .then_with(|| a.center[2].total_cmp(&b.center[2]))
    });
    cylinders.truncate(32);

    (cylinders, claimed)
}

fn detect_symmetry(
    mesh: &PolyMesh,
    face_valid: &[bool],
    face_a: &[f64],
    face_c: &[Vec3],
    bb: &Aabb,
    diag: f64,
) -> [bool; 3] {
    if mesh.verts.is_empty() || !bb.is_valid() {
        return [false; 3];
    }
    let center = bb.center();
    let tol = (1e-3 * diag).max(1e-5);
    let tol2 = tol * tol;
    let inv_cell = 1.0 / tol;

    let cell_of = |p: Vec3| -> (i64, i64, i64) {
        let rel = p - center;
        (
            (rel.x * inv_cell).floor() as i64,
            (rel.y * inv_cell).floor() as i64,
            (rel.z * inv_cell).floor() as i64,
        )
    };

    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(mesh.verts.len());
    for (vi, &v) in mesh.verts.iter().enumerate() {
        if v.is_finite() {
            grid.entry(cell_of(v)).or_default().push(vi);
        }
    }

    let mut tris_cache: Option<Vec<([Vec3; 3], Aabb)>> = None;
    let point_on_surface = |p: Vec3, cache: &mut Option<Vec<([Vec3; 3], Aabb)>>| -> bool {
        let tris = cache.get_or_insert_with(|| {
            let mut out = Vec::with_capacity(mesh.faces.len() * 2);
            for (fi, &ok) in face_valid.iter().enumerate() {
                if !ok {
                    continue;
                }
                for [a, b, c] in mesh.triangulate_face(fi) {
                    let va = mesh.verts[a];
                    let vb = mesh.verts[b];
                    let vc = mesh.verts[c];
                    out.push((
                        [va, vb, vc],
                        Aabb {
                            min: va.min(vb).min(vc),
                            max: va.max(vb).max(vc),
                        },
                    ));
                }
            }
            out
        });
        for &(tri, ref tbb) in tris.iter() {
            if p.x < tbb.min.x - tol
                || p.x > tbb.max.x + tol
                || p.y < tbb.min.y - tol
                || p.y > tbb.max.y + tol
                || p.z < tbb.min.z - tol
                || p.z > tbb.max.z + tol
            {
                continue;
            }
            let q = crate::spatial::closest_pt_on_tri(p, tri[0], tri[1], tri[2]);
            if (p - q).len_sq() <= tol2 {
                return true;
            }
        }
        false
    };

    let v_stride = (mesh.verts.len() / 2048).max(1);
    let f_stride = (mesh.faces.len() / 1024).max(1);
    let mut check_axis = |axis: usize| -> bool {
        let mirror = |v: Vec3| -> Vec3 {
            match axis {
                0 => Vec3::new(2.0 * center.x - v.x, v.y, v.z),
                1 => Vec3::new(v.x, 2.0 * center.y - v.y, v.z),
                _ => Vec3::new(v.x, v.y, 2.0 * center.z - v.z),
            }
        };

        // 1. Vertex check (O(V) spatial hash with surface-distance fallback for asymmetric tessellation).
        let mut checked = 0usize;
        let mut misses = 0usize;
        let max_misses = ((mesh.verts.len() / v_stride) / 100).max(2);
        for vi in (0..mesh.verts.len()).step_by(v_stride) {
            let v = mesh.verts[vi];
            if !v.is_finite() {
                continue;
            }
            let mirrored = mirror(v);
            checked += 1;
            let (cx, cy, cz) = cell_of(mirrored);
            let mut found = false;
            'search: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &ovi in bucket {
                                if (mesh.verts[ovi] - mirrored).len_sq() <= tol2 {
                                    found = true;
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
            if !found && !point_on_surface(mirrored, &mut tris_cache) {
                misses += 1;
                if misses > max_misses {
                    return false;
                }
            }
        }
        if checked == 0 || ((checked - misses) as f64) / (checked as f64) < 0.99 {
            return false;
        }

        // 2. Face-centroid surface check: catches asymmetric through-holes whose vertices all
        // sit on symmetric top/bottom cap planes while their interior wall centroids do not.
        let mut f_checked = 0usize;
        let mut f_misses = 0usize;
        let max_f_misses = ((mesh.faces.len() / f_stride) / 100).max(1);
        for fi in (0..mesh.faces.len()).step_by(f_stride) {
            if !face_valid[fi] || face_a[fi] <= 1e-10 {
                continue;
            }
            let c = face_c[fi];
            if !c.is_finite() {
                continue;
            }
            f_checked += 1;
            if !point_on_surface(mirror(c), &mut tris_cache) {
                f_misses += 1;
                if f_misses > max_f_misses {
                    return false;
                }
            }
        }
        f_checked == 0 || ((f_checked - f_misses) as f64) / (f_checked as f64) >= 0.99
    };

    [check_axis(0), check_axis(1), check_axis(2)]
}

struct RayTri {
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    normal: Vec3,
    aabb: Aabb,
}

#[inline]
fn ray_hits_aabb(orig: Vec3, inv_dir: Vec3, aabb: &Aabb, t_max: f64) -> bool {
    let tx1 = (aabb.min.x - orig.x) * inv_dir.x;
    let tx2 = (aabb.max.x - orig.x) * inv_dir.x;
    let mut tmin = tx1.min(tx2);
    let mut tmax = tx1.max(tx2);

    let ty1 = (aabb.min.y - orig.y) * inv_dir.y;
    let ty2 = (aabb.max.y - orig.y) * inv_dir.y;
    tmin = tmin.max(ty1.min(ty2));
    tmax = tmax.min(ty1.max(ty2));

    let tz1 = (aabb.min.z - orig.z) * inv_dir.z;
    let tz2 = (aabb.max.z - orig.z) * inv_dir.z;
    tmin = tmin.max(tz1.min(tz2));
    tmax = tmax.min(tz1.max(tz2));

    tmax >= tmin.max(0.0) && tmin <= t_max
}

#[inline]
fn ray_tri_hit(orig: Vec3, dir: Vec3, tri: &RayTri, t_min: f64, t_max: f64) -> Option<f64> {
    let pvec = dir.cross(tri.e2);
    let det = tri.e1.dot(pvec);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = orig - tri.v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(tri.e1);
    let v = dir.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = tri.e2.dot(qvec) * inv_det;
    if t > t_min && t < t_max {
        Some(t)
    } else {
        None
    }
}

fn estimate_wall_thickness(
    mesh: &PolyMesh,
    face_valid: &[bool],
    face_n: &[Vec3],
    face_a: &[f64],
    face_c: &[Vec3],
    total_area: f64,
    diag: f64,
) -> Option<WallThicknessReport> {
    let mut tris: Vec<RayTri> = Vec::with_capacity(mesh.faces.len() * 2);
    for (fi, &valid) in face_valid.iter().enumerate().take(mesh.faces.len()) {
        if !valid {
            continue;
        }
        for [a, b, c] in mesh.triangulate_face(fi) {
            if a >= mesh.verts.len() || b >= mesh.verts.len() || c >= mesh.verts.len() {
                continue;
            }
            let v0 = mesh.verts[a];
            let v1 = mesh.verts[b];
            let v2 = mesh.verts[c];
            if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
                continue;
            }
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let n = e1.cross(e2).normalized();
            if n.len_sq() < 0.5 {
                continue;
            }
            tris.push(RayTri {
                v0,
                e1,
                e2,
                normal: n,
                aabb: Aabb {
                    min: v0.min(v1).min(v2),
                    max: v0.max(v1).max(v2),
                },
            });
        }
    }
    if tris.is_empty() {
        return None;
    }

    // Deterministically pick top large faces + evenly strided faces so both major walls
    // and thinner ribs/flanges are sampled. Skip tiny boolean slivers when larger faces exist,
    // falling back to all positive-area faces for finely faceted micro-scale meshes.
    let area_floor = (total_area * 1e-7).max(1e-12);
    let mut valid_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| face_a[fi] >= area_floor && face_n[fi].len_sq() > 0.5)
        .collect();
    if valid_faces.is_empty() {
        valid_faces = (0..mesh.faces.len())
            .filter(|&fi| face_a[fi] > 0.0 && face_n[fi].len_sq() > 0.5)
            .collect();
    }
    if valid_faces.is_empty() {
        return None;
    }
    valid_faces.sort_by(|&a, &b| face_a[b].total_cmp(&face_a[a]).then_with(|| a.cmp(&b)));

    let max_rays = if tris.len() > 20_000 { 64 } else { 128 };
    let mut sample_faces: Vec<usize> = Vec::with_capacity(max_rays);
    if valid_faces.len() <= max_rays {
        sample_faces = valid_faces;
    } else {
        let top_k = (max_rays / 3).min(valid_faces.len());
        sample_faces.extend_from_slice(&valid_faces[..top_k]);
        let rem = &valid_faces[top_k..];
        let need = max_rays - top_k;
        let stride = (rem.len() / need).max(1);
        for &fi in rem.iter().step_by(stride).take(need) {
            sample_faces.push(fi);
        }
    }

    let eps = (1e-5 * diag).max(1e-7);
    let mut distances: Vec<f64> = Vec::with_capacity(sample_faces.len());

    for fi in sample_faces {
        let fn0 = face_n[fi];
        let dir = -fn0;
        let orig = face_c[fi] + dir * eps;
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-15 { 1.0 / dir.x } else { f64::INFINITY },
            if dir.y.abs() > 1e-15 { 1.0 / dir.y } else { f64::INFINITY },
            if dir.z.abs() > 1e-15 { 1.0 / dir.z } else { f64::INFINITY },
        );

        let mut best_t = f64::INFINITY;
        let mut best_dot = 0.0;
        for tri in &tris {
            if !ray_hits_aabb(orig, inv_dir, &tri.aabb, best_t) {
                continue;
            }
            if let Some(t) = ray_tri_hit(orig, dir, tri, eps, best_t) {
                best_t = t;
                best_dot = tri.normal.dot(fn0);
            }
        }
        if best_t.is_finite() && best_dot < -0.5 {
            distances.push(best_t + eps);
        }
    }

    if distances.is_empty() {
        return None;
    }
    distances.sort_by(|a, b| a.total_cmp(b));
    let min = distances[0];
    let p01 = distances[(distances.len() / 100).min(distances.len() - 1)];
    let median = distances[distances.len() / 2];
    Some(WallThicknessReport {
        min,
        p01,
        median,
        samples: distances.len(),
    })
}

/// Compile compact, deterministic geometric facts from `mesh`.
pub fn extract_features(mesh: &PolyMesh) -> MeshFeatures {
    let empty = || MeshFeatures {
        bbox_min: [0.0; 3],
        bbox_max: [0.0; 3],
        size: [0.0; 3],
        center: [0.0; 3],
        surface_area: 0.0,
        symmetry: [false; 3],
        wall_thickness: None,
        planes: Vec::new(),
        cylinders: Vec::new(),
    };

    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return empty();
    }

    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    let face_valid: Vec<bool> = mesh
        .faces
        .iter()
        .map(|f| f.verts.len() >= 3 && f.verts.iter().all(|&vi| vi < nv && mesh.verts[vi].is_finite()))
        .collect();

    let mut bb = Aabb::empty();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if !face_valid[fi] {
            continue;
        }
        for &vi in &f.verts {
            bb.include(mesh.verts[vi]);
        }
    }
    if !bb.is_valid() || !bb.min.is_finite() || !bb.max.is_finite() {
        return empty();
    }

    let size = bb.size();
    let diag = size.len();
    if !diag.is_finite() || diag <= 1e-12 {
        return empty();
    }

    let face_n: Vec<Vec3> = (0..nf)
        .map(|fi| if face_valid[fi] { mesh.face_normal(fi) } else { Vec3::ZERO })
        .collect();
    let face_a: Vec<f64> = (0..nf)
        .map(|fi| if face_valid[fi] { mesh.face_area(fi) } else { 0.0 })
        .collect();
    let face_c: Vec<Vec3> = (0..nf)
        .map(|fi| if face_valid[fi] { mesh.face_centroid(fi) } else { Vec3::ZERO })
        .collect();
    let total_area: f64 = face_a.iter().filter(|a| a.is_finite()).sum();

    let face_adj = build_face_adjacency(mesh, &face_valid);
    let (patches, patch_of_face) = segment_coplanar_patches(mesh, &face_n, &face_a, &face_c, &face_adj, diag);
    let (cylinders, claimed_by_cyl) = detect_cylinders(mesh, &patches, &patch_of_face, &face_adj, diag);

    let area_floor = (total_area * 1e-5).max(1e-10);
    let mut planes: Vec<PlanarRegion> = patches
        .iter()
        .enumerate()
        .filter(|&(pid, p)| !claimed_by_cyl[pid] && p.area >= area_floor)
        .map(|(_, p)| {
            let psize = p.bbox.size();
            PlanarRegion {
                orientation: orient_label(p.normal),
                normal: p.normal.to_array(),
                offset: p.normal.dot(p.centroid),
                area: p.area,
                centroid: p.centroid.to_array(),
                bbox_min: p.bbox.min.to_array(),
                bbox_max: p.bbox.max.to_array(),
                span: psize.to_array(),
                face_count: p.faces.len(),
            }
        })
        .collect();
    planes.sort_by(|a, b| {
        b.area
            .total_cmp(&a.area)
            .then_with(|| a.orientation.cmp(&b.orientation))
            .then_with(|| a.offset.total_cmp(&b.offset))
    });
    planes.truncate(16);

    let symmetry = detect_symmetry(mesh, &face_valid, &face_a, &face_c, &bb, diag);
    let wall_thickness =
        estimate_wall_thickness(mesh, &face_valid, &face_n, &face_a, &face_c, total_area, diag);

    MeshFeatures {
        bbox_min: bb.min.to_array(),
        bbox_max: bb.max.to_array(),
        size: size.to_array(),
        center: bb.center().to_array(),
        surface_area: total_area,
        symmetry,
        wall_thickness,
        planes,
        cylinders,
    }
}
