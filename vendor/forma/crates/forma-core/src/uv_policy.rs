//! Tiny quantized (`int4`) contextual-bandit decision model for adaptive UV unwrapping.
//!
//! Architecture: `16 -> 24 -> 16 -> 12` integer-only MLP (`960` 4-bit packed weights = `480 B`,
//! `832 B` total including biases, feature normalization, and fixed-point requantizers),
//! zero external dependencies, `~1 µs` CPU/WASM inference, bit-exact across x86/ARM/WASM.
//!
//! Given 16 fast, invariant geometric features extracted from a `PolyMesh`, the model predicts
//! expected UV packing quality for 12 diverse `UvPolicy` arms and selects `argmax`.

use crate::math::Vec3;
use crate::mesh::{EdgeAdjacency, PolyMesh};

pub const UV_FEATURE_DIM: usize = 16;
pub const UV_NUM_ARMS: usize = 12;
pub const UV_SPLIT_FEATURE_DIM: usize = 16;

/// Candidate cut fractions (including thin rim/flange cuts at `0.12` / `0.88`, inspired by `hullyeah`).
pub const SPLIT_FRACS: [f64; 7] = [0.12, 0.22, 0.35, 0.50, 0.65, 0.78, 0.88];

/// Per-mesh UV unwrapping & packing strategy controlled by the tiny quantized decision model.
#[derive(Debug, Clone, Copy)]
pub struct UvPolicy {
    /// Max angular drift from chart seed normal (`cos(theta)`).
    pub seed_dot_min: f64,
    /// Minimum fill ratio (`area_3d / bbox_area`) below which concave charts are bisected.
    pub split_fill_thresh: f64,
    /// Minimum face count to attempt concave bisection.
    pub split_min_faces: usize,
    /// Required bbox-area reduction ratio (`sum_child_bb < parent_bb * split_gain_ratio`).
    pub split_gain_ratio: f64,
    /// Maximum recursion depth for Pass-1 concave bisection.
    pub split_max_depth: usize,
    /// Minimum wasted bbox area as a fraction of total mesh area.
    pub waste_frac: f64,
    /// Pass-2 elongated-strip threshold as a multiple of `sqrt(total_mesh_area)`.
    pub target_max_side_mult: f64,
    /// Pass-2 required worst-side reduction ratio.
    pub strip_gain_ratio: f64,
    /// Pass-2 max recursion depth.
    pub strip_max_depth: usize,
    /// Number of deterministic 2-opt swap permutation trials in MaxRects.
    pub perm_trials: usize,
    /// Preferred first sort order index (`0=max, 1=area, 2=perim, 3=diff, 4=min, 5=ratio`).
    pub primary_sort: u8,
    /// Preferred first MaxRects heuristic (`0=Bssf, 1=Blsf, 2=Baf, 3=Bl, 4=Cp`).
    pub primary_heur: u8,
    /// Enable fold-free small-island absorption (from `hullyeah`) during segmentation.
    pub absorb_small: bool,
}

impl UvPolicy {
    /// Exact pre-model baseline policy (Arm 0).
    pub const fn baseline() -> Self {
        UV_POLICY_ARMS[0]
    }
}

/// 12 diverse geometric UV strategy arms spanning prismatic, concave/L-shape, perforated plate,
/// cylindrical/pipe, curved dome/organic, twisted/swept rail, and high-poly assembly regimes.
pub const UV_POLICY_ARMS: [UvPolicy; UV_NUM_ARMS] = [
    // Arm 0: Exact original baseline
    UvPolicy {
        seed_dot_min: 0.2588,
        split_fill_thresh: 0.8200,
        split_min_faces: 6,
        split_gain_ratio: 0.9200,
        split_max_depth: 4,
        waste_frac: 0.0040,
        target_max_side_mult: 1.15,
        strip_gain_ratio: 0.90,
        strip_max_depth: 4,
        perm_trials: 21,
        primary_sort: 0,
        primary_heur: 0,
        absorb_small: false,
    },
    // Arm 1: Tight-curved balanced (Wave 2.5 style)
    UvPolicy {
        seed_dot_min: 0.5733,
        split_fill_thresh: 0.8500,
        split_min_faces: 6,
        split_gain_ratio: 0.9200,
        split_max_depth: 4,
        waste_frac: 0.0040,
        target_max_side_mult: 1.15,
        strip_gain_ratio: 0.90,
        strip_max_depth: 4,
        perm_trials: 21,
        primary_sort: 1,
        primary_heur: 1,
        absorb_small: false,
    },
    // Arm 2: Aggressive concave / L-bracket & shell splitter
    UvPolicy {
        seed_dot_min: 0.3500,
        split_fill_thresh: 0.8800,
        split_min_faces: 2,
        split_gain_ratio: 0.9500,
        split_max_depth: 5,
        waste_frac: 0.0020,
        target_max_side_mult: 0.95,
        strip_gain_ratio: 0.92,
        strip_max_depth: 4,
        perm_trials: 24,
        primary_sort: 1,
        primary_heur: 0,
        absorb_small: false,
    },
    // Arm 3: Tight strip slicer + island absorption (twisted bars, pipes, cylinders)
    UvPolicy {
        seed_dot_min: 0.4500,
        split_fill_thresh: 0.8400,
        split_min_faces: 3,
        split_gain_ratio: 0.9400,
        split_max_depth: 4,
        waste_frac: 0.0030,
        target_max_side_mult: 0.78,
        strip_gain_ratio: 0.92,
        strip_max_depth: 5,
        perm_trials: 24,
        primary_sort: 0,
        primary_heur: 2,
        absorb_small: true,
    },
    // Arm 4: High-curvature dome / beveled cylinder / L-bracket (no absorption)
    UvPolicy {
        seed_dot_min: 0.7200,
        split_fill_thresh: 0.8600,
        split_min_faces: 4,
        split_gain_ratio: 0.9400,
        split_max_depth: 4,
        waste_frac: 0.0030,
        target_max_side_mult: 0.90,
        strip_gain_ratio: 0.92,
        strip_max_depth: 4,
        perm_trials: 21,
        primary_sort: 2,
        primary_heur: 1,
        absorb_small: false,
    },
    // Arm 5: Medium-curvature + concave hybrid (beveled enclosures, mugs)
    UvPolicy {
        seed_dot_min: 0.5800,
        split_fill_thresh: 0.8800,
        split_min_faces: 2,
        split_gain_ratio: 0.9500,
        split_max_depth: 5,
        waste_frac: 0.0020,
        target_max_side_mult: 0.82,
        strip_gain_ratio: 0.92,
        strip_max_depth: 5,
        perm_trials: 28,
        primary_sort: 1,
        primary_heur: 0,
        absorb_small: false,
    },
    // Arm 6: Fast compact prismatic + island absorption (clean boxes, twisted bars)
    UvPolicy {
        seed_dot_min: 0.2588,
        split_fill_thresh: 0.7800,
        split_min_faces: 2,
        split_gain_ratio: 0.9200,
        split_max_depth: 3,
        waste_frac: 0.0050,
        target_max_side_mult: 1.25,
        strip_gain_ratio: 0.88,
        strip_max_depth: 3,
        perm_trials: 12,
        primary_sort: 0,
        primary_heur: 0,
        absorb_small: true,
    },
    // Arm 7: Low-drift strip preservation + aggressive length cut (twisted/swept rails)
    UvPolicy {
        seed_dot_min: 0.2000,
        split_fill_thresh: 0.8500,
        split_min_faces: 3,
        split_gain_ratio: 0.9400,
        split_max_depth: 4,
        waste_frac: 0.0020,
        target_max_side_mult: 0.72,
        strip_gain_ratio: 0.93,
        strip_max_depth: 5,
        perm_trials: 24,
        primary_sort: 5,
        primary_heur: 2,
        absorb_small: true,
    },
    // Arm 8: Perforated plate / flange / concave shell specialist
    UvPolicy {
        seed_dot_min: 0.5000,
        split_fill_thresh: 0.9000,
        split_min_faces: 2,
        split_gain_ratio: 0.9600,
        split_max_depth: 5,
        waste_frac: 0.0015,
        target_max_side_mult: 0.88,
        strip_gain_ratio: 0.92,
        strip_max_depth: 4,
        perm_trials: 28,
        primary_sort: 3,
        primary_heur: 0,
        absorb_small: false,
    },
    // Arm 9: Fine curvature + island absorption (spheres, domes, organic)
    UvPolicy {
        seed_dot_min: 0.6600,
        split_fill_thresh: 0.8400,
        split_min_faces: 4,
        split_gain_ratio: 0.9300,
        split_max_depth: 4,
        waste_frac: 0.0040,
        target_max_side_mult: 0.75,
        strip_gain_ratio: 0.91,
        strip_max_depth: 4,
        perm_trials: 18,
        primary_sort: 1,
        primary_heur: 4,
        absorb_small: true,
    },
    // Arm 10: Loose-curvature moderate-split + absorption (smooth ducts, revolved vessels)
    UvPolicy {
        seed_dot_min: 0.3800,
        split_fill_thresh: 0.8600,
        split_min_faces: 3,
        split_gain_ratio: 0.9400,
        split_max_depth: 4,
        waste_frac: 0.0025,
        target_max_side_mult: 0.85,
        strip_gain_ratio: 0.92,
        strip_max_depth: 4,
        perm_trials: 24,
        primary_sort: 2,
        primary_heur: 0,
        absorb_small: true,
    },
    // Arm 11: Conservative low-chart budget (heavy assemblies, clean boxes/mugs)
    UvPolicy {
        seed_dot_min: 0.3000,
        split_fill_thresh: 0.7800,
        split_min_faces: 8,
        split_gain_ratio: 0.9000,
        split_max_depth: 2,
        waste_frac: 0.0080,
        target_max_side_mult: 1.10,
        strip_gain_ratio: 0.88,
        strip_max_depth: 3,
        perm_trials: 10,
        primary_sort: 1,
        primary_heur: 1,
        absorb_small: false,
    },
];

/// Extract 16 fast, deterministic, scale/translation-invariant geometric features from `mesh`.
pub fn extract_uv_features(mesh: &PolyMesh, angle_deg: f64, _margin: f32) -> [f32; UV_FEATURE_DIM] {
    let nf = mesh.faces.len();
    let nv = mesh.verts.len();
    if nf == 0 || nv == 0 {
        return [0.0; UV_FEATURE_DIM];
    }
    let mut face_n = Vec::with_capacity(nf);
    let mut face_c = Vec::with_capacity(nf);
    let mut face_a = Vec::with_capacity(nf);
    let mut total_area = 0.0f64;
    for fi in 0..nf {
        let a = mesh.face_area(fi).max(0.0);
        total_area += a;
        face_n.push(mesh.face_normal(fi));
        face_c.push(mesh.face_centroid(fi));
        face_a.push(a);
    }
    let adj = mesh.build_adjacency();
    extract_uv_features_cached(mesh, angle_deg, &face_n, &face_c, &face_a, total_area, &adj)
}

/// Extract 16 mesh features reusing precomputed normals, centroids, areas, and adjacency (0 redundant scans).
pub fn extract_uv_features_cached(
    mesh: &PolyMesh,
    angle_deg: f64,
    face_n: &[Vec3],
    face_c: &[Vec3],
    face_a: &[f64],
    total_area: f64,
    adj: &EdgeAdjacency,
) -> [f32; UV_FEATURE_DIM] {
    let nf = mesh.faces.len();
    let nv = mesh.verts.len();
    if nf == 0 || nv == 0 {
        return [0.0; UV_FEATURE_DIM];
    }

    let cos_thresh = angle_deg.clamp(5.0, 179.0).to_radians().cos();

    // Bounding box & per-face stats
    let mut bb_min = Vec3::splat(f64::INFINITY);
    let mut bb_max = Vec3::splat(f64::NEG_INFINITY);
    for &v in &mesh.verts {
        bb_min = bb_min.min(v);
        bb_max = bb_max.max(v);
    }
    let ext_v = bb_max - bb_min;
    let mut ext = [ext_v.x.abs(), ext_v.y.abs(), ext_v.z.abs()];
    ext.sort_by(|a, b| a.total_cmp(b));
    let ext_max = ext[2].max(1e-9);
    let aspect_mid = (ext[1] / ext_max).clamp(0.0, 1.0);
    let aspect_min = (ext[0] / ext_max).clamp(0.0, 1.0);

    let mut total_k = 0usize;
    let mut area_weighted_centroid = Vec3::ZERO;
    let mut top_areas = [0.0f64; 3];
    let mut dom_n = Vec3::Z;
    let mut dom_a = -1.0f64;

    for fi in 0..nf {
        let a = face_a[fi];
        let n = face_n[fi];
        let c = face_c[fi];
        total_k += mesh.faces[fi].verts.len();
        area_weighted_centroid += c * a;
        if a > dom_a && n.len_sq() > 1e-18 {
            dom_a = a;
            dom_n = n;
        }
        if a > top_areas[0] {
            top_areas[2] = top_areas[1];
            top_areas[1] = top_areas[0];
            top_areas[0] = a;
        } else if a > top_areas[1] {
            top_areas[2] = top_areas[1];
            top_areas[1] = a;
        } else if a > top_areas[2] {
            top_areas[2] = a;
        }
    }
    let total_area_safe = total_area.max(1e-12);
    let centroid = area_weighted_centroid / total_area_safe;

    // Rotation-invariant compactness proxy (surface area / 4*pi*R_rms^2) and dominant-normal alignment
    let mut r2_sum = 0.0f64;
    let mut dom_aligned_area = 0.0f64;
    for fi in 0..nf {
        let a = face_a[fi];
        let d = face_c[fi] - centroid;
        r2_sum += a * d.len_sq();
        let n = face_n[fi];
        if n.len_sq() > 1e-18 {
            let dp = n.dot(dom_n).abs();
            if dp >= 0.98 || dp <= 0.05 {
                dom_aligned_area += a;
            }
        }
    }
    let r_rms_sq = (r2_sum / total_area_safe).max(1e-12);
    let compactness_excess = ((total_area_safe / (4.0 * std::f64::consts::PI * r_rms_sq)) * 0.25)
        .clamp(0.0, 1.0);
    let dom_aligned_frac = (dom_aligned_area / total_area_safe).clamp(0.0, 1.0);

    // Dihedral edge distribution & genus proxy
    let ne = adj.edge_faces.len();
    let mut n_interior = 0usize;
    let mut n_flat = 0usize;
    let mut n_smooth = 0usize;
    let mut n_sharp = 0usize;
    let mut n_concave = 0usize;
    let mut turn_sum = 0.0f64;
    let mut smooth_turn_sum = 0.0f64;

    for (&(u, v), inc) in &adj.edge_faces {
        if inc.len() == 2 {
            let (fa, fb) = (inc[0], inc[1]);
            let na = face_n[fa];
            let nb = face_n[fb];
            if na.len_sq() <= 1e-18 || nb.len_sq() <= 1e-18 {
                continue;
            }
            n_interior += 1;
            let dot = na.dot(nb).clamp(-1.0, 1.0);
            let turn = (1.0 - dot) * 0.5;
            turn_sum += turn;
            if dot >= 0.999 {
                n_flat += 1;
            } else if dot >= cos_thresh {
                n_smooth += 1;
                smooth_turn_sum += turn;
            } else {
                n_sharp += 1;
            }
            // Concave / reflex edge check: centroid of fb lies in +na half-space
            let elen = (mesh.verts[v] - mesh.verts[u]).len().max(1e-9);
            if (face_c[fb] - face_c[fa]).dot(na) > 1e-4 * elen {
                n_concave += 1;
            }
        }
    }
    let ni = (n_interior.max(1)) as f64;
    let flat_frac = (n_flat as f64) / ni;
    let smooth_frac = (n_smooth as f64) / ni;
    let sharp_frac = (n_sharp as f64) / ni;
    let concave_frac = (n_concave as f64) / ni;
    let mean_turn = (turn_sum / ni).clamp(0.0, 1.0);
    let smooth_turn = if n_smooth > 0 {
        (smooth_turn_sum / (n_smooth as f64) * 4.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let euler_chi = (nv as isize) - (ne as isize) + (nf as isize);
    let genus_est = ((2 - euler_chi).max(0) as f64) * 0.5;

    let log_faces = ((nf as f64 + 1.0).ln() / 8.0).clamp(0.0, 1.0);
    let log_verts = ((nv as f64 + 1.0).ln() / 8.0).clamp(0.0, 1.0);
    let mean_k_norm = (((total_k as f64) / (nf as f64) - 3.0) / 5.0).clamp(0.0, 1.0);
    let max_face_frac = (top_areas[0] / total_area_safe).clamp(0.0, 1.0);
    let top3_frac = ((top_areas[0] + top_areas[1] + top_areas[2]) / total_area_safe).clamp(0.0, 1.0);
    let genus_norm = (genus_est / 10.0).clamp(0.0, 1.0);

    [
        log_faces as f32,
        log_verts as f32,
        mean_k_norm as f32,
        aspect_mid as f32,
        aspect_min as f32,
        compactness_excess as f32,
        flat_frac as f32,
        smooth_frac as f32,
        sharp_frac as f32,
        concave_frac as f32,
        mean_turn as f32,
        smooth_turn as f32,
        max_face_frac as f32,
        top3_frac as f32,
        genus_norm as f32,
        dom_aligned_frac as f32,
    ]
}

// ---------------------------------------------------------------------------
// Quantized `int4` Contextual-Bandit MLP (`16 -> 24 -> 16 -> 12`, 832 bytes)
// ---------------------------------------------------------------------------
// Trained offline via QAT on 706 synthetic procedural Forma meshes across 18
// geometric families (strictly disjoint from UV benchmarks) and selected on
// 178 unseen synthetic validation meshes.
// Footprint: 480 B packed int4 weights + 208 B i32 biases + 144 B norm/scales = 832 B total.

const MODEL_ENABLED: bool = true;
const H1: usize = 24;
const H2: usize = 16;

const FEAT_MEAN: [f32; UV_FEATURE_DIM] = [
    0.582596, 0.550475, 0.126408, 0.753604, 0.423226, 0.394132, 0.308098, 0.264744,
    0.427159, 0.124445, 0.215833, 0.098228, 0.086975, 0.208415, 0.071813, 0.681530,
];
#[expect(
    clippy::excessive_precision,
    reason = "exported 6-decimal normalization constants kept verbatim from trained policy"
)]
const FEAT_INV_STD: [f32; UV_FEATURE_DIM] = [
    5.926237, 7.231557, 6.921344, 4.784729, 4.232138, 5.401090, 4.454523, 3.796320,
    3.828142, 9.541981, 7.892409, 8.910910, 10.929259, 5.039339, 8.227720, 2.640654,
];

const W1_PACKED: [u8; (H1 * UV_FEATURE_DIM) / 2] = [
    0x77, 0x79, 0x59, 0xA9, 0x56, 0xB8, 0xA8, 0x77, 0xDC, 0x9A, 0x67, 0xA5, 0xC7, 0x88, 0xA9, 0xA9,
    0x9A, 0xD8, 0x47, 0x87, 0x8A, 0x69, 0xC8, 0x99, 0x97, 0xBA, 0xC6, 0xB6, 0x96, 0xA9, 0x89, 0x89,
    0xA7, 0x8B, 0x59, 0x96, 0x78, 0x7A, 0x28, 0x84, 0x99, 0xA6, 0x49, 0x9C, 0x84, 0x76, 0x98, 0x98,
    0xB9, 0xC7, 0xA8, 0x7A, 0x48, 0x68, 0x67, 0xA9, 0x97, 0x6A, 0x87, 0xB6, 0x89, 0xBA, 0x44, 0x79,
    0x78, 0x97, 0xB8, 0x88, 0x87, 0xA7, 0x98, 0x6A, 0x99, 0x5A, 0x71, 0xA6, 0xB9, 0x58, 0x79, 0x58,
    0x66, 0x9A, 0x88, 0x86, 0x26, 0x88, 0xA8, 0xD9, 0xCB, 0xC7, 0xC9, 0x59, 0xAB, 0x5B, 0x59, 0x57,
    0x89, 0xCA, 0x47, 0x87, 0x8A, 0x88, 0x49, 0x58, 0x56, 0x5A, 0x84, 0xA6, 0x49, 0x27, 0xA7, 0xC8,
    0xAA, 0x74, 0x83, 0x97, 0x67, 0xA8, 0xC7, 0x46, 0x97, 0x8C, 0x76, 0xC6, 0x76, 0x58, 0x46, 0xB7,
    0x9B, 0x89, 0x64, 0x77, 0x9A, 0x7B, 0xA7, 0xA7, 0xA9, 0x98, 0x55, 0x89, 0x99, 0x69, 0x9B, 0xC6,
    0x88, 0x7B, 0x4D, 0x6A, 0x8A, 0xB6, 0x89, 0xC7, 0xDC, 0x86, 0x86, 0xA8, 0xB7, 0xA7, 0x77, 0x98,
    0xA9, 0xCA, 0x75, 0xA7, 0x88, 0x7B, 0x8A, 0x88, 0x99, 0x58, 0x79, 0x97, 0x5A, 0x37, 0x44, 0x98,
    0x88, 0x77, 0x4A, 0x89, 0xA7, 0x7D, 0xCA, 0x87, 0xA7, 0x9A, 0x5C, 0xAA, 0x87, 0x78, 0x48, 0xBB,
];
const B1: [i32; H1] = [
    24, -87, -84, -86, 6, -45, -60, -24,
    -35, -62, -57, -1, -23, 0, -150, -14,
    59, 12, 73, -50, -65, -116, 102, -47,
];
const M1: i32 = 9458;
const S1: u32 = 16;

const W2_PACKED: [u8; (H2 * H1) / 2] = [
    0x69, 0xCA, 0xA9, 0x89, 0x67, 0x88, 0x59, 0xB3, 0x87, 0x37, 0x99, 0xA8, 0xAB, 0x8C, 0x79, 0x97,
    0xA8, 0x96, 0xA9, 0x77, 0x65, 0xBA, 0x76, 0x96, 0xA9, 0x85, 0xB2, 0x42, 0x49, 0x6A, 0x9B, 0xB9,
    0x83, 0x9A, 0x75, 0x27, 0x88, 0x49, 0x97, 0x97, 0x59, 0x82, 0x9A, 0x7A, 0x97, 0xB7, 0x78, 0x5B,
    0x59, 0x2A, 0xB8, 0x89, 0x46, 0x84, 0x76, 0xB4, 0x9A, 0x64, 0xB5, 0xCA, 0xA9, 0x7A, 0x6A, 0x88,
    0xA6, 0x7B, 0x44, 0x6C, 0x7B, 0x8B, 0xA7, 0xB6, 0x47, 0x87, 0xB9, 0xB6, 0x38, 0x7A, 0x59, 0x6A,
    0xBA, 0x69, 0x2A, 0xB6, 0x89, 0x78, 0x88, 0x77, 0x77, 0x87, 0x87, 0x98, 0x87, 0x87, 0x77, 0x78,
    0x6C, 0x7D, 0xA7, 0x59, 0x69, 0x96, 0x4A, 0x58, 0x88, 0x8A, 0xA9, 0x7A, 0x97, 0x5B, 0x95, 0x77,
    0x84, 0x36, 0x7B, 0x9B, 0x99, 0x99, 0xAA, 0x74, 0x56, 0x85, 0x88, 0xAC, 0x59, 0x68, 0x69, 0x7C,
    0xA9, 0xBA, 0x7B, 0xA8, 0x99, 0x97, 0xA9, 0xA8, 0x6A, 0x66, 0x49, 0xA9, 0xA9, 0x89, 0x88, 0x9B,
    0x58, 0xA5, 0x88, 0x9A, 0x88, 0x28, 0x59, 0x89, 0xA8, 0x69, 0x99, 0xAC, 0x59, 0x79, 0xAB, 0xA8,
    0x5A, 0x95, 0x77, 0xB6, 0x97, 0x76, 0x89, 0x77, 0x58, 0x68, 0x89, 0xB5, 0x57, 0x89, 0x27, 0xAB,
    0x84, 0x6A, 0x9C, 0x77, 0x76, 0x83, 0x98, 0xA8, 0x47, 0x1C, 0x6B, 0x8B, 0xB9, 0x7B, 0x79, 0xB3,
];
const B2: [i32; H2] = [
    -5, 29, -79, 10, 3, 48, 42, -9,
    3, -3, 6, 4, -2, 38, 19, -24,
];
const M2: i32 = 12073;
const S2: u32 = 16;

const W3_PACKED: [u8; (UV_NUM_ARMS * H2) / 2] = [
    0xA5, 0x51, 0xD7, 0x68, 0x99, 0x49, 0x75, 0x3A, 0x66, 0x7A, 0x85, 0x7A, 0xA3, 0x7C, 0xB8, 0x5F,
    0x86, 0xA4, 0xA7, 0x86, 0x9B, 0x96, 0xC5, 0x94, 0xA8, 0xC9, 0x5B, 0x82, 0x38, 0xB8, 0x89, 0x79,
    0x47, 0x57, 0xB2, 0x8C, 0x73, 0xBC, 0x8B, 0xCC, 0x69, 0xCE, 0x9D, 0x89, 0x86, 0x86, 0xB7, 0x9A,
    0xC4, 0xB4, 0xCD, 0x7A, 0x87, 0x55, 0x67, 0x46, 0xC4, 0xA3, 0x59, 0x8B, 0xEB, 0x55, 0x27, 0xB6,
    0xAE, 0x64, 0x7F, 0x81, 0x3D, 0x84, 0xB6, 0x15, 0x7B, 0x4E, 0x26, 0x85, 0x77, 0x9D, 0xAD, 0x95,
    0x98, 0xE4, 0x86, 0x84, 0x6B, 0x68, 0x98, 0x94, 0xA3, 0x73, 0x95, 0x98, 0xC9, 0x68, 0x74, 0xD6,
];
const B3: [i32; UV_NUM_ARMS] = [
    18, 22, 6, -18, 11, 19, -48, 25, 16, -15, 3, -20,
];

/// Dot product of an `int8` activation slice against a row of nibble-packed signed `int4` weights
/// (offset-binary `w + 8`, low nibble = even index, high nibble = odd index).
#[inline]
fn dot_int4_row(packed: &[u8], row_byte_offset: usize, x: &[i8]) -> i32 {
    let mut acc = 0i32;
    let pairs = x.len() / 2;
    for k in 0..pairs {
        let byte = packed[row_byte_offset + k];
        let w_lo = ((byte & 0x0F) as i32) - 8;
        let w_hi = ((byte >> 4) as i32) - 8;
        acc += w_lo * (x[2 * k] as i32) + w_hi * (x[2 * k + 1] as i32);
    }
    acc
}

/// Evaluate the pure-integer `int4` Q-network and return raw scores for all 12 policy arms.
pub fn score_policy_arms(features: &[f32; UV_FEATURE_DIM]) -> [i32; UV_NUM_ARMS] {
    if !MODEL_ENABLED {
        return [0; UV_NUM_ARMS];
    }

    // Quantize normalized features to signed int8 (Q2.5: scale = 32)
    let mut q0 = [0i8; UV_FEATURE_DIM];
    for i in 0..UV_FEATURE_DIM {
        let f = if features[i].is_finite() { features[i] } else { 0.0 };
        let z = (f - FEAT_MEAN[i]) * FEAT_INV_STD[i];
        let q = (z * 32.0).round().clamp(-127.0, 127.0) as i32;
        q0[i] = q as i8;
    }

    // Layer 1: 16 -> 24 (int4 * int8 -> i32 + ReLU + fixed-point requant to [0, 127])
    let mut q1 = [0i8; H1];
    for o in 0..H1 {
        let acc = B1[o] + dot_int4_row(&W1_PACKED, o * (UV_FEATURE_DIM / 2), &q0);
        q1[o] = if acc <= 0 {
            0
        } else {
            (((acc as i64) * (M1 as i64)) >> S1).clamp(0, 127) as i8
        };
    }

    // Layer 2: 24 -> 16 (int4 * int8 -> i32 + ReLU + fixed-point requant to [0, 127])
    let mut q2 = [0i8; H2];
    for o in 0..H2 {
        let acc = B2[o] + dot_int4_row(&W2_PACKED, o * (H1 / 2), &q1);
        q2[o] = if acc <= 0 {
            0
        } else {
            (((acc as i64) * (M2 as i64)) >> S2).clamp(0, 127) as i8
        };
    }

    // Layer 3: 16 -> 12 linear Q-value head
    let mut out = [0i32; UV_NUM_ARMS];
    for o in 0..UV_NUM_ARMS {
        out[o] = B3[o] + dot_int4_row(&W3_PACKED, o * (H2 / 2), &q2);
    }
    out
}

/// Predict the optimal UV strategy arm index (`0..12`) for `mesh`.
pub fn predict_policy_arm(mesh: &PolyMesh, angle_deg: f64, margin: f32) -> usize {
    if !MODEL_ENABLED {
        return 0;
    }
    let feats = extract_uv_features(mesh, angle_deg, margin);
    predict_arm_from_features(&feats)
}

/// Predict the optimal UV strategy arm index (`0..12`) reusing precomputed mesh geometry & adjacency.
pub fn predict_policy_arm_cached(
    mesh: &PolyMesh,
    angle_deg: f64,
    face_n: &[Vec3],
    face_c: &[Vec3],
    face_a: &[f64],
    total_area: f64,
    adj: &EdgeAdjacency,
) -> usize {
    if !MODEL_ENABLED {
        return 0;
    }
    let feats = extract_uv_features_cached(mesh, angle_deg, face_n, face_c, face_a, total_area, adj);
    predict_arm_from_features(&feats)
}

#[inline]
fn predict_arm_from_features(feats: &[f32; UV_FEATURE_DIM]) -> usize {
    let scores = score_policy_arms(feats);
    let mut best_arm = 0usize;
    let mut best_score = scores[0];
    for (arm, &s) in scores.iter().enumerate().skip(1) {
        if s > best_score {
            best_score = s;
            best_arm = arm;
        }
    }
    best_arm
}

// ---------------------------------------------------------------------------
// Quantized `int4` Non-Myopic Chart Split-Cut Pre-Ranker (`16 -> 24 -> 12 -> 1`)
// ---------------------------------------------------------------------------
// Inspired by `hullyeah/hull_policy.rs`: scores 28 candidate cuts (U, V, +45°, -45°
// × 7 fractions) in ~15 µs using cheap O(F) 2D features so Pass 1 only invokes
// expensive sparse LSCM solves on the Top-K ranked cuts.

// Trained quantized `int4` chart split-cut pre-ranker (`16 -> 24 -> 12 -> 1`)
// Footprint: 342 B packed int4 weights + 148 B i32 biases + 144 B norm/scales = 634 B total.
// Val Top-3 Recall: 93.5% (regret 0.0045 vs heuristic 0.0332) on 828 unseen chart split groups.
pub const SPLIT_MODEL_ENABLED: bool = true;
const SH1: usize = 24;
const SH2: usize = 12;

const SFEAT_MEAN: [f32; UV_SPLIT_FEATURE_DIM] = [
    0.497973, 0.412728, 0.519346, 0.838078, 0.498560, 0.507855, 0.680425, 0.670692,
    -0.251231, 0.490802, 0.505876, 0.133309, 0.694512, 0.286709, 0.638844, 0.102578,
];
const SFEAT_INV_STD: [f32; UV_SPLIT_FEATURE_DIM] = [
    4.131928, 3.953679, 2.001417, 4.203129, 3.458421, 3.629275, 2.297999, 2.275113,
    4.226786, 4.926341, 5.071832, 10.562157, 3.736125, 5.041269, 5.968018, 6.761045,
];

const SW1_PACKED: [u8; (SH1 * UV_SPLIT_FEATURE_DIM) / 2] = [
    0x96, 0xC6, 0x77, 0x6A, 0x38, 0x8D, 0x74, 0x9A, 0x88, 0xA7, 0x85, 0x7A, 0x5B, 0x8E, 0x75, 0x88,
    0x99, 0xB7, 0x98, 0x98, 0x56, 0xA8, 0xAA, 0x4A, 0x95, 0x48, 0x68, 0xA9, 0x86, 0x42, 0xB7, 0x25,
    0x87, 0x58, 0x98, 0x8A, 0x78, 0x77, 0xB8, 0x75, 0x58, 0x87, 0xA9, 0xB9, 0x56, 0xA6, 0x6A, 0x77,
    0x87, 0x8A, 0x97, 0xAB, 0x78, 0x97, 0x3D, 0x9A, 0x86, 0x93, 0x66, 0x93, 0xBB, 0x87, 0x66, 0x9A,
    0x87, 0x68, 0xCB, 0x98, 0xB7, 0x85, 0xB8, 0x66, 0x97, 0x8A, 0x68, 0x69, 0xAA, 0x88, 0x5A, 0x9B,
    0x95, 0x56, 0x71, 0x89, 0x36, 0x99, 0xAB, 0x63, 0xA9, 0xA7, 0x87, 0xBA, 0x67, 0x89, 0x5C, 0x7B,
    0x99, 0x75, 0x6D, 0x49, 0x7C, 0x8B, 0x77, 0x99, 0xF8, 0xA6, 0x87, 0x68, 0x98, 0xA7, 0x93, 0x86,
    0x87, 0x78, 0xB9, 0x54, 0x78, 0x96, 0x8D, 0x75, 0x76, 0xA8, 0x8A, 0x67, 0x7C, 0x99, 0x89, 0x77,
    0x78, 0x8B, 0x92, 0x5A, 0x35, 0x8F, 0x97, 0xA5, 0x77, 0x56, 0x87, 0xB9, 0x37, 0x88, 0x88, 0x79,
    0x76, 0xC7, 0x79, 0xBC, 0x88, 0xA3, 0x85, 0xA4, 0x98, 0x48, 0x58, 0x98, 0x86, 0x87, 0x86, 0xD6,
    0x7D, 0x46, 0x6A, 0x7A, 0x27, 0x7A, 0x99, 0x89, 0xB9, 0x88, 0x9A, 0xA3, 0xDB, 0x86, 0x78, 0x82,
    0x7A, 0x77, 0xA9, 0x9C, 0x58, 0x79, 0x46, 0x78, 0x88, 0x8D, 0x6A, 0xCA, 0x87, 0x98, 0x92, 0x9A,
];
const SB1: [i32; SH1] = [
    -1, -6, 14, -62, -73, 63, -15, -52,
    -42, -46, -135, 153, -19, -101, 71, -41,
    7, 136, -81, 31, 58, -28, 192, -102,
];
const SM1: i32 = 8580;
const SS1: u32 = 16;

const SW2_PACKED: [u8; (SH2 * SH1) / 2] = [
    0xB8, 0x56, 0xA9, 0xA8, 0xA9, 0x3C, 0x9A, 0x9A, 0x56, 0x8C, 0x87, 0x46, 0x39, 0x68, 0x8A, 0xBA,
    0x5C, 0x79, 0xB2, 0x77, 0xC8, 0x68, 0x78, 0x37, 0x92, 0x54, 0x41, 0xDA, 0xAC, 0x84, 0x81, 0x53,
    0xC9, 0xA9, 0xD6, 0x98, 0x25, 0xAA, 0xB5, 0x8A, 0x84, 0xA9, 0x98, 0x79, 0x75, 0x87, 0x7B, 0x79,
    0xA3, 0x79, 0xD9, 0x98, 0xAA, 0xAC, 0x29, 0x89, 0x9B, 0x76, 0x8C, 0xA9, 0xA7, 0xB3, 0x4A, 0xB8,
    0xB8, 0x7C, 0x6A, 0x77, 0x68, 0x75, 0xBC, 0xAD, 0xAC, 0x68, 0x87, 0x2B, 0x79, 0x82, 0x5B, 0x88,
    0x77, 0xA4, 0x2A, 0x6C, 0x19, 0x76, 0xB9, 0xAA, 0x86, 0xA9, 0x87, 0x5A, 0xB2, 0x77, 0x4B, 0x28,
    0x97, 0x9A, 0xD8, 0xA9, 0x89, 0x9C, 0x7B, 0x9A, 0x99, 0x6A, 0xAD, 0xDB, 0xCB, 0xC6, 0x96, 0x92,
    0x7E, 0x57, 0x68, 0x69, 0x28, 0xB6, 0x73, 0xEB, 0x35, 0xBA, 0xC8, 0x8C, 0xA4, 0xB8, 0x67, 0x79,
    0x85, 0x87, 0x5A, 0x49, 0x9B, 0xEA, 0x95, 0x88, 0x65, 0x9A, 0x8A, 0x31, 0x7B, 0x8D, 0xA9, 0x69,
];
const SB2: [i32; SH2] = [
    -22, 54, 102, 43, -10, -22, 86, 134,
    19, 37, 70, 10,
];
const SM2: i32 = 5035;
const SS2: u32 = 16;

const SW3_PACKED: [u8; SH2 / 2] = [
    0x3C, 0x65, 0xBC, 0x12, 0xCA, 0x35,
];
const SB3: i32 = -7;

/// Score a single candidate 2D chart split cut (`16 -> 24 -> 12 -> 1` packed `int4` MLP).
/// When `SPLIT_MODEL_ENABLED == false`, falls back to ranking by `aabb_gain` (`features[8]`).
#[inline]
pub fn score_split_cut(features: &[f32; UV_SPLIT_FEATURE_DIM]) -> i32 {
    if !SPLIT_MODEL_ENABLED {
        let gain = if features[8].is_finite() { features[8] } else { -1.0 };
        let neck_bonus = if features[12].is_finite() { 1.0 - features[12] } else { 0.0 };
        return ((gain * 10000.0) + (neck_bonus * 1500.0)) as i32;
    }

    let mut q0 = [0i8; UV_SPLIT_FEATURE_DIM];
    for i in 0..UV_SPLIT_FEATURE_DIM {
        let f = if features[i].is_finite() { features[i] } else { 0.0 };
        let z = (f - SFEAT_MEAN[i]) * SFEAT_INV_STD[i];
        q0[i] = (z * 32.0).round().clamp(-127.0, 127.0) as i8;
    }

    let mut q1 = [0i8; SH1];
    for o in 0..SH1 {
        let acc = SB1[o] + dot_int4_row(&SW1_PACKED, o * (UV_SPLIT_FEATURE_DIM / 2), &q0);
        q1[o] = if acc <= 0 {
            0
        } else {
            (((acc as i64) * (SM1 as i64)) >> SS1).clamp(0, 127) as i8
        };
    }

    let mut q2 = [0i8; SH2];
    for o in 0..SH2 {
        let acc = SB2[o] + dot_int4_row(&SW2_PACKED, o * (SH1 / 2), &q1);
        q2[o] = if acc <= 0 {
            0
        } else {
            (((acc as i64) * (SM2 as i64)) >> SS2).clamp(0, 127) as i8
        };
    }

    SB3 + dot_int4_row(&SW3_PACKED, 0, &q2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn int4_policy_is_deterministic_and_routes_distinct_shapes() {
        let b = primitives::make_box(2.0, 1.5, 1.0, 1);
        let s = primitives::make_sphere(1.0, 24, 16, 2);
        let a_box_1 = predict_policy_arm(&b, 45.0, 0.01);
        let a_box_2 = predict_policy_arm(&b, 45.0, 0.01);
        let a_sph = predict_policy_arm(&s, 45.0, 0.01);
        assert_eq!(a_box_1, a_box_2);
        assert!(a_box_1 < UV_NUM_ARMS);
        assert!(a_sph < UV_NUM_ARMS);
        assert_ne!(a_box_1, a_sph, "box and sphere should route to distinct UV strategies");
    }

    #[test]
    fn int4_policy_handles_nan_and_empty_safely() {
        let empty = PolyMesh::new();
        assert!(predict_policy_arm(&empty, 45.0, f32::NAN) < UV_NUM_ARMS);
        let scores = score_policy_arms(&[f32::NAN; UV_FEATURE_DIM]);
        assert_eq!(scores.len(), UV_NUM_ARMS);
        let _ = score_split_cut(&[f32::NAN; UV_SPLIT_FEATURE_DIM]);
    }

    #[test]
    fn int4_split_ranker_prefers_high_gain_neck_cut() {
        let good_cut = [
            0.50, 0.0, 0.0, 1.0, 0.50, 1.0, 0.35, 0.35, 0.30, 0.85, 0.85, 0.04, 0.15, 0.05, 0.55,
            0.0,
        ];
        let bad_cut = [
            0.12, 0.76, 1.0, 0.6, 0.10, 0.2, 0.90, 0.90, -0.45, 0.35, 0.35, 0.35, 0.95, 0.60,
            0.55, 0.4,
        ];
        assert!(
            score_split_cut(&good_cut) > score_split_cut(&bad_cut),
            "high-gain narrow-neck cut should outscore negative-gain diagonal cut"
        );
    }
}
