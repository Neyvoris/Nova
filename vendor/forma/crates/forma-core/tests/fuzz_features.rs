//! Adversarial & randomized fuzzing suite for `forma_core::features`.
//!
//! Exercises:
//! - Malformed, OOB-index, NaN/Inf, degenerate, and random triangle-soup meshes (0 panics, 0 NaNs)
//! - 60 randomized multi-bore plates across X/Y/Z axes + STL/GLB round-trips
//! - 20 arbitrarily rotated oblique cylinders/pipes + counterbored coaxial stepped holes
//! - Negative shapes (cones, 90deg filleted boxes, hex prisms, spheres, tori) for zero false cylinders
//! - 100 randomized complex CAD meshes (gears, lofts, revolves, shells, remesh, deform) for determinism
//! - Extreme scales (1e-3..1e4) and huge translations (1e6)
//! - Scene `OnceLock` cache hit, invalidation on mutation, and CoW rollback/undo parity

use forma_core::boolean::BoolOp;
use forma_core::export::export_mesh_bytes_with_unit;
use forma_core::features::{extract_features, MeshFeatures};
use forma_core::import::import_mesh_bytes;
use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use forma_core::ops::{bevel_edges, shell_solid, subsurf_catmull_clark};
use forma_core::primitives::{
    make_box, make_cone, make_cylinder, make_gear, make_loft, make_pipe, make_revolve, make_sphere, make_torus,
};
use forma_core::remesh::{bisect_mesh, remesh_voxel};
use forma_core::selector::EdgeSelector;
use forma_core::{Scene, Unit};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo)
    }
}

fn assert_features_sane(label: &str, f: &MeshFeatures) {
    for &v in f
        .bbox_min
        .iter()
        .chain(&f.bbox_max)
        .chain(&f.size)
        .chain(&f.center)
        .chain(std::iter::once(&f.surface_area))
    {
        assert!(v.is_finite(), "{label}: non-finite summary float {v}");
    }
    if let Some(w) = &f.wall_thickness {
        assert!(w.min.is_finite() && w.min > 0.0, "{label}: bad wall_min {}", w.min);
        assert!(
            w.p01.is_finite() && w.p01 >= w.min && w.p01 <= w.median,
            "{label}: bad wall_p01 {} (min={}, med={})",
            w.p01,
            w.min,
            w.median
        );
        assert!(w.median.is_finite() && w.median >= w.min, "{label}: bad wall_med {}", w.median);
        assert!(w.samples > 0, "{label}: wall_thickness samples == 0");
    }
    for p in &f.planes {
        assert!(p.area.is_finite() && p.area > 0.0, "{label}: bad plane area {}", p.area);
        assert!(p.offset.is_finite(), "{label}: non-finite plane offset");
        for &v in p
            .normal
            .iter()
            .chain(&p.centroid)
            .chain(&p.bbox_min)
            .chain(&p.bbox_max)
            .chain(&p.span)
        {
            assert!(v.is_finite(), "{label}: non-finite plane value {v}");
        }
    }
    for c in &f.cylinders {
        assert!(c.kind == "bore" || c.kind == "boss", "{label}: bad kind {}", c.kind);
        assert!(c.radius.is_finite() && c.radius > 0.0, "{label}: bad radius {}", c.radius);
        assert!((c.diameter - 2.0 * c.radius).abs() < 1e-9);
        assert!(c.height.is_finite() && c.height > 0.0, "{label}: bad height {}", c.height);
        assert!(c.arc_deg.is_finite() && c.arc_deg >= 175.0 && c.arc_deg <= 360.0);
        for &v in c.axis.iter().chain(&c.center) {
            assert!(v.is_finite(), "{label}: non-finite cylinder value {v}");
        }
    }
    let text = f.summary(label, Unit::Meter);
    assert!(!text.contains("NaN"), "{label}: NaN in summary:\n{text}");
    assert!(!text.contains("inf"), "{label}: inf in summary:\n{text}");
    assert!(!text.contains("-0.000"), "{label}: -0.000 in summary:\n{text}");
}

#[test]
fn fuzz_malformed_degenerate_and_nan_meshes_never_panic() {
    // 1. Empty mesh
    let empty = PolyMesh::new();
    let f = extract_features(&empty);
    assert!(f.planes.is_empty() && f.cylinders.is_empty());
    assert_features_sane("empty", &f);

    // 2. Vertices only, no faces
    let mut v_only = PolyMesh::new();
    v_only.add_vert(Vec3::new(1.0, 2.0, 3.0));
    assert_features_sane("v_only", &extract_features(&v_only));

    // 3. Out-of-bounds vertex indices + <3 vert faces + NaN/Inf vertices
    let mut bad = PolyMesh::new();
    bad.add_vert(Vec3::new(0.0, 0.0, 0.0));
    bad.add_vert(Vec3::new(1.0, 0.0, 0.0));
    bad.add_vert(Vec3::new(0.0, 1.0, 0.0));
    bad.add_vert(Vec3::new(f64::NAN, 0.0, 0.0));
    bad.add_vert(Vec3::new(f64::INFINITY, -f64::INFINITY, 1.0));
    bad.add_face(vec![0, 1, 2], 1, None); // valid
    bad.add_face(vec![0, 1, 9999], 1, None); // OOB
    bad.add_face(vec![0, 1], 1, None); // degenerate 2-vert
    bad.add_face(vec![0, 3, 2], 1, None); // NaN vert
    bad.add_face(vec![0, 4, 1], 1, None); // Inf vert
    bad.add_face(vec![0, 0, 0], 1, None); // zero-area
    assert_features_sane("malformed", &extract_features(&bad));

    // 4. 200 random triangle soups with mixed valid, degenerate, and OOB faces
    let mut rng = Rng::new(0xBAD_F00D);
    for case in 0..200 {
        let mut m = PolyMesh::new();
        let nv = rng.range_usize(1, 40);
        for _ in 0..nv {
            let roll = rng.range_usize(0, 25);
            let v = match roll {
                0 => Vec3::new(f64::NAN, 1.0, 0.0),
                1 => Vec3::new(f64::INFINITY, 0.0, 0.0),
                _ => Vec3::new(
                    rng.range_f64(-10.0, 10.0),
                    rng.range_f64(-10.0, 10.0),
                    rng.range_f64(-10.0, 10.0),
                ),
            };
            m.add_vert(v);
        }
        let nf = rng.range_usize(1, 60);
        for _ in 0..nf {
            let k = rng.range_usize(1, 6);
            let mut fverts = Vec::with_capacity(k);
            for _ in 0..k {
                let idx = if rng.range_usize(0, 15) == 0 {
                    nv + rng.range_usize(0, 10)
                } else {
                    rng.range_usize(0, nv)
                };
                fverts.push(idx);
            }
            m.add_face(fverts, 1, None);
        }
        assert_features_sane(&format!("soup_{case}"), &extract_features(&m));
    }
}

#[test]
fn fuzz_60_random_multi_bore_plates_exact_recovery() {
    let mut rng = Rng::new(0xF1A9_6E01);
    for case in 0..60 {
        let axis_idx = case % 3; // 0=Z, 1=X, 2=Y
        let w = rng.range_f64(6.0, 12.0);
        let d = rng.range_f64(5.0, 10.0);
        let h = rng.range_f64(0.4, 2.0);
        let offset = Vec3::new(
            rng.range_f64(-500.0, 500.0),
            rng.range_f64(-500.0, 500.0),
            rng.range_f64(-500.0, 500.0),
        );

        let (sx, sy, sz) = match axis_idx {
            0 => (w, d, h),
            1 => (h, w, d),
            _ => (w, h, d),
        };
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        scene.add_box("plate", sx, sy, sz, offset).unwrap();

        let n_holes = rng.range_usize(1, 6);
        let mut placed: Vec<(f64, f64, f64)> = Vec::new();
        for _ in 0..(n_holes * 12) {
            if placed.len() >= n_holes {
                break;
            }
            let r = rng.range_f64(0.25, 0.85);
            let margin = r + 0.45;
            let u = rng.range_f64(-0.5 * w + margin, 0.5 * w - margin);
            let v = rng.range_f64(-0.5 * d + margin, 0.5 * d - margin);
            if placed
                .iter()
                .all(|&(pu, pv, pr)| (u - pu).hypot(v - pv) > r + pr + 0.35)
            {
                placed.push((u, v, r));
            }
        }
        assert!(!placed.is_empty());

        for (i, &(u, v, r)) in placed.iter().enumerate() {
            let segs = rng.range_usize(16, 40);
            let mut cyl = make_cylinder(r, h + 1.0, segs, 2 + i as u32);
            let hole_center = match axis_idx {
                0 => offset + Vec3::new(u, v, 0.0),
                1 => {
                    cyl.rotate_deg(0.0, 90.0, 0.0);
                    offset + Vec3::new(0.0, u, v)
                }
                _ => {
                    cyl.rotate_deg(90.0, 0.0, 0.0);
                    offset + Vec3::new(u, 0.0, v)
                }
            };
            cyl.translate(hole_center);
            scene.set_part("cutter", cyl).unwrap();
            scene.boolean_parts("plate", "cutter", BoolOp::Difference, false).unwrap();
        }

        let expected_axis = ["+z", "+x", "+y"][axis_idx];
        let verify = |tag: &str, f: &MeshFeatures| {
            assert_features_sane(tag, f);
            assert_eq!(f.planes.len(), 6, "{tag}: expected 6 planes, got {:?}", f.planes);
            let bores: Vec<_> = f.cylinders.iter().filter(|c| c.kind == "bore").collect();
            assert_eq!(
                bores.len(),
                placed.len(),
                "{tag}: expected {} bores, got {:?}",
                placed.len(),
                f.cylinders
            );
            for &(u, v, r) in &placed {
                let exp_c = match axis_idx {
                    0 => offset + Vec3::new(u, v, 0.0),
                    1 => offset + Vec3::new(0.0, u, v),
                    _ => offset + Vec3::new(u, 0.0, v),
                };
                let found = bores.iter().any(|b| {
                    b.axis_label == expected_axis
                        && (b.radius - r).abs() <= (0.02 * r).max(0.015)
                        && (b.height - h).abs() <= (0.02 * h).max(0.015)
                        && (Vec3::from_array(b.center) - exp_c).len() <= (0.03 * r).max(0.02)
                });
                assert!(
                    found,
                    "{tag}: missing expected bore r={r:.3} h={h:.3} center={exp_c:?} in {bores:?}"
                );
            }
        };

        let (_, feats) = scene.features(Some("plate")).unwrap();
        verify(&format!("plate_{case}_native"), feats);

        if case % 4 == 0 {
            let mesh = scene.get_part("plate").unwrap();
            for ext in ["stl", "glb"] {
                let bytes = export_mesh_bytes_with_unit(mesh, ext, Unit::Meter).unwrap();
                let reimported = import_mesh_bytes(&bytes, ext).unwrap();
                let rf = extract_features(&reimported);
                verify(&format!("plate_{case}_{ext}"), &rf);
            }
        }
    }
}

#[test]
fn fuzz_oblique_cylinders_and_counterbored_coaxial_holes() {
    let mut rng = Rng::new(0x0B11_C0DE);
    for i in 0..20 {
        let r_out = rng.range_f64(0.6, 2.5);
        let r_in = r_out * rng.range_f64(0.4, 0.75);
        let h = rng.range_f64(1.0, 5.0);
        let segs = rng.range_usize(18, 40);
        let rx = rng.range_f64(10.0, 80.0);
        let ry = rng.range_f64(10.0, 80.0);
        let rz = rng.range_f64(0.0, 180.0);
        let shift = Vec3::new(
            rng.range_f64(-20.0, 20.0),
            rng.range_f64(-20.0, 20.0),
            rng.range_f64(-20.0, 20.0),
        );

        let mut pipe = make_pipe(r_out, r_in, h, segs, 1).unwrap();
        pipe.rotate_deg(rx, ry, rz);
        pipe.translate(shift);
        let exp_axis = Vec3::Z.rotate_euler_xyz_deg(rx, ry, rz).normalized();

        let f = extract_features(&pipe);
        assert_features_sane(&format!("oblique_pipe_{i}"), &f);
        assert_eq!(f.planes.len(), 2, "oblique pipe {i}: planes={:?}", f.planes);
        assert_eq!(f.cylinders.len(), 2, "oblique pipe {i}: cyls={:?}", f.cylinders);

        let bore = f.cylinders.iter().find(|c| c.kind == "bore").expect("missing oblique bore");
        let boss = f.cylinders.iter().find(|c| c.kind == "boss").expect("missing oblique boss");
        for (label, c, exp_r) in [("bore", bore, r_in), ("boss", boss, r_out)] {
            let dot = Vec3::from_array(c.axis).dot(exp_axis).abs();
            assert!(dot > 0.995, "oblique {i} {label}: axis dot={dot}");
            assert!((c.radius - exp_r).abs() < 0.015 * exp_r, "oblique {i} {label}: r={} vs {exp_r}", c.radius);
            assert!((c.height - h).abs() < 0.02 * h, "oblique {i} {label}: h={} vs {h}", c.height);
            assert!((Vec3::from_array(c.center) - shift).len() < 0.03 * exp_r);
        }
    }

    // Counterbored stepped coaxial hole: blind r=0.8 depth=0.4 + through r=0.35 depth=1.0
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene.add_box("block", 4.0, 4.0, 1.0, Vec3::ZERO).unwrap();
    let mut cbore = make_cylinder(0.8, 0.6, 32, 2);
    cbore.translate(Vec3::new(0.0, 0.0, 0.4)); // cuts z in [0.1, 0.5] (depth 0.4)
    scene.set_part("cbore", cbore).unwrap();
    scene.boolean_parts("block", "cbore", BoolOp::Difference, false).unwrap();
    let through = make_cylinder(0.35, 2.0, 28, 3);
    scene.set_part("through", through).unwrap();
    scene.boolean_parts("block", "through", BoolOp::Difference, false).unwrap();

    let (_, f) = scene.features(Some("block")).unwrap();
    assert_features_sane("counterbore", f);
    let bores: Vec<_> = f.cylinders.iter().filter(|c| c.kind == "bore").collect();
    assert_eq!(bores.len(), 2, "expected 2 coaxial stepped bores, got {:?}", bores);
    assert!((bores[0].radius - 0.8).abs() < 0.01, "cbore r={}", bores[0].radius);
    assert!((bores[0].height - 0.4).abs() < 0.01, "cbore h={}", bores[0].height);
    assert!((bores[1].radius - 0.35).abs() < 0.01, "through r={}", bores[1].radius);
    assert!((bores[1].height - 0.6).abs() < 0.01, "through h={}", bores[1].height);
}

#[test]
fn fuzz_negative_shapes_no_false_cylinders() {
    let mut rng = Rng::new(0xDEC0_DE01);

    // 1. Cones & frustums (15 random tapers with half-angle >= 5deg)
    for i in 0..15 {
        let r0 = rng.range_f64(0.8, 2.5);
        let r1 = rng.range_f64(0.0, r0 * 0.72);
        let h = rng.range_f64(0.8, 3.0);
        let segs = rng.range_usize(16, 40);
        let cone = make_cone(r0, r1, h, segs, 1);
        let f = extract_features(&cone);
        assert_features_sane(&format!("cone_{i}"), &f);
        assert!(f.cylinders.is_empty(), "cone_{i} (r0={r0:.2}, r1={r1:.2}, h={h:.2}) false cyl: {:?}", f.cylinders);
    }

    // 2. Beveled boxes (90deg fillets must NOT trigger false cylinders)
    for segs in 1..=4 {
        let b = make_box(3.0, 2.0, 1.5, 1);
        let bev = bevel_edges(&b, &EdgeSelector::Vertical, 0.25, segs, 2).unwrap();
        let f = extract_features(&bev);
        assert_features_sane(&format!("bevel_{segs}"), &f);
        assert!(f.cylinders.is_empty(), "bevel segs={segs} false cyl: {:?}", f.cylinders);
    }

    // 3. Hexagonal prism (60deg dihedral => 6 planar walls, 0 cylinders)
    let hex = make_cylinder(1.0, 2.0, 6, 1);
    let hf = extract_features(&hex);
    assert_features_sane("hex_prism", &hf);
    assert!(hf.cylinders.is_empty(), "hex prism false cyl: {:?}", hf.cylinders);
    assert_eq!(hf.planes.len(), 8, "hex prism should have 8 planar faces, got {:?}", hf.planes);

    // 4. Multiple sphere & torus resolutions
    for (u, v) in [(12, 8), (20, 12), (32, 20)] {
        let s = make_sphere(1.2, u, v, 1);
        let sf = extract_features(&s);
        assert_features_sane(&format!("sphere_{u}x{v}"), &sf);
        assert!(sf.cylinders.is_empty(), "sphere {u}x{v} false cyl: {:?}", sf.cylinders);

        let t = make_torus(2.2, 0.55, u, v, 2);
        let tf = extract_features(&t);
        assert_features_sane(&format!("torus_{u}x{v}"), &tf);
        assert!(tf.cylinders.is_empty(), "torus {u}x{v} false cyl: {:?}", tf.cylinders);
    }
}

#[test]
fn fuzz_100_random_complex_cad_parts_determinism_and_finiteness() {
    let mut rng = Rng::new(0xCAAD_F022);
    for case in 0..100 {
        let mesh: PolyMesh = match case % 7 {
            0 => {
                // Spur gear with central bore — must detect the bore cleanly!
                let teeth = rng.range_usize(10, 26);
                let module = rng.range_f64(0.5, 2.0);
                let h = rng.range_f64(1.0, 4.0);
                let pitch_r = 0.5 * module * teeth as f64;
                let bore_r = (pitch_r * 0.35).max(0.4);
                let g = make_gear(teeth, module, h, 20.0, bore_r, 1).unwrap();
                let f = extract_features(&g);
                assert_features_sane(&format!("gear_{case}"), &f);
                let has_bore = f.cylinders.iter().any(|c| {
                    c.kind == "bore" && (c.radius - bore_r).abs() < 0.03 * bore_r
                });
                assert!(has_bore, "gear_{case} missing expected bore r={bore_r:.3}: {:?}", f.cylinders);
                g
            }
            1 => {
                // Revolve profile
                let prof = [
                    (0.4, 0.0),
                    (rng.range_f64(0.7, 1.4), 0.2),
                    (rng.range_f64(0.5, 1.0), 0.9),
                    (rng.range_f64(0.8, 1.5), 1.6),
                    (0.3, 1.8),
                ];
                make_revolve(&prof, rng.range_usize(16, 36), 1).unwrap()
            }
            2 => {
                // Multi-section loft
                let s0 = rng.range_f64(0.8, 1.6);
                let s1 = rng.range_f64(0.4, 1.1);
                let h = rng.range_f64(1.0, 3.0);
                make_loft(
                    &[
                        (0.0, vec![(-s0, -s0), (s0, -s0), (s0, s0), (-s0, s0)]),
                        (h, vec![(-s1, -s1), (s1, -s1), (s1, s1), (-s1, s1)]),
                    ],
                    rng.range_usize(12, 32),
                    1,
                )
                .unwrap()
            }
            3 => {
                // Shelled beveled box
                let b = make_box(rng.range_f64(2.0, 4.0), rng.range_f64(2.0, 4.0), rng.range_f64(1.5, 3.0), 1);
                let bev = bevel_edges(&b, &EdgeSelector::Vertical, 0.2, 2, 2).unwrap();
                shell_solid(&bev, 0.15, true, 3).unwrap()
            }
            4 => {
                // Subdivided box
                let b = make_box(2.0, 1.5, 1.0, 1);
                subsurf_catmull_clark(&b, 2, 2)
            }
            5 => {
                // Bisected cylinder
                let c = make_cylinder(rng.range_f64(0.6, 1.5), rng.range_f64(1.5, 3.0), 24, 1);
                let n = Vec3::new(rng.range_f64(-1.0, 1.0), rng.range_f64(-1.0, 1.0), 0.5).normalized();
                bisect_mesh(&c, n, 0.1, false, 2).unwrap()
            }
            _ => {
                // Voxel remeshed box
                let b = make_box(2.0, 1.6, 1.2, 1);
                remesh_voxel(&b, 0.22, 2).unwrap()
            }
        };

        let f1 = extract_features(&mesh);
        let f2 = extract_features(&mesh);
        assert_features_sane(&format!("complex_{case}"), &f1);
        let j1 = serde_json::to_string(&f1).unwrap();
        let j2 = serde_json::to_string(&f2).unwrap();
        assert_eq!(j1, j2, "complex_{case}: non-deterministic feature extraction!");
    }
}

#[test]
fn fuzz_extreme_scales_and_huge_translations() {
    for (scale, shift) in [
        (1e-3, Vec3::ZERO),
        (1e4, Vec3::ZERO),
        (1.0, Vec3::new(1e6, -2e6, 5e5)),
    ] {
        let mut scene = Scene::new();
        scene.add_box("p", 4.0 * scale, 2.0 * scale, 0.4 * scale, shift).unwrap();
        let mut hole = make_cylinder(0.4 * scale, 1.0 * scale, 28, 2);
        hole.translate(shift);
        scene.set_part("h", hole).unwrap();
        scene.boolean_parts("p", "h", BoolOp::Difference, false).unwrap();

        let (_, f) = scene.features(Some("p")).unwrap();
        assert_features_sane(&format!("scale_{scale}"), f);
        assert_eq!(f.planes.len(), 6);
        assert_eq!(f.cylinders.len(), 1);
        assert_eq!(f.cylinders[0].kind, "bore", "scale={scale} shift={shift:?} f={f:?}");
        assert!((f.cylinders[0].radius - 0.4 * scale).abs() < 0.01 * scale);
        assert_eq!(f.symmetry, [true, true, true]);
        let wt = f.wall_thickness.as_ref().unwrap();
        assert!((wt.min - 0.4 * scale).abs() < 0.02 * scale);
    }
}

#[test]
fn cache_invalidation_on_mutation_and_cow_rollback() {
    let mut scene = Scene::new();
    scene.add_box("p", 4.0, 2.0, 0.4, Vec3::ZERO).unwrap();

    // Populate cache before checkpoint
    let (_, f_before) = scene.features(Some("p")).unwrap();
    let ptr_before = f_before as *const _;
    assert_eq!(f_before.cylinders.len(), 0);

    scene.checkpoint("clean");

    // Mutate part -> cache must invalidate and reflect the new bore
    let hole = make_cylinder(0.5, 1.0, 24, 2);
    scene.set_part("h", hole).unwrap();
    scene.boolean_parts("p", "h", BoolOp::Difference, false).unwrap();

    let (_, f_after) = scene.features(Some("p")).unwrap();
    let ptr_after = f_after as *const _;
    assert!(!std::ptr::eq(ptr_before, ptr_after));
    assert_eq!(f_after.cylinders.len(), 1);

    // Rollback restores the original Arc<CachedPart> WITH its already-compiled features!
    scene.rollback("clean").unwrap();
    let (_, f_rolled) = scene.features(Some("p")).unwrap();
    let ptr_rolled = f_rolled as *const _;
    assert!(std::ptr::eq(ptr_before, ptr_rolled), "rollback should restore original cached Arc");
    assert_eq!(f_rolled.cylinders.len(), 0);

    // Undo restores the mutated Arc<CachedPart> WITH its cached features!
    scene.undo().unwrap();
    let (_, f_undone) = scene.features(Some("p")).unwrap();
    let ptr_undone = f_undone as *const _;
    assert!(std::ptr::eq(ptr_after, ptr_undone), "undo should restore mutated cached Arc");
    assert_eq!(f_undone.cylinders.len(), 1);
}
