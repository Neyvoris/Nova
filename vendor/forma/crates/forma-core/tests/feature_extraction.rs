use forma_core::boolean::BoolOp;
use forma_core::export::export_mesh_bytes_with_unit;
use forma_core::features::extract_features;
use forma_core::import::import_mesh_bytes;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cylinder, make_pipe, make_sphere, make_torus};
use forma_core::{Scene, Unit};

#[test]
fn box_planes_symmetry_and_wall_thickness() {
    let m = make_box(4.0, 2.0, 0.4, 1);
    let f = extract_features(&m);
    assert_eq!(f.planes.len(), 6, "expected 6 planar faces, got {:?}", f.planes);
    assert!(f.cylinders.is_empty(), "box should have no cylinders");
    assert_eq!(f.symmetry, [true, true, true]);
    let wt = f.wall_thickness.as_ref().expect("expected wall thickness");
    assert!((wt.min - 0.4).abs() < 1e-3, "expected min thickness 0.4, got {}", wt.min);
}

#[test]
fn pipe_detects_boss_bore_and_wall_thickness() {
    let m = make_pipe(1.0, 0.75, 2.0, 32, 1).unwrap();
    let f = extract_features(&m);
    assert_eq!(f.planes.len(), 2, "expected top and bottom annular rings, got {:?}", f.planes);
    assert_eq!(f.cylinders.len(), 2, "expected 1 bore + 1 boss, got {:?}", f.cylinders);

    let bore = f.cylinders.iter().find(|c| c.kind == "bore").expect("missing inner bore");
    let boss = f.cylinders.iter().find(|c| c.kind == "boss").expect("missing outer boss");
    assert_eq!(bore.axis_label, "+z");
    assert_eq!(boss.axis_label, "+z");
    assert!((bore.radius - 0.75).abs() < 1e-3, "bore r={}", bore.radius);
    assert!((boss.radius - 1.0).abs() < 1e-3, "boss r={}", boss.radius);
    assert!((bore.height - 2.0).abs() < 1e-3, "bore h={}", bore.height);
    assert!((boss.height - 2.0).abs() < 1e-3, "boss h={}", boss.height);
    assert!((bore.arc_deg - 360.0).abs() < 1.0);
    assert!((boss.arc_deg - 360.0).abs() < 1.0);

    let wt = f.wall_thickness.as_ref().expect("expected wall thickness");
    assert!((wt.min - 0.25).abs() < 0.02, "expected pipe wall ~0.25, got {}", wt.min);
}

#[test]
fn flange_with_five_holes_survives_stl_and_glb_roundtrip() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene.add_box("flange", 4.0, 2.0, 0.4, Vec3::ZERO).unwrap();

    scene.set_part("h0", make_cylinder(0.5, 1.0, 32, 2)).unwrap();
    scene.boolean_parts("flange", "h0", BoolOp::Difference, false).unwrap();
    for (idx, (x, y)) in [(-1.4, -0.5), (-1.4, 0.5), (1.4, -0.5), (1.4, 0.5)]
        .into_iter()
        .enumerate()
    {
        let mut bolt = make_cylinder(0.25, 1.0, 24, 3 + idx as u32);
        bolt.translate(Vec3::new(x, y, 0.0));
        scene.set_part("bolt", bolt).unwrap();
        scene.boolean_parts("flange", "bolt", BoolOp::Difference, false).unwrap();
    }

    // Verify lazy caching returns the exact same allocation on repeated calls.
    let (n1, f1) = scene.features(Some("flange")).unwrap();
    let p1 = f1 as *const _;
    let (n2, f2) = scene.features(Some("flange")).unwrap();
    let p2 = f2 as *const _;
    assert_eq!(n1, "flange");
    assert_eq!(n2, "flange");
    assert!(std::ptr::eq(p1, p2), "expected cached MeshFeatures pointer");

    let verify_flange = |label: &str, f: &forma_core::MeshFeatures| {
        assert_eq!(f.planes.len(), 6, "{label}: expected 6 planes, got {:?}", f.planes);
        let bores: Vec<_> = f.cylinders.iter().filter(|c| c.kind == "bore").collect();
        assert_eq!(bores.len(), 5, "{label}: expected 5 bores, got {:?}", f.cylinders);
        assert!((bores[0].radius - 0.5).abs() < 0.01, "{label}: main bore r={}", bores[0].radius);
        assert!(bores[0].center[0].abs() < 0.01 && bores[0].center[1].abs() < 0.01);
        for b in &bores[1..] {
            assert!((b.radius - 0.25).abs() < 0.01, "{label}: bolt bore r={}", b.radius);
            assert!((b.height - 0.4).abs() < 0.01, "{label}: bolt bore h={}", b.height);
            assert_eq!(b.axis_label, "+z");
        }
        assert_eq!(f.symmetry, [true, true, true], "{label}: expected XYZ symmetry");
    };

    verify_flange("native", f1);

    let mesh = scene.get_part("flange").unwrap();
    for ext in ["stl", "glb"] {
        let bytes = export_mesh_bytes_with_unit(mesh, ext, Unit::Meter).unwrap();
        let imported = import_mesh_bytes(&bytes, ext).unwrap();
        let imported_feats = extract_features(&imported);
        verify_flange(ext, &imported_feats);
    }
}

#[test]
fn horizontal_bore_and_asymmetry_detection() {
    let mut scene = Scene::new();
    scene.add_box("block", 3.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    let mut bore = make_cylinder(0.4, 4.0, 28, 2);
    bore.rotate_deg(0.0, 90.0, 0.0);
    bore.translate(Vec3::new(0.0, 0.3, 0.0));
    scene.set_part("bore", bore).unwrap();
    scene.boolean_parts("block", "bore", BoolOp::Difference, false).unwrap();

    let (_, f) = scene.features(Some("block")).unwrap();
    assert_eq!(f.cylinders.len(), 1, "expected 1 horizontal bore, got {:?}", f.cylinders);
    let c = &f.cylinders[0];
    assert_eq!(c.kind, "bore");
    assert_eq!(c.axis_label, "+x");
    assert!((c.radius - 0.4).abs() < 0.01, "r={}", c.radius);
    assert!((c.height - 3.0).abs() < 0.01, "h={}", c.height);
    assert!((c.center[1] - 0.3).abs() < 0.01, "cy={}", c.center[1]);
    // Symmetric in X and Z, asymmetric in Y (hole shifted +0.3 in Y).
    assert_eq!(f.symmetry, [true, false, true], "symmetry={:?}", f.symmetry);
}

#[test]
fn sphere_and_torus_do_not_produce_false_cylinders() {
    let sph = make_sphere(1.0, 24, 16, 1);
    let sf = extract_features(&sph);
    assert!(sf.cylinders.is_empty(), "sphere false cylinders: {:?}", sf.cylinders);

    let tor = make_torus(2.0, 0.5, 24, 16, 2);
    let tf = extract_features(&tor);
    assert!(tf.cylinders.is_empty(), "torus false cylinders: {:?}", tf.cylinders);
}

#[test]
fn shelled_box_measures_wall_thickness() {
    let mut scene = Scene::new();
    scene.add_box("box", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    scene.shell("box", 0.15, true).unwrap();
    let (_, f) = scene.features(Some("box")).unwrap();
    let wt = f.wall_thickness.as_ref().expect("expected wall thickness");
    assert!((wt.min - 0.15).abs() < 0.015, "expected wall_min ~0.15, got {}", wt.min);
    assert!(wt.p01 >= wt.min && wt.p01 <= wt.median);
    let summary = f.summary("box", Unit::Meter);
    assert!(summary.contains("wall_p01="), "expected wall_p01 in summary: {summary}");
}

#[test]
fn wall_thickness_p01_and_small_face_fallback() {
    // High-segment pipe has >= 100 sampled faces so p01 is a genuine 1st-percentile check.
    let pipe = make_pipe(1.0, 0.75, 2.0, 64, 1).unwrap();
    let f = extract_features(&pipe);
    let wt = f.wall_thickness.as_ref().expect("expected wall thickness on high-seg pipe");
    assert!(wt.samples >= 100, "expected >= 100 samples, got {}", wt.samples);
    assert!(wt.min <= wt.p01 && wt.p01 <= wt.median);
    assert!((wt.p01 - 0.25).abs() < 0.02, "expected pipe wall_p01 ~0.25, got {}", wt.p01);

    // Micro-scale collar where every triangle area falls below 1e-12 still samples via fallback.
    let mut micro = make_pipe(1.0e-5, 0.75e-5, 2.0e-5, 32, 1).unwrap();
    micro.translate(Vec3::ZERO);
    let mf = extract_features(&micro);
    let mwt = mf.wall_thickness.as_ref().expect("expected fallback wall thickness on micro collar");
    assert!(mwt.samples > 0 && mwt.min > 0.0 && mwt.min <= mwt.p01 && mwt.p01 <= mwt.median);
    assert!(
        (mwt.p01 - 0.25e-5).abs() < 0.03e-5,
        "expected micro wall_p01 ~0.25e-5, got {}",
        mwt.p01
    );
}
