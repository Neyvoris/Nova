//! Kernel invariant tests for multi-shell overlap checks, extreme-ratio CSG,
//! self-intersection guards, exact inset geometry, text3d glyph validation, and revolve bounds.
use forma_core::boolean::{check_overlapping_components, has_overlapping_components, OverlapCheck};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use forma_core::Scene;
use std::time::Instant;

fn add_tet(m: &mut PolyMesh, a: Vec3, b: Vec3, c: Vec3, d: Vec3) {
    let base = m.verts.len();
    for p in [a, b, c, d] {
        m.add_vert(p);
    }
    // Outward winding when (b-a) x (c-a) points away from d.
    let flip = (b - a).cross(c - a).dot(d - a) > 0.0;
    let tris = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]];
    for t in tris {
        let (i, j, k) = if flip { (t[0], t[2], t[1]) } else { (t[0], t[1], t[2]) };
        m.add_face(vec![base + i, base + j, base + k], 0, None);
    }
}

/// N long thin parallel tetrahedra along (1,1,0): no two intersect, though every pair of
/// axis-aligned shell bounding boxes overlaps.
fn sliver_mesh(n: usize) -> PolyMesh {
    let mut m = PolyMesh::new();
    let l = 10.0;
    let w = (0.25 * l * 0.5 / n as f64).min(0.001);
    for k in 0..n {
        let c = k as f64 * (l * 0.5 / n as f64);
        add_tet(
            &mut m,
            Vec3::new(c, 0.0, 0.0),
            Vec3::new(c + w, 0.0, 0.0),
            Vec3::new(c + l, l, 0.0),
            Vec3::new(c, 0.0, w),
        );
    }
    m
}

/// Thousands of small loose shells, as in an import made of many separate pieces: a jittered grid of tets.
fn loose_shell_mesh(n: usize) -> PolyMesh {
    let mut m = PolyMesh::new();
    let side = (n as f64).cbrt().ceil() as usize;
    let mut s: u64 = 0x9E3779B97F4A7C15;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for k in 0..n {
        let (i, j, l) = (k % side, (k / side) % side, k / (side * side));
        let o = Vec3::new(i as f64 + rnd() * 0.2, j as f64 + rnd() * 0.2, l as f64 + rnd() * 0.2);
        add_tet(
            &mut m,
            o,
            o + Vec3::new(0.5, 0.05, 0.0),
            o + Vec3::new(0.1, 0.5, 0.05),
            o + Vec3::new(0.2, 0.2, 0.6),
        );
    }
    m
}

#[test]
fn overlap_check_is_near_linear_on_thousands_of_shells() {
    // Parallel diagonal slivers (overlapping AABBs) and jittered loose shells must both clear rapidly.
    let slivers = sliver_mesh(8000);
    let t0 = Instant::now();
    let r = check_overlapping_components(&slivers);
    let dt_sliver = t0.elapsed().as_secs_f64();
    assert_eq!(r, OverlapCheck::Clear, "parallel slivers do not overlap");

    let loose = loose_shell_mesh(6000);
    let t1 = Instant::now();
    let r2 = check_overlapping_components(&loose);
    let dt_loose = t1.elapsed().as_secs_f64();
    assert_eq!(r2, OverlapCheck::Clear, "jittered grid shells do not overlap");

    println!("overlap_check: 8000 slivers {dt_sliver:.3}s, 6000 loose shells {dt_loose:.3}s");
    let sliver_limit = if cfg!(debug_assertions) { 5.0 } else { 1.0 };
    let loose_limit = if cfg!(debug_assertions) { 5.0 } else { 1.0 };
    assert!(dt_sliver < sliver_limit, "8000 slivers took {dt_sliver:.2}s (limit {sliver_limit:.1}s)");
    assert!(dt_loose < loose_limit, "6000 loose shells took {dt_loose:.2}s (limit {loose_limit:.1}s)");
}

#[test]
fn strict_eval_path_on_slivers_is_fast_and_ok() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let t0 = Instant::now();
    let inv = s.set_part("m", sliver_mesh(4000)).expect("valid disjoint slivers pass strict");
    let obs = s.observe(0.0, None);
    let dt = t0.elapsed().as_secs_f64();
    assert_eq!(inv.components, 4000);
    assert!(obs.warnings.iter().all(|w| !w.contains("overlap")), "{:?}", obs.warnings);
    let eval_limit = if cfg!(debug_assertions) { 15.0 } else { 2.0 };
    assert!(dt < eval_limit, "strict set_part + observe on 4000 slivers took {dt:.2}s (limit {eval_limit:.1}s)");
}

#[test]
fn overlap_check_detects_crossing_contained_and_coplanar_shells() {
    // Crossing shells among thousands of clean ones.
    let mut m = loose_shell_mesh(3000);
    let o = Vec3::new(0.05, 0.05, 0.05);
    add_tet(&mut m, o, o + Vec3::new(0.5, 0.05, 0.0), o + Vec3::new(0.1, 0.5, 0.05), o + Vec3::new(0.2, 0.2, 0.6));
    assert!(has_overlapping_components(&m), "a shell crossing another must be reported");

    // A small solid fully inside a large one (no triangle crossings at all).
    let mut big = PolyMesh::new();
    add_tet(&mut big, Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0), Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, 0.0, 10.0));
    add_tet(&mut big, Vec3::new(1.0, 1.0, 1.0), Vec3::new(2.0, 1.0, 1.0), Vec3::new(1.0, 2.0, 1.0), Vec3::new(1.0, 1.0, 2.0));
    assert_eq!(check_overlapping_components(&big), OverlapCheck::Overlap, "contained solid must be reported");

    // Same two shells far apart: clear.
    let mut apart = PolyMesh::new();
    add_tet(&mut apart, Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0), Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, 0.0, 10.0));
    add_tet(&mut apart, Vec3::new(21.0, 1.0, 1.0), Vec3::new(22.0, 1.0, 1.0), Vec3::new(21.0, 2.0, 1.0), Vec3::new(21.0, 1.0, 2.0));
    assert_eq!(check_overlapping_components(&apart), OverlapCheck::Clear);

    // Slivers with one crossing sliver: the dominant-frame retry must still see it.
    let mut sl = sliver_mesh(8000);
    add_tet(&mut sl, Vec3::new(4.0, 6.0, -1.0), Vec3::new(4.2, 6.0, -1.0), Vec3::new(9.0, 2.0, 1.0), Vec3::new(4.0, 6.2, -1.0));
    assert_eq!(check_overlapping_components(&sl), OverlapCheck::Overlap, "crossing sliver must be reported");

    // Two shells with overlapping coplanar faces (identical Z=0 base plane, overlapping interiors).
    let mut coplanar = PolyMesh::new();
    add_tet(&mut coplanar, Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 0.0, 2.0));
    add_tet(&mut coplanar, Vec3::new(0.2, 0.2, 0.0), Vec3::new(1.5, 0.2, 0.0), Vec3::new(0.2, 1.5, 0.0), Vec3::new(0.2, 0.2, -1.5));
    assert_eq!(check_overlapping_components(&coplanar), OverlapCheck::Overlap, "coplanar overlapping faces must be reported");

    // A valid closed shell (negative-volume inner cavity) stays clear.
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("b", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    let inv = s.shell("b", 0.2, false).expect("closed shell is a valid two-shell solid");
    assert_eq!(inv.components, 2);
    assert_eq!(check_overlapping_components(s.get_part("b").unwrap()), OverlapCheck::Clear);
}

// ---------------------------------------------------------------------------------------------
// Extreme part-to-cutter size ratios in boolean difference
// ---------------------------------------------------------------------------------------------

#[test]
fn cut_resolves_small_cutter_in_large_part() {
    use forma_core::boolean::BoolOp;
    // 32-gon prism area for r = 1.
    let ngon_area = 0.5 * 32.0 * (2.0 * std::f64::consts::PI / 32.0).sin();
    for size in [1.0e3, 1.0e4, 1.0e5, 1.0e6] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_box("p", size, size, size, Vec3::ZERO).unwrap();
        s.add_cyl("c", 1.0, 2.0 * size, 32, Vec3::ZERO, 'z').unwrap();
        let inv = s
            .boolean_parts("p", "c", BoolOp::Difference, false)
            .unwrap_or_else(|e| panic!("cut at ratio {size:e} must succeed: {e}"));
        assert_eq!(inv.genus, 1, "through hole must exist at ratio {size:e}");
        let removed = size * size * size - inv.volume;
        let expect = ngon_area * size;
        assert!(
            (removed - expect).abs() <= expect * 1e-3 + size * size * size * 1e-12,
            "ratio {size:e}: removed {removed} expected {expect}"
        );
        assert_eq!(inv.degenerate_faces, 0, "no slivers at ratio {size:e}");
    }
}

#[test]
fn millimetre_plate_small_hole_is_clean() {
    use forma_core::boolean::{has_self_intersections, BoolOp};
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("p", 500.0, 300.0, 4.0, Vec3::ZERO).unwrap();
    s.add_cyl("c", 0.5, 10.0, 32, Vec3::ZERO, 'z').unwrap();
    let inv = s.boolean_parts("p", "c", BoolOp::Difference, false).unwrap();
    assert_eq!(inv.genus, 1);
    assert_eq!(inv.degenerate_faces, 0, "plate hole must not leave micro-sliver faces");
    assert!(!has_self_intersections(s.get_part("p").unwrap()));
}

#[test]
fn unresolvable_ratio_fails_loudly_never_silently() {
    use forma_core::boolean::BoolOp;
    // Far past f64-resolvable ratios the cut must either work or say why: never return the box.
    for size in [1.0e9, 1.0e12, 1.0e15] {
        let mut s = Scene::new();
        s.add_box("p", size, size, size, Vec3::ZERO).unwrap();
        // The tool is a needle a billion times longer than wide, which strict mode refuses as a
        // part of its own (negligible volume). The cut is what is under test, so strict goes on
        // once the tool exists.
        s.add_cyl("c", 1.0, 2.0 * size, 32, Vec3::ZERO, 'z').unwrap();
        s.strict_manifold = true;
        match s.boolean_parts("p", "c", BoolOp::Difference, false) {
            Ok(inv) => assert_eq!(inv.genus, 1, "ratio {size:e}: OK result must contain the hole"),
            Err(e) => {
                let msg = e.to_string();
                assert!(!msg.contains("components overlap"), "ratio {size:e}: misleading error: {msg}");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Single-shell self-intersection guards (deformed meshes, negative extrude, tube paths, empty CSG)
// ---------------------------------------------------------------------------------------------

#[test]
fn strict_rejects_single_shell_self_intersection() {
    use forma_core::boolean::has_self_intersections;
    // One closed, consistently wound shell whose corner is dragged through the opposite faces.
    let mut m = forma_core::primitives::make_box(2.0, 2.0, 2.0, 1);
    let corner = m
        .verts
        .iter()
        .position(|v| v.x > 0.0 && v.y > 0.0 && v.z > 0.0)
        .unwrap();
    m.verts[corner] = Vec3::new(-3.0, -3.0, -0.2);
    let inv = MeshInvariants::compute(&m);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.components == 1);
    assert!(has_self_intersections(&m));

    let mut s = Scene::new();
    s.strict_manifold = true;
    let err = s.set_part("p", m.clone()).expect_err("strict must reject a self-intersecting shell").to_string();
    assert!(err.contains("self-intersecting"), "{err}");

    // Non-strict keeps the part but must warn.
    let mut loose = Scene::new();
    loose.strict_manifold = false;
    loose.set_part("p", m).unwrap();
    let obs = loose.observe(0.0, None);
    assert!(obs.warnings.iter().any(|w| w.contains("self-intersecting")), "{:?}", obs.warnings);
}

#[test]
fn negative_extrude_cuts_a_pocket_instead_of_folding_walls() {
    use forma_core::boolean::has_self_intersections;
    use forma_core::selector::FaceSelector;
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("p", 2.0, 2.0, 1.0, Vec3::ZERO).unwrap();
    let inv = s.extrude("p", &FaceSelector::Top, -0.5, None).expect("push the top face down by 0.5");
    assert!((inv.volume - 2.0).abs() < 1e-6, "vol {}", inv.volume);
    assert!((inv.bbox_max[2] - 0.0).abs() < 1e-9, "top must now sit at z=0, got {}", inv.bbox_max[2]);
    assert!((inv.bbox_min[2] + 0.5).abs() < 1e-9);
    assert!(!has_self_intersections(s.get_part("p").unwrap()));

    // Past the opposite face nothing would remain: a named error, never a folded solid.
    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    s2.add_box("p", 2.0, 2.0, 1.0, Vec3::ZERO).unwrap();
    let err = s2.extrude("p", &FaceSelector::Top, -2.0, None).expect_err("extrude through the part").to_string();
    assert!(err.contains("extrude") && err.contains("-2"), "{err}");

    // Same rule without strict: the kernel op itself refuses.
    let b = forma_core::primitives::make_box(2.0, 2.0, 1.0, 1);
    assert!(forma_core::ops::extrude_faces(&b, &FaceSelector::Top, -2.0, None, 2).is_err());
    let pocket = forma_core::ops::extrude_faces(&b, &FaceSelector::Top, -0.25, None, 2).unwrap();
    assert!(!has_self_intersections(&pocket));
    assert!((pocket.signed_volume() - 3.0).abs() < 1e-6);
}

#[test]
fn tube_repeated_closing_and_foldback_paths() {
    use forma_core::boolean::has_self_intersections;
    use forma_core::primitives::make_tube;
    let p = |x: f64, y: f64| Vec3::new(x, y, 0.0);
    // Repeated point: same solid as the path without it.
    let dup = make_tube(&[p(0.0, 0.0), p(1.0, 0.0), p(1.0, 0.0), p(1.0, 1.0)], 0.1, 12, false, 1).unwrap();
    let plain = make_tube(&[p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0)], 0.1, 12, false, 1).unwrap();
    assert_eq!(dup.verts.len(), plain.verts.len());
    assert!(!has_self_intersections(&dup));
    // End == start: a closed loop without caps (genus 1), not two overlapping end caps.
    let ring = make_tube(&[p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 0.0)], 0.1, 12, false, 1).unwrap();
    let inv = MeshInvariants::compute(&ring);
    assert!(inv.watertight && inv.genus == 1, "closed loop must be a torus-like shell: {inv:?}");
    assert!(!has_self_intersections(&ring));
    // Fold-back tighter than the radius: named error.
    let err = make_tube(&[p(0.0, 0.0), p(1.0, 0.0), p(0.0, 0.05)], 0.2, 12, false, 1).unwrap_err();
    assert!(err.starts_with("tube:") && err.contains("self-intersects"), "{err}");
    // All points identical.
    assert!(make_tube(&[p(1.0, 1.0), p(1.0, 1.0), p(1.0, 1.0)], 0.1, 12, false, 1).is_err());
    // Controls stay valid.
    for path in [
        vec![p(0.0, 0.0), p(1.0, 0.0), p(2.0, 1.0)],
        vec![p(0.0, 0.0), p(2.0, 0.0)],
        vec![p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)],
    ] {
        let t = make_tube(&path, 0.1, 12, false, 1).unwrap();
        assert!(!has_self_intersections(&t));
    }
}

// Issues #42 and #71: every corner of a tube or sweep is a miter joint. The expected values are
// worked out by hand: a mitred band of half-width r along a centreline of length L covers 2rL in
// the path plane, and a profile centred on the path sweeps (profile area) x L. A 12-gon ring of
// radius r has area 3r^2 and its in-plane extremes are vertices.

const SQUARE_R02: [(f64, f64); 4] = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)];

fn xyz(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

fn assert_near(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() < 1e-9, "{what}: got {got}, want {want}");
}

fn has_vertex(m: &PolyMesh, p: Vec3) -> bool {
    m.verts.iter().any(|v| (*v - p).len() < 1e-9)
}

/// `make_sweep` and `make_sweep_advanced` without taper or twist, which must build the same rings.
fn both_sweeps(profile: &[(f64, f64)], path: &[Vec3], closed: bool) -> [PolyMesh; 2] {
    let plain = forma_core::primitives::make_sweep(profile, path, closed, 1)
        .expect("make_sweep succeeds");
    let adv = forma_core::curves::make_sweep_advanced(profile, path, 1.0, 0.0, closed, 1)
        .expect("make_sweep_advanced succeeds");
    assert_eq!(plain.verts.len(), adv.verts.len());
    for (i, (a, b)) in plain.verts.iter().zip(&adv.verts).enumerate() {
        assert!((*a - *b).len() < 1e-12, "sweep and sweep_advanced differ at vertex {i}: {a:?} vs {b:?}");
    }
    [plain, adv]
}

#[test]
fn tube_and_sweep_keep_their_full_width_through_a_right_angle() {
    use forma_core::primitives::make_tube;
    use forma_core::spatial::section_z;
    let l_path = [xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(2.0, 2.0, 0.0)];
    let tube = make_tube(&l_path, 0.2, 12, false, 1).unwrap();
    assert_near(section_z(&tube, 0.0).area, 1.6, "tube L section"); // 0.4 wide, 4 long
    assert_near(tube.signed_volume(), 0.48, "tube L volume"); // 3 * 0.2^2 * 4
    // Miter corners: outer at (2 + r, -r), inner at (2 - r, r).
    assert!(has_vertex(&tube, xyz(2.2, -0.2, 0.0)) && has_vertex(&tube, xyz(1.8, 0.2, 0.0)));
    for sweep in both_sweeps(&SQUARE_R02, &l_path, false) {
        assert_near(section_z(&sweep, 0.0).area, 1.6, "sweep L section");
        assert_near(sweep.signed_volume(), 0.64, "sweep L volume"); // 0.4^2 * 4
    }
}

#[test]
fn closed_square_tube_and_sweep_reach_full_radius_at_every_corner() {
    use forma_core::primitives::make_tube;
    let square = [xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(2.0, 2.0, 0.0), xyz(0.0, 2.0, 0.0)];
    let mut back_to_start = square.to_vec();
    back_to_start.push(square[0]);
    let tube = make_tube(&back_to_start, 0.2, 12, false, 1).unwrap();
    let [plain, adv] = both_sweeps(&SQUARE_R02, &square, true);
    // Perimeter 8: tube 3 * 0.2^2 * 8, sweep 0.4^2 * 8.
    for (m, volume) in [(&tube, 0.96), (&plain, 1.28), (&adv, 1.28)] {
        let bb = m.aabb();
        assert_near(bb.min.x, -0.2, "min x");
        assert_near(bb.min.y, -0.2, "min y");
        assert_near(bb.max.x, 2.2, "max x");
        assert_near(bb.max.y, 2.2, "max y");
        assert_near(m.signed_volume(), volume, "closed square volume");
    }
}

#[test]
fn corners_sit_on_the_true_bisector_for_unequal_legs_and_sharp_turns() {
    use forma_core::primitives::make_tube;
    use forma_core::spatial::section_z;
    // Legs of 2 and 0.6: the inner corner is r in from both walls, not tilted toward the long leg.
    let t = make_tube(&[xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(2.0, 0.6, 0.0)], 0.1, 12, false, 1).unwrap();
    assert_near(section_z(&t, 0.0).area, 0.52, "unequal legs section"); // 0.2 * 2.6
    assert!(has_vertex(&t, xyz(1.9, 0.1, 0.0)) && has_vertex(&t, xyz(2.1, -0.1, 0.0)));
    // A 120-degree turn stretches the miter 1 / cos(60) = 2 times in the bend plane.
    let sharp = [xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), xyz(0.5, 0.75f64.sqrt(), 0.0)];
    let t = make_tube(&sharp, 0.1, 12, false, 1).unwrap();
    assert_near(section_z(&t, 0.0).area, 0.4, "120-degree turn section"); // 0.2 * 2
    // Issue #71: a 50 x 200 mm moulding swept inside a 6 x 4 m room.
    let room = [xyz(0.0, 0.0, 0.0), xyz(0.0, 4.0, 0.0), xyz(6.0, 4.0, 0.0), xyz(6.0, 0.0, 0.0)];
    let moulding = [(0.0, 0.0), (0.05, 0.0), (0.05, -0.2), (0.0, -0.2)];
    for sweep in both_sweeps(&moulding, &room, true) {
        assert_near(sweep.signed_volume(), 0.198, "moulding volume"); // (24 - 5.9 * 3.9) * 0.2
        for (x, y) in [(0.05, 0.05), (0.05, 3.95), (5.95, 3.95), (5.95, 0.05)] {
            for z in [0.0, 0.2] {
                assert!(has_vertex(&sweep, xyz(x, y, z)), "inner corner ({x}, {y}, {z}) is not 0.05 from both walls");
            }
        }
    }
}

/// Pins the frame convention: on a straight path every ring is the plain cross-section, tube rings
/// start at +Z and turn toward -Y, and sweep profiles map x to -Y and y to -Z.
#[test]
fn straight_paths_keep_their_rings_and_frame_orientation() {
    use forma_core::primitives::make_tube;
    use std::f64::consts::PI;
    let line = [xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), xyz(3.0, 0.0, 0.0)];
    let tube = make_tube(&line, 0.2, 12, false, 1).unwrap();
    let bar = [(-0.3, -0.1), (0.3, -0.1), (0.3, 0.1), (-0.3, 0.1)];
    let sweeps = both_sweeps(&bar, &line, false);
    for (i, p) in line.iter().enumerate() {
        for j in 0..12 {
            let (s, c) = (2.0 * PI * j as f64 / 12.0).sin_cos();
            let v = tube.verts[i * 12 + j];
            assert!((v - xyz(p.x, -0.2 * s, 0.2 * c)).len() < 1e-12, "tube ring {i} vertex {j}: {v:?}");
        }
        for (j, &(px, py)) in bar.iter().enumerate() {
            let v = sweeps[0].verts[i * 4 + j];
            assert!((v - xyz(p.x, -px, -py)).len() < 1e-12, "sweep ring {i} vertex {j}: {v:?}");
        }
    }
}

/// Pins the first frame of a closed path: it is built for the direction at point 0
/// (`p[1] - p[n-1]`), so on a vertical loop the bar's wide side faces out of the loop's plane.
#[test]
fn closed_vertical_loops_keep_their_profile_roll() {
    let bar = [(-0.3, -0.1), (0.3, -0.1), (0.3, 0.1), (-0.3, 0.1)];
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let walls = [
        ([xyz(0.0, 0.0, 0.0), xyz(0.0, 0.0, 2.0), xyz(0.0, 2.0, 2.0), xyz(0.0, 2.0, 0.0)], xyz(1.0, 0.0, 0.0)),
        ([xyz(0.0, 0.0, 0.0), xyz(0.0, 0.0, 2.0), xyz(1.0, 1.0, 2.0), xyz(1.0, 1.0, 0.0)], xyz(s, -s, 0.0)),
    ];
    for (loop_path, wall_normal) in walls {
        for sweep in both_sweeps(&bar, &loop_path, true) {
            let off_wall: Vec<f64> = sweep.verts.iter().map(|v| v.dot(wall_normal)).collect();
            let (lo, hi) = off_wall.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &d| (lo.min(d), hi.max(d)));
            assert_near(lo, -0.3, "wide side behind the wall");
            assert_near(hi, 0.3, "wide side in front of the wall");
        }
    }
}

#[test]
fn a_finely_segmented_arc_keeps_its_section() {
    use forma_core::primitives::make_tube;
    use forma_core::spatial::section_z;
    use std::f64::consts::PI;
    // 16 chords of a quarter circle of radius 2; every joint turns 5.625 degrees.
    let arc: Vec<Vec3> = (0..=16)
        .map(|i| {
            let a = PI / 2.0 * i as f64 / 16.0;
            xyz(2.0 * a.cos(), 2.0 * a.sin(), 0.0)
        })
        .collect();
    let tube = make_tube(&arc, 0.1, 12, false, 1).unwrap();
    let chords = 16.0 * 4.0 * (PI / 64.0).sin(); // 16 chords of length 2 * 2 * sin(pi / 64)
    let area = section_z(&tube, 0.0).area;
    assert_near(area, 0.2 * chords, "arc section"); // 0.628066
    assert!((area / (0.2 * PI) - 1.0).abs() < 5e-4, "arc section {area} drifts from the true 0.2 * pi");
}

#[test]
fn a_non_planar_sweep_keeps_the_exact_profile_along_every_run() {
    // A 0.6 x 0.2 bar along +X, then +Y, then +Z. Each run must be a plain prism of the profile:
    // every edge parallel to its run, so the profile neither twists nor shrinks between corners.
    let bar = [(-0.3, -0.1), (0.3, -0.1), (0.3, 0.1), (-0.3, 0.1)];
    let path = [xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(2.0, 2.0, 0.0), xyz(2.0, 2.0, 2.0)];
    for sweep in both_sweeps(&bar, &path, false) {
        assert_near(sweep.signed_volume(), 0.72, "bar volume"); // 0.12 * 6
        for k in 0..3 {
            let run = (path[k + 1] - path[k]).normalized();
            for j in 0..4 {
                let edge = sweep.verts[(k + 1) * 4 + j] - sweep.verts[k * 4 + j];
                assert!(edge.cross(run).len() < 1e-12, "run {k}, profile point {j} is not parallel to its run: {edge:?}");
            }
        }
        // The frame starts as x -> -Y, y -> -Z; turning +X to +Y rolls it about Z and +Y to +Z
        // about X, so the last ring carries profile x along +X and y along +Y.
        for (j, &(px, py)) in bar.iter().enumerate() {
            let v = sweep.verts[3 * 4 + j];
            assert!((v - xyz(2.0 + px, 2.0 + py, 2.0)).len() < 1e-12, "end ring vertex {j}: {v:?}");
        }
    }
}

#[test]
fn a_path_that_turns_straight_back_is_a_named_error() {
    use forma_core::curves::make_sweep_advanced;
    use forma_core::primitives::{make_sweep, make_tube};
    // A 180-degree turn has no miter plane; it must not become a spike or a self-intersection.
    let back = [xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0)];
    let err = make_tube(&back, 0.1, 12, false, 1).unwrap_err();
    assert!(err.starts_with("tube:") && err.contains("turns back") && err.contains("(2, 0, 0)"), "{err}");
    let err = make_sweep(&SQUARE_R02, &back, false, 1).unwrap_err();
    assert!(err.starts_with("sweep:") && err.contains("turns back") && err.contains("(2, 0, 0)"), "{err}");
    let err = make_sweep_advanced(&SQUARE_R02, &back, 0.5, 30.0, false, 1).unwrap_err();
    assert!(err.starts_with("sweep:") && err.contains("turns back") && err.contains("(2, 0, 0)"), "{err}");
    // The joint where a closed path wraps around counts too.
    let line = [xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0)];
    let err = make_sweep(&SQUARE_R02, &line, true, 1).unwrap_err();
    assert!(err.starts_with("sweep:") && err.contains("turns back"), "{err}");
    let err = make_tube(&line, 0.1, 12, true, 1).unwrap_err();
    assert!(err.starts_with("tube:") && err.contains("turns back"), "{err}");
}

#[test]
fn a_segment_too_short_for_its_miter_is_a_named_error() {
    use forma_core::curves::make_sweep_advanced;
    use forma_core::primitives::{make_sweep, make_tube};
    // After a 120-degree turn the miter's inner corner sits r * tan(60) = 0.346 along the next
    // segment, which is only 0.3 long: that edge would run backwards and fold the solid over
    // itself, a fold the triangle-pair self-intersection test can miss.
    let short_leg = [xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), xyz(0.85, 0.75f64.sqrt() * 0.3, 0.0)];
    let err = make_tube(&short_leg, 0.2, 12, false, 1).unwrap_err();
    assert!(err.starts_with("tube:") && err.contains("self-intersects") && err.contains("from (1, 0, 0)"), "{err}");
    let err = make_sweep(&SQUARE_R02, &short_leg, false, 1).unwrap_err();
    assert!(err.starts_with("sweep:") && err.contains("self-intersects") && err.contains("from (1, 0, 0)"), "{err}");
    // A hairpin whose middle segment is shorter than the two 90-degree miters need (2r).
    let hairpin = [xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(2.0, 0.15, 0.0), xyz(0.0, 0.15, 0.0)];
    let err = make_sweep_advanced(&SQUARE_R02.map(|(x, y)| (x / 2.0, y / 2.0)), &hairpin, 1.0, 0.0, false, 1).unwrap_err();
    assert!(err.starts_with("sweep:") && err.contains("from (2, 0, 0) to (2, 0.15, 0)"), "{err}");
    // Just long enough: the same turns with room for the miters stay valid.
    assert!(make_tube(&[xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), xyz(0.8, 0.75f64.sqrt() * 0.4, 0.0)], 0.2, 12, false, 1).is_ok());
    let roomy = [xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(2.0, 0.25, 0.0), xyz(0.0, 0.25, 0.0)];
    assert!(make_sweep(&SQUARE_R02.map(|(x, y)| (x / 2.0, y / 2.0)), &roomy, false, 1).is_ok());
}

/// A cut or intersect whose true result is empty must return an empty mesh rather than a
/// zero-thickness perturbation skin.
#[test]
fn cut_or_intersect_with_empty_result_never_returns_a_skin() {
    use forma_core::boolean::{boolean_op, BoolOp};
    let a = forma_core::primitives::make_box(2.0, 2.0, 2.0, 1);
    let same = boolean_op(&a, &a.clone(), BoolOp::Difference, None, 2).unwrap();
    assert!(same.faces.is_empty(), "box minus itself is empty, got {} faces", same.faces.len());
    let bigger = forma_core::primitives::make_box(3.0, 3.0, 3.0, 1);
    assert!(boolean_op(&a, &bigger, BoolOp::Difference, None, 2).unwrap().faces.is_empty());
    let mut touching = a.clone();
    touching.translate(Vec3::new(2.0, 0.0, 0.0));
    let t = boolean_op(&a, &touching, BoolOp::Intersect, None, 2).unwrap();
    assert!(t.faces.is_empty(), "face-touching boxes share no volume, got {} faces", t.faces.len());

    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("a", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    s.add_box("b", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    let err = s.boolean_parts("a", "b", BoolOp::Difference, true).expect_err("empty cut").to_string();
    assert!(err.contains("empty result"), "{err}");
}

// ---------------------------------------------------------------------------------------------
// Exact edge-offset inset geometry and bounds validation
// ---------------------------------------------------------------------------------------------

#[test]
fn inset_border_is_exactly_amount_wide_on_every_side() {
    use forma_core::selector::FaceSelector;
    // 4 x 1 top face, border 0.3, floor 0.5 down: the floor is exactly 3.4 x 0.4 and the rim
    // slopes from the face outline to it, so the pocket is a prismatoid.
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("p", 4.0, 1.0, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
    let inv = s.inset("p", &FaceSelector::Top, 0.3, -0.5).unwrap();
    let expect_vol = 4.0 - 0.5 / 6.0 * (4.0 * 1.0 + 4.0 * (3.7 * 0.7) + 3.4 * 0.4);
    assert!((inv.volume - expect_vol).abs() < 1e-9, "vol {} expected {expect_vol}", inv.volume);
    let sec = s.section_z("p", 0.75).unwrap();
    // Halfway down the opening is 3.7 x 0.7 (wall area = 1.41).
    assert!((sec.area - (4.0 - 3.7 * 0.7)).abs() < 1e-6, "wall area {} expected {}", sec.area, 4.0 - 3.7 * 0.7);

    // The inner face corners sit exactly 0.3 from both adjacent edges.
    let m = s.get_part("p").unwrap();
    let inner: Vec<Vec3> = m
        .faces
        .iter()
        .filter(|f| f.has_tag("inner"))
        .flat_map(|f| f.verts.iter().map(|&v| m.verts[v]))
        .collect();
    assert_eq!(inner.len(), 4);
    for p in inner {
        assert!((p.x.abs() - 1.7).abs() < 1e-12 && (p.y.abs() - 0.2).abs() < 1e-12, "{p:?}");
    }

    // Small positive inset amounts are preserved verbatim without silent clamping.
    let b = forma_core::primitives::make_box(2.0, 2.0, 2.0, 1);
    let tiny = forma_core::ops::inset_faces(&b, &FaceSelector::Top, 1e-4, 0.0, 2).unwrap();
    let max_x = tiny.faces.iter().filter(|f| f.has_tag("inner")).flat_map(|f| f.verts.iter().map(|&v| tiny.verts[v].x)).fold(0.0, f64::max);
    assert!((max_x - (1.0 - 1e-4)).abs() < 1e-12, "inner corner x {max_x}");
}

#[test]
fn inset_that_cannot_fit_or_is_not_positive_is_an_error() {
    use forma_core::selector::FaceSelector;
    let b = forma_core::primitives::make_box(4.0, 1.0, 1.0, 1);
    // 0.5 collapses the 1-wide face completely and must return an error.
    let err = forma_core::ops::inset_faces(&b, &FaceSelector::Top, 0.5, 0.0, 2).unwrap_err();
    assert!(err.starts_with("inset:") && err.contains("does not fit") && err.contains("0.5"), "{err}");
    assert!(forma_core::ops::inset_faces(&b, &FaceSelector::Top, 0.49, 0.0, 2).is_ok());
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let e = forma_core::ops::inset_faces(&b, &FaceSelector::Top, bad, 0.0, 2).unwrap_err();
        assert!(e.starts_with("inset: amount"), "{bad}: {e}");
    }
    assert!(forma_core::ops::inset_faces(&b, &FaceSelector::Top, 0.1, f64::NAN, 2).is_err());
}

// ---------------------------------------------------------------------------------------------
// Input validation for text3d glyphs and revolve radii
// ---------------------------------------------------------------------------------------------

#[test]
fn text3d_names_unsupported_characters() {
    use forma_core::primitives::make_text_3d;
    assert!(make_text_3d("Acao 12-3.4_5:6", 0.5, 0.1, 1).is_ok());
    let err = make_text_3d("A\u{e7}\u{e3}o \u{f1} \u{20ac}", 0.5, 0.1, 1).unwrap_err();
    assert!(err.starts_with("text3d: unsupported character"), "{err}");
    for c in ["\u{e7}", "\u{e3}", "\u{f1}", "\u{20ac}"] {
        assert!(err.contains(c), "error must list {c}: {err}");
    }
    assert!(make_text_3d("A!B", 0.5, 0.1, 1).unwrap_err().contains("'!'"));
    assert!(make_text_3d("AB", f64::NAN, 0.1, 1).is_err());
    assert!(make_text_3d("AB", 0.5, f64::INFINITY, 1).is_err());
}

#[test]
fn revolve_rejects_negative_and_non_finite_radii() {
    use forma_core::primitives::make_revolve;
    let err = make_revolve(&[(0.0, 0.0), (1.0, 0.0), (-0.5, 1.0), (0.0, 1.0)], 32, 1).unwrap_err();
    assert!(err.starts_with("revolve:") && err.contains("negative radius") && err.contains("point 2"), "{err}");
    assert!(make_revolve(&[(0.0, 0.0), (f64::NAN, 0.0), (0.5, 1.0)], 32, 1).is_err());
    assert!(make_revolve(&[(0.0, 0.0), (1.0, f64::INFINITY), (0.5, 1.0)], 32, 1).is_err());
    assert!(make_revolve(&[(0.0, 0.0), (1.0, 0.0), (0.5, 1.0), (0.0, 1.0)], 32, 1).is_ok());
}

#[test]
fn remesh_bisect_direct_watertight_across_offsets_and_hollow_shells() {
    use forma_core::boolean::{boolean_op, BoolOp};
    use forma_core::ops::shell_solid;
    use forma_core::primitives::{make_box, make_sphere};
    use forma_core::remesh::{bisect_mesh, remesh_voxel};

    let b = make_box(2.0, 2.0, 2.0, 1);
    let sp = make_sphere(1.25, 24, 16, 2);
    let combined = boolean_op(&b, &sp, BoolOp::Union, Some("sp"), 3).unwrap();
    let rem = remesh_voxel(&combined, 0.14, 4).unwrap();

    // Previously failed strict manifold checks with NM=5..9 at offset=0.4 and NM=1/B=3 at offset=0.35.
    for (offset, clear_inner) in [(0.4, false), (0.35, false), (0.4, true), (0.0, false), (-0.4, true)] {
        let cut = bisect_mesh(&rem, Vec3::Z, offset, clear_inner, 5).unwrap();
        let inv = MeshInvariants::compute(&cut);
        assert!(
            inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
            "remesh(0.14)|bisect(z={offset}, clear={clear_inner}) invalid: WT={} CW={} NM={} B={}",
            inv.watertight,
            inv.consistent_winding,
            inv.non_manifold_edges,
            inv.boundary_edges
        );
        assert!(inv.volume > 0.5, "unexpected tiny volume {}", inv.volume);
    }

    // Hollow shell bisect (multi-hole planar cap) and dual orthogonal bisect (quarter cutaway)
    let hollow = shell_solid(&make_sphere(1.4, 24, 16, 1), 0.18, false, 2).unwrap();
    let half_dome = bisect_mesh(&hollow, Vec3::Z, 0.0, false, 3).unwrap();
    let hd_inv = MeshInvariants::compute(&half_dome);
    assert!(
        hd_inv.watertight && hd_inv.non_manifold_edges == 0 && hd_inv.boundary_edges == 0,
        "hollow dome bisect invalid: {hd_inv:?}"
    );
    let quarter = bisect_mesh(&half_dome, Vec3::X, 0.0, false, 4).unwrap();
    let q_inv = MeshInvariants::compute(&quarter);
    assert!(
        q_inv.watertight && q_inv.non_manifold_edges == 0 && q_inv.boundary_edges == 0,
        "quarter dome bisect invalid: {q_inv:?}"
    );
    assert!(
        (q_inv.volume - 0.5 * hd_inv.volume).abs() / hd_inv.volume < 0.02,
        "quarter volume {} should be ~half of dome volume {}",
        q_inv.volume,
        hd_inv.volume
    );
}
