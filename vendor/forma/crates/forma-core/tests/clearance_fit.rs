use forma_core::{math::Vec3, primitives::make_box, spatial::clearance, PolyMesh};

fn bar(x: f64, y: f64, z: f64, at: Vec3) -> PolyMesh {
    let mut mesh = make_box(x, y, z, 0);
    mesh.translate(at);
    mesh
}

#[test]
fn transverse_face_piercing_has_a_shared_witness() {
    let mut a = bar(1.0, 0.08, 0.10, Vec3::ZERO);
    let mut b = bar(0.08, 1.0, 0.06, Vec3::new(0.08, 0.10, 0.005));
    for rotation in [0.0, 17.0, 82.0] {
        a.rotate_deg(rotation, 7.0, 3.0);
        b.rotate_deg(rotation, 7.0, 3.0);
        for (p, q) in [(&a, &b), (&b, &a)] {
            let hit = clearance(p, q);
            assert!(hit.intersecting);
            assert_eq!(hit.min_distance, 0.0);
            assert_eq!(hit.closest_a, hit.closest_b);
        }
    }
}

#[test]
fn contact_coplanar_and_positive_gap() {
    let a = bar(1.0, 0.08, 0.10, Vec3::ZERO);
    for (z, gap) in [(0.08, 0.0), (0.081, 0.001), (0.09, 0.01)] {
        let b = bar(0.08, 1.0, 0.06, Vec3::new(0.08, 0.10, z));
        let hit = clearance(&a, &b);
        assert_eq!(hit.intersecting, gap == 0.0);
        assert!((hit.min_distance - gap).abs() < 1e-10);
    }
}

#[test]
fn contained_islands_are_independent_of_order() {
    let outer = bar(0.5, 0.5, 0.5, Vec3::ZERO);
    let inner = bar(0.03, 0.08, 0.01, Vec3::new(0.1, 0.1, 0.1));
    let mut islands = bar(0.05, 0.05, 0.05, Vec3::new(1.0, 0.0, 0.0));
    assert!(!clearance(&islands, &outer).intersecting);
    islands.append_mesh(&inner);
    assert!(clearance(&islands, &outer).intersecting);
    assert!(clearance(&outer, &islands).intersecting);
}

#[test]
fn empty_mesh_has_no_contact() {
    let empty = PolyMesh::new();
    let mesh = make_box(1.0, 1.0, 1.0, 0);
    for (a, b) in [(&empty, &mesh), (&mesh, &empty)] {
        let hit = clearance(a, b);
        assert!(!hit.intersecting);
        assert!(hit.min_distance.is_infinite());
    }
}

#[test]
fn translated_boxes_agree_with_analytical_distance() {
    let a = bar(0.9, 0.07, 0.11, Vec3::ZERO);
    for x in [-0.51_f64, -0.4, 0.0, 0.07, 0.49, 0.65] {
        for y in [-0.4_f64, 0.09, 0.6] {
            for z in [-0.16_f64, -0.02, 0.01, 0.09] {
                let b = bar(0.09, 0.83, 0.05, Vec3::new(x, y, z));
                let distance = Vec3::new(
                    (x.abs() - 0.495).max(0.0),
                    (y.abs() - 0.45).max(0.0),
                    (z.abs() - 0.08).max(0.0),
                )
                .len();
                let result = clearance(&a, &b);
                assert_eq!(result.intersecting, distance == 0.0);
                assert!((result.min_distance - distance).abs() < 1e-8);
            }
        }
    }
}
