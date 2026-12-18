use forma_core::boolean::has_overlapping_components;
use forma_core::export::{write_glb_bytes, write_scene_glb_bytes};
use forma_core::import::read_glb_bytes;
use forma_core::math::Vec3;
use forma_core::mesh::{Material, PolyMesh};
use forma_core::primitives::{make_box, make_cylinder};
use forma_core::render::{render_blueprint_svg_string, render_quad_png_bytes, render_view_png_bytes};
use forma_core::uv::unwrap_lscm;
use std::sync::Arc;
use std::time::Instant;

fn parse_glb(bytes: &[u8]) -> (serde_json::Value, &[u8]) {
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().expect("4-byte json len")) as usize;
    let json: serde_json::Value =
        serde_json::from_slice(&bytes[20..20 + json_len]).expect("valid glb json");
    let bin_hdr = 20 + json_len;
    let bin_len =
        u32::from_le_bytes(bytes[bin_hdr..bin_hdr + 4].try_into().expect("4-byte bin len"))
            as usize;
    let bin = &bytes[bin_hdr + 8..bin_hdr + 8 + bin_len];
    (json, bin)
}

#[test]
fn test_zero_length_normals_repaired_and_shifted_newell_accurate() {
    // Box far from origin with an intentional collinear stitch triangle attached
    let mut mesh = make_box(1.0, 1.0, 1.0, 1);
    mesh.translate(Vec3::new(1000.0, -500.0, 250.0));
    let v0 = mesh.verts[0];
    let v1 = mesh.verts[1];
    let mid = (v0 + v1) * 0.5;
    let vm = mesh.add_vert(mid);
    // Collinear micro-sliver triangle (exact zero 3D area)
    mesh.add_face(smallvec::smallvec![0, vm, 1], 2, Some("sliver"));

    for smooth in [None, Some(38.0)] {
        let mut m = mesh.clone();
        m.smooth_angle_deg = smooth;
        m.weighted_normals = smooth.is_some();

        let cn = m.compute_corner_normals();
        for face_cn in &cn {
            for &n in face_cn {
                assert!(n.is_finite(), "non-finite corner normal");
                assert!(
                    (n.len() - 1.0).abs() < 1e-6,
                    "non-unit corner normal len={}",
                    n.len()
                );
            }
        }

        let glb = write_glb_bytes(&m, true).expect("glb export");
        let (json, bin) = parse_glb(&glb);
        let prims = json["meshes"][0]["primitives"].as_array().unwrap();
        for prim in prims {
            let nrm_acc_i = prim["attributes"]["NORMAL"].as_u64().unwrap() as usize;
            let nrm_acc = &json["accessors"][nrm_acc_i];
            let bv = &json["bufferViews"][nrm_acc["bufferView"].as_u64().unwrap() as usize];
            let off = bv["byteOffset"].as_u64().unwrap() as usize;
            let cnt = nrm_acc["count"].as_u64().unwrap() as usize;
            for i in 0..cnt {
                let o = off + i * 12;
                let nx = f32::from_le_bytes(bin[o..o + 4].try_into().unwrap());
                let ny = f32::from_le_bytes(bin[o + 4..o + 8].try_into().unwrap());
                let nz = f32::from_le_bytes(bin[o + 8..o + 12].try_into().unwrap());
                let l2 = (nx as f64).powi(2) + (ny as f64).powi(2) + (nz as f64).powi(2);
                assert!(
                    (l2 - 1.0).abs() < 1e-4,
                    "GLB normal #{i} non-unit: [{nx},{ny},{nz}] len^2={l2}"
                );
            }
        }
    }
}

#[test]
fn test_glb_unconditional_welding_per_prim_compaction_and_u16_indices() {
    let mut a = make_cylinder(0.1, 1.0, 16, 1);
    a.assign_material(
        Material {
            name: "orange".into(),
            color: [0.92, 0.28, 0.08, 1.0],
            metallic: 0.2,
            roughness: 0.3,
            ..Default::default()
        },
        None,
    );
    let mut b = make_box(0.4, 0.4, 0.1, 2);
    b.translate(Vec3::new(0.0, 0.0, -0.55));
    b.assign_material(
        Material {
            name: "steel".into(),
            color: [0.58, 0.62, 0.67, 1.0],
            metallic: 0.85,
            roughness: 0.35,
            ..Default::default()
        },
        None,
    );
    // Explicitly test flat raw mesh (smooth_angle_deg = None, no UVs)
    a.smooth_angle_deg = None;
    a.weighted_normals = false;
    a.append_mesh(&b);
    assert!(a.smooth_angle_deg.is_none());

    let glb = write_glb_bytes(&a, true).expect("raw glb");
    let (json, _bin) = parse_glb(&glb);
    let prims = json["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(prims.len(), 2);

    // Distinct per-primitive vertex attribute accessors (no cross-material sharing)
    let pos0 = prims[0]["attributes"]["POSITION"].as_u64().unwrap();
    let pos1 = prims[1]["attributes"]["POSITION"].as_u64().unwrap();
    assert_ne!(pos0, pos1, "primitives must have compacted independent POSITION buffers");

    // Both primitives use u16 (5123) indices and weld vertices (< 3 * tris)
    for prim in prims {
        let idx_acc = &json["accessors"][prim["indices"].as_u64().unwrap() as usize];
        assert_eq!(idx_acc["componentType"].as_u64().unwrap(), 5123);
        let pos_cnt = json["accessors"][prim["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
            .as_u64()
            .unwrap();
        let idx_cnt = idx_acc["count"].as_u64().unwrap();
        assert!(pos_cnt < idx_cnt, "raw GLB vertices should be welded ({pos_cnt} vs {idx_cnt})");
    }

    // Scene GLB export also welds, compacts per-prim, and uses u16 indices
    let arc_a = Arc::new(a);
    let sglb = write_scene_glb_bytes(&[("prop", &arc_a, [0.0, 0.0, 0.0])], true).expect("scene glb");
    let (sjson, _) = parse_glb(&sglb);
    let sprims = sjson["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(sprims.len(), 2);
    assert_ne!(
        sprims[0]["attributes"]["POSITION"],
        sprims[1]["attributes"]["POSITION"]
    );
    assert_eq!(
        sjson["accessors"][sprims[0]["indices"].as_u64().unwrap() as usize]["componentType"],
        5123
    );

    // Round-trip import succeeds with u16 indices
    let rt = read_glb_bytes(&glb).expect("round-trip u16 glb");
    assert_eq!(rt.faces.len(), arc_a.triangulated().faces.len());
}

#[test]
fn test_uv_unwrap_deterministic_zero_inversions_and_elongated_packing() {
    // Build an 8m kinked tubular rail with stanchions (representative elongated prop)
    let pts = vec![
        Vec3::new(-4.0, 0.0, 0.85),
        Vec3::new(-1.5, 0.0, 0.85),
        Vec3::new(1.5, 0.0, 0.35),
        Vec3::new(4.0, 0.0, 0.35),
    ];
    let bar = forma_core::primitives::make_tube(&pts, 0.045, 16, false, 1).expect("tube");
    let mut post1 = make_cylinder(0.032, 0.85, 12, 2);
    post1.translate(Vec3::new(-3.4, 0.0, 0.445));
    let mut post2 = make_cylinder(0.032, 0.35, 12, 3);
    post2.translate(Vec3::new(3.4, 0.0, 0.195));
    let m1 = forma_core::boolean::boolean_op(&bar, &post1, forma_core::boolean::BoolOp::Union, None, 4)
        .expect("union 1");
    let base = forma_core::boolean::boolean_op(&m1, &post2, forma_core::boolean::BoolOp::Union, None, 5)
        .expect("union 2");

    let mut run1 = base.clone();
    let stats1 = unwrap_lscm(&mut run1, 45.0, 0.01).expect("unwrap run1");
    let mut run2 = base;
    let stats2 = unwrap_lscm(&mut run2, 45.0, 0.01).expect("unwrap run2");

    assert_eq!(stats1.charts, stats2.charts, "chart count must be deterministic");
    assert!((stats1.utilization - stats2.utilization).abs() < 1e-12);
    assert_eq!(stats1.inverted_tris, 0, "expected zero inverted UV tris");
    // Longest single indivisible quad on the middle ramp is 3.04m while total surface area is ~2.53 m^2,
    // so the theoretical square-atlas ceiling is 2.53 / 3.04^2 = 27.4%.
    assert!(
        stats1.utilization >= 0.25,
        "expected >=25% atlas utilization (near 27.4% theoretical ceiling), got {:.1}%",
        stats1.utilization * 100.0
    );
    // Byte-identical GLB output across runs
    let g1 = write_glb_bytes(&run1, true).unwrap();
    let g2 = write_glb_bytes(&run2, true).unwrap();
    assert_eq!(g1, g2, "unwrapped GLB must be byte-identical across runs");

    // Multi-segment elongated rail with baseplates reaches >40% utilization
    let seg_pts = vec![
        Vec3::new(-4.0, 0.0, 0.85),
        Vec3::new(-2.5, 0.0, 0.85),
        Vec3::new(-1.0, 0.0, 0.85),
        Vec3::new(0.5, 0.0, 0.60),
        Vec3::new(2.0, 0.0, 0.35),
        Vec3::new(4.0, 0.0, 0.35),
    ];
    let mut seg_rail = forma_core::primitives::make_tube(&seg_pts, 0.045, 16, false, 10).unwrap();
    for x in [-3.4, -1.5, 1.5, 3.4] {
        let mut plate = make_box(0.32, 0.42, 0.03, 11);
        plate.translate(Vec3::new(x, 0.0, 0.015));
        seg_rail.append_mesh(&plate);
    }
    let seg_stats = unwrap_lscm(&mut seg_rail, 45.0, 0.01).expect("unwrap seg_rail");
    assert_eq!(seg_stats.inverted_tris, 0);
    assert!(
        seg_stats.utilization >= 0.45,
        "expected >=45% utilization on segmented rail + plates, got {:.1}%",
        seg_stats.utilization * 100.0
    );
}

#[test]
fn test_renderer_per_view_tight_framing_on_elongated_prop() {
    // 20:1 aspect ratio beam (8.0m X, 0.4m Y, 0.4m Z)
    let beam = make_box(8.0, 0.4, 0.4, 1);
    let png = render_quad_png_bytes(&beam, 256).expect("quad png");
    assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut rendered: Vec<Vec<u8>> = Vec::new();
    for view in ["quad", "front", "back", "right", "left", "top", "iso"] {
        let bytes = render_view_png_bytes(&beam, 256, view).expect(view);
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(bytes.len() > 1500, "view '{view}' PNG too small ({} bytes)", bytes.len());
        rendered.push(bytes);
    }
    assert_ne!(rendered[1], rendered[3], "front and right views of 20:1 beam must differ");
    assert_ne!(rendered[1], rendered[6], "front and iso views of 20:1 beam must differ");
    let svg = render_blueprint_svg_string(&beam, "beam").expect("svg");
    assert!(svg.contains("8.000 m"));
    assert!(svg.contains("0.400 m"));
}

#[test]
fn test_sweep_and_prune_many_disjoint_shells_fast_and_accurate() {
    // 10 x 10 x 10 = 1,000 disjoint shells verified via sweep-and-prune broadphase.
    let mut grid = PolyMesh::new();
    let unit = make_box(0.5, 0.5, 0.5, 1);
    for ix in 0..10 {
        for iy in 0..10 {
            for iz in 0..10 {
                let mut c = unit.clone();
                c.translate(Vec3::new(ix as f64 * 1.0, iy as f64 * 1.0, iz as f64 * 1.0));
                grid.append_mesh(&c);
            }
        }
    }
    let t0 = Instant::now();
    let ov = has_overlapping_components(&grid);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(!ov, "disjoint 1,000-shell grid must not report overlap");
    let max_ms = if cfg!(debug_assertions) { 2000.0 } else { 250.0 };
    assert!(
        elapsed_ms < max_ms,
        "1,000-shell overlap check took too long: {elapsed_ms:.2} ms (limit {max_ms:.0} ms)"
    );

    // Inject one overlapping shell into the grid -> must return true
    let mut collider = make_box(0.6, 0.6, 0.6, 2);
    collider.translate(Vec3::new(4.2, 4.2, 4.2));
    grid.append_mesh(&collider);
    assert!(
        has_overlapping_components(&grid),
        "injected overlapping shell must be detected"
    );

    // Valid negative-volume inner cavity inside an outer shell -> must return false
    let mut hollow = make_box(2.0, 2.0, 2.0, 3);
    let mut cavity = make_box(1.0, 1.0, 1.0, 4);
    cavity.flip_winding();
    hollow.append_mesh(&cavity);
    assert!(
        !has_overlapping_components(&hollow),
        "valid negative-volume inner cavity must not trigger overlap"
    );
}

#[test]
fn test_glb_omits_unused_texcoord0_and_welds_smooth_vertices_without_45deg_splits() {
    use forma_core::primitives::{make_sphere, make_thread};
    use std::collections::HashSet;

    fn count_unique_pos_normal_pairs(mesh: &PolyMesh) -> usize {
        let cn = mesh.compute_corner_normals();
        let mut uniq: HashSet<([i64; 3], [i64; 3])> = HashSet::new();
        for (fi, f) in mesh.faces.iter().enumerate() {
            let raw_n = mesh.face_normal(fi);
            for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                let va = mesh.verts[f.verts[ca]];
                let vb = mesh.verts[f.verts[cb]];
                let vc = mesh.verts[f.verts[cc]];
                let tri_n = (vb - va).cross(vc - va).normalized();
                let fb = if tri_n.len_sq() > 1e-18 { tri_n } else { raw_n };
                for ci in [ca, cb, cc] {
                    let v = mesh.verts[f.verts[ci]];
                    let p = [v.x as f32, v.z as f32, (-v.y) as f32];
                    let raw = cn[fi][ci];
                    let n_raw = [raw.x as f32, raw.z as f32, (-raw.y) as f32];
                    let n = if n_raw.iter().all(|x| x.is_finite()) {
                        let l = ((n_raw[0] as f64).powi(2)
                            + (n_raw[1] as f64).powi(2)
                            + (n_raw[2] as f64).powi(2))
                        .sqrt();
                        if l > 1e-6 {
                            [(n_raw[0] as f64 / l) as f32, (n_raw[1] as f64 / l) as f32, (n_raw[2] as f64 / l) as f32]
                        } else {
                            [fb.x as f32, fb.z as f32, (-fb.y) as f32]
                        }
                    } else {
                        [fb.x as f32, fb.z as f32, (-fb.y) as f32]
                    };
                    uniq.insert((
                        [
                            (p[0] as f64 * 1e6).round() as i64,
                            (p[1] as f64 * 1e6).round() as i64,
                            (p[2] as f64 * 1e6).round() as i64,
                        ],
                        [
                            (n[0] as f64 * 1e4).round() as i64,
                            (n[1] as f64 * 1e4).round() as i64,
                            (n[2] as f64 * 1e4).round() as i64,
                        ],
                    ));
                }
            }
        }
        uniq.len()
    }

    // 1. Smooth sphere & smooth thread (crosses 45° normal octant boundaries repeatedly)
    let mut sphere = make_sphere(1.0, 32, 16, 1);
    sphere.smooth_angle_deg = Some(60.0);
    sphere.weighted_normals = true;

    let mut thread = make_thread(0.12, 0.25, 0.15, 6.0, 32, 2).unwrap();
    thread.smooth_angle_deg = Some(180.0);
    thread.weighted_normals = true;

    for (label, mesh) in [("sphere", &sphere), ("thread", &thread)] {
        let expected_verts = count_unique_pos_normal_pairs(mesh);
        let glb = write_glb_bytes(mesh, true).expect("glb export");
        let (json, _bin) = parse_glb(&glb);
        let prim = &json["meshes"][0]["primitives"][0];
        let attrs = prim["attributes"].as_object().unwrap();
        assert!(attrs.get("TEXCOORD_0").is_none(), "{label}: untextured GLB must omit TEXCOORD_0");
        assert!(attrs.contains_key("POSITION") && attrs.contains_key("NORMAL"));
        let pos_cnt = json["accessors"][attrs["POSITION"].as_u64().unwrap() as usize]["count"]
            .as_u64()
            .unwrap() as usize;
        assert_eq!(
            pos_cnt, expected_verts,
            "{label}: UV-less GLB should weld strictly on (POSITION, NORMAL) ({pos_cnt} != {expected_verts})"
        );
        let rt = read_glb_bytes(&glb).expect("round-trip untextured glb");
        assert_eq!(rt.faces.len(), mesh.triangulated().faces.len());
    }

    // 2. Scene GLB export also omits TEXCOORD_0 when untextured and preserves it when unwrapped
    let arc_sphere = Arc::new(sphere);
    let mut unwrapped_box = make_box(1.0, 1.0, 1.0, 3);
    unwrap_lscm(&mut unwrapped_box, 45.0, 0.01).expect("unwrap box");
    let arc_box = Arc::new(unwrapped_box);

    let sglb = write_scene_glb_bytes(
        &[("smooth_sphere", &arc_sphere, [0.0, 0.0, 0.0]), ("uv_box", &arc_box, [3.0, 0.0, 0.0])],
        true,
    )
    .expect("scene glb");
    let (sjson, _) = parse_glb(&sglb);
    let sphere_prim = &sjson["meshes"][0]["primitives"][0]["attributes"];
    let box_prim = &sjson["meshes"][1]["primitives"][0]["attributes"];
    assert!(sphere_prim.get("TEXCOORD_0").is_none(), "untextured scene mesh must omit TEXCOORD_0");
    assert!(box_prim.get("TEXCOORD_0").is_some(), "unwrapped scene mesh must keep TEXCOORD_0");

    // 3. Mixed partial-UV primitive group still emits a valid TEXCOORD_0 accessor matching POSITION count
    let mut mixed = make_box(1.0, 1.0, 1.0, 4);
    mixed.faces[0].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mglb = write_glb_bytes(&mixed, true).expect("mixed uv glb");
    let (mjson, _) = parse_glb(&mglb);
    let mattrs = &mjson["meshes"][0]["primitives"][0]["attributes"];
    let mpos = mjson["accessors"][mattrs["POSITION"].as_u64().unwrap() as usize]["count"].as_u64().unwrap();
    let muv = mjson["accessors"][mattrs["TEXCOORD_0"].as_u64().unwrap() as usize]["count"].as_u64().unwrap();
    assert_eq!(mpos, muv, "mixed-UV primitive TEXCOORD_0 count must match POSITION count");
}

#[test]
fn test_auto_smooth_default_propagation_and_smooth_render() {
    use forma_core::boolean::{boolean_op, BoolOp};
    use forma_core::mesh::DEFAULT_SMOOTH_ANGLE_DEG;
    use forma_core::ops::{decimate_mesh, subsurf_catmull_clark_creased};
    use forma_core::primitives::make_sphere;
    use forma_core::render::render_view_png_bytes;

    // 1. Primitives default to 35° weighted auto-smooth
    let sphere = make_sphere(1.0, 24, 16, 1);
    assert_eq!(sphere.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(sphere.weighted_normals);

    let mut flat_sphere = sphere.clone();
    flat_sphere.smooth_angle_deg = None;
    flat_sphere.weighted_normals = false;

    let smooth_glb = write_glb_bytes(&sphere, true).expect("smooth glb");
    let flat_glb = write_glb_bytes(&flat_sphere, true).expect("flat glb");
    let (sjson, _) = parse_glb(&smooth_glb);
    let (fjson, _) = parse_glb(&flat_glb);
    let smooth_v = sjson["accessors"][sjson["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
        .as_u64()
        .unwrap();
    let flat_v = fjson["accessors"][fjson["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
        .as_u64()
        .unwrap();
    assert!(
        smooth_v * 2 < flat_v,
        "default auto-smooth sphere should weld far fewer GLB vertices than flat ({smooth_v} vs {flat_v})"
    );
    assert!(smooth_glb.len() < flat_glb.len());

    // 2. Sharp 90° box and 60° hex prism remain razor-sharp flat under 35° auto-smooth
    for sharp_mesh in [make_box(2.0, 2.0, 2.0, 2), make_cylinder(1.0, 2.0, 6, 3)] {
        let cn = sharp_mesh.compute_corner_normals();
        for (fi, face_cn) in cn.iter().enumerate() {
            let fnrm = sharp_mesh.face_normal(fi).normalized();
            for &n in face_cn {
                assert!(n.dot(fnrm) > 0.9999);
            }
        }
    }

    // 3. Smooth settings propagate across boolean, subsurf, and decimate
    let hole = make_cylinder(0.4, 3.0, 24, 4);
    let cut_res = boolean_op(&sphere, &hole, BoolOp::Difference, Some("hole"), 5).unwrap();
    assert_eq!(cut_res.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(cut_res.weighted_normals);

    let sub = subsurf_catmull_clark_creased(&make_box(1.0, 1.0, 1.0, 6), 1, Some(35.0), 7);
    assert_eq!(sub.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(sub.weighted_normals);

    let dec = decimate_mesh(&sphere, 0.6, None, 8).unwrap();
    assert_eq!(dec.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(dec.weighted_normals);

    let flat_cut = boolean_op(&flat_sphere, &hole, BoolOp::Difference, Some("hole"), 9).unwrap();
    assert!(flat_cut.smooth_angle_deg.is_none());

    // 4. Studio renderer visibly distinguishes smooth Gouraud shading from flat shading
    let smooth_png = render_view_png_bytes(&sphere, 256, "iso").expect("smooth png");
    let flat_png = render_view_png_bytes(&flat_sphere, 256, "iso").expect("flat png");
    assert!(smooth_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_ne!(smooth_png, flat_png);
}

#[test]
fn test_concave_loft_alignment_hollow_loft_and_3d_sheet() {
    use forma_core::boolean::has_self_intersections;
    use forma_core::invariants::MeshInvariants;
    use forma_core::primitives::{make_loft_ext, make_sheet};

    let c_profile = |dx: f64, dy: f64, scale: f64, rot_idx: usize| -> Vec<(f64, f64)> {
        let mut pts = vec![
            (1.0, 0.2),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, -0.2),
            (0.4, -0.2),
            (0.4, -0.6),
            (-0.4, -0.6),
            (-0.4, 0.6),
            (0.4, 0.6),
            (0.4, 0.2),
        ];
        for p in &mut pts {
            p.0 = p.0 * scale + dx;
            p.1 = p.1 * scale + dy;
        }
        let len = pts.len();
        pts.rotate_left(rot_idx % len);
        pts
    };

    let secs = vec![
        (0.0, c_profile(0.0, 0.0, 1.0, 0)),
        (1.0, c_profile(0.35, -0.2, 0.9, 5)),
        (2.0, c_profile(0.7, -0.4, 0.8, 9)),
    ];
    let solid_c = make_loft_ext(&secs, 48, 0.0, true, 1).expect("concave solid loft");
    let inv_c = MeshInvariants::compute(&solid_c);
    assert!(inv_c.watertight && inv_c.non_manifold_edges == 0 && inv_c.boundary_edges == 0);
    assert_eq!(inv_c.genus, 0);
    assert!(inv_c.signed_volume > 2.0);
    assert!(!has_self_intersections(&solid_c));

    let pleated_ring = |r_base: f64, amp: f64, n: usize| -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
                let r = r_base + amp * (6.0 * a).sin();
                (r * a.cos(), r * a.sin())
            })
            .collect()
    };
    let mantle_secs = vec![
        (0.0, pleated_ring(0.75, 0.07, 48)),
        (0.5, pleated_ring(0.52, 0.04, 48)),
        (1.0, pleated_ring(0.28, 0.01, 48)),
    ];
    let mantle = make_loft_ext(&mantle_secs, 48, 0.035, true, 2).expect("hollow loft mantle");
    let inv_m = MeshInvariants::compute(&mantle);
    assert!(inv_m.watertight && inv_m.non_manifold_edges == 0 && inv_m.boundary_edges == 0);
    assert_eq!(inv_m.genus, 1);
    assert!(inv_m.signed_volume > 0.0);
    assert!(!has_self_intersections(&mantle));

    let open_grid: Vec<Vec<Vec3>> = (0..10)
        .map(|r| {
            let v = (r as f64) / 9.0 * 2.0 - 1.0;
            (0..12)
                .map(|c| {
                    let u = (c as f64) / 11.0 * 2.0 - 1.0;
                    let z = 0.25 * (u * u - v * v) + 0.08 * (3.0 * u).sin();
                    Vec3::new(u, v, z)
                })
                .collect()
        })
        .collect();
    let canopy = make_sheet(&open_grid, 0.03, false, 3).expect("open 3D sheet");
    let inv_canopy = MeshInvariants::compute(&canopy);
    assert!(inv_canopy.watertight && inv_canopy.non_manifold_edges == 0 && inv_canopy.boundary_edges == 0);
    assert_eq!(inv_canopy.genus, 0);
    assert!(inv_canopy.signed_volume > 0.0);
    assert!(!has_self_intersections(&canopy));

    let poncho_grid: Vec<Vec<Vec3>> = (0..9)
        .map(|r| {
            let t = (r as f64) / 8.0;
            let r_base = 0.65 * (1.0 - t) + 0.20 * t;
            let z_base = 0.72 * t;
            (0..28)
                .map(|c| {
                    let a = 2.0 * std::f64::consts::PI * (c as f64) / 28.0;
                    let pleat = (1.0 - t) * 0.045 * (5.0 * a).sin();
                    let dip = (1.0 - t) * (-0.14 * a.cos().abs());
                    let rad = r_base + pleat;
                    Vec3::new(rad * a.cos(), rad * a.sin(), z_base + dip)
                })
                .collect()
        })
        .collect();
    let poncho = make_sheet(&poncho_grid, 0.025, true, 4).expect("wrapped 3D poncho sheet");
    let inv_p = MeshInvariants::compute(&poncho);
    assert!(inv_p.watertight && inv_p.non_manifold_edges == 0 && inv_p.boundary_edges == 0);
    assert_eq!(inv_p.genus, 1);
    assert!(inv_p.signed_volume > 0.0);
    assert!(!has_self_intersections(&poncho));
}
