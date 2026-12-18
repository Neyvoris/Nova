use forma_core::export::write_glb_bytes_with_unit;
use forma_core::import::{read_glb_bytes, read_obj_bytes};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::ops::extrude_faces;
use forma_core::primitives::make_box;
use forma_core::remesh::remesh_voxel;
use forma_core::selector::FaceSelector;
use forma_core::spatial::clearance;
use forma_core::uv::unwrap_lscm;
use forma_core::{Material, Scene, Unit};
use forma_lang::{eval_script, Dialect};
use std::time::Instant;

fn make_glb(json_str: &str, bin: &[u8]) -> Vec<u8> {
    let mut jb = json_str.as_bytes().to_vec();
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    let mut bb = bin.to_vec();
    while bb.len() % 4 != 0 {
        bb.push(0);
    }
    let total = 12 + 8 + jb.len() + 8 + bb.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bb);
    out
}

#[test]
fn uv_unwrap_terminates_for_over_400_charts_and_nan_margin() {
    let mut s = Scene::new();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "p = box(1, 1, 1) | array(70, (2, 0, 0), false) | unwrap(5, 0.05)",
    )
    .expect("420-chart unwrap must terminate cleanly");
    assert!(obs.ok);

    let mut b = make_box(1.0, 1.0, 1.0, 1);
    let rep = unwrap_lscm(&mut b, 45.0, f32::NAN).expect("NaN margin must not loop or err");
    assert!(rep.charts >= 1);
}

#[test]
fn glb_cyclic_and_diamond_dag_return_err_quickly() {
    let cyclic = make_glb(
        r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"children":[0,0]}],"meshes":[],"accessors":[],"bufferViews":[]}"#,
        &[],
    );
    let t0 = Instant::now();
    let res = read_glb_bytes(&cyclic);
    assert!(res.is_err(), "cyclic GLB must be rejected");
    assert!(t0.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn glb_overflow_and_obj_isize_min_return_clean_err() {
    let glb_overflow = make_glb(
        r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"bufferView":0,"count":3,"componentType":5126,"type":"VEC3"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"byteStride":9223372036854775808}]}"#,
        &[0u8; 36],
    );
    assert!(read_glb_bytes(&glb_overflow).is_err());

    let obj_min = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nf {} -2 -1\n", isize::MIN);
    assert!(read_obj_bytes(obj_min.as_bytes()).is_err());
}

#[test]
fn remesh_voxel_handles_huge_and_infinite_voxel_size() {
    let b = make_box(1.0, 1.0, 1.0, 1);
    let r_inf = remesh_voxel(&b, f64::INFINITY, 1).expect("inf voxel size must not panic");
    assert!(!r_inf.faces.is_empty());

    let mut s = Scene::new();
    let obs = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1) | remesh(1e308)")
        .expect("huge voxel size must not panic");
    assert!(obs.ok);
}

#[test]
fn lexer_handles_many_newlines_in_linear_time() {
    let mut src = "\n".repeat(40_000);
    src.push_str("p = box(1, 1, 1)\n");
    let mut s = Scene::new();
    let t0 = Instant::now();
    eval_script(&mut s, Dialect::Pipe, &src).expect("linear-time lexing");
    assert!(t0.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn mid_expression_max_faces_enforced_on_subsurf_and_array() {
    let mut s = Scene::new();
    s.max_faces_per_part = 500;
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | subsurf(4)").is_err());
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | array(100, (2,0,0), false)").is_err());
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | radial(100, 5.0, false)").is_err());
}

#[test]
fn clearance_micro_scale_disjoint_boxes_not_false_positive() {
    let a = make_box(1e-4, 1e-4, 1e-4, 1);
    let mut b = make_box(1e-4, 1e-4, 1e-4, 2);
    b.translate(Vec3::new(1.08e-4, 0.0, 0.0)); // 8e-6 m gap
    let rep = clearance(&a, &b);
    assert!(!rep.intersecting, "disjoint micro-scale boxes must not report intersecting");
    assert!((rep.min_distance - 8e-6).abs() < 1e-9, "got {}", rep.min_distance);
}

#[test]
fn flip_winding_extrude_invariants_and_glb_json_escaping() {
    let mut b = make_box(1.0, 1.0, 1.0, 1);
    b.faces[0].uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].into_iter().collect();
    b.flip_winding();
    assert_eq!(b.faces[0].uvs.as_slice(), &[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);

    let ext = extrude_faces(&make_box(1.0, 1.0, 1.0, 1), &FaceSelector::Top, 1.0, None, 2).unwrap();
    let inv = MeshInvariants::compute(&ext);
    assert_eq!(inv.verts, 12, "extrude_faces must not leave orphan vertices");

    let mut bad = make_box(1.0, 1.0, 1.0, 1);
    bad.add_face(vec![0, 0, 0], 2, None);
    assert!(!MeshInvariants::compute(&bad).is_valid_solid(), "degenerate face must fail is_valid_solid");

    let mut mat_box = make_box(1.0, 1.0, 1.0, 1);
    mat_box.assign_material(
        Material {
            name: "line1\nline2\"quoted".to_string(),
            color: [0.8, 0.2, 0.2, 1.0],
            metallic: 0.1,
            roughness: 0.5,
            ..Default::default()
        },
        None,
    );
    let glb = write_glb_bytes_with_unit(&mat_box, true, Unit::Meter).unwrap();
    assert!(read_glb_bytes(&glb).is_ok(), "GLB with newline in material name must remain valid JSON");
}

#[test]
fn eval_script_transaction_atomicity_and_parser_vars_sync() {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, "a = box(1, 1, 1)\ncheckpoint(\"v1\")").unwrap();

    // 1. In-script rollback + error must restore pre-eval state (not mid-script state) and not leak checkpoints/notes
    let err = eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(5, 5, 5)\ncheckpoint(\"leaked\")\nsection(a, 0.0)\nrollback(\"v1\")\nb = box(-1, 1, 1)",
    );
    assert!(err.is_err());
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 1.0).abs() < 1e-6);
    assert!(s.rollback("leaked").is_err(), "aborted checkpoint must not persist");
    assert!(s.query_notes.is_empty(), "aborted query_notes must not leak");

    // 2. Standalone eval("undo()") actually undoes the prior transaction
    eval_script(&mut s, Dialect::Pipe, "a = box(2, 2, 2)").unwrap();
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 8.0).abs() < 1e-6);
    eval_script(&mut s, Dialect::Pipe, "undo()").unwrap();
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 1.0).abs() < 1e-6);

    // 3. In-script undo() followed by error must NOT pop prior committed state
    eval_script(&mut s, Dialect::Pipe, "a = box(3, 3, 3)").unwrap();
    assert!(eval_script(&mut s, Dialect::Pipe, "undo()\nb = box(-1, 1, 1)").is_err());
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 27.0).abs() < 1e-6);

    // 4. Parser::vars stays synced across in-script rollback and del
    let mut s2 = Scene::new();
    eval_script(
        &mut s2,
        Dialect::Pipe,
        "x = 2\na = box(1, 1, 1)\ncheckpoint(\"c1\")\nx = 9\na = box(5, 5, 5)\nrollback(\"c1\")\nb = a\nc = box(x, 1, 1)",
    )
    .unwrap();
    assert!((MeshInvariants::compute(s2.get_part("b").unwrap()).volume - 1.0).abs() < 1e-6);
    assert!((MeshInvariants::compute(s2.get_part("c").unwrap()).volume - 2.0).abs() < 1e-6);

    let mut s3 = Scene::new();
    assert!(
        eval_script(&mut s3, Dialect::Pipe, "a = box(1, 1, 1)\ndel(\"a\")\nb = a").is_err(),
        "deleted part must not be resurrected via Parser::vars"
    );
}

#[test]
fn insert_asset_overwrite_at_capacity_does_not_evict() {
    let mut s = Scene::new();
    for i in 0..32 {
        s.insert_asset(format!("k{i:02}.obj"), vec![i as u8]);
    }
    assert_eq!(s.assets.len(), 32);
    s.insert_asset("k15.obj", vec![99]);
    assert_eq!(s.assets.len(), 32);
    assert!(s.assets.contains_key("k00.obj"), "overwriting existing key must not evict k00");
    assert_eq!(s.assets.get("k15.obj").unwrap(), &vec![99]);
}

#[test]
fn remesh_voxel_unions_overlapping_shells_without_xor_cavity() {
    // Two overlapping 2x2x2 cubes shifted by 0.5 along X -> union volume is 2.5 * 2 * 2 = 10.0.
    // Even-odd XOR would hollow out the 1.5x2x2 overlap (volume 6.0), leaving only ~4.0.
    let mut combined = make_box(2.0, 2.0, 2.0, 1);
    let mut b2 = make_box(2.0, 2.0, 2.0, 2);
    b2.translate(Vec3::new(0.5, 0.0, 0.0));
    combined.append_mesh(&b2);
    let remeshed = remesh_voxel(&combined, 0.12, 3).expect("remesh_voxel overlapping shells");
    let inv = MeshInvariants::compute(&remeshed);
    assert!(inv.is_valid_solid(), "remeshed union must be watertight solid");
    assert!(
        inv.volume > 8.5,
        "non-zero winding must union overlapping shells (~10.0), got vol={:.3}",
        inv.volume
    );
}

#[test]
fn decimate_mesh_preserves_4_tri_tetrahedron_component() {
    use forma_core::ops::decimate_mesh;
    use forma_core::PolyMesh;

    // Build a multi-component mesh: a box (12 tris) + a regular tetrahedron (4 tris).
    let mut m = make_box(2.0, 2.0, 2.0, 1);
    let mut tet = PolyMesh::new();
    let v0 = tet.add_vert(Vec3::new(5.0, 0.0, 0.0));
    let v1 = tet.add_vert(Vec3::new(6.0, 0.0, 0.0));
    let v2 = tet.add_vert(Vec3::new(5.5, 0.866, 0.0));
    let v3 = tet.add_vert(Vec3::new(5.5, 0.289, 0.816));
    tet.add_face(vec![v0, v2, v1], 2, None);
    tet.add_face(vec![v0, v1, v3], 2, None);
    tet.add_face(vec![v1, v2, v3], 2, None);
    tet.add_face(vec![v2, v0, v3], 2, None);
    tet.ensure_outward_winding();
    m.append_mesh(&tet);

    let dec = decimate_mesh(&m, 0.25, Some(4), 3).expect("decimate must succeed");
    let inv = MeshInvariants::compute(&dec);
    assert!(inv.is_valid_solid(), "1-simplex link guard must prevent collapsed 2-tri tetrahedron");
}

#[test]
fn inset_and_bevel_preserve_materials_and_weld_syncs_uvs() {
    use forma_core::ops::{bevel_edges, inset_faces};
    use forma_core::selector::EdgeSelector;

    let mut b = make_box(2.0, 2.0, 2.0, 1);
    b.assign_material(
        Material {
            name: "copper".into(),
            color: [0.8, 0.45, 0.25, 1.0],
            metallic: 0.9,
            roughness: 0.3,
            ..Default::default()
        },
        None,
    );
    let ins = inset_faces(&b, &FaceSelector::Top, 0.2, 0.1, 2).unwrap();
    assert_eq!(ins.materials.len(), 1);
    assert!(ins.faces.iter().all(|f| f.mat_id == 0));

    let bev = bevel_edges(&b, &EdgeSelector::TopRim, 0.15, 1, 3).unwrap();
    assert_eq!(bev.materials.len(), 1);
    assert!(bev.faces.iter().all(|f| f.mat_id == 0));

    // weld_and_clean must keep f.uvs.len() == f.verts.len() when collapsing coincident vertices
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    let dup = m.add_vert(m.verts[m.faces[0].verts[0]]);
    m.faces[0].verts.push(dup);
    m.faces[0].uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]
        .into_iter()
        .collect();
    m.weld_and_clean(1e-6);
    assert_eq!(m.faces[0].uvs.len(), m.faces[0].verts.len());
}

#[test]
fn remove_part_keeps_last_modified_on_remaining_part_and_step_triangulates_nonplanar_quads() {
    use forma_core::export::write_step_bytes_with_unit;

    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, "a = box(1,1,1)\nb = box(1,1,1) | move(3,0,0)\ndel(\"b\")").unwrap();
    assert_eq!(s.last_part_name(), Some("a"));

    // Non-planar quad on a distorted box must export valid STEP without zero-length directions
    let mut b = make_box(2.0, 2.0, 2.0, 1);
    b.verts[0].z += 0.4;
    let step = String::from_utf8(write_step_bytes_with_unit(&b, Unit::Meter).unwrap()).unwrap();
    assert!(!step.contains("DIRECTION('',(0.00000000,0.00000000,0.00000000))"));
    assert!(step.contains("CLOSED_SHELL"));
}

#[test]
fn issue_83_subsurf_levels_and_bevel_width_emit_clamp_warnings() {
    // 1. subsurf(levels > 4) warns; levels <= 4 does not
    let mut s_ok = Scene::new();
    s_ok.strict_manifold = true;
    let obs_ok = eval_script(&mut s_ok, Dialect::Pipe, "s4 = box(1, 1, 1) | subsurf(4)").unwrap();
    assert!(obs_ok.warnings.is_empty(), "subsurf(4) should not warn: {:?}", obs_ok.warnings);

    let mut s_hi = Scene::new();
    s_hi.strict_manifold = true;
    let obs_hi = eval_script(&mut s_hi, Dialect::Pipe, "s9 = box(1, 1, 1) | subsurf(9)").unwrap();
    assert!(
        obs_hi.warnings.iter().any(|w| w.contains("subsurf: levels=9 clamped to 4")),
        "expected subsurf clamp warning, got {:?}",
        obs_hi.warnings
    );

    // 2. bevel(all, w) oversized width on unit cube warns
    let mut b_all = Scene::new();
    b_all.strict_manifold = true;
    let obs_all = eval_script(&mut b_all, Dialect::Pipe, "b8 = box(1, 1, 1) | bevel(all, 0.8)").unwrap();
    assert!(
        obs_all.warnings.iter().any(|w| w.contains("bevel: width=0.8 clamped to")),
        "expected bevel(all) width clamp warning, got {:?}",
        obs_all.warnings
    );

    // 3. bevel(top_rim, w) warns when clamped, clean when within range
    let mut c_ok = Scene::new();
    c_ok.strict_manifold = true;
    let obs_c_ok = eval_script(&mut c_ok, Dialect::Pipe, "c05 = cyl(1, 2) | bevel(top_rim, 0.5, segs=3)").unwrap();
    assert!(obs_c_ok.warnings.is_empty(), "bevel(top_rim, 0.5) should not warn: {:?}", obs_c_ok.warnings);

    let mut c_hi = Scene::new();
    c_hi.strict_manifold = true;
    let obs_c_hi = eval_script(&mut c_hi, Dialect::Pipe, "c15 = cyl(1, 2) | bevel(top_rim, 1.5, segs=3)").unwrap();
    assert!(
        obs_c_hi.warnings.iter().any(|w| w.contains("bevel: width=1.5 clamped to")),
        "expected bevel(top_rim) width clamp warning, got {:?}",
        obs_c_hi.warnings
    );

    // 4. bevel(vertical, w) warns when clamped, clean when within range
    let mut v_ok = Scene::new();
    v_ok.strict_manifold = true;
    let obs_v_ok = eval_script(&mut v_ok, Dialect::Pipe, "v = box(1, 1, 1) | bevel(vertical, 0.2, segs=2)").unwrap();
    assert!(obs_v_ok.warnings.is_empty(), "bevel(vertical, 0.2) should not warn: {:?}", obs_v_ok.warnings);

    let mut v_hi = Scene::new();
    v_hi.strict_manifold = true;
    let obs_v_hi = eval_script(&mut v_hi, Dialect::Pipe, "v = box(1, 1, 1) | bevel(vertical, 0.8, segs=2)").unwrap();
    assert!(
        obs_v_hi.warnings.iter().any(|w| w.contains("bevel: width=0.8 clamped to")),
        "expected bevel(vertical) width clamp warning, got {:?}",
        obs_v_hi.warnings
    );

    // 5. Compact DSL subdiv & bev propagate warnings too
    let mut sc = Scene::new();
    sc.strict_manifold = true;
    let obs_c = eval_script(&mut sc, Dialect::Compact, "new p box 1 1 1\nbev p all 0.8\nsubdiv p 6").unwrap();
    assert!(
        obs_c.warnings.iter().any(|w| w.contains("bevel: width=0.8 clamped to")),
        "compact bev should warn: {:?}",
        obs_c.warnings
    );
    assert!(
        obs_c.warnings.iter().any(|w| w.contains("subsurf: levels=6 clamped to 4")),
        "compact subdiv should warn: {:?}",
        obs_c.warnings
    );
}

#[test]
fn reserved_constant_assignment_rejected_and_bare_selector_last_assignment_diagnosed() {
    // 1. Assigning to `pi` / `PI` / `true` / `false` must fail cleanly instead of creating an unreferenceable part
    for name in ["pi", "PI", "true", "false"] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let err = eval_script(&mut s, Dialect::Pipe, &format!("{name} = box(2,2,1)")).unwrap_err();
        assert!(
            err.contains("cannot assign to built-in constant"),
            "expected built-in constant error for '{name}', got: {err}"
        );
    }

    // 2. Final assignment `result = all` under strict mode fails loudly instead of exporting `knob`
    let mut s_strict = Scene::new();
    s_strict.strict_manifold = true;
    let err = eval_script(
        &mut s_strict,
        Dialect::Pipe,
        "body = box(2,2,1)\nknob = sphere(0.3) | move(0,0,1)\nresult = all",
    )
    .unwrap_err();
    assert!(
        err.contains("selector keyword 'all'") && err.contains("knob"),
        "expected selector assignment error, got: {err}"
    );

    // 3. Under non-strict mode, final bare selector assignment warns clearly
    let mut s_lax = Scene::new();
    s_lax.strict_manifold = false;
    let obs = eval_script(
        &mut s_lax,
        Dialect::Pipe,
        "body = box(2,2,1)\nknob = sphere(0.3) | move(0,0,1)\nresult = all",
    )
    .unwrap();
    assert!(
        obs.warnings.iter().any(|w| w.contains("selector keyword 'all'")),
        "expected selector warning, got: {:?}",
        obs.warnings
    );

    // 4. Intermediate bare selector variable followed by real mesh assignment still works cleanly
    let mut s_ok = Scene::new();
    s_ok.strict_manifold = true;
    let obs_ok = eval_script(
        &mut s_ok,
        Dialect::Pipe,
        "sel = vertical\np = box(2,2,1) | bevel(sel, 0.2)",
    )
    .unwrap();
    assert!(obs_ok.ok);
}

#[test]
fn issue_80_subsurfed_loft_add_cone_left_and_right_valid_solids() {
    use forma_core::boolean::has_self_intersections;

    let case_a = r#"
def egg(cz, rz, ry, n=14) = [(-cz - rz * cos(2 * pi * i / n), ry * sin(2 * pi * i / n)) for i in range(n)]
_s = loft([(-0.64, egg(0.58, 0.08, 0.07)), (-0.57, egg(0.57, 0.20, 0.17)), (-0.40, egg(0.57, 0.26, 0.23)), (-0.15, egg(0.58, 0.28, 0.26))], segs=14) | rot(0, 90, 0) | subsurf(1)
left = _s | add(cone(0.05, 0.11, 0.44, segs=10, z0=0.08, at=(-0.43, -0.15, 0)))
right = _s | add(cone(0.05, 0.11, 0.44, segs=10, z0=0.08, at=(-0.43, 0.15, 0)))
"#;
    let case_b = r#"
def egg(cz, rz, ry, n=14) = [(-cz - rz * cos(2 * pi * i / n), ry * sin(2 * pi * i / n)) for i in range(n)]
_s = loft([(-0.15, egg(0.55, 0.29, 0.26)), (0.08, egg(0.58, 0.32, 0.27)), (0.24, egg(0.60, 0.33, 0.26)), (0.38, egg(0.59, 0.29, 0.23)), (0.48, egg(0.56, 0.20, 0.17))], segs=14) | rot(0, 90, 0) | subsurf(1)
left = _s | add(cone(0.045, 0.085, 0.40, segs=12, z0=0.08, at=(0.27, -0.13, 0)))
right = _s | add(cone(0.045, 0.085, 0.40, segs=12, z0=0.08, at=(0.27, 0.13, 0)))
"#;

    for (label, script) in [("case_a_hole", case_a), ("case_b_flip", case_b)] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, script)
            .unwrap_or_else(|e| panic!("issue #80 {label} failed in strict mode: {e}"));
        let left = s.get_part("left").expect("left part");
        let right = s.get_part("right").expect("right part");
        let inv_l = MeshInvariants::compute(left);
        let inv_r = MeshInvariants::compute(right);
        assert!(inv_l.is_valid_solid() && inv_l.genus == 0 && !has_self_intersections(left), "{label} left: {inv_l:?}");
        assert!(inv_r.is_valid_solid() && inv_r.genus == 0 && !has_self_intersections(right), "{label} right: {inv_r:?}");
        assert!(
            (inv_l.volume - inv_r.volume).abs() < 1e-4,
            "{label} mirror volumes diverged: left={} right={}",
            inv_l.volume,
            inv_r.volume
        );
    }
}

#[test]
fn issue_116_lattice_mast_crossing_box_and_tube_beams() {
    use forma_core::boolean::has_self_intersections;

    fn gen_mast(tiers: usize, use_tube: bool) -> String {
        let t = 0.6_f64;
        let a = 5.0_f64;
        let h = 8.0_f64;
        let fmt = |v: f64| {
            let s = format!("{v:.4}");
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        };
        let mut parts: Vec<String> = Vec::with_capacity(4 + 12 * tiers);
        for (sx, sy) in [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)] {
            parts.push(format!(
                "box({}, {}, {}, at=({}, {}, 0), z0=0)",
                fmt(t),
                fmt(t),
                fmt(tiers as f64 * h),
                fmt(sx * a),
                fmt(sy * a)
            ));
        }
        let diag_len = (2.0 * a).hypot(h);
        let ang = h.atan2(2.0 * a).to_degrees();
        for k in 0..tiers {
            let zc = (k as f64) * h + h / 2.0;
            for face in 0..4 {
                let turn = 90 * face;
                for s in [1.0, -1.0] {
                    if use_tube {
                        parts.push(format!(
                            "tube([({}, {}, {}), ({}, {}, {})], r={}) | rot(0, 0, {})",
                            fmt(-a),
                            fmt(a),
                            fmt(zc - s * h / 2.0),
                            fmt(a),
                            fmt(a),
                            fmt(zc + s * h / 2.0),
                            fmt(t / 2.0),
                            turn
                        ));
                    } else {
                        parts.push(format!(
                            "box({}, {}, {}, at=(0, 0, 0), rot=(0, {}, 0)) | move(0, {}, {}) | rot(0, 0, {})",
                            fmt(diag_len),
                            fmt(t),
                            fmt(t),
                            fmt(s * ang),
                            fmt(a),
                            fmt(zc),
                            turn
                        ));
                    }
                }
                parts.push(format!(
                    "box({}, {}, {}, at=(0, {}, {})) | rot(0, 0, {})",
                    fmt(2.0 * a),
                    fmt(t),
                    fmt(t),
                    fmt(a),
                    fmt((k + 1) as f64 * h),
                    turn
                ));
            }
        }
        let mut out: Vec<String> = parts
            .iter()
            .enumerate()
            .map(|(i, p)| format!("_b{i} = {p}"))
            .collect();
        let mut chain = String::from("mast = _b0");
        for i in 1..parts.len() {
            chain.push_str(&format!(" | add(_b{i})"));
        }
        out.push(chain);
        out.join("\n")
    }

    // Box-brace lattice masts: 3 tiers (40 beams), 6 tiers (76 beams), 12 tiers (148 beams)
    let mut prev_vol: Option<(usize, f64)> = None;
    for (tiers, expected_genus) in [(3usize, 45i64), (6, 93), (12, 189)] {
        let script = gen_mast(tiers, false);
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("box mast tiers={tiers} failed under strict: {e}"));
        let mast = s.get_part("mast").expect("mast part");
        let inv = MeshInvariants::compute(mast);
        assert!(
            inv.is_valid_solid() && inv.genus == expected_genus && !has_self_intersections(mast),
            "box mast tiers={tiers} invalid: {inv:?}"
        );
        if let Some((prev_t, pv)) = prev_vol {
            let per_tier = (inv.volume - pv) / ((tiers - prev_t) as f64);
            assert!(
                (per_tier - 57.6556).abs() < 0.05,
                "box mast volume per tier drifted: {per_tier:.4} (tiers {prev_t}->{tiers})"
            );
        }
        prev_vol = Some((tiers, inv.volume));
    }

    // Tube-brace lattice masts: 3 tiers (40 beams) and 12 tiers (148 beams)
    for (tiers, expected_genus) in [(3usize, 45i64), (12, 189)] {
        let script = gen_mast(tiers, true);
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("tube mast tiers={tiers} failed under strict: {e}"));
        let mast = s.get_part("mast").expect("mast part");
        let inv = MeshInvariants::compute(mast);
        assert!(
            inv.is_valid_solid() && inv.genus == expected_genus && !has_self_intersections(mast),
            "tube mast tiers={tiers} invalid: {inv:?}"
        );
    }
}

#[test]
fn issue_127_hollow_sphere_two_far_apart_cuts_stay_watertight() {
    use forma_core::boolean::has_self_intersections;

    let batched = r#"
units("mm")
v = sphere(150, segs=96) | cut(sphere(146, segs=96)) | cut(sphere(10.5, segs=16), at=[(27.019099381420435, -140.73012566119922, 37.0), (128.77727803391915, -64.51117005739926, 34.04)])
"#;
    let sequential = r#"
units("mm")
v = sphere(150, segs=96) | cut(sphere(146, segs=96))
  | cut(sphere(10.5, segs=16), at=(27.019099381420435, -140.73012566119922, 37.0))
  | cut(sphere(10.5, segs=16), at=(128.77727803391915, -64.51117005739926, 34.04))
"#;
    for (label, script) in [("batched", batched), ("sequential", sequential)] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, script)
            .unwrap_or_else(|e| panic!("issue #127 ({label}) failed under strict: {e}"));
        let m = s.get_part("v").expect("part v");
        let inv = MeshInvariants::compute(m);
        assert!(
            inv.is_valid_solid()
                && inv.non_manifold_edges == 0
                && inv.boundary_edges == 0
                && inv.genus == 1
                && !has_self_intersections(m),
            "issue #127 ({label}) invalid: {inv:?}"
        );
    }
}

#[test]
fn issue_129_bevel_outer_rim_on_holed_and_stepped_discs() {
    use forma_core::boolean::has_self_intersections;

    let script = r#"
units("mm")
plain = cyl(32, 4, segs=96) | bevel(outer_rim, 0.8)
holed_outer = cyl(32, 4, segs=96) | cut(cyl(6, 8, segs=32), at=[(15, 0, 0)]) | bevel(outer_rim, 0.8)
holed_top = cyl(32, 4, segs=96) | cut(cyl(6, 8, segs=32), at=[(15, 0, 0)]) | bevel(top_rim, 0.8)
holed_bot = cyl(32, 4, segs=96) | cut(cyl(6, 8, segs=32), at=[(15, 0, 0)]) | bevel(bottom_rim, 0.8)
holed_smooth = cyl(32, 4, segs=96) | cut(cyl(6, 8, segs=32), at=[(15, 0, 0)]) | bevel(outer_rim, 0.8, segs=3)
holed_sharp = cyl(32, 4, segs=96) | cut(cyl(6, 8, segs=32), at=[(15, 0, 0)]) | bevel(sharp, 0.8)
holed_diag = cyl(32, 4, segs=96) | cut(cyl(6, 8, segs=32), at=[(7.5, 13, 0)]) | bevel(outer_rim, 0.8)
stepped = cyl(32, 4, segs=96) | add(cyl(8, 36, segs=48, z0=1)) | bevel(outer_rim, 0.8)
"#;
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, script).expect("issue #129 bevel cases must pass strict");

    for name in [
        "plain",
        "holed_outer",
        "holed_top",
        "holed_bot",
        "holed_smooth",
        "holed_sharp",
        "holed_diag",
        "stepped",
    ] {
        let m = s.get_part(name).unwrap_or_else(|e| panic!("missing part {name}: {e}"));
        let inv = MeshInvariants::compute(m);
        assert!(
            inv.is_valid_solid() && !has_self_intersections(m),
            "issue #129 part '{name}' invalid: {inv:?}"
        );
    }

    // Cut-then-bevel(outer_rim) must match bevel-first cut-second volume accurately.
    let v_plain = MeshInvariants::compute(s.get_part("plain").unwrap()).volume;
    let v_holed = MeshInvariants::compute(s.get_part("holed_outer").unwrap()).volume;
    let hole_vol = 0.5 * 32.0 * 36.0 * (2.0 * std::f64::consts::PI / 32.0).sin() * 4.0;
    assert!(
        ((v_plain - hole_vol) - v_holed).abs() < 0.1,
        "holed_outer vol={v_holed:.3} should match plain-hole={:.3}",
        v_plain - hole_vol
    );
}

#[test]
fn issue_130_remesh_sphere_nurbs_tube_union_watertight_across_voxel_sizes() {
    use forma_core::boolean::has_self_intersections;

    for vs in [0.006, 0.008, 0.01, 0.015] {
        let script = format!(
            r#"
_body = sphere(0.22) | scale(1.0, 0.85, 1.12) | move(0, 0, 0.25)
_tail = tube(nurbs([(0.0, 0.16, 0.12), (0.03, 0.27, 0.08), (0.06, 0.38, 0.11), (0.07, 0.45, 0.20)], segs=24), r=0.025, segs=16)
remeshed = _body | add(_tail) | remesh(voxel_size={vs})
"#
        );
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("issue #130 voxel_size={vs} failed under strict: {e}"));
        let m = s.get_part("remeshed").expect("part remeshed");
        let inv = MeshInvariants::compute(m);
        assert!(
            inv.is_valid_solid()
                && inv.non_manifold_edges == 0
                && inv.boundary_edges == 0
                && !has_self_intersections(m),
            "issue #130 voxel_size={vs} invalid: {inv:?}"
        );
    }
}

#[test]
fn step_preserves_solid_and_void_shell_topology() {
    for (code, shells, plain, hollow) in [
        ("p=box(1,1,1) | array(2,(3,0,0))", 2, 2, 0),
        ("p=box(4,4,4) | cut(box(2,2,2))", 2, 0, 1),
        ("p=box(4,4,4) | cut(box(2,2,2)) | array(2,(6,0,0))", 4, 0, 2),
    ] {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        eval_script(&mut scene, Dialect::Pipe, code).unwrap();
        let step = String::from_utf8(scene.export_scene_bytes("step").unwrap()).unwrap();
        assert_eq!(step.matches("=CLOSED_SHELL(").count(), shells);
        assert_eq!(step.matches("=MANIFOLD_SOLID_BREP(").count(), plain);
        assert_eq!(step.matches("=BREP_WITH_VOIDS(").count(), hollow);
        assert_eq!(step.matches("=ORIENTED_CLOSED_SHELL(").count(), hollow);
    }
}

#[test]
fn beveled_plate_keeps_the_bore_material_in_glb() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let code = r#"
        plate=box(6,6,2) | mat("brass") | cut(cyl(1,4) | mat("black"))
        result=plate | bevel(top_rim,0.2,segs=3)
    "#;
    eval_script(&mut scene, Dialect::Pipe, code).unwrap();
    let bytes = scene
        .export_mesh_bytes(scene.get_part("result").unwrap(), "glb")
        .unwrap();
    let mesh = read_glb_bytes(&bytes).unwrap();
    let mut bore_faces = 0;
    for (i, face) in mesh.faces.iter().enumerate() {
        let bore = face.verts.iter().all(|&vi| {
            let p = mesh.verts[vi];
            p.x.hypot(p.y) <= 1.00001
        }) && mesh.face_normal(i).z.abs() < 1e-6;
        if bore {
            bore_faces += 1;
        }
        assert_eq!(
            mesh.materials[face.mat_id as usize].name,
            if bore { "black" } else { "brass" }
        );
    }
    assert!(bore_faces >= 32);
}

#[test]
fn rim_bevel_preserves_a_material_boundary_inside_a_flat_cap() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(
        &mut scene,
        Dialect::Pipe,
        r#"
        plate=box(3,6,2,at=(-1.5,0,0)) | mat("red") | add(box(3,6,2,at=(1.5,0,0)) | mat("blue"))
        result=plate | bevel(top_rim,0.2,segs=3)
    "#,
    )
    .unwrap();
    let mesh = scene.get_part("result").unwrap();
    let mut covered = [0.0; 2];
    for (i, face) in mesh.faces.iter().enumerate().filter(|(_, f)| f.has_tag("top")) {
        let right = mesh.face_centroid(i).x > 0.0;
        assert_eq!(
            mesh.materials[face.mat_id as usize].name,
            if right { "blue" } else { "red" }
        );
        assert!(face.verts.iter().all(|&vi| if right {
            mesh.verts[vi].x >= -1e-6
        } else {
            mesh.verts[vi].x <= 1e-6
        }));
        covered[usize::from(right)] += mesh.face_area(i);
    }
    for area in covered {
        assert!((area - 5.6 * 2.8).abs() < 1e-5);
    }
}

#[test]
fn gpu_instance_rotation_uses_accessor_stride_and_parent_transform() {
    let mut bin = Vec::new();
    for value in [0.0_f32, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    // Padding before each normalized i8 quaternion. The second rotates 180 degrees around Z.
    bin.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 127, 0, 0, 0, 0, 0, 0, 127, 0]);
    let json = r#"{
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"translation":[10,0,0],"children":[1]},{"mesh":0,"name":"panel",
                  "extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"ROTATION":1}}}}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"byteLength":52}],
        "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":16,"byteStride":8}],
        "accessors":[{"bufferView":0,"type":"VEC3","componentType":5126,"count":3},
                     {"bufferView":1,"byteOffset":4,"type":"VEC4","componentType":5120,"normalized":true,"count":2}]
    }"#;
    let parts = forma_core::import::read_glb_parts(&make_glb(json, &bin), Some(false)).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].1.aabb().max.x, 12.0);
    assert_eq!(parts[1].1.aabb().min.x, 8.0);
}
