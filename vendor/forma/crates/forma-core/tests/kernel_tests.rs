use forma_core::boolean::BoolOp;
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::selector::{EdgeSelector, FaceSelector};
use forma_core::Scene;
use std::time::Instant;

#[test]
fn test_coplanar_union_exact_watertight() {
    // Coplanar-face union of two touching cubes must merge cleanly with zero non-manifold edges.
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("a", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    s.add_box("b", 2.0, 2.0, 2.0, Vec3::new(1.0, 0.0, 0.0)).unwrap();
    let inv = s.boolean_parts("a", "b", BoolOp::Union, false).unwrap();
    assert!(inv.watertight, "coplanar union must be watertight");
    assert_eq!(inv.non_manifold_edges, 0);
    assert!((inv.volume - 12.0).abs() < 1e-4, "expected vol=12.0 got {}", inv.volume);
}

#[test]
fn test_transactional_checkpoint_and_rollback() {
    let mut s = Scene::new();
    s.add_box("base", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    s.checkpoint("v1");
    s.add_cyl("hole", 0.5, 3.0, 24, Vec3::ZERO, 'z').unwrap();
    let inv_cut = s.boolean_parts("base", "hole", BoolOp::Difference, false).unwrap();
    assert!(inv_cut.volume < 7.0);
    s.rollback("v1").unwrap();
    let inv_orig = MeshInvariants::compute(s.get_part("base").unwrap());
    assert!((inv_orig.volume - 8.0).abs() < 1e-5);
}

#[test]
fn test_semantic_selectors_extrude_inset_subsurf() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("p", 2.0, 2.0, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
    let inv1 = s.extrude("p", &FaceSelector::Top, 1.0, None).unwrap();
    assert!(inv1.watertight);
    assert!((inv1.volume - 8.0).abs() < 1e-4);
    let inv2 = s.inset("p", &FaceSelector::Top, 0.2, -0.2).unwrap();
    assert!(inv2.watertight);
    let inv3 = s.subsurf("p", 2).unwrap();
    assert!(inv3.watertight);
    assert_eq!(inv3.non_manifold_edges, 0);
}

#[test]
fn test_all_12_benchmark_geometries_and_export() {
    let out_dir = std::env::temp_dir().join("forma_kernel_selfcheck");
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut failures = Vec::new();
    let mut check = |name: &str, inv: MeshInvariants, ms: f64| {
        println!(
            "{name:18} {:6.2}ms V={:5} F={:5} WT={:5} NM={:3} B={:3} vol={:.4}",
            ms, inv.verts, inv.faces, inv.watertight, inv.non_manifold_edges, inv.boundary_edges, inv.volume
        );
        if !inv.watertight || inv.non_manifold_edges != 0 {
            failures.push(format!("{name}(WT={},NM={},B={})", inv.watertight, inv.non_manifold_edges, inv.boundary_edges));
        }
    };

    // 1. flange_plate
    let t0 = Instant::now();
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("flange", 4.0, 2.0, 0.4, Vec3::ZERO).unwrap();
        s.add_cyl("bore", 0.5, 1.0, 32, Vec3::ZERO, 'z').unwrap();
        s.boolean_parts("flange", "bore", BoolOp::Difference, false).unwrap();
        for &x in &[-1.4, 1.4] {
            for &y in &[-0.5, 0.5] {
                s.add_cyl("bolt", 0.25, 1.0, 24, Vec3::new(x, y, 0.0), 'z').unwrap();
                s.boolean_parts("flange", "bolt", BoolOp::Difference, false).unwrap();
            }
        }
        let inv = s.export(&out_dir.join("flange_plate.glb"), None).unwrap();
        check("flange_plate", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 2. l_bracket
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("h", 2.0, 1.0, 0.4, Vec3::new(0.0, 0.0, -0.8)).unwrap();
        s.add_box("v", 0.4, 1.0, 2.0, Vec3::new(-0.8, 0.0, 0.0)).unwrap();
        s.boolean_parts("h", "v", BoolOp::Union, false).unwrap();
        s.add_cyl("c1", 0.25, 1.0, 24, Vec3::new(0.4, 0.0, -0.8), 'z').unwrap();
        s.boolean_parts("h", "c1", BoolOp::Difference, false).unwrap();
        s.add_cyl("c2", 0.25, 1.0, 24, Vec3::new(-0.8, 0.0, 0.4), 'x').unwrap();
        s.boolean_parts("h", "c2", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("l_bracket.glb"), None).unwrap();
        check("l_bracket", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 3. pipe_tee
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_cyl("h", 0.6, 4.0, 28, Vec3::ZERO, 'x').unwrap();
        s.add_cyl("v", 0.5, 2.0, 28, Vec3::new(0.0, 0.0, 1.0), 'z').unwrap();
        s.boolean_parts("h", "v", BoolOp::Union, false).unwrap();
        s.add_cyl("ih", 0.4, 4.4, 28, Vec3::ZERO, 'x').unwrap();
        s.boolean_parts("h", "ih", BoolOp::Difference, false).unwrap();
        s.add_cyl("iv", 0.32, 2.4, 28, Vec3::new(0.0, 0.0, 1.2), 'z').unwrap();
        s.boolean_parts("h", "iv", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("pipe_tee.glb"), None).unwrap();
        check("pipe_tee", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 4. slotted_block
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("b", 3.0, 2.0, 1.2, Vec3::ZERO).unwrap();
        s.add_box("slot", 3.4, 1.0, 0.7, Vec3::new(0.0, 0.0, 0.45)).unwrap();
        s.boolean_parts("b", "slot", BoolOp::Difference, false).unwrap();
        s.add_cyl("hole", 0.25, 2.6, 24, Vec3::new(0.0, 0.0, -0.2), 'y').unwrap();
        s.boolean_parts("b", "hole", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("slotted_block.glb"), None).unwrap();
        check("slotted_block", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 5. stepped_shaft (using revolve!)
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        let prof = [
            (0.9, 0.0), (0.9, 0.4), (0.5, 0.4), (0.5, 1.6),
            (0.75, 1.6), (0.75, 2.2), (0.4, 2.2), (0.4, 3.2),
            (0.25, 3.2), (0.25, 3.6),
        ];
        s.add_revolve("shaft", &prof, 32, Vec3::ZERO).unwrap();
        let inv = s.export(&out_dir.join("stepped_shaft.glb"), None).unwrap();
        check("stepped_shaft", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 6. table_frame
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("top", 2.4, 1.4, 0.12, Vec3::new(0.0, 0.0, 0.94)).unwrap();
        for &sx in &[-1.04, 1.04] {
            for &sy in &[-0.54, 0.54] {
                s.add_box("leg", 0.12, 0.12, 0.88, Vec3::new(sx, sy, 0.44)).unwrap();
                s.boolean_parts("top", "leg", BoolOp::Union, false).unwrap();
            }
        }
        let inv = s.export(&out_dir.join("table_frame.glb"), None).unwrap();
        check("table_frame", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 7. beveled_enclosure
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("enc", 2.4, 1.6, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        s.bevel("enc", &EdgeSelector::Vertical, 0.15, 3).unwrap();
        s.shell("enc", 0.15, true).unwrap();
        let inv = s.export(&out_dir.join("beveled_enclosure.glb"), None).unwrap();
        check("beveled_enclosure", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 8. hex_nut
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_cyl("nut", 1.0, 0.8, 6, Vec3::ZERO, 'z').unwrap();
        s.bevel("nut", &EdgeSelector::OuterRim, 0.1, 1).unwrap();
        s.add_cyl("bore", 0.5, 1.2, 32, Vec3::ZERO, 'z').unwrap();
        s.boolean_parts("nut", "bore", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("hex_nut.glb"), None).unwrap();
        check("hex_nut", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 9. subdiv_mug
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_cyl("cup", 0.6, 1.4, 32, Vec3::new(0.0, 0.0, 0.7), 'z').unwrap();
        let h_inv = s.add_arc_tube("handle", Vec3::new(0.55, 0.0, 0.70), 0.42, 0.35, -90.0, 90.0, 0.08, 16, 12).unwrap();
        println!("  handle alone: WT={} CW={} NM={} B={} vol={:.5}", h_inv.watertight, h_inv.consistent_winding, h_inv.non_manifold_edges, h_inv.boundary_edges, h_inv.signed_volume);
        let u_inv = s.boolean_parts("cup", "handle", BoolOp::Union, false).unwrap();
        println!("  cup+handle:   WT={} CW={} NM={} B={} vol={:.5}", u_inv.watertight, u_inv.consistent_winding, u_inv.non_manifold_edges, u_inv.boundary_edges, u_inv.signed_volume);
        s.add_cyl("cav", 0.48, 1.4, 32, Vec3::new(0.0, 0.0, 0.84), 'z').unwrap();
        s.boolean_parts("cup", "cav", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("subdiv_mug.glb"), None).unwrap();
        check("subdiv_mug", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 10. pedestal_bowl
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        let prof = [
            (0.0, 0.0), (0.55, 0.0), (0.55, 0.15), (0.22, 0.15),
            (0.22, 0.60), (0.35, 0.60), (1.0, 1.30), (0.90, 1.30),
            (0.30, 0.70), (0.0, 0.70),
        ];
        s.add_revolve("bowl", &prof, 48, Vec3::ZERO).unwrap();
        let inv = s.export(&out_dir.join("pedestal_bowl.glb"), None).unwrap();
        check("pedestal_bowl", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 11. arched_bridge
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("blk", 4.0, 1.2, 1.6, Vec3::new(0.0, 0.0, 0.8)).unwrap();
        s.bevel("blk", &EdgeSelector::TopRim, 0.1, 2).unwrap();
        s.add_cyl("arch", 1.1, 2.0, 48, Vec3::ZERO, 'y').unwrap();
        s.boolean_parts("blk", "arch", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("arched_bridge.glb"), None).unwrap();
        check("arched_bridge", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 12. chess_pawn
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        let z_join = 2.02 - (0.38f64.powi(2) - 0.20f64.powi(2)).sqrt();
        let mut prof = vec![
            (0.65, 0.0), (0.65, 0.20), (0.55, 0.20), (0.28, 0.70),
            (0.20, 1.40), (0.36, 1.40), (0.36, 1.55), (0.20, 1.55), (0.20, z_join),
        ];
        let a0 = ((z_join - 2.02) / 0.38).asin();
        for k in 1..=14 {
            let a = a0 + (std::f64::consts::FRAC_PI_2 - a0) * (k as f64 / 14.0);
            prof.push((0.38 * a.cos(), 2.02 + 0.38 * a.sin()));
        }
        s.add_revolve("pawn", &prof, 32, Vec3::ZERO).unwrap();
        let inv = s.export(&out_dir.join("chess_pawn.glb"), None).unwrap();
        check("chess_pawn", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
    println!("ALL 12 BENCHMARK MESHES BUILT + EXPORTED IN {elapsed:.2}ms (avg {:.2}ms/mesh)", elapsed / 12.0);
    assert!(failures.is_empty(), "non-manifold meshes: {failures:?}");
}

#[test]
fn test_chained_top_and_bottom_rim_bevel_matches_outer_rim() {
    // Chaining bevel(top_rim) then bevel(bottom_rim) must preserve rim dimensions identically to bevel(outer_rim).
    let build = |mode: u8| -> MeshInvariants {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_cyl("nut", 1.0, 0.8, 6, Vec3::ZERO, 'z').unwrap();
        match mode {
            0 => {
                s.bevel("nut", &EdgeSelector::OuterRim, 0.1, 1).unwrap();
            }
            1 => {
                s.bevel("nut", &EdgeSelector::TopRim, 0.1, 1).unwrap();
                s.bevel("nut", &EdgeSelector::BottomRim, 0.1, 1).unwrap();
            }
            _ => {
                s.bevel("nut", &EdgeSelector::BottomRim, 0.1, 1).unwrap();
                s.bevel("nut", &EdgeSelector::TopRim, 0.1, 1).unwrap();
            }
        }
        s.add_cyl("bore", 0.5, 1.2, 32, Vec3::ZERO, 'z').unwrap();
        s.boolean_parts("nut", "bore", BoolOp::Difference, false).unwrap()
    };
    let ref_inv = build(0);
    let top_bot = build(1);
    let bot_top = build(2);
    for (label, inv) in [("top->bot", &top_bot), ("bot->top", &bot_top)] {
        assert!(inv.watertight && inv.non_manifold_edges == 0, "{label} not watertight");
        assert!(
            (inv.volume - ref_inv.volume).abs() < 1e-4,
            "{label} volume mismatch: got {:.5} expected {:.5}",
            inv.volume, ref_inv.volume
        );
        assert!(
            (inv.bbox_max[0] - 1.0).abs() < 1e-4 && (inv.bbox_min[0] + 1.0).abs() < 1e-4,
            "{label} outer radius shrank: bbox_x=[{:.4}, {:.4}]",
            inv.bbox_min[0], inv.bbox_max[0]
        );
    }
}

#[test]
fn test_pbr_materials_spatial_queries_and_headless_png_renderer() {
    let mut s = Scene::new();
    s.add_box("flange", 4.0, 2.0, 0.4, Vec3::ZERO).unwrap();
    // Apply PBR steel material + cut 5 holes via batch boolean
    let mut base = (**s.get_part("flange").unwrap()).clone();
    base.assign_material(
        forma_core::Material {
            name: "brushed_steel".into(),
            color: [0.72, 0.76, 0.82, 1.0],
            metallic: 0.9,
            roughness: 0.25,
            ..Default::default()
        },
        None,
    );
    let mut holes = vec![forma_core::primitives::make_cylinder(0.5, 1.0, 32, 2)];
    for &x in &[-1.4, 1.4] {
        for &y in &[-0.5, 0.5] {
            let mut h = forma_core::primitives::make_cylinder(0.25, 1.0, 24, 3);
            h.translate(Vec3::new(x, y, 0.0));
            holes.push(h);
        }
    }
    let drilled = forma_core::boolean::boolean_batch(&base, &holes, BoolOp::Difference, Some("hole"), 4).unwrap();
    let inv = s.set_part("flange", drilled).unwrap();
    assert!(inv.watertight && inv.non_manifold_edges == 0);
    assert!((inv.volume - 2.5773).abs() < 0.01, "batch flange vol={:.4}", inv.volume);

    // Verify 2D cross-section at z=0: 1 outer boundary + 5 circular holes = 6 loops!
    let sec = s.section_z("flange", 0.0).unwrap();
    assert_eq!(sec.loops, 6, "expected 6 section loops on 5-hole flange, got {}", sec.loops);
    assert!((sec.area - 2.5773 / 0.4).abs() < 0.05, "section area={:.4}", sec.area);

    // Verify clearance & relational placement
    s.add_box("cap", 1.0, 1.0, 0.5, Vec3::new(0.0, 0.0, 0.95)).unwrap(); // bottom at 0.70, flange top at 0.20 -> gap 0.50!
    let clr = s.clearance("flange", "cap").unwrap();
    assert!(!clr.intersecting);
    assert!((clr.min_distance - 0.5).abs() < 1e-4, "expected clearance=0.5 got {:.5}", clr.min_distance);

    let mut cap_placed = (**s.get_part("cap").unwrap()).clone();
    forma_core::spatial::place_on_mesh(&mut cap_placed, s.get_part("flange").unwrap(), 0.0);
    assert!((cap_placed.aabb().min.z - 0.2).abs() < 1e-6);

    // Verify GLB contains PBR materials, omits unused TEXCOORD_0 when un-unwrapped, and emits TEXCOORD_0 after unwrap
    let glb_path = std::env::temp_dir().join("forma_pbr_test.glb");
    s.export(&glb_path, Some("flange")).unwrap();
    let glb_bytes = std::fs::read(&glb_path).unwrap();
    let glb_str = String::from_utf8_lossy(&glb_bytes);
    assert!(glb_str.contains("brushed_steel"), "GLB missing PBR material name");
    assert!(!glb_str.contains("TEXCOORD_0"), "untextured GLB without UVs should omit unused TEXCOORD_0");

    let mut unwrapped_flange = (**s.get_part("flange").unwrap()).clone();
    forma_core::uv::unwrap_lscm(&mut unwrapped_flange, 45.0, 0.01).unwrap();
    let unwrapped_glb = forma_core::export::write_glb_bytes(&unwrapped_flange, true).unwrap();
    let unwrapped_str = String::from_utf8_lossy(&unwrapped_glb);
    assert!(unwrapped_str.contains("TEXCOORD_0"), "unwrapped GLB missing TEXCOORD_0 UVs");

    // Verify pure-Rust <5ms headless PNG software renderer
    let png_path = std::env::temp_dir().join("forma_preview_test.png");
    let t_r = Instant::now();
    s.render_preview(&png_path, Some("flange"), 512).unwrap();
    let render_ms = t_r.elapsed().as_secs_f64() * 1000.0;
    let png_bytes = std::fs::read(&png_path).unwrap();
    assert_eq!(&png_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10], "invalid PNG header");
    println!("HEADLESS 512x512 QUAD-VIEW PNG RENDERED IN {render_ms:.2}ms ({} bytes)", png_bytes.len());
    #[cfg(not(debug_assertions))]
    assert!(render_ms < 50.0, "software renderer too slow: {render_ms:.2}ms");
    #[cfg(debug_assertions)]
    assert!(render_ms < 250.0, "software renderer too slow in debug mode: {render_ms:.2}ms");
    assert!(png_bytes.len() < 150_000, "expected compressed PNG <150 KB, got {} bytes", png_bytes.len());
}

#[test]
fn test_pipe_loft_thread_creased_subsurf_and_3mf_export() {
    // 1. Pipe primitive: exact genus=1, watertight, 0 non-manifold edges
    let pipe = forma_core::primitives::make_pipe(0.6, 0.4, 2.0, 32, 1).unwrap();
    let pinv = MeshInvariants::compute(&pipe);
    assert!(pinv.watertight && pinv.non_manifold_edges == 0 && pinv.genus == 1, "pipe inv={pinv:?}");

    // 2. Loft: square base -> octagonal top duct transition
    let sq = vec![(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let oct: Vec<(f64, f64)> = (0..8)
        .map(|k| {
            let a = std::f64::consts::TAU * (k as f64) / 8.0;
            (0.6 * a.cos(), 0.6 * a.sin())
        })
        .collect();
    let loft = forma_core::primitives::make_loft(&[(0.0, sq), (2.0, oct)], 24, 2).unwrap();
    let linv = MeshInvariants::compute(&loft);
    assert!(linv.watertight && linv.non_manifold_edges == 0 && linv.volume > 2.5, "loft inv={linv:?}");

    // 3. Helical screw thread shaft
    let bolt = forma_core::primitives::make_thread(0.4, 0.5, 0.25, 5.0, 28, 3).unwrap();
    let tinv = MeshInvariants::compute(&bolt);
    assert!(tinv.watertight && tinv.non_manifold_edges == 0 && tinv.genus == 0, "thread inv={tinv:?}");

    // 4. Crease-preserving Catmull-Clark subsurf preserves exact bounding box on sharp cube
    let cube = forma_core::primitives::make_box(2.0, 2.0, 2.0, 4);
    let creased = forma_core::ops::subsurf_catmull_clark_creased(&cube, 2, Some(55.0), 5);
    let cinv = MeshInvariants::compute(&creased);
    assert!(cinv.watertight && cinv.non_manifold_edges == 0);
    assert!((cinv.volume - 8.0).abs() < 1e-4, "creased cube volume shrank: {}", cinv.volume);

    // 5. Pure-Rust 3MF export (valid ZIP OPC container with 3D/3dmodel.model)
    let path_3mf = std::env::temp_dir().join("forma_bolt_test.3mf");
    forma_core::export::export_mesh(&bolt, &path_3mf).unwrap();
    let bytes = std::fs::read(&path_3mf).unwrap();
    assert_eq!(&bytes[0..4], b"PK\x03\x04", "3MF must start with valid ZIP local header");
    let as_str = String::from_utf8_lossy(&bytes);
    assert!(as_str.contains("3D/3dmodel.model") && as_str.contains("<triangle "), "3MF missing model XML");
}

#[test]
fn test_step_blueprint_svg_sweep_and_text3d() {
    // 1. Arbitrary 2D profile sweep along 3D L-rail
    let prof = [(-0.1, -0.05), (0.1, -0.05), (0.1, 0.05), (-0.1, 0.05)];
    let path = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0)];
    let sw = forma_core::primitives::make_sweep(&prof, &path, false, 1).unwrap();
    let sinv = MeshInvariants::compute(&sw);
    assert!(sinv.watertight && sinv.non_manifold_edges == 0, "sweep inv={sinv:?}");

    // 2. Watertight 3D extruded typography
    let txt = forma_core::primitives::make_text_3d("FORMA", 0.5, 0.1, 2).unwrap();
    let tinv = MeshInvariants::compute(&txt);
    assert!(tinv.watertight && tinv.non_manifold_edges == 0 && tinv.volume > 0.01, "text3d inv={tinv:?}");

    // 3. ISO 10303-21 STEP AP214 export
    let step_path = std::env::temp_dir().join("forma_sweep_test.step");
    forma_core::export::export_mesh(&sw, &step_path).unwrap();
    let step_txt = std::fs::read_to_string(&step_path).unwrap();
    assert!(step_txt.starts_with("ISO-10303-21;"));
    assert!(step_txt.contains("MANIFOLD_SOLID_BREP") && step_txt.contains("CLOSED_SHELL") && step_txt.contains("ADVANCED_FACE"));

    // 4. Vector SVG Engineering Blueprint export
    let svg_path = std::env::temp_dir().join("forma_sweep_blueprint.svg");
    forma_core::render::write_blueprint_svg(&sw, "L_RAIL", &svg_path).unwrap();
    let svg_txt = std::fs::read_to_string(&svg_path).unwrap();
    assert!(svg_txt.starts_with("<svg ") && svg_txt.contains("PART: L_RAIL") && svg_txt.contains("WATERTIGHT"));
}

#[test]
fn test_strict_patterns_zero_vol_and_scale_invariant_csg() {
    // 1. Overlapping linear pattern: union=true merges cleanly; union=false rejected under strict
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("b", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
    let inv_u = s.array_linear("b", 3, Vec3::new(0.5, 0.0, 0.0), true).unwrap();
    assert!(inv_u.is_valid_solid() && inv_u.components == 1);
    assert!((inv_u.volume - 2.0).abs() < 1e-4, "expected vol=2.0 got {}", inv_u.volume);

    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    s2.add_box("b", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
    assert!(
        s2.array_linear("b", 3, Vec3::new(0.5, 0.0, 0.0), false).is_err(),
        "overlapping multi-shell linear pattern with union=false must fail strict mode"
    );

    // Disjoint linear pattern passes strict via O(1) AABB fast-path
    let inv_d = s2.array_linear("b", 3, Vec3::new(2.0, 0.0, 0.0), true).unwrap();
    assert!(inv_d.is_valid_solid() && inv_d.components == 3 && (inv_d.volume - 3.0).abs() < 1e-4);

    // 2. Radial pattern: r=0 overlapping vs r=2.0 disjoint
    let cyl = forma_core::primitives::make_cylinder(1.0, 0.2, 16, 1);
    let rad_u = forma_core::ops::array_radial_with_radius(&cyl, 6, 0.0, true, 2).unwrap();
    let mut sr = Scene::new();
    sr.strict_manifold = true;
    let inv_ru = sr.set_part("ru", rad_u).unwrap();
    assert!(inv_ru.is_valid_solid() && inv_ru.components == 1);

    let rad_bad = forma_core::ops::array_radial_with_radius(&cyl, 6, 0.0, false, 3).unwrap();
    assert!(
        sr.set_part("rb", rad_bad).is_err(),
        "overlapping radial pattern with union=false must fail strict mode"
    );

    let small_cyl = forma_core::primitives::make_cylinder(0.25, 0.5, 16, 4);
    let rad_disjoint = forma_core::ops::array_radial_with_radius(&small_cyl, 6, 2.0, true, 5).unwrap();
    let inv_rd = sr.set_part("rd", rad_disjoint).unwrap();
    assert!(inv_rd.is_valid_solid() && inv_rd.components == 6);

    // 3. Zero/negative dimensions and zero-scale rejected
    let mut sv = Scene::new();
    sv.strict_manifold = true;
    assert!(sv.add_box("z0", 0.0, 1.0, 1.0, Vec3::ZERO).is_err());
    assert!(sv.add_cyl("z1", 1.0, 0.0, 16, Vec3::ZERO, 'z').is_err());
    assert!(sv.add_cone("z2", 0.0, 0.0, 1.0, 16, Vec3::ZERO, 'z').is_err());
    assert!(sv.add_sphere("z3", 0.0, 16, 8, Vec3::ZERO).is_err());
    assert!(sv.add_torus("z4", 1.0, 0.0, 16, 8, Vec3::ZERO).is_err());
    assert!(forma_core::primitives::make_extrude_2d(&[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], 0.0, 0.0, 1).is_err());
    sv.add_box("ok", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
    assert!(sv.transform("ok", Vec3::ZERO, Vec3::ZERO, Vec3::new(0.0, 1.0, 1.0)).is_err());

    // 4. Inconsistent winding rejected by watertight & strict mode
    let mut bad_wind = forma_core::primitives::make_box(1.0, 1.0, 1.0, 10);
    bad_wind.faces[0].verts.reverse();
    let bw_inv = MeshInvariants::compute(&bad_wind);
    assert!(!bw_inv.consistent_winding && !bw_inv.watertight);
    assert!(sv.set_part("bw", bad_wind).is_err());

    // 5. Closed hollow shell (2 components: positive outer + negative inner void) MUST pass strict
    let mut sh = Scene::new();
    sh.strict_manifold = true;
    sh.add_box("hollow", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    let sh_inv = sh.shell("hollow", 0.2, false).unwrap();
    assert!(sh_inv.is_valid_solid() && sh_inv.components == 2);
    assert!((sh_inv.volume - (8.0 - 1.6_f64.powi(3))).abs() < 1e-3);

    // 6. Scale-invariant boolean_op at 1e-3 (mm) and 1e+3 (km) scales
    for scale in [1e-3_f64, 1e+3_f64] {
        let mut sc = Scene::new();
        sc.strict_manifold = true;
        sc.add_box("plate", 4.0 * scale, 2.0 * scale, 0.4 * scale, Vec3::ZERO).unwrap();
        sc.add_cyl("hole", 0.5 * scale, 1.0 * scale, 24, Vec3::ZERO, 'z').unwrap();
        let inv = sc.boolean_parts("plate", "hole", BoolOp::Difference, false).unwrap();
        assert!(inv.is_valid_solid(), "scale={scale} boolean failed: {inv:?}");
        let exp_vol = (4.0 * 2.0 - std::f64::consts::PI * 0.25) * 0.4 * scale.powi(3);
        let rel_err = (inv.volume - exp_vol).abs() / exp_vol;
        assert!(rel_err < 0.02, "scale={scale} vol err={rel_err:.4}");
    }
}

#[test]
fn test_glb_yup_roundtrip_legacy_compat_and_import_fixes() {
    use forma_core::export::{export_mesh_bytes, write_glb_bytes};
    use forma_core::import::{read_glb_bytes, read_glb_bytes_with_opts, read_obj_bytes};

    // 1. Asymmetric box at asymmetric offset: Forma Z-up -> GLB Y-up -> Forma Z-up exact round-trip
    let mut orig = forma_core::primitives::make_box(4.0, 2.0, 1.0, 1);
    orig.translate(Vec3::new(0.5, -1.0, 3.0));
    let orig_bb = orig.aabb();

    let glb_yup = export_mesh_bytes(&orig, "glb").unwrap();
    // Verify GLB header JSON stamps forma_yup:true and stores Y-up coordinates (height 1.0 along glTF Y)
    let jlen = u32::from_le_bytes([glb_yup[12], glb_yup[13], glb_yup[14], glb_yup[15]]) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb_yup[20..20 + jlen]).unwrap();
    assert_eq!(gltf["asset"]["extras"]["forma_yup"].as_bool(), Some(true));
    let acc_min = gltf["accessors"][0]["min"].as_array().unwrap();
    let acc_max = gltf["accessors"][0]["max"].as_array().unwrap();
    let gltf_dy = acc_max[1].as_f64().unwrap() - acc_min[1].as_f64().unwrap();
    let gltf_dz = acc_max[2].as_f64().unwrap() - acc_min[2].as_f64().unwrap();
    assert!((gltf_dy - 1.0).abs() < 1e-4, "glTF Y extent should be Forma Z=1.0, got {gltf_dy}");
    assert!((gltf_dz - 2.0).abs() < 1e-4, "glTF Z extent should be Forma Y=2.0, got {gltf_dz}");

    // Round-trip back into Forma Z-up
    let rt = read_glb_bytes(&glb_yup).unwrap();
    let rt_inv = MeshInvariants::compute(&rt);
    assert!(rt_inv.is_valid_solid(), "round-tripped GLB must be valid solid: {rt_inv:?}");
    let rt_bb = rt.aabb();
    assert!((rt_bb.min - orig_bb.min).len() < 1e-4, "min mismatch: {:?} vs {:?}", rt_bb.min, orig_bb.min);
    assert!((rt_bb.max - orig_bb.max).len() < 1e-4, "max mismatch: {:?} vs {:?}", rt_bb.max, orig_bb.max);

    // 2. Explicit yup=false export stamps forma_yup:false and round-trips without rotating
    let glb_zup = write_glb_bytes(&orig, false).unwrap();
    let rt_zup = read_glb_bytes(&glb_zup).unwrap();
    assert!((rt_zup.aabb().min - orig_bb.min).len() < 1e-4);
    assert!((rt_zup.aabb().max - orig_bb.max).len() < 1e-4);

    // Older forma-core GLBs without extras.forma_yup stay Z-up on import
    let glb_raw_z = write_glb_bytes(&orig, false).unwrap();
    let ljlen = u32::from_le_bytes([glb_raw_z[12], glb_raw_z[13], glb_raw_z[14], glb_raw_z[15]]) as usize;
    let bin_part = &glb_raw_z[20 + ljlen..];
    let mut legacy_gltf: serde_json::Value = serde_json::from_slice(&glb_raw_z[20..20 + ljlen]).unwrap();
    legacy_gltf["asset"] = serde_json::json!({"version": "2.0", "generator": "forma-core 0.2"});
    let mut ljb = legacy_gltf.to_string().into_bytes();
    while ljb.len() % 4 != 0 {
        ljb.push(b' ');
    }
    let ltot = 12 + 8 + ljb.len() + bin_part.len();
    let mut legacy_glb = Vec::with_capacity(ltot);
    legacy_glb.extend_from_slice(&0x46546C67u32.to_le_bytes());
    legacy_glb.extend_from_slice(&2u32.to_le_bytes());
    legacy_glb.extend_from_slice(&(ltot as u32).to_le_bytes());
    legacy_glb.extend_from_slice(&(ljb.len() as u32).to_le_bytes());
    legacy_glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    legacy_glb.extend_from_slice(&ljb);
    legacy_glb.extend_from_slice(bin_part);
    let rt_legacy = read_glb_bytes(&legacy_glb).unwrap();
    assert!((rt_legacy.aabb().size() - orig_bb.size()).len() < 1e-4);

    // Explicit override yup=true rotates Z-up data
    let forced = read_glb_bytes_with_opts(&glb_zup, Some(true)).unwrap();
    assert!((forced.aabb().size().z - 2.0).abs() < 1e-4);

    // 3. Mirrored node (negative determinant scale=[-1,1,1]) + inactive scene node filtering
    let mut mir_gltf: serde_json::Value = serde_json::from_slice(&glb_yup[20..20 + jlen]).unwrap();
    mir_gltf["nodes"] = serde_json::json!([
        {"mesh": 0, "scale": [-1.0, 1.0, 1.0]},
        {"mesh": 0, "translation": [100.0, 0.0, 0.0]}
    ]);
    mir_gltf["scene"] = serde_json::json!(0);
    mir_gltf["scenes"] = serde_json::json!([
        {"nodes": [0]},
        {"nodes": [1]}
    ]);
    let mut mjb = mir_gltf.to_string().into_bytes();
    while mjb.len() % 4 != 0 {
        mjb.push(b' ');
    }
    let mbin = &glb_yup[20 + jlen..];
    let mtot = 12 + 8 + mjb.len() + mbin.len();
    let mut mir_glb = Vec::with_capacity(mtot);
    mir_glb.extend_from_slice(&0x46546C67u32.to_le_bytes());
    mir_glb.extend_from_slice(&2u32.to_le_bytes());
    mir_glb.extend_from_slice(&(mtot as u32).to_le_bytes());
    mir_glb.extend_from_slice(&(mjb.len() as u32).to_le_bytes());
    mir_glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    mir_glb.extend_from_slice(&mjb);
    mir_glb.extend_from_slice(mbin);
    let mir_mesh = read_glb_bytes(&mir_glb).unwrap();
    let mir_inv = MeshInvariants::compute(&mir_mesh);
    assert!(mir_inv.is_valid_solid(), "mirrored node must preserve outward winding: {mir_inv:?}");
    assert_eq!(mir_inv.components, 1, "inactive scene 1 node must not be imported");

    // 4. Open mesh must NOT be inverted by ensure_outward_winding_if_closed
    let open_obj = b"v 0 0 -10\nv 1 0 -10\nv 1 1 -10\nv 0 1 -10\nf 1 2 3 4\n";
    let open_mesh = read_obj_bytes(open_obj).unwrap();
    let n = open_mesh.face_normal(0);
    assert!(n.z > 0.99, "open quad +Z normal must not be inverted at negative Z, got {n:?}");
}

#[test]
fn test_ergonomics_radial_axis_disjoint_array_caps_and_high_segs() {
    // 1. High-resolution wheel rim (segs=96)
    let rim = forma_core::primitives::make_pipe(1.0, 0.88, 0.14, 96, 1).unwrap();
    let rinv = MeshInvariants::compute(&rim);
    assert!(rinv.is_valid_solid() && rinv.genus == 1 && rinv.faces == 96 * 4, "rim={rinv:?}");

    // 2. Vertical wheel spoke/rivet ring via radial(axis='x') & radial(axis='y')
    let rivet = forma_core::primitives::make_box(0.06, 0.04, 0.04, 2);
    let ring_x = forma_core::ops::array_radial_ex(&rivet, 80, 0.95, 'x', true, 3).unwrap();
    let xinv = MeshInvariants::compute(&ring_x);
    assert!(xinv.is_valid_solid() && xinv.components == 80, "ring_x={xinv:?}");
    let xbb = ring_x.aabb();
    assert!((xbb.size().x - 0.06).abs() < 1e-4 && xbb.size().y > 1.8 && xbb.size().z > 1.8, "axis=x ring should lie in YZ plane: {xbb:?}");

    let ring_y = forma_core::ops::array_radial_ex(&rivet, 12, 1.0, 'y', true, 4).unwrap();
    let yinv = MeshInvariants::compute(&ring_y);
    assert!(yinv.is_valid_solid() && yinv.components == 12);
    let ybb = ring_y.aabb();
    assert!((ybb.size().y - 0.04).abs() < 1e-4 && ybb.size().x > 1.8 && ybb.size().z > 1.8, "axis=y ring should lie in XZ plane: {ybb:?}");

    // 3. 100-instance disjoint linear array passes via O(1) AABB fast-path
    let plank = forma_core::primitives::make_box(0.05, 1.0, 0.02, 5);
    let deck = forma_core::ops::array_linear(&plank, 100, Vec3::new(0.1, 0.0, 0.0), true, 6).unwrap();
    let dinv = MeshInvariants::compute(&deck);
    assert!(dinv.is_valid_solid() && dinv.components == 100, "deck={dinv:?}");
}

#[test]
fn test_bevel_xy_clamping_solidify_guard_and_bvh_self_intersection() {
    use forma_core::boolean::has_self_intersections;

    // 1. Wide top_rim bevel on a thin bar (0.2 x 4.0 x 4.0) MUST clamp in XY without self-intersection
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("bar", 0.2, 4.0, 4.0, Vec3::ZERO).unwrap();
    let binv = s.bevel("bar", &EdgeSelector::TopRim, 0.5, 3).unwrap();
    assert!(binv.is_valid_solid(), "clamped bar bevel must be valid solid: {binv:?}");
    assert!(!has_self_intersections(s.get_part("bar").unwrap()), "clamped bar bevel must not self-intersect");

    // 2. Wide outer_rim bevel on a narrow cylinder (r=0.5, h=4.0) MUST clamp safely in XY
    s.add_cyl("rod", 0.5, 4.0, 24, Vec3::ZERO, 'z').unwrap();
    let rinv = s.bevel("rod", &EdgeSelector::OuterRim, 0.9, 3).unwrap();
    assert!(rinv.is_valid_solid());
    assert!(!has_self_intersections(s.get_part("rod").unwrap()));

    // 3. Micro-scale (mm) bevel + shell work cleanly with scale-relative Z tolerances
    let mut sm = Scene::new();
    sm.strict_manifold = true;
    sm.add_box("tiny", 0.002, 0.002, 0.001, Vec3::ZERO).unwrap();
    let tinv = sm.bevel("tiny", &EdgeSelector::OuterRim, 0.0002, 2).unwrap();
    assert!(tinv.is_valid_solid(), "micro-scale bevel failed: {tinv:?}");
    let shinv = sm.shell("tiny", 0.0002, true).unwrap();
    assert!(shinv.is_valid_solid(), "micro-scale shell failed: {shinv:?}");

    // 4. Excessive shell height (closed & open) and excessive solidify thickness are rejected
    let mut sg = Scene::new();
    sg.add_box("flat", 2.0, 2.0, 0.4, Vec3::ZERO).unwrap();
    assert!(sg.shell("flat", 0.25, false).is_err(), "closed shell exceeding half height must err");
    assert!(sg.shell("flat", 0.45, true).is_err(), "open shell exceeding full height must err");

    let thin_box = forma_core::primitives::make_box(0.4, 0.4, 1.0, 1);
    assert!(
        forma_core::deform::solidify_mesh(&thin_box, 0.35, -1.0, true, 2).is_err(),
        "excessive solidify thickness inverting inner wall must err"
    );

    // 5. BVH self-intersection detector: false on clean box, true when top cap plunges through bottom cap
    let clean = forma_core::primitives::make_box(2.0, 2.0, 2.0, 3);
    assert!(!has_self_intersections(&clean));
    // Extrude top face up by 1.0, then plunge those top vertices down to z = -2.0 through the bottom face!
    let mut plunged = forma_core::ops::extrude_faces(&clean, &FaceSelector::Top, 1.0, None, 4).unwrap();
    assert!(!has_self_intersections(&plunged));
    for v in &mut plunged.verts {
        if v.z > 1.5 {
            v.z = -2.0;
        }
    }
    assert!(has_self_intersections(&plunged), "plunged self-intersecting mesh must be flagged");
}

#[test]
fn test_rim_breaking_scallop_cuts() {
    use forma_core::boolean::boolean_batch;
    use forma_core::primitives::make_cylinder;

    // Hollow ring base: cyl(0.6, 0.5, segs=48) | cut(cyl(0.25, 1))
    let mut base_s = Scene::new();
    base_s.strict_manifold = true;
    base_s.add_cyl("ring", 0.6, 0.5, 48, Vec3::ZERO, 'z').unwrap();
    base_s.add_cyl("bore", 0.25, 1.0, 32, Vec3::ZERO, 'z').unwrap();
    base_s.boolean_parts("ring", "bore", BoolOp::Difference, false).unwrap();
    let base = (**base_s.get_part("ring").unwrap()).clone();

    let pts = [
        Vec3::new(0.58, 0.0, 0.0),
        Vec3::new(0.29, 0.502, 0.0),
        Vec3::new(-0.29, 0.502, 0.0),
        Vec3::new(-0.58, 0.0, 0.0),
        Vec3::new(-0.29, -0.502, 0.0),
        Vec3::new(0.29, -0.502, 0.0),
    ];

    // 1. Single failing 120-deg cut alone
    let mut c120 = make_cylinder(0.05, 0.7, 32, 10);
    c120.translate(pts[2]);
    let single = forma_core::boolean::boolean_op(&base, &c120, BoolOp::Difference, None, 11).unwrap();
    let sinv = MeshInvariants::compute(&single);
    assert!(sinv.is_valid_solid() && sinv.genus == 1, "single 120-deg scallop cut failed: {sinv:?}");

    // 2. All 6 batched cuts
    let tools: Vec<_> = pts
        .iter()
        .map(|&p| {
            let mut c = make_cylinder(0.05, 0.7, 32, 12);
            c.translate(p);
            c
        })
        .collect();
    let batched = boolean_batch(&base, &tools, BoolOp::Difference, None, 13).unwrap();
    let binv = MeshInvariants::compute(&batched);
    assert!(binv.is_valid_solid() && binv.genus == 1, "batched 6 scallop cuts failed: {binv:?}");

    // 3. All 6 sequential cuts
    let mut seq = base;
    for (i, t) in tools.iter().enumerate() {
        seq = forma_core::boolean::boolean_op(&seq, t, BoolOp::Difference, None, 20 + i as u32).unwrap();
    }
    let qinv = MeshInvariants::compute(&seq);
    assert!(qinv.is_valid_solid() && qinv.genus == 1, "sequential 6 scallop cuts failed: {qinv:?}");
}

#[test]
fn test_batch_hole_rows_8_to_20_holes_all_scales() {
    use forma_core::boolean::boolean_batch;
    use forma_core::primitives::{make_box, make_cylinder};

    for &n in &[8usize, 12, 20] {
        let len = (n + 1) as f64;
        let plate = make_box(len, 2.0, 0.5, 1);
        let tools: Vec<_> = (0..n)
            .map(|i| {
                let x = -0.5 * ((n - 1) as f64) + (i as f64);
                let mut c = make_cylinder(0.2, 1.0, 32, 2);
                c.translate(Vec3::new(x, 0.0, 0.0));
                c
            })
            .collect();
        let res = boolean_batch(&plate, &tools, BoolOp::Difference, None, 3).unwrap();
        let inv = MeshInvariants::compute(&res);
        assert!(
            inv.is_valid_solid() && inv.genus == n as i64,
            "batch {n}-hole row failed (expected g={n}): {inv:?}"
        );
    }

    // Also verify high-scale L=20 and compact L=2 8-hole rows
    for &scale in &[2.0_f64, 20.0_f64] {
        let n = 8usize;
        let plate = make_box(scale, 0.2 * scale, 0.05 * scale, 10);
        let r = 0.02 * scale;
        let tools: Vec<_> = (0..n)
            .map(|i| {
                let x = (-0.42 + 0.84 * (i as f64) / ((n - 1) as f64)) * scale;
                let mut c = make_cylinder(r, 0.2 * scale, 32, 11);
                c.translate(Vec3::new(x, 0.0, 0.0));
                c
            })
            .collect();
        let res = boolean_batch(&plate, &tools, BoolOp::Difference, None, 12).unwrap();
        let inv = MeshInvariants::compute(&res);
        assert!(
            inv.is_valid_solid() && inv.genus == n as i64,
            "scaled L={scale} batch 8-hole row failed: {inv:?}"
        );
    }
}

#[test]
fn test_twisted_loft_shell_cut_and_scale_invariant_vol() {
    use std::f64::consts::PI;

    // 1. Scale-invariant negligible-volume check: tiny 1e-4 cube passes, giant pancake fails
    let mut s_vol = Scene::new();
    s_vol.strict_manifold = true;
    let tiny_inv = s_vol.add_box("tiny", 1e-4, 1e-4, 1e-4, Vec3::ZERO).unwrap();
    assert!(tiny_inv.is_valid_solid());
    let pancake = forma_core::primitives::make_box(1000.0, 1000.0, 1e-10, 1);
    assert!(MeshInvariants::compute(&pancake).has_negligible_volume());

    // 2. Twisted rounded-triangle loft from Issues #10 & #11
    let n = 48usize;
    let levels = [0.0_f64, 0.10, 0.20, 0.30];
    let make_ring = |r_base: f64, flip: bool| -> Vec<f64> {
        let phase = if flip { PI } else { 0.0 };
        (0..n)
            .map(|i| {
                let phi = 2.0 * PI * (i as f64) / (n as f64);
                r_base * (1.0 + 0.22 * (3.0 * (phi + phase)).cos())
            })
            .collect()
    };
    let build_sections = |r_base: f64, z0: f64, ztop: f64, sub: usize| -> Vec<(f64, Vec<(f64, f64)>)> {
        let ra = make_ring(r_base, false);
        let rb = make_ring(r_base, true);
        let mut raw: Vec<(f64, Vec<f64>)> = Vec::new();
        for l in 0..(levels.len() - 1) {
            for s in 0..sub {
                let f = (s as f64) / (sub as f64);
                let w = 0.5 - 0.5 * (PI * f).cos();
                let (a, b) = if l % 2 == 0 { (&ra, &rb) } else { (&rb, &ra) };
                let zl = (levels[l] + f * (levels[l + 1] - levels[l])).max(z0);
                let rs: Vec<f64> = (0..n).map(|i| a[i] * (1.0 - w) + b[i] * w).collect();
                raw.push((zl, rs));
            }
        }
        let last = if (levels.len() - 1) % 2 == 0 { ra } else { rb };
        raw.push((if ztop > levels[3] { ztop } else { levels[3] }, last));
        let mut dedup: Vec<(f64, Vec<f64>)> = Vec::new();
        for (z, r) in raw {
            if let Some(prev) = dedup.last_mut() {
                if (prev.0 - z).abs() < 1e-9 {
                    *prev = (z, r);
                    continue;
                }
            }
            dedup.push((z, r));
        }
        dedup
            .into_iter()
            .map(|(z, rs)| {
                let poly: Vec<(f64, f64)> = (0..n)
                    .map(|i| {
                        let phi = 2.0 * PI * (i as f64) / (n as f64);
                        (rs[i] * phi.cos(), rs[i] * phi.sin())
                    })
                    .collect();
                (z, poly)
            })
            .collect()
    };

    // shell(0.01, open_top=true) and solidify on twisted loft at SUB=1, 2 -> g=0
    for sub in [1usize, 2] {
        let outer = forma_core::primitives::make_loft(&build_sections(0.065, 0.0, 0.30, sub), n, 10).unwrap();
        let shelled = forma_core::ops::shell_solid(&outer, 0.01, true, 11).unwrap();
        let sh_inv = MeshInvariants::compute(&shelled);
        assert!(sh_inv.is_valid_solid() && sh_inv.genus == 0, "twisted loft shell SUB={sub}: {sh_inv:?}");

        let solidified = forma_core::deform::solidify_mesh(&outer, 0.01, -1.0, true, 12).unwrap();
        let so_inv = MeshInvariants::compute(&solidified);
        assert!(so_inv.is_valid_solid() && so_inv.genus == 0, "twisted loft solidify SUB={sub}: {so_inv:?}");
    }

    // outer_loft | cut(inner_loft) at SUB=7, 8 -> WT=ok NM=0 g=0
    for sub in [7usize, 8] {
        let outer = forma_core::primitives::make_loft(&build_sections(0.065, 0.0, 0.30, sub), n, 20).unwrap();
        let inner = forma_core::primitives::make_loft(&build_sections(0.055, 0.01, 0.32, sub), n, 21).unwrap();
        let cut = forma_core::boolean::boolean_op(&outer, &inner, BoolOp::Difference, None, 22).unwrap();
        let cinv = MeshInvariants::compute(&cut);
        assert!(cinv.is_valid_solid() && cinv.genus == 0, "twisted loft cut SUB={sub}: {cinv:?}");
    }
}

#[test]
fn test_strict_volume_floor_is_relative_to_the_part() {
    use forma_core::primitives::make_box;
    let strict = || {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s
    };

    // A real solid passes at any size, down to a 0.1 mm cube that an absolute 1e-12 floor refused.
    for size in [1e-5, 1e-4, 1e-2, 1.0, 1e3, 1e30] {
        strict()
            .set_part("cube", make_box(size, size, size, 1))
            .unwrap_or_else(|e| panic!("cube of {size} refused: {e:?}"));
    }
    // Long and thin is not flat.
    for (x, y, z) in [(1000.0, 1.0, 0.001), (1e5, 1.0, 1.0), (1e6, 1e-3, 1e-3)] {
        strict()
            .set_part("bar", make_box(x, y, z, 1))
            .unwrap_or_else(|e| panic!("{x} x {y} x {z} refused: {e:?}"));
    }
    // Copies far apart are small next to their bounding box, but each one is solid.
    for gap in [1e3, 1e6, 1e9, 1e12] {
        let mut s = strict();
        s.add_box("b", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        let inv = s
            .array_linear("b", 3, Vec3::new(gap, 0.0, 0.0), true)
            .unwrap_or_else(|e| panic!("3 copies {gap} apart refused: {e:?}"));
        assert_eq!(inv.components, 3);
    }
    // A sheet is refused once its thickness drops under about a billionth of its width. The first three
    // pairs sit a factor of ten either side of that line, the last pair about 1.8 above and 1.4 below.
    for (side, thick) in [(1000.0, 1e-5), (1e4, 1e-4), (100.0, 1e-6), (1000.0, 5e-6)] {
        strict()
            .set_part("sheet", make_box(side, side, thick, 1))
            .unwrap_or_else(|e| panic!("{side} x {side} x {thick} refused: {e:?}"));
    }
    for (side, thick) in [(1000.0, 1e-6), (1e4, 1e-5), (100.0, 1e-7), (1000.0, 2e-6)] {
        let err = strict().set_part("sheet", make_box(side, side, thick, 1)).unwrap_err();
        assert!(format!("{err:?}").contains("negligible volume"), "{side} x {side} x {thick}: {err:?}");
    }

    // Without strict the part is kept, and only the sheet is warned about.
    let mut s = Scene::new();
    s.set_part("cube", make_box(1e-4, 1e-4, 1e-4, 1)).unwrap();
    s.set_part("sheet", make_box(1e3, 1e3, 1e-6, 1)).unwrap();
    let obs = s.observe(0.0, None);
    assert!(obs.warnings.iter().any(|w| w.contains("part 'sheet' invalid solid")), "{:?}", obs.warnings);
    assert!(!obs.warnings.iter().any(|w| w.contains("part 'cube'")), "{:?}", obs.warnings);

    // The library predicate agrees with strict.
    assert!(MeshInvariants::compute(&make_box(1e-4, 1e-4, 1e-4, 1)).is_valid_solid());
    assert!(!MeshInvariants::compute(&make_box(1e3, 1e3, 1e-6, 1)).is_valid_solid());
    // An inside-out solid has negative volume, which is not a volume to build on.
    let mut inside_out = make_box(1.0, 1.0, 1.0, 1);
    inside_out.flip_winding();
    assert!(MeshInvariants::compute(&inside_out).has_negligible_volume());
    // A volume that is not a number, or an area of zero, is never a volume to build on.
    let mut inv = MeshInvariants::compute(&make_box(1.0, 1.0, 1.0, 1));
    assert!(!inv.has_negligible_volume());
    inv.signed_volume = f64::INFINITY;
    assert!(inv.has_negligible_volume());
    inv.signed_volume = 1.0;
    inv.surface_area = 0.0;
    assert!(inv.has_negligible_volume());
}

#[test]
fn test_shell_preserves_walls_on_notches_and_holes() {
    // 1. L-shaped tray: outline area=5, inward 0.1 offset area=3.84 -> wall section=1.16, vol=1.544
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_extrude_2d(
        "l_tray",
        &[(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)],
        0.0,
        1.0,
    )
    .unwrap();
    let l_inv = s.shell("l_tray", 0.1, true).unwrap();
    assert!(l_inv.is_valid_solid(), "l_tray invalid: {l_inv:?}");
    assert!((l_inv.volume - 1.544).abs() < 1e-3, "l_tray vol={}, expected 1.544", l_inv.volume);
    let l_sec = s.section_z("l_tray", 0.5).unwrap();
    assert_eq!(l_sec.loops, 2, "l_tray section at z=0.5 should have outer+inner loop, got {:?}", l_sec);
    assert!((l_sec.area - 1.16).abs() < 1e-3, "l_tray section area={}, expected 1.16", l_sec.area);

    // 2. U-shaped tray: outline area = 8 (4*3 - 2*2); inward 0.1 shell has exact volume 2.384.
    s.add_extrude_2d(
        "u_tray",
        &[
            (0.0, 0.0),
            (4.0, 0.0),
            (4.0, 3.0),
            (3.0, 3.0),
            (3.0, 1.0),
            (1.0, 1.0),
            (1.0, 3.0),
            (0.0, 3.0),
        ],
        0.0,
        1.0,
    )
    .unwrap();
    let u_inv = s.shell("u_tray", 0.1, true).unwrap();
    assert!(u_inv.is_valid_solid(), "u_tray invalid: {u_inv:?}");
    assert!((u_inv.volume - 2.384).abs() < 1e-3, "u_tray vol={}, expected 2.384", u_inv.volume);

    // 3. Box with a through-hole: 4x4x1 minus cyl(r=0.5), shelled by 0.1 -> ~3.237 with 0.1 wall around hole
    s.add_box("holed", 4.0, 4.0, 1.0, Vec3::ZERO).unwrap();
    s.add_cyl("hole", 0.5, 3.0, 32, Vec3::ZERO, 'z').unwrap();
    s.boolean_parts("holed", "hole", BoolOp::Difference, false).unwrap();
    let h_inv = s.shell("holed", 0.1, true).unwrap();
    assert!(h_inv.is_valid_solid() && h_inv.genus == 1, "holed shell invalid: {h_inv:?}");
    assert!((h_inv.volume - 3.231).abs() < 0.01, "holed shell vol={}, expected ~3.231", h_inv.volume);
    let h_sec = s.section_z("holed", 0.0).unwrap();
    assert_eq!(h_sec.loops, 4, "expected 4 loops (outer box, cavity wall, hole wall, bore), got {:?}", h_sec);

    // 4. Plain box(4,4,1) control: vol=3.004
    s.add_box("plain", 4.0, 4.0, 1.0, Vec3::ZERO).unwrap();
    let p_inv = s.shell("plain", 0.1, true).unwrap();
    assert!(p_inv.is_valid_solid());
    assert!((p_inv.volume - 3.004).abs() < 1e-3, "plain vol={}, expected 3.004", p_inv.volume);
}

#[test]
fn test_bevel_vertical_after_hole_cut_and_curved_wall_guard() {
    // 1. Cut hole first, then bevel(vertical, 0.2, segs=3) -> must match bevel-first cut-second
    let mut s_after = Scene::new();
    s_after.strict_manifold = true;
    s_after.add_box("a", 4.0, 2.0, 0.4, Vec3::ZERO).unwrap();
    s_after.add_cyl("h", 0.5, 1.0, 32, Vec3::ZERO, 'z').unwrap();
    s_after.boolean_parts("a", "h", BoolOp::Difference, false).unwrap();
    let inv_after = s_after.bevel("a", &EdgeSelector::Vertical, 0.2, 3).unwrap();

    let mut s_before = Scene::new();
    s_before.strict_manifold = true;
    s_before.add_box("a", 4.0, 2.0, 0.4, Vec3::ZERO).unwrap();
    s_before.bevel("a", &EdgeSelector::Vertical, 0.2, 3).unwrap();
    s_before.add_cyl("h", 0.5, 1.0, 32, Vec3::ZERO, 'z').unwrap();
    let inv_before = s_before.boolean_parts("a", "h", BoolOp::Difference, false).unwrap();

    assert!(inv_after.is_valid_solid() && inv_after.genus == 1, "inv_after={inv_after:?}");
    assert!(
        (inv_after.volume - inv_before.volume).abs() < 1e-3,
        "cut-then-bevel vol={} vs bevel-then-cut vol={}",
        inv_after.volume,
        inv_before.volume
    );
    let sec = s_after.section_z("a", 0.0).unwrap();
    assert_eq!(sec.loops, 2, "expected outer + hole loop, got {:?}", sec);

    // 2. Curved 32-gon vertical cylinder must not be chewed up by EdgeSelector::Vertical
    let mut s_cyl = Scene::new();
    s_cyl.add_cyl("c", 1.0, 0.4, 32, Vec3::ZERO, 'z').unwrap();
    assert!(
        s_cyl.bevel("c", &EdgeSelector::Vertical, 0.1, 1).is_err(),
        "smooth cylinder has no sharp vertical corners to bevel"
    );

    // 3. Fallback general polyhedron bevel with segs > 1 emits warning via bevel_edges_with_warning
    let b = forma_core::primitives::make_box(2.0, 2.0, 2.0, 1);
    let (res, warn) = forma_core::ops::bevel_edges_with_warning(&b, &EdgeSelector::All, 0.3, 4, 2).unwrap();
    assert!(MeshInvariants::compute(&res).is_valid_solid());
    assert!(warn.is_some_and(|w| w.contains("fell back to 1-segment chamfer")));
}

#[test]
fn test_snapshot_restores_last_modified_and_mesh_materials() {
    // 1. checkpoint/rollback/undo must restore last_modified so merged_mesh(None) exports the active part
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("base", 2.0, 2.0, 1.0, Vec3::ZERO).unwrap();
    s.add_cyl("pin", 0.3, 1.5, 16, Vec3::ZERO, 'z').unwrap();
    assert_eq!(s.last_part_name(), Some("pin"));
    s.checkpoint("v1");

    s.add_sphere("temp", 0.5, 16, 12, Vec3::new(3.0, 0.0, 0.0)).unwrap();
    assert_eq!(s.last_part_name(), Some("temp"));

    s.rollback("v1").unwrap();
    assert_eq!(s.last_part_name(), Some("pin"));
    let exported = s.merged_mesh(None).unwrap();
    let pin = s.get_part("pin").unwrap();
    assert_eq!(exported.faces.len(), pin.faces.len());

    s.undo().unwrap();
    assert_eq!(s.last_part_name(), Some("temp"));

    // 2. append_mesh must not bleed slot-0 custom material onto an uncolored appended mesh
    let mut colored = forma_core::primitives::make_box(1.0, 1.0, 1.0, 1);
    colored.assign_material(
        forma_core::Material {
            name: "red".into(),
            color: [1.0, 0.0, 0.0, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            ..Default::default()
        },
        None,
    );
    let mut plain = forma_core::primitives::make_box(1.0, 1.0, 1.0, 2);
    plain.translate(Vec3::new(3.0, 0.0, 0.0));
    let plain_faces = plain.faces.len();
    colored.append_mesh(&plain);
    assert_eq!(colored.materials.len(), 2);
    assert_eq!(colored.materials[1], forma_core::Material::default());
    for f in &colored.faces[(colored.faces.len() - plain_faces)..] {
        assert_eq!(f.mat_id, 1);
    }

    // 3. triangulated() preserves materials, mat_id, smooth_angle_deg, and UVs
    colored.smooth_angle_deg = Some(35.0);
    colored.weighted_normals = true;
    for f in &mut colored.faces {
        f.uvs = vec![[0.0, 0.0]; f.verts.len()];
    }
    let tri = colored.triangulated();
    assert_eq!(tri.materials, colored.materials);
    assert_eq!(tri.smooth_angle_deg, Some(35.0));
    assert!(tri.weighted_normals);
    assert!(tri.faces.iter().all(|f| f.uvs.len() == 3));
    assert!(tri.faces.iter().any(|f| f.mat_id == 1));

    // 4. STEP exporter emits non-zero orthogonal ref_dir even if first face edge is zero-length
    let mut poly = forma_core::primitives::make_box(1.0, 1.0, 1.0, 3);
    let v0 = poly.faces[0].verts[0];
    poly.faces[0].verts.insert(1, v0); // repeated vertex on edge 0..1
    let step = String::from_utf8(forma_core::export::write_step_bytes(&poly).unwrap()).unwrap();
    assert!(!step.contains("DIRECTION('',(0.00000000,0.00000000,0.00000000))"), "zero DIRECTION in STEP");
}

#[test]
fn test_unit_scale_tiny_hole_and_close_shell_holes() {
    // 1. Unit-scale box (scale=5.0 inside 0.25..8.0) with a 0.0005 radius cutter must normalize to feature scale
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("plate", 5.0, 5.0, 5.0, Vec3::ZERO).unwrap();
    s.add_cyl("pinhole", 0.0005, 10.0, 16, Vec3::ZERO, 'z').unwrap();
    let inv = s.boolean_parts("plate", "pinhole", BoolOp::Difference, false).unwrap();
    assert!(inv.is_valid_solid() && inv.genus == 1, "unit-scale box with tiny hole failed: {inv:?}");

    // 2. Shelling a prism with two closely spaced holes whose expanded walls overlap must error cleanly
    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    s2.add_box("blk", 4.0, 4.0, 1.0, Vec3::ZERO).unwrap();
    s2.add_cyl("h1", 0.4, 2.0, 24, Vec3::new(-0.5, 0.0, 0.0), 'z').unwrap();
    s2.boolean_parts("blk", "h1", BoolOp::Difference, false).unwrap();
    s2.add_cyl("h2", 0.4, 2.0, 24, Vec3::new(0.5, 0.0, 0.0), 'z').unwrap();
    s2.boolean_parts("blk", "h2", BoolOp::Difference, false).unwrap();
    // Gap between holes is 0.2 -> wall thickness 0.15 per hole (0.30 total) collides
    let err = s2.shell("blk", 0.15, true).unwrap_err();
    assert!(
        format!("{err}").contains("between adjacent holes"),
        "expected adjacent-hole clearance error, got {err}"
    );
}

#[test]
fn test_sweep_and_sweep_advanced_share_initial_frame() {
    // Non-square profile along +X so a 90-degree frame flip would swap Y and Z extents.
    let prof = [(-0.4, -0.1), (0.4, -0.1), (0.4, 0.1), (-0.4, 0.1)];
    let path = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)];
    let plain = forma_core::primitives::make_sweep(&prof, &path, false, 1).unwrap();
    let adv = forma_core::curves::make_sweep_advanced(&prof, &path, 1.0, 0.0, false, 2).unwrap();
    let sz_plain = plain.aabb().size();
    let sz_adv = adv.aabb().size();
    assert!(
        (sz_plain - sz_adv).len() < 1e-9,
        "make_sweep ({sz_plain:?}) and make_sweep_advanced ({sz_adv:?}) must agree on frame orientation"
    );
}

#[test]
fn test_deform_curve_on_3d_bezier_has_no_false_self_intersection() {
    let path = forma_core::curves::eval_bezier_3d(
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.2),
            Vec3::new(2.5, 0.8, 1.2),
            Vec3::new(3.5, 0.0, 0.0),
        ],
        24,
    )
    .unwrap();
    let beam = forma_core::primitives::make_box(3.5, 0.3, 0.3, 1);
    let curved = forma_core::deform::deform_curve(&beam, &path, 'x', 2).unwrap();
    let mut s = Scene::new();
    s.strict_manifold = true;
    let inv = s.set_part("curved", curved).expect("smooth curved beam must pass strict manifold check");
    assert!(inv.is_valid_solid());
}

#[test]
fn test_issue_82_glb_base_color_srgb_to_linear_roundtrip() {
    let mut b = forma_core::primitives::make_box(1.0, 1.0, 1.0, 1);
    let srgb = [0.5_f32, 0.2, 0.8, 0.75];
    b.assign_material(
        forma_core::Material {
            name: "swatch".into(),
            color: srgb,
            metallic: 0.2,
            roughness: 0.7,
            ..Default::default()
        },
        None,
    );

    let parse_glb_base_color = |glb: &[u8]| -> [f64; 4] {
        let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
        let v: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
        let arr = v["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
            .as_array()
            .unwrap();
        [
            arr[0].as_f64().unwrap(),
            arr[1].as_f64().unwrap(),
            arr[2].as_f64().unwrap(),
            arr[3].as_f64().unwrap(),
        ]
    };

    // Expected IEC 61966-2-1 linear RGB values (alpha stays linear)
    let expected_lin = [0.21404114_f64, 0.03310477, 0.60382734, 0.75];

    // Single-mesh GLB export
    let single_glb = forma_core::export::write_glb_bytes(&b, true).unwrap();
    let single_bc = parse_glb_base_color(&single_glb);
    for i in 0..4 {
        assert!(
            (single_bc[i] - expected_lin[i]).abs() < 1e-4,
            "single GLB baseColorFactor[{i}]={} != expected {}",
            single_bc[i],
            expected_lin[i]
        );
    }

    // Multi-part scene GLB export
    let mut scene = Scene::new();
    scene.set_part("swatch", b).unwrap();
    let scene_glb = scene.export_scene_glb_bytes(true).unwrap();
    let scene_bc = parse_glb_base_color(&scene_glb);
    for i in 0..4 {
        assert!(
            (scene_bc[i] - expected_lin[i]).abs() < 1e-4,
            "scene GLB baseColorFactor[{i}]={} != expected {}",
            scene_bc[i],
            expected_lin[i]
        );
    }

    // Importing the GLB back converts linear -> sRGB losslessly
    let reimported = forma_core::import::read_glb_bytes_with_opts(&single_glb, None).unwrap();
    assert_eq!(reimported.materials.len(), 1);
    for (i, &expected) in srgb.iter().enumerate() {
        assert!(
            (reimported.materials[0].color[i] - expected).abs() < 1e-4,
            "round-trip sRGB color[{i}]={} != {expected}",
            reimported.materials[0].color[i],
        );
    }
}

#[test]
fn test_issue_93_open_top_requires_flat_top_face() {
    let sph = forma_core::primitives::make_sphere(1.0, 24, 16, 1);
    let err = forma_core::ops::shell_solid(&sph, 0.1, true, 2).unwrap_err();
    assert!(err.contains("open_top=true"), "expected open_top error on sphere, got {err}");
    let err2 = forma_core::deform::solidify_mesh(&sph, 0.1, -1.0, true, 3).unwrap_err();
    assert!(err2.contains("open_top=true"), "expected open_top error on solidify sphere, got {err2}");

    let mut hcyl = forma_core::primitives::make_cylinder(1.0, 3.0, 24, 4);
    hcyl.rotate_deg(0.0, 90.0, 0.0);
    assert!(forma_core::ops::shell_solid(&hcyl, 0.1, true, 5).is_err());

    // Closed shell (open_top=false) on sphere still works cleanly
    let closed = forma_core::ops::shell_solid(&sph, 0.1, false, 6).unwrap();
    let cinv = MeshInvariants::compute(&closed);
    assert!(cinv.is_valid_solid() && cinv.components == 2);
}

#[test]
fn test_issue_94_bevel_general_polyhedron_is_deterministic() {
    let build = || -> Vec<u8> {
        let mut m = forma_core::primitives::make_box(2.0, 1.0, 1.0, 1);
        m = forma_core::ops::bevel_edges(&m, &EdgeSelector::All, 0.1, 1, 2).unwrap();
        let stats = forma_core::uv::unwrap_lscm(&mut m, 45.0, 0.01).unwrap();
        assert_eq!(stats.inverted_tris, 0);
        forma_core::export::write_glb_bytes(&m, true).unwrap()
    };
    let first = build();
    for _ in 0..8 {
        assert_eq!(build(), first, "bevel(all) + unwrap() must produce byte-identical GLB");
    }
}

#[test]
fn test_issue_81_remesh_voxel_preserves_center_all_axes() {
    for &vs in &[0.03, 0.05, 0.1] {
        let b = forma_core::primitives::make_box(1.0, 1.0, 1.0, 1);
        let r = forma_core::remesh::remesh_voxel(&b, vs, 2).unwrap();
        let c = r.aabb().center();
        assert!(
            c.len() < 1e-3,
            "voxel_size={vs}: expected center near (0,0,0), got {c:?}"
        );
    }
    let mut b_off = forma_core::primitives::make_box(1.0, 1.0, 1.0, 3);
    b_off.translate(Vec3::new(10.0, 10.0, 10.0));
    let r_off = forma_core::remesh::remesh_voxel(&b_off, 0.1, 4).unwrap();
    let c_off = r_off.aabb().center();
    assert!(
        (c_off - Vec3::new(10.0, 10.0, 10.0)).len() < 1e-3,
        "translated box center shifted to {c_off:?}"
    );
}

#[test]
fn test_issue_78_high_res_twisted_loft_shell_and_cut() {
    use forma_core::boolean::has_self_intersections;
    use std::f64::consts::PI;

    let side = 0.20_f64;
    let r_corner = 0.03_f64;
    let inr = side / (2.0 * 3.0_f64.sqrt());
    let cd = 2.0 * (inr - r_corner);
    let levels = [0.0_f64, 0.10, 0.20, 0.30];

    // Exact rounded-equilateral-triangle polar radius sampler from issue #78
    let polar_radii = |n: usize, flip: bool, rr: f64| -> Vec<f64> {
        let samples = 240usize;
        let mut boundary: Vec<(f64, f64)> = Vec::with_capacity(3 * samples);
        for k in 0..3 {
            let t = (90.0 + 120.0 * (k as f64) + if flip { 180.0 } else { 0.0 }).to_radians();
            let (cx, cy) = (cd * t.cos(), cd * t.sin());
            for j in 0..samples {
                let a = t - 60.0_f64.to_radians() + 120.0_f64.to_radians() * (j as f64) / (samples as f64);
                boundary.push((cx + rr * a.cos(), cy + rr * a.sin()));
            }
        }
        let m = boundary.len();
        (0..n)
            .map(|i| {
                let phi = 2.0 * PI * (i as f64) / (n as f64);
                let (dx, dy) = (phi.cos(), phi.sin());
                let mut best = f64::INFINITY;
                for j in 0..m {
                    let (x1, y1) = boundary[j];
                    let (x2, y2) = boundary[(j + 1) % m];
                    let (ex, ey) = (x2 - x1, y2 - y1);
                    let den = dx * ey - dy * ex;
                    if den.abs() < 1e-15 {
                        continue;
                    }
                    let t = (x1 * ey - y1 * ex) / den;
                    let u = (x1 * dy - y1 * dx) / den;
                    if t > 0.0 && (-1e-9..=1.0 + 1e-9).contains(&u) && t < best {
                        best = t;
                    }
                }
                best
            })
            .collect()
    };

    let build_sections = |n: usize, sub: usize, rr: f64, z0: f64, ztop: f64| -> Vec<(f64, Vec<(f64, f64)>)> {
        let ra = polar_radii(n, false, rr);
        let rb = polar_radii(n, true, rr);
        let mut raw: Vec<(f64, Vec<f64>)> = Vec::new();
        for l in 0..3 {
            let (a, b) = if l % 2 == 0 { (&ra, &rb) } else { (&rb, &ra) };
            for s in 0..sub {
                let f = (s as f64) / (sub as f64);
                let w = 0.5 - 0.5 * (PI * f).cos();
                let zl = (levels[l] + f * (levels[l + 1] - levels[l])).max(z0);
                let rs: Vec<f64> = (0..n).map(|i| a[i] * (1.0 - w) + b[i] * w).collect();
                raw.push((zl, rs));
            }
        }
        raw.push((if ztop > levels[3] { ztop } else { levels[3] }, rb));
        let mut dedup: Vec<(f64, Vec<f64>)> = Vec::new();
        for (z, r) in raw {
            if let Some(prev) = dedup.last_mut() {
                if (prev.0 - z).abs() < 1e-9 {
                    *prev = (z, r);
                    continue;
                }
            }
            dedup.push((z, r));
        }
        dedup
            .into_iter()
            .map(|(z, rs)| {
                let z_r = (z * 1e5).round() * 1e-5;
                let poly: Vec<(f64, f64)> = (0..n)
                    .map(|i| {
                        let phi = 2.0 * PI * (i as f64) / (n as f64);
                        let x = (rs[i] * phi.cos() * 1e5).round() * 1e-5;
                        let y = (rs[i] * phi.sin() * 1e5).round() * 1e-5;
                        (x, y)
                    })
                    .collect();
                (z_r, poly)
            })
            .collect()
    };

    // Part 1: shell(0.01) must succeed even when vertical section spacing dz <= thickness (SUB >= 9..15)
    for (n, sub) in [(48usize, 9usize), (48, 10), (48, 12), (48, 15), (96, 12)] {
        let outer = forma_core::primitives::make_loft(&build_sections(n, sub, r_corner, 0.0, 0.30), n, 1).unwrap();
        for open_top in [true, false] {
            let shelled = forma_core::ops::shell_solid(&outer, 0.01, open_top, 2)
                .unwrap_or_else(|e| panic!("shell(0.01, open_top={open_top}) failed at N={n} SUB={sub}: {e}"));
            let inv = MeshInvariants::compute(&shelled);
            assert!(
                inv.is_valid_solid() && inv.genus == 0 && !has_self_intersections(&shelled),
                "invalid shell(0.01, open_top={open_top}) at N={n} SUB={sub}: {inv:?}"
            );
        }
    }
    // Excessive thickness (> 30 mm corner radius) must still be cleanly rejected
    let outer_48 = forma_core::primitives::make_loft(&build_sections(48, 12, r_corner, 0.0, 0.30), 48, 3).unwrap();
    assert!(
        forma_core::ops::shell_solid(&outer_48, 0.045, true, 4).is_err(),
        "shell exceeding corner radius must still return Err"
    );

    // Part 2: outer_loft | cut(inner_loft) across previously failing (N, SUB) combinations
    for (n, sub) in [
        (32usize, 8usize),
        (32, 12),
        (48, 12),
        (64, 6),
        (64, 10),
        (64, 12),
        (96, 6),
        (96, 8),
        (96, 10),
        (96, 11),
        (96, 12),
        (128, 6),
        (128, 10),
        (128, 12),
    ] {
        let outer = forma_core::primitives::make_loft(&build_sections(n, sub, r_corner, 0.0, 0.30), n, 10).unwrap();
        let inner = forma_core::primitives::make_loft(&build_sections(n, sub, r_corner - 0.01, 0.01, 0.32), n, 11).unwrap();
        let vase = forma_core::boolean::boolean_op(&outer, &inner, BoolOp::Difference, None, 12)
            .unwrap_or_else(|e| panic!("loft cut failed at N={n} SUB={sub}: {e}"));
        let inv = MeshInvariants::compute(&vase);
        assert!(
            inv.is_valid_solid() && inv.genus == 0 && !has_self_intersections(&vase),
            "invalid loft cut at N={n} SUB={sub}: {inv:?}"
        );
    }
}
