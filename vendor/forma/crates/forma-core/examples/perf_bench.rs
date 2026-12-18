//! Microsecond-precision kernel benchmark & manifold invariant check.
//! Run with: cargo run --release -p forma-core --example perf_bench

#![expect(
    clippy::unwrap_used,
    reason = "standalone benchmark harness panics immediately on setup failure"
)]

use forma_core::boolean::BoolOp;
use forma_core::export::write_glb_bytes;
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::ops::{bevel_edges, extrude_faces, inset_faces, shell_solid, subsurf_catmull_clark};
use forma_core::primitives::{make_arc_tube, make_box, make_cylinder, make_revolve, make_sphere};
use forma_core::selector::{EdgeSelector, FaceSelector};
use forma_core::Scene;
use std::time::Instant;

fn bench_us<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    // 1 warmup
    f();
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn main() {
    let mut total_suite_ms = 0.0;

    // --- Microbenchmarks of individual primitives & ops ---
    let us_box = bench_us(200, || { let _ = make_box(2.0, 2.0, 2.0, 1); });
    let us_cyl = bench_us(200, || { let _ = make_cylinder(0.6, 2.0, 32, 1); });
    let us_sph = bench_us(100, || { let _ = make_sphere(1.0, 32, 16, 1); });
    let bowl_prof = [
        (0.55, 0.0), (0.55, 0.15), (0.22, 0.15), (0.22, 0.60),
        (0.35, 0.60), (1.0, 1.30), (0.90, 1.30), (0.30, 0.70),
    ];
    let us_rev = bench_us(100, || { let _ = make_revolve(&bowl_prof, 48, 1).unwrap(); });
    let us_arc = bench_us(100, || {
        let _ = make_arc_tube(Vec3::new(0.55, 0.0, 0.70), 0.42, 0.35, -90.0, 90.0, 0.08, 16, 12, 1).unwrap();
    });

    let b = make_box(2.4, 1.6, 1.0, 1);
    let us_ext = bench_us(100, || { let _ = extrude_faces(&b, &FaceSelector::Top, 0.5, None, 2).unwrap(); });
    let us_ins = bench_us(100, || { let _ = inset_faces(&b, &FaceSelector::Top, 0.2, -0.1, 2).unwrap(); });
    let us_bev_v = bench_us(50, || { let _ = bevel_edges(&b, &EdgeSelector::Vertical, 0.15, 3, 2).unwrap(); });
    let hex = make_cylinder(1.0, 0.8, 6, 1);
    let us_bev_r = bench_us(50, || { let _ = bevel_edges(&hex, &EdgeSelector::OuterRim, 0.1, 1, 2).unwrap(); });
    let us_sub2 = bench_us(50, || { let _ = subsurf_catmull_clark(&b, 2, 2); });
    let us_sub3 = bench_us(20, || { let _ = subsurf_catmull_clark(&b, 3, 2); });

    let bev_box = bevel_edges(&b, &EdgeSelector::Vertical, 0.15, 3, 2).unwrap();
    let us_shell = bench_us(10, || { let _ = shell_solid(&bev_box, 0.15, true, 3).unwrap(); });

    let sub3 = subsurf_catmull_clark(&b, 3, 2);
    let us_inv = bench_us(50, || { let _ = MeshInvariants::compute(&sub3); });
    let us_glb = bench_us(50, || { let _ = write_glb_bytes(&sub3, false).unwrap(); });
    let us_png = bench_us(10, || { let _ = forma_core::render::render_quad_png_bytes(&sub3, 512).unwrap(); });

    println!("=== MICRO-OP MEDIAN LATENCY (us) ===");
    println!("  make_box:     {:8.1} us", us_box);
    println!("  make_cyl(32): {:8.1} us", us_cyl);
    println!("  make_sph:     {:8.1} us", us_sph);
    println!("  make_revolve: {:8.1} us", us_rev);
    println!("  make_arc:     {:8.1} us", us_arc);
    println!("  extrude:      {:8.1} us", us_ext);
    println!("  inset:        {:8.1} us", us_ins);
    println!("  bevel_vert:   {:8.1} us", us_bev_v);
    println!("  bevel_rim:    {:8.1} us", us_bev_r);
    println!("  subsurf(2):   {:8.1} us", us_sub2);
    println!("  subsurf(3):   {:8.1} us", us_sub3);
    println!("  shell_solid:  {:8.1} us", us_shell);
    println!("  invariants:   {:8.1} us", us_inv);
    println!("  write_glb:    {:8.1} us", us_glb);
    println!("  render_512px: {:8.1} us", us_png);

    // --- Full end-to-end macro benchmarks (8 canonical modeling tasks + invariant assertions) ---
    println!("\n=== FULL MODELING PIPELINE LATENCY (ms, median of 3, strict WT=true NM=0) ===");
    let run_case = |name: &str, exp_vol: f64, f: &dyn Fn() -> Scene| -> f64 {
        let mut times = Vec::new();
        let mut last_inv = None;
        for _ in 0..3 {
            let t0 = Instant::now();
            let s = f();
            let mesh = s.merged_mesh(None).unwrap();
            let inv = MeshInvariants::compute(&mesh);
            let _ = write_glb_bytes(&mesh, false).unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_inv = Some(inv);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = times[1];
        let inv = last_inv.unwrap();
        assert!(
            inv.watertight && inv.non_manifold_edges == 0 && (inv.volume - exp_vol).abs() < 0.03,
            "INVARIANT FAILURE on {name}: WT={} NM={} B={} vol={:.4} (exp {:.4})",
            inv.watertight, inv.non_manifold_edges, inv.boundary_edges, inv.volume, exp_vol
        );
        println!("  {:18} {:8.2} ms  V={:5} F={:5}  vol={:.4}  WT=ok", name, med, inv.verts, inv.faces, inv.volume);
        med
    };

    let flange_seq = run_case("flange_plate", 2.5773, &|| {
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
        s
    });
    total_suite_ms += flange_seq;

    total_suite_ms += run_case("l_bracket", 1.2847, &|| {
        let mut s = Scene::new();
        s.add_box("h", 2.0, 1.0, 0.4, Vec3::new(0.0, 0.0, -0.8)).unwrap();
        s.add_box("v", 0.4, 1.0, 2.0, Vec3::new(-0.8, 0.0, 0.0)).unwrap();
        s.boolean_parts("h", "v", BoolOp::Union, false).unwrap();
        s.add_cyl("c1", 0.25, 1.0, 24, Vec3::new(0.4, 0.0, -0.8), 'z').unwrap();
        s.boolean_parts("h", "c1", BoolOp::Difference, false).unwrap();
        s.add_cyl("c2", 0.25, 1.0, 24, Vec3::new(-0.8, 0.0, 0.4), 'x').unwrap();
        s.boolean_parts("h", "c2", BoolOp::Difference, false).unwrap();
        s
    });

    total_suite_ms += run_case("pipe_tee", 3.1074, &|| {
        let mut s = Scene::new();
        s.add_cyl("h", 0.6, 4.0, 28, Vec3::ZERO, 'x').unwrap();
        s.add_cyl("v", 0.5, 2.0, 28, Vec3::new(0.0, 0.0, 1.0), 'z').unwrap();
        s.boolean_parts("h", "v", BoolOp::Union, false).unwrap();
        s.add_cyl("ih", 0.4, 4.4, 28, Vec3::ZERO, 'x').unwrap();
        s.boolean_parts("h", "ih", BoolOp::Difference, false).unwrap();
        s.add_cyl("iv", 0.32, 2.4, 28, Vec3::new(0.0, 0.0, 1.2), 'z').unwrap();
        s.boolean_parts("h", "iv", BoolOp::Difference, false).unwrap();
        s
    });

    total_suite_ms += run_case("beveled_enclosure", 1.5106, &|| {
        let mut s = Scene::new();
        s.add_box("enc", 2.4, 1.6, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        s.bevel("enc", &EdgeSelector::Vertical, 0.15, 3).unwrap();
        s.shell("enc", 0.15, true).unwrap();
        s
    });

    total_suite_ms += run_case("hex_nut", 1.3965, &|| {
        let mut s = Scene::new();
        s.add_cyl("nut", 1.0, 0.8, 6, Vec3::ZERO, 'z').unwrap();
        s.bevel("nut", &EdgeSelector::OuterRim, 0.1, 1).unwrap();
        s.add_cyl("bore", 0.5, 1.2, 32, Vec3::ZERO, 'z').unwrap();
        s.boolean_parts("nut", "bore", BoolOp::Difference, false).unwrap();
        s
    });

    total_suite_ms += run_case("subdiv_mug", 0.6884, &|| {
        let mut s = Scene::new();
        s.add_cyl("cup", 0.6, 1.4, 32, Vec3::new(0.0, 0.0, 0.7), 'z').unwrap();
        s.add_arc_tube("handle", Vec3::new(0.55, 0.0, 0.70), 0.42, 0.35, -90.0, 90.0, 0.08, 16, 12).unwrap();
        s.boolean_parts("cup", "handle", BoolOp::Union, false).unwrap();
        s.add_cyl("cav", 0.48, 1.4, 32, Vec3::new(0.0, 0.0, 0.84), 'z').unwrap();
        s.boolean_parts("cup", "cav", BoolOp::Difference, false).unwrap();
        s
    });

    total_suite_ms += run_case("arched_bridge", 5.3759, &|| {
        let mut s = Scene::new();
        s.add_box("blk", 4.0, 1.2, 1.6, Vec3::new(0.0, 0.0, 0.8)).unwrap();
        s.bevel("blk", &EdgeSelector::TopRim, 0.1, 2).unwrap();
        s.add_cyl("arch", 1.1, 2.0, 48, Vec3::ZERO, 'y').unwrap();
        s.boolean_parts("blk", "arch", BoolOp::Difference, false).unwrap();
        s
    });

    total_suite_ms += run_case("table_frame", 0.4539, &|| {
        let mut s = Scene::new();
        s.add_box("top", 2.4, 1.4, 0.12, Vec3::new(0.0, 0.0, 0.94)).unwrap();
        for &sx in &[-1.04, 1.04] {
            for &sy in &[-0.54, 0.54] {
                s.add_box("leg", 0.12, 0.12, 0.88, Vec3::new(sx, sy, 0.44)).unwrap();
                s.boolean_parts("top", "leg", BoolOp::Union, false).unwrap();
            }
        }
        s
    });

    println!("--------------------------------------------------------");
    println!("TOTAL SUITE SCORE (lower is better): {:.2} ms", total_suite_ms);

    // Also benchmark batch CSG on flange_plate (5 disjoint holes in 1 BVH pass!)
    let batch_flange = run_case("flange_batch_5h", 2.5773, &|| {
        let mut s = Scene::new();
        let base = make_box(4.0, 2.0, 0.4, 1);
        let mut holes = vec![make_cylinder(0.5, 1.0, 32, 2)];
        for &x in &[-1.4, 1.4] {
            for &y in &[-0.5, 0.5] {
                let mut h = make_cylinder(0.25, 1.0, 24, 3);
                h.translate(Vec3::new(x, y, 0.0));
                holes.push(h);
            }
        }
        let res = forma_core::boolean::boolean_batch(&base, &holes, BoolOp::Difference, None, 4).unwrap();
        s.set_part("flange", res).unwrap();
        s
    });
    println!("  (flange_plate 5-hole batch CSG speedup: {:.2}x vs sequential)", flange_seq / batch_flange);
}
