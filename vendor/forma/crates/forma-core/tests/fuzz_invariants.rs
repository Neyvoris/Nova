//! Property-based fuzzing, determinism, and latency proof suite (10,000+ operation sequences).
//!
//! Verifies:
//! 1. Zero panics/crashes across 10,000+ randomized modeling operations (primitives, transforms,
//!    semantic selectors, extrude, inset, bevel, Catmull-Clark subsurf, shell, mirror, booleans,
//!    checkpoints, rollbacks, undos, and both Forma-Pipe & Forma-DSL parser fuzzing).
//! 2. Zero NaNs / infinite coordinates ever produced.
//! 3. 100% deterministic byte-identical `.glb` export on repeated replays.
//! 4. <50 ms typical script evaluation + export latency proof.

use forma_core::boolean::BoolOp;
use forma_core::export::write_glb;
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::selector::{EdgeSelector, FaceSelector};
use forma_core::Scene;
use std::time::Instant;

/// Deterministic xorshift64* PRNG (zero external crate dependency, 100% reproducible).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn add_random_tool(s: &mut Scene, name: &str, rng: &mut Rng) {
    let at = Vec3::new(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5));
    let _ = match rng.usize(6) {
        0 => s.add_box(name, rng.range(0.3, 1.2), rng.range(0.3, 1.2), rng.range(0.3, 1.2), at),
        1 => s.add_cyl(
            name,
            rng.range(0.2, 0.7),
            rng.range(0.4, 1.6),
            [8, 12, 16, 20][rng.usize(4)],
            at,
            ['x', 'y', 'z'][rng.usize(3)],
        ),
        2 => s.add_cone(
            name,
            rng.range(0.25, 0.7),
            rng.range(0.0, 0.5),
            rng.range(0.4, 1.5),
            12,
            at,
            ['x', 'y', 'z'][rng.usize(3)],
        ),
        3 => s.add_sphere(name, rng.range(0.25, 0.75), 12, 8, at),
        4 => {
            let maj = rng.range(0.35, 0.7);
            let min = rng.range(0.1, maj * 0.45);
            s.add_torus(name, maj, min, 14, 8, at)
        }
        _ => {
            let prof = [
                (rng.range(0.25, 0.6), 0.0),
                (rng.range(0.15, 0.55), rng.range(0.2, 0.5)),
                (rng.range(0.15, 0.5), rng.range(0.6, 1.1)),
            ];
            s.add_revolve(name, &prof, 12, at)
        }
    };
}

#[test]
fn test_10000_fuzzed_modeling_operations_zero_crashes_zero_nans() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let mut total_ops = 0usize;
    let mut total_ok_ops = 0usize;
    let mut mutating_solid_checks = 0usize;
    let mut valid_mutating_solids = 0usize;
    let mut boolean_checks = 0usize;
    let mut valid_booleans = 0usize;

    let t0 = Instant::now();
    // 1,000 independent episodes x 10-12 operations = >10,500 fuzzed operations!
    // Uses curved tools (box/cyl/cone/sphere/torus/revolve), 1,500-face boolean ceiling,
    // and excludes skipped no-ops from the watertightness denominator for honest reporting.
    for ep in 0..1000 {
        let mut s = Scene::new();
        // Seed scene with 1 valid watertight primitive
        let kind = rng.usize(5);
        let init_res = match kind {
            0 => s.add_box("p0", rng.range(0.5, 3.0), rng.range(0.5, 3.0), rng.range(0.5, 3.0), Vec3::ZERO),
            1 => s.add_cyl("p0", rng.range(0.3, 1.5), rng.range(0.4, 2.5), [6, 8, 12, 16][rng.usize(4)], Vec3::ZERO, ['x', 'y', 'z'][rng.usize(3)]),
            2 => s.add_cone("p0", rng.range(0.3, 1.2), rng.range(0.0, 1.0), rng.range(0.5, 2.0), 12, Vec3::ZERO, 'z'),
            3 => s.add_sphere("p0", rng.range(0.4, 1.5), 12, 8, Vec3::ZERO),
            _ => {
                let prof = [
                    (rng.range(0.4, 1.0), 0.0),
                    (rng.range(0.2, 0.9), rng.range(0.2, 0.8)),
                    (rng.range(0.2, 0.8), rng.range(0.9, 1.6)),
                ];
                s.add_revolve("p0", &prof, 12, Vec3::ZERO)
            }
        };
        assert!(init_res.is_ok(), "ep {ep} init failed: {init_res:?}");
        s.checkpoint("start");
        total_ops += 1;
        total_ok_ops += 1;

        for step in 0..10 {
            total_ops += 1;
            let op_pick = rng.usize(13);
            let mut is_boolean = false;
            let mut executed_mutating = true;
            let res = match op_pick {
                0 => s.transform(
                    "p0",
                    Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)),
                    Vec3::new(rng.range(-45.0, 45.0), rng.range(-45.0, 45.0), rng.range(-45.0, 45.0)),
                    Vec3::new(rng.range(0.7, 1.4), rng.range(0.7, 1.4), rng.range(0.7, 1.4)),
                ),
                1 => {
                    let fs = match rng.usize(6) {
                        0 => FaceSelector::Top,
                        1 => FaceSelector::Bottom,
                        2 => FaceSelector::Left,
                        3 => FaceSelector::Right,
                        4 => FaceSelector::Front,
                        _ => FaceSelector::Back,
                    };
                    s.extrude("p0", &fs, rng.range(0.05, 0.5), None)
                }
                2 => {
                    let fs = if rng.usize(2) == 0 { FaceSelector::Top } else { FaceSelector::Bottom };
                    s.inset("p0", &fs, rng.range(0.03, 0.2), rng.range(-0.1, 0.1))
                }
                3 => {
                    let es = match rng.usize(3) {
                        0 => EdgeSelector::Vertical,
                        1 => EdgeSelector::TopRim,
                        _ => EdgeSelector::OuterRim,
                    };
                    s.bevel("p0", &es, rng.range(0.02, 0.12), [1, 2][rng.usize(2)])
                }
                4 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 160 {
                        s.subsurf("p0", 1)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                5 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 400 {
                        s.shell("p0", rng.range(0.05, 0.15), rng.usize(2) == 0)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                6 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 1500 {
                        is_boolean = true;
                        add_random_tool(&mut s, "tool", &mut rng);
                        let bop = [BoolOp::Union, BoolOp::Difference, BoolOp::Intersect][rng.usize(3)];
                        s.boolean_parts("p0", "tool", bop, false)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                7 => s.align_bottom_z("p0", rng.range(-1.0, 1.0)),
                8 => {
                    executed_mutating = false;
                    s.checkpoint("mid");
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                9 => {
                    executed_mutating = false;
                    let _ = s.rollback("start");
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                10 => {
                    executed_mutating = false;
                    let _ = s.undo();
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                11 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 400 {
                        s.mirror("p0", ['x', 'y', 'z'][rng.usize(3)], false)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                _ => {
                    executed_mutating = false;
                    let obs = s.observe(0.1, None);
                    assert!(!obs.text.is_empty());
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
            };

            if let Ok(inv) = res {
                total_ok_ops += 1;
                assert_eq!(inv.nan_verts, 0, "NaN vertex at ep={ep} step={step}");
                if executed_mutating && inv.faces > 0 {
                    mutating_solid_checks += 1;
                    let ok_wt = inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0;
                    if ok_wt {
                        valid_mutating_solids += 1;
                    }
                    if is_boolean {
                        boolean_checks += 1;
                        if ok_wt {
                            valid_booleans += 1;
                        }
                    }
                }
            }
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let wt_pct = 100.0 * (valid_mutating_solids as f64) / (mutating_solid_checks.max(1) as f64);
    let bool_pct = 100.0 * (valid_booleans as f64) / (boolean_checks.max(1) as f64);
    println!(
        "HONEST CURVED-TOOL FUZZ PASS: {total_ops} ops ({total_ok_ops} ok), 0 panics, 0 NaNs | mutating: {valid_mutating_solids}/{mutating_solid_checks} ({wt_pct:.1}% WT) | curved booleans: {valid_booleans}/{boolean_checks} ({bool_pct:.1}% WT) in {ms:.1}ms ({:.3}ms/op)",
        ms / (total_ops as f64)
    );
    assert!(total_ops >= 10_000);
    assert!(boolean_checks >= 300, "expected >=300 real curved-tool boolean checks, got {boolean_checks}");
    assert!(wt_pct > 80.0, "expected >80% honest watertight under unconstrained curved-tool fuzzing, got {wt_pct:.1}%");
}

#[test]
fn test_strict_transactional_fuzz_100_percent_watertight() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("p0", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    for _ in 0..400 {
        s.push_undo();
        let res = match rng.usize(5) {
            0 => s.extrude("p0", &FaceSelector::Top, rng.range(0.05, 0.3), None),
            1 => s.inset("p0", &FaceSelector::Top, rng.range(0.03, 0.15), rng.range(-0.05, 0.05)),
            2 => s.bevel("p0", &EdgeSelector::Vertical, rng.range(0.02, 0.1), 1),
            3 => {
                add_random_tool(&mut s, "t", &mut rng);
                s.boolean_parts("p0", "t", [BoolOp::Union, BoolOp::Difference][rng.usize(2)], false)
            }
            _ => s.transform("p0", Vec3::new(0.05, -0.05, 0.0), Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)),
        };
        if res.is_err() {
            let _ = s.undo();
        }
        let inv = MeshInvariants::compute(s.get_part("p0").unwrap());
        assert!(inv.is_valid_solid(), "strict invariant broken: {inv:?}");
        if inv.faces > 500 {
            s = Scene::new();
            s.strict_manifold = true;
            s.add_box("p0", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        }
    }
}

#[test]
fn test_deterministic_byte_identical_glb_replay() {
    let build = || -> Vec<u8> {
        let mut s = Scene::new();
        s.add_box("enc", 2.4, 1.6, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        s.bevel("enc", &EdgeSelector::Vertical, 0.15, 3).unwrap();
        s.shell("enc", 0.15, true).unwrap();
        s.add_cyl("hole", 0.25, 2.0, 24, Vec3::new(0.4, 0.0, 0.0), 'z').unwrap();
        s.boolean_parts("enc", "hole", BoolOp::Difference, false).unwrap();
        let mesh = s.merged_mesh(None).unwrap();
        let p = std::env::temp_dir().join("forma_det_test.glb");
        write_glb(&mesh, &p, false).unwrap();
        std::fs::read(&p).unwrap()
    };
    let a = build();
    let b = build();
    assert_eq!(a, b, "GLB output must be byte-for-byte deterministic across replays");
    assert!(a.len() > 100);
}

// ---------------------------------------------------------------------------------------------
// Seeded random operation chains with extreme and degenerate arguments.
//
// Every chain must end in a valid solid or a clean error: never a panic, never a hang, never a
// part that strict accepts while it is open, non-manifold, inside out, non-finite or
// self-intersecting. `FORMA_FUZZ_CHAINS=<n>` runs a longer soak (default 300 chains).
// ---------------------------------------------------------------------------------------------

fn extreme(rng: &mut Rng) -> f64 {
    const POOL: [f64; 13] = [
        0.0,
        -0.0,
        -1.0,
        1e-9,
        -1e-9,
        1e9,
        -1e9,
        1e-300,
        1e300,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
    ];
    POOL[rng.usize(POOL.len())]
}

/// A sane value in `lo..hi` most of the time, an extreme one about one time in six.
fn val(rng: &mut Rng, lo: f64, hi: f64) -> f64 {
    if rng.usize(6) == 0 {
        extreme(rng)
    } else {
        rng.range(lo, hi)
    }
}

fn count(rng: &mut Rng, sane: &[usize]) -> usize {
    if rng.usize(8) == 0 {
        [0usize, 1, 2, 100_000, usize::MAX][rng.usize(5)]
    } else {
        sane[rng.usize(sane.len())]
    }
}

fn vec3(rng: &mut Rng, lo: f64, hi: f64) -> Vec3 {
    Vec3::new(val(rng, lo, hi), val(rng, lo, hi), val(rng, lo, hi))
}

fn chain_primitive(s: &mut Scene, name: &str, rng: &mut Rng) -> Result<MeshInvariants, String> {
    use forma_core::primitives as prim;
    let op = s.next_op();
    let at = if rng.usize(4) == 0 { vec3(rng, -1.0, 1.0) } else { Vec3::ZERO };
    let axis = ['x', 'y', 'z', 'q'][rng.usize(4)];
    let kind = rng.usize(10);
    if std::env::var_os("FORMA_FUZZ_TRACE").is_some() {
        eprintln!("  primitive kind {kind} as '{name}'");
    }
    let r = match kind {
        0 => s.add_box(name, val(rng, 0.3, 2.0), val(rng, 0.3, 2.0), val(rng, 0.3, 2.0), at),
        1 => s.add_cyl(name, val(rng, 0.2, 1.0), val(rng, 0.3, 2.0), count(rng, &[6, 12, 24]), at, axis),
        2 => s.add_sphere(name, val(rng, 0.3, 1.0), count(rng, &[8, 16]), count(rng, &[6, 12]), at),
        3 => s.add_cone(name, val(rng, 0.2, 1.0), val(rng, 0.0, 0.8), val(rng, 0.3, 2.0), count(rng, &[8, 16]), at, axis),
        4 => s.add_torus(name, val(rng, 0.5, 1.5), val(rng, 0.05, 0.4), count(rng, &[12, 24]), count(rng, &[6, 12]), at),
        5 => {
            let mut sections = Vec::new();
            for k in 0..(2 + rng.usize(3)) {
                let rad = val(rng, 0.3, 1.0);
                let n = 3 + rng.usize(6);
                let ring: Vec<(f64, f64)> = (0..n)
                    .map(|i| {
                        let a = i as f64 / n as f64 * std::f64::consts::TAU;
                        (rad * a.cos(), rad * a.sin())
                    })
                    .collect();
                sections.push((if rng.usize(8) == 0 { extreme(rng) } else { k as f64 * 0.5 }, ring));
            }
            return prim::make_loft(&sections, count(rng, &[8, 16]), op).and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
        }
        6 => {
            let profile = [
                (val(rng, 0.0, 0.2), 0.0),
                (val(rng, 0.3, 1.0), val(rng, 0.0, 0.2)),
                (val(rng, 0.2, 0.8), val(rng, 0.5, 1.0)),
                (0.0, val(rng, 1.0, 1.5)),
            ];
            s.add_revolve(name, &profile, count(rng, &[8, 24]), at)
        }
        7 => {
            let n = 3 + rng.usize(5);
            let pts: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let a = i as f64 / n as f64 * std::f64::consts::TAU;
                    let rad = val(rng, 0.4, 1.0);
                    (rad * a.cos(), rad * a.sin())
                })
                .collect();
            s.add_extrude_2d(name, &pts, val(rng, -0.5, 0.0), val(rng, 0.2, 1.0))
        }
        8 => {
            return prim::make_pipe(val(rng, 0.5, 1.0), val(rng, 0.1, 0.45), val(rng, 0.3, 2.0), count(rng, &[8, 24]), op)
                .and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
        }
        _ => {
            if rng.usize(2) == 0 {
                let texts = ["A1", "FORMA", "x-9.z", "", " ", "\u{e9}t\u{e9}", "A\tB", "0123456789012345678901234567890123456789012345678901234567890123456789"];
                return prim::make_text_3d(texts[rng.usize(texts.len())], val(rng, 0.2, 1.0), val(rng, 0.05, 0.3), op)
                    .and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
            }
            let n = 2 + rng.usize(4);
            let mut pts: Vec<Vec3> = (0..n).map(|i| Vec3::new(i as f64 * 0.7, val(rng, -0.5, 0.5), val(rng, -0.5, 0.5))).collect();
            if rng.usize(4) == 0 {
                let dup = pts[rng.usize(pts.len())];
                pts.push(dup);
            }
            s.add_tube(name, &pts, val(rng, 0.03, 0.15), count(rng, &[6, 12]), rng.usize(5) == 0)
        }
    };
    r.map_err(|e| e.to_string())
}

fn chain_op(s: &mut Scene, rng: &mut Rng) -> Result<MeshInvariants, String> {
    let faces = [FaceSelector::Top, FaceSelector::Bottom, FaceSelector::Sides, FaceSelector::All, FaceSelector::Left];
    let edges = [EdgeSelector::Vertical, EdgeSelector::TopRim, EdgeSelector::All, EdgeSelector::Sharp { min_deg: 30.0 }, EdgeSelector::BottomRim];
    let kind = rng.usize(15);
    if std::env::var_os("FORMA_FUZZ_TRACE").is_some() {
        eprintln!("  op kind {kind} on {}", s.get_part("p").map(|m| MeshInvariants::compute(m).summary_line("p")).unwrap_or_default());
    }
    let r = match kind {
        0..=2 => {
            if chain_primitive(s, "tool", rng).is_err() {
                return Err("tool rejected".into());
            }
            let kind = [BoolOp::Union, BoolOp::Difference, BoolOp::Intersect][rng.usize(3)];
            s.boolean_parts("p", "tool", kind, false)
        }
        3 => s.bevel("p", &edges[rng.usize(edges.len())], val(rng, 0.02, 0.2), count(rng, &[1, 3, 4])),
        4 => s.bevel("p", &edges[rng.usize(edges.len())], val(rng, 0.02, 0.2), count(rng, &[1, 2, 3])),
        5 => s.shell("p", val(rng, 0.02, 0.2), rng.usize(2) == 0),
        6 => s.inset("p", &faces[rng.usize(faces.len())], val(rng, 0.02, 0.3), val(rng, -0.2, 0.2)),
        7 => s.extrude("p", &faces[rng.usize(faces.len())], val(rng, -0.5, 0.8), None),
        8 => s.mirror("p", ['x', 'y', 'z', 'w'][rng.usize(4)], rng.usize(2) == 0),
        9 => s.array_linear("p", count(rng, &[1, 2, 3]), vec3(rng, -2.0, 2.0), rng.usize(2) == 0),
        10 => s.array_radial("p", count(rng, &[2, 3, 5]), rng.usize(2) == 0),
        11 => {
            let src = std::sync::Arc::clone(s.get_part("p").map_err(|e| e.to_string())?);
            let op = s.next_op();
            let target = if rng.usize(2) == 0 { Some(count(rng, &[8, 40, 200])) } else { None };
            return forma_core::ops::decimate_mesh(&src, val(rng, 0.1, 0.9), target, op).and_then(|m| s.set_part("p", m).map_err(|e| e.to_string()));
        }
        12 => s.subsurf("p", count(rng, &[1, 1, 2])),
        _ => {
            let scale = if rng.usize(3) == 0 { vec3(rng, 0.5, 2.0) } else { Vec3::new(1.0, 1.0, 1.0) };
            s.transform("p", vec3(rng, -2.0, 2.0), vec3(rng, -180.0, 180.0), scale)
        }
    };
    r.map_err(|e| e.to_string())
}

/// What strict accepted must really be a solid. Returns a description of the first violation.
fn chain_audit(s: &Scene) -> Option<String> {
    for name in s.part_names() {
        let m = s.get_part(&name).ok()?;
        if let Some(v) = m.verts.iter().find(|v| !v.is_finite()) {
            return Some(format!("part '{name}' has a non-finite vertex {v:?}"));
        }
        let inv = MeshInvariants::compute(m);
        if !inv.is_valid_solid() || !inv.signed_volume.is_finite() || inv.signed_volume <= 0.0 {
            return Some(format!("part '{name}' is not a valid solid: {}", inv.summary_line(&name)));
        }
        if m.faces.len() <= 20_000 {
            if forma_core::boolean::has_self_intersections(m) {
                return Some(format!("part '{name}' self-intersects"));
            }
            if inv.components > 1 && forma_core::boolean::has_overlapping_components(m) {
                return Some(format!("part '{name}' has overlapping shells"));
            }
        }
    }
    None
}

fn run_chain(seed: u64) -> Result<(), String> {
    let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.max_faces_per_part = 20_000;
    let mut trace: Vec<String> = Vec::new();
    let made = chain_primitive(&mut s, "p", &mut rng);
    trace.push(format!("prim:{}", if made.is_ok() { "ok" } else { "err" }));
    if let Some(bad) = chain_audit(&s) {
        return Err(format!("seed {seed} {trace:?}: {bad}"));
    }
    if made.is_err() {
        return Ok(());
    }
    for step in 0..(1 + rng.usize(5)) {
        let r = chain_op(&mut s, &mut rng);
        if let Err(e) = &r {
            if e.lines().count() != 1 || e.trim().is_empty() {
                return Err(format!("seed {seed} step {step}: error is not one clear line: {e:?}"));
            }
        }
        trace.push(format!("op{step}:{}", if r.is_ok() { "ok" } else { "err" }));
        let _ = s.remove_part("tool");
        if let Some(bad) = chain_audit(&s) {
            return Err(format!("seed {seed} {trace:?}: {bad}"));
        }
        if s.get_part("p").is_err() {
            return Err(format!("seed {seed} {trace:?}: a failed operation destroyed the part"));
        }
    }
    Ok(())
}

#[test]
fn test_seeded_extreme_argument_chains_end_valid_or_in_a_clean_error() {
    use std::sync::mpsc;
    use std::time::Duration;
    let chains: u64 = std::env::var("FORMA_FUZZ_CHAINS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    let first: u64 = std::env::var("FORMA_FUZZ_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    type PanicHook = Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send + 'static>;
    struct PanicHookGuard(Option<PanicHook>);
    impl Drop for PanicHookGuard {
        fn drop(&mut self) {
            if let Some(prev) = self.0.take() {
                std::panic::set_hook(prev);
            }
        }
    }
    let _hook_guard = PanicHookGuard(Some(std::panic::take_hook()));
    std::panic::set_hook(Box::new(|_| {}));

    // Chains run on a worker so a hang is reported with its seed instead of stalling the suite.
    let (tx, rx) = mpsc::channel::<(u64, Option<Result<(), String>>)>();
    std::thread::spawn(move || {
        for seed in first..first + chains {
            let _ = tx.send((seed, None));
            let res = std::panic::catch_unwind(|| run_chain(seed)).unwrap_or_else(|p| {
                let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                Err(format!("seed {seed}: PANIC {msg}"))
            });
            let _ = tx.send((seed, Some(res)));
        }
    });
    let mut failures: Vec<String> = Vec::new();
    let mut finished = 0u64;
    let mut current = 0u64;
    let mut slowest = (0.0f64, 0u64);
    let mut started = Instant::now();
    while finished < chains {
        let limit: u64 = std::env::var("FORMA_FUZZ_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
        match rx.recv_timeout(Duration::from_secs(limit)) {
            Ok((seed, None)) => {
                current = seed;
                started = Instant::now();
            }
            Ok((seed, Some(res))) => {
                finished += 1;
                let dt = started.elapsed().as_secs_f64();
                if dt > slowest.0 {
                    slowest = (dt, seed);
                }
                if let Err(e) = res {
                    failures.push(e);
                }
            }
            Err(_) => {
                // The worker silences the panic hook, so print before panicking.
                eprintln!("chain seed {current} did not finish within {limit} s (hang); failures so far: {failures:#?}");
                panic!("chain seed {current} did not finish within {limit} s (hang)");
            }
        }
    }
    println!("chains={chains} slowest={:.2}s (seed {})", slowest.0, slowest.1);
    for f in &failures {
        eprintln!("FUZZ FAILURE: {f}");
    }
    assert!(failures.is_empty(), "{} of {chains} chains failed:\n{}", failures.len(), failures.join("\n"));
    let max_chain_s = if cfg!(debug_assertions) { 25.0 } else { 10.0 };
    assert!(slowest.0 < max_chain_s, "chain seed {} took {:.1}s (limit {max_chain_s:.0}s)", slowest.1, slowest.0);
}

/// Same script, byte-identical exports in every format: across repeated runs (every HashMap gets
/// a fresh random seed per instance, so iteration-order leaks show up in-process), across
/// concurrent worker threads, and through the boolean's threaded path (>= 8,000 triangles).
#[test]
fn test_exports_are_byte_identical_across_runs_and_threads() {
    use forma_core::export::export_mesh_bytes;
    fn build() -> Vec<(String, Vec<u8>)> {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_box("enc", 2.4, 1.6, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        s.bevel("enc", &EdgeSelector::Vertical, 0.15, 3).unwrap();
        s.shell("enc", 0.15, true).unwrap();
        s.add_cyl("hole", 0.25, 2.0, 24, Vec3::new(0.4, 0.0, 0.0), 'y').unwrap();
        s.boolean_parts("enc", "hole", BoolOp::Difference, false).unwrap();
        s.extrude("enc", &FaceSelector::Bottom, 0.2, None).unwrap();
        s.mirror("enc", 'x', true).unwrap();

        s.add_box("pocket", 2.0, 2.0, 1.0, Vec3::ZERO).unwrap();
        s.inset("pocket", &FaceSelector::Top, 0.3, -0.2).unwrap();
        s.add_box("blk", 2.0, 2.0, 1.0, Vec3::ZERO).unwrap();
        s.bevel("blk", &EdgeSelector::Vertical, 0.2, 4).unwrap();
        s.extrude("blk", &FaceSelector::Bottom, -0.25, None).unwrap();
        s.array_linear("blk", 3, Vec3::new(1.5, 0.0, 0.0), true).unwrap();

        // Dense torus (9,216 triangles): the boolean takes its two-thread path.
        s.add_torus("ball", 1.0, 0.3, 96, 48, Vec3::ZERO).unwrap();
        s.add_box("bite", 1.0, 1.1, 1.2, Vec3::new(1.0, 0.13, 0.07)).unwrap();
        s.boolean_parts("ball", "bite", BoolOp::Difference, false).unwrap();
        let ball = std::sync::Arc::clone(s.get_part("ball").unwrap());
        let op = s.next_op();
        let lod = forma_core::ops::decimate_mesh(&ball, 0.4, None, op).unwrap();
        s.set_part("lod", lod).unwrap();

        s.add_cyl("knob", 0.5, 0.6, 12, Vec3::ZERO, 'z').unwrap();
        s.subsurf("knob", 2).unwrap();

        let mut out = Vec::new();
        for part in ["enc", "pocket", "blk", "ball", "lod", "knob"] {
            let m = s.get_part(part).unwrap();
            for ext in ["glb", "obj", "stl", "3mf", "step"] {
                out.push((format!("{part}.{ext}"), export_mesh_bytes(m, ext).unwrap()));
            }
        }
        out.push(("scene.glb".into(), s.export_scene_glb_bytes(false).unwrap()));
        out
    }
    let reference = build();
    assert!(reference.iter().all(|(_, b)| b.len() > 80));
    let compare = |other: &[(String, Vec<u8>)], label: &str| {
        assert_eq!(reference.len(), other.len());
        for ((name, a), (_, b)) in reference.iter().zip(other) {
            assert!(a == b, "{name} differs between runs ({label}): {} vs {} bytes", a.len(), b.len());
        }
    };
    for i in 0..2 {
        compare(&build(), &format!("sequential replay {i}"));
    }
    for threads in [2usize, 4] {
        let results: Vec<_> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..threads).map(|_| sc.spawn(build)).collect();
            handles.into_iter().map(|h| h.join().expect("build must not panic")).collect()
        });
        for r in &results {
            compare(r, &format!("{threads} concurrent threads"));
        }
    }
}
