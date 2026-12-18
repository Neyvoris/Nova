//! Randomized fuzz and stress tests for Forma-Pipe expressiveness & MCP ergonomics:
//! - 200 randomized involute spur gears (4..=200 teeth, varied module/height/pressure_angle/bore)
//! - 50 randomized meshing gear pairs (even/odd combinations) verified collision-free with clearance > 0
//! - 500 randomized parser/macro/comprehension/scalar-tx/strict-rollback fuzz episodes (zero panics, zero NaNs)

use forma_core::boolean::{check_self_intersections, OverlapCheck, SELF_INTERSECTION_BUDGET};
use forma_core::spatial::clearance;
use forma_core::{MeshInvariants, Scene};
use forma_lang::{eval_script, Dialect};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_inclusive - lo + 1)
    }
    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

#[test]
fn fuzz_200_random_gears_watertight_and_non_self_intersecting() {
    let mut rng = Rng::new(0x6E4A_F001_CAFE_BEEF);
    for case in 0..200 {
        let teeth = match case {
            0 => 4,
            1 => 5,
            2 => 6,
            3 => 7,
            4 => 199,
            5 => 200,
            _ => rng.range_usize(4, 140),
        };
        let module = rng.range_f64(0.05, 15.0);
        let height = rng.range_f64(0.1, 40.0);
        let pa = rng.range_f64(5.0, 45.0);
        let rp = module * (teeth as f64) * 0.5;
        let rf = (rp - 1.25 * module).max(0.1 * rp);
        let has_bore = case % 2 == 1 && rf > 0.05;
        let bore = if has_bore {
            rng.range_f64(0.05 * rf, 0.85 * rf)
        } else {
            0.0
        };

        let script = format!(
            "g = gear({teeth}, module={module:.6}, h={height:.6}, pressure_angle={pa:.4}, bore={bore:.6}, z0=0)"
        );
        let mut s = Scene::new();
        s.strict_manifold = true;
        let obs = eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("case {case} failed ({script}): {e}"));
        assert!(obs.ok, "case {case} obs not ok: {}", obs.text);

        let m = s.get_part("g").unwrap();
        let inv = MeshInvariants::compute(m);
        assert!(
            inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.nan_verts == 0,
            "case {case} ({script}) bad invariants: {inv:?}"
        );
        let expected_genus = if has_bore { 1 } else { 0 };
        assert_eq!(inv.genus, expected_genus, "case {case} ({script}) genus mismatch");
        assert!(inv.signed_volume > 0.0, "case {case} non-positive volume");
        assert_ne!(
            check_self_intersections(m, SELF_INTERSECTION_BUDGET),
            OverlapCheck::Overlap,
            "case {case} ({script}) self-intersects"
        );
    }
}

#[test]
fn fuzz_50_random_meshing_gear_pairs_positive_clearance() {
    let mut rng = Rng::new(0x50A7_7EED_1234_5678);
    for case in 0..50 {
        let z1 = rng.range_usize(6, 48);
        let z2 = rng.range_usize(6, 48);
        let module = rng.range_f64(0.25, 8.0);
        let height = rng.range_f64(0.5, 20.0);
        let pa = rng.range_f64(14.5, 35.0);
        let rot2 = if z2 % 2 == 0 { 180.0 / (z2 as f64) } else { 0.0 };
        let cdist = module * ((z1 + z2) as f64) * 0.5;

        let script = format!(
            "g1 = gear({z1}, m={module:.5}, h={height:.4}, pa={pa:.3}, z0=0)\n\
             g2 = gear({z2}, m={module:.5}, h={height:.4}, pa={pa:.3}, rot=(0,0,{rot2:.8}), at=({cdist:.6},0,0), z0=0)"
        );
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("pair {case} failed ({script}): {e}"));
        let m1 = s.get_part("g1").unwrap();
        let m2 = s.get_part("g2").unwrap();
        let bb1 = m1.aabb();
        let bb2 = m2.aabb();
        // Teeth actually interleave in X
        assert!(
            bb1.max.x > bb2.min.x + 0.5 * module,
            "pair {case} (z1={z1}, z2={z2}, m={module}) did not interleave: bb1.max.x={} bb2.min.x={}",
            bb1.max.x,
            bb2.min.x
        );
        let rep = clearance(m1, m2);
        assert!(
            !rep.intersecting && rep.min_distance > 0.0,
            "pair {case} (z1={z1}, z2={z2}, m={module:.3}, pa={pa:.2}, rot2={rot2:.3}) collided! dist={} inter={}",
            rep.min_distance,
            rep.intersecting
        );
    }
}

#[test]
fn fuzz_500_adversarial_parser_macros_comprehensions_and_scalar_tx() {
    let mut rng = Rng::new(0xF022_DEAD_C0DE_9999);
    let mut s = Scene::new();
    s.strict_manifold = true;

    let tokens = [
        "def", "for", "in", "range", "(", ")", "[", "]", ",", "=", "|", "+", "-", "*", "/",
        "box", "cyl", "gear", "extrude2d", "add", "cut", "move", "rot", "tan", "atan", "atan2",
        "sin", "cos", "pi", "del", "_tmp", "a", "b", "i", "x", "0", "1", "-2", "3.5", "\"a\"",
    ];

    // 1. 250 completely random token-soup programs: must NEVER panic!
    for ep in 0..250 {
        let len = rng.range_usize(1, 22);
        let mut code = String::new();
        for _ in 0..len {
            let tok = tokens[rng.range_usize(0, tokens.len() - 1)];
            code.push_str(tok);
            code.push(if rng.range_usize(0, 5) == 0 { '\n' } else { ' ' });
        }
        let _ = eval_script(&mut s, Dialect::Pipe, &code);
        // Every accepted part in scene must remain strictly watertight & NaN-free
        for name in s.part_names() {
            assert!(!name.starts_with('_'), "ep {ep}: leaked underscore part '{name}'");
            let inv = MeshInvariants::compute(s.get_part(&name).unwrap());
            assert!(
                inv.watertight && inv.non_manifold_edges == 0 && inv.nan_verts == 0,
                "ep {ep}: scene corrupted part '{name}': {inv:?}"
            );
        }
    }

    // 2. 250 structured stateful multi-eval episodes exercising persistent scalars, macros,
    //    comprehensions, `_tmp` locals, `del()`, checkpoints, rollbacks, and undo!
    let mut st = Scene::new();
    st.strict_manifold = true;
    eval_script(&mut st, Dialect::Pipe, "base_s = 2.0\nanchor = box(2, 2, 1, z0=0)").unwrap();
    st.checkpoint("init");

    let mut structured_ok = 0usize;
    let mut structured_attempts = 0usize;
    for ep in 0..250 {
        let kind = ep % 7;
        let script = match kind {
            0 => {
                let n = rng.range_usize(2, 8);
                let r = rng.range_f64(1.2, 4.0);
                format!(
                    "rad = {r:.3}\n\
                     _holes = [({r:.3} * cos(2*pi*i/{n}), {r:.3} * sin(2*pi*i/{n}), 0) for i in range({n})]\n\
                     plate = cyl({:.3}, 1.0, segs=32, z0=0) | cut(cyl(0.25, 2.0, z0=-0.5), at=_holes)",
                    r + 1.0
                )
            }
            1 => {
                let w = rng.range_f64(0.8, 3.0);
                format!(
                    "def boss(r, h=1.2) = cyl(r, h, segs=20, z0=0) | bevel(top_rim, 0.08)\n\
                     _b = boss({:.3})\n\
                     part_m = box({w:.3}, {w:.3}, 0.6, z0=0) | add(_b)",
                    (w * 0.25).max(0.25)
                )
            }
            2 => {
                // Intentional strict failure mid-script: scalar mutation MUST roll back!
                let prev = st.get_scalar("base_s").unwrap_or(2.0);
                let bad = "base_s = 9999.0\nbroken = box(0, 1, 1)";
                assert!(eval_script(&mut st, Dialect::Pipe, bad).is_err());
                assert_eq!(st.get_scalar("base_s"), Some(prev));
                continue;
            }
            3 => {
                // Trig + persistent scalar reference
                let ang = rng.range_f64(-1.2, 1.2);
                format!(
                    "t_val = abs(tan({ang:.4})) + abs(atan({ang:.4})) + abs(atan2(1, base_s))\n\
                     trig_box = box(1 + t_val * 0.2, 1, 1, z0=0)"
                )
            }
            4 => {
                // Meshing pair using persistent scalar
                let z1 = rng.range_usize(8, 20);
                let z2 = rng.range_usize(8, 24);
                let rot2 = if z2 % 2 == 0 { 180.0 / (z2 as f64) } else { 0.0 };
                format!(
                    "g_a = gear({z1}, m=0.5, h=1.0, z0=0)\n\
                     g_b = gear({z2}, m=0.5, h=1.0, rot=(0,0,{rot2:.6}), at=(0.5*({z1}+{z2})/2, 0, 0), z0=0)"
                )
            }
            5 => {
                // Rollback to checkpoint and confirm base_s == 2.0 and anchor exists
                st.rollback("init").unwrap();
                assert_eq!(st.get_scalar("base_s"), Some(2.0));
                assert!(st.get_part("anchor").is_ok());
                continue;
            }
            _ => {
                // Multi-part scene preview render + SVG blueprint
                let png = st.render_preview_scene_bytes(128).unwrap();
                assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
                let svg = st.export_blueprint_svg_scene_string().unwrap();
                assert!(svg.contains("<svg"));
                continue;
            }
        };
        structured_attempts += 1;
        let res = eval_script(&mut st, Dialect::Pipe, &script);
        if kind != 0 {
            // Non-curved-boolean structured scripts (macros, trig, gears) must succeed 100%
            assert!(res.is_ok(), "structured ep {ep} (kind={kind}) failed ({script}): {res:?}");
        }
        if res.is_ok() {
            structured_ok += 1;
        }
        for name in st.part_names() {
            assert!(!name.starts_with('_'), "ep {ep}: leaked underscore part '{name}'");
            let inv = MeshInvariants::compute(st.get_part(&name).unwrap());
            assert!(
                inv.watertight && inv.non_manifold_edges == 0 && inv.nan_verts == 0,
                "structured ep {ep}: bad part '{name}': {inv:?}"
            );
        }
    }
    assert!(
        structured_ok * 100 >= structured_attempts * 95,
        "expected >= 95% structured strict pass rate, got {structured_ok}/{structured_attempts}"
    );
}
