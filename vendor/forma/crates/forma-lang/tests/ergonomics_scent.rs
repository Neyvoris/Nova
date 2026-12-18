//! Track 3 tests: cached Scene invariants, honest Observation status, error scent,
//! named spatial query notes, and O(N) disjoint primitive `at=[...]` batching.

use forma_core::math::Vec3;
use forma_core::primitives::make_box;
use forma_core::{MeshInvariants, Scene};
use forma_lang::{eval_script, Dialect};
use std::sync::Arc;
use std::time::Instant;

#[test]
fn scene_cached_invariants_preserve_parity_across_tx_and_avoid_recomputation() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(
        &mut s,
        Dialect::Pipe,
        "base = sphere(1.5, segs=32)\nbracket = box(2, 1, 0.5, at=(3, 0, 0))",
    )
    .unwrap();

    let base_arc = Arc::clone(s.get_part("base").unwrap());
    let obs_v1 = s.observe(0.0, None);
    assert!(obs_v1.ok);
    assert_eq!(s.get_invariants("base").unwrap().faces, MeshInvariants::compute(&base_arc).faces);

    s.checkpoint("v1");
    eval_script(&mut s, Dialect::Pipe, "base = box(5, 5, 5)\nextra = cyl(0.5, 2, at=(-3, 0, 0))").unwrap();
    assert!(!Arc::ptr_eq(&base_arc, s.get_part("base").unwrap()));

    s.rollback("v1").unwrap();
    assert!(
        Arc::ptr_eq(&base_arc, s.get_part("base").unwrap()),
        "rollback must restore original Arc<PolyMesh> / CachedPart"
    );
    let obs_after_rb = s.observe(0.0, None);
    assert_eq!(obs_after_rb.ok, obs_v1.ok);
    assert_eq!(obs_after_rb.warnings, obs_v1.warnings);
    assert_eq!(obs_after_rb.text, obs_v1.text);
    assert_eq!(obs_after_rb.parts.len(), obs_v1.parts.len());

    // Undo the rollback -> back to 3 parts, then rollback again -> exact parity
    s.undo().unwrap();
    assert_eq!(s.part_names().len(), 3);
    s.rollback("v1").unwrap();
    let obs_after_second_rb = s.observe(0.0, None);
    assert_eq!(obs_after_second_rb.text, obs_v1.text);

    // Repeated observe() calls on cached dense meshes must be very fast (cache hits).
    let t0 = Instant::now();
    for _ in 0..50 {
        let obs = s.observe(0.0, None);
        assert!(obs.ok);
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let limit_ms = if cfg!(debug_assertions) { 500.0 } else { 50.0 };
    assert!(dt_ms < limit_ms, "50 cached observe() calls took {dt_ms:.2}ms (limit {limit_ms:.1}ms)");
}

#[test]
fn observe_prints_err_header_for_invalid_open_mesh_in_non_strict_scene() {
    let mut open = make_box(2.0, 2.0, 2.0, 1);
    open.faces.pop(); // Remove a face -> open mesh with boundary edges

    let mut s = Scene::new();
    s.strict_manifold = false;
    s.set_part("open_box", open).unwrap();

    let obs = s.observe(1.25, None);
    assert!(!obs.ok, "open mesh must set obs.ok = false");
    assert!(
        obs.text.starts_with("ERR [1.25ms] parts=1"),
        "expected ERR header, got:\n{}",
        obs.text
    );
    assert!(!obs.text.starts_with("OK ["), "invalid scene must never report OK header");
    assert!(obs.text.contains("WARN:"), "expected WARN line:\n{}", obs.text);

    // Also verify with non-default unit suffix.
    s.unit = forma_core::Unit::Millimeter;
    let obs_mm = s.observe(0.5, None);
    assert!(!obs_mm.ok);
    assert!(
        obs_mm.text.starts_with("ERR [0.50ms] parts=1 unit=mm"),
        "expected ERR header with unit, got:\n{}",
        obs_mm.text
    );
}

#[test]
fn unknown_checkpoint_lists_available_tags_when_non_empty() {
    let mut s = Scene::new();
    let empty_err = s.rollback("missing").unwrap_err().to_string();
    assert_eq!(empty_err, "unknown checkpoint 'missing'");

    s.add_box("a", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
    s.checkpoint("alpha");
    s.checkpoint("beta");
    let err = s.rollback("gamma").unwrap_err().to_string();
    assert!(
        err.contains("unknown checkpoint 'gamma'")
            && err.contains("alpha")
            && err.contains("beta"),
        "expected available checkpoint names in error, got: {err}"
    );

    // Through Forma-Pipe script as well.
    let pipe_err = eval_script(&mut s, Dialect::Pipe, "rollback(\"nope\")").unwrap_err();
    assert!(
        pipe_err.contains("alpha") && pipe_err.contains("beta"),
        "pipe rollback error should list checkpoints: {pipe_err}"
    );
}

#[test]
fn pipeline_readable_tokens_named_queries_line_numbers_and_fast_disjoint_at_batch() {
    let mut s = Scene::new();
    s.strict_manifold = true;

    // 1. Readable Tok::describe() in parse_pipe and parse_atom (no raw Rust Debug names).
    let pipe_err = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1) | 42").unwrap_err();
    assert!(
        pipe_err.contains("expected op name after '|'")
            && pipe_err.contains("number '42'")
            && !pipe_err.contains("Num("),
        "pipe_err={pipe_err}"
    );
    let pipe_eof = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1) |").unwrap_err();
    assert!(
        pipe_eof.contains("end of input") && !pipe_eof.contains("Eof"),
        "pipe_eof={pipe_eof}"
    );
    let atom_err = eval_script(&mut s, Dialect::Pipe, "p = )").unwrap_err();
    assert!(
        atom_err.contains("unexpected ')'") && !atom_err.contains("RParen"),
        "atom_err={atom_err}"
    );

    // 2. SceneError on assignment includes statement line number.
    let line_err = eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(2, 2, 2)\nb = box(2, 2, 2) | cut(box(3, 3, 3))",
    )
    .unwrap_err();
    assert!(
        line_err.contains("line 2:") && line_err.contains("empty result"),
        "expected line 2 in SceneError, got: {line_err}"
    );

    // 3. Unknown identifier suggests close variable/part names.
    let id_err = eval_script(&mut s, Dialect::Pipe, "flange = box(2, 2, 1)\ncopy = flnge").unwrap_err();
    assert!(
        id_err.contains("unknown identifier 'flnge'") && id_err.contains("did you mean 'flange'"),
        "id_err={id_err}"
    );

    // 4. clearance() and section() query notes use real variable/part names and fall back on anonymous exprs.
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "shaft = cyl(0.5, 2, at=(0, 0, 0))\n\
         collar = cyl(0.5, 2, at=(3, 0, 0))\n\
         gap1 = clearance(shaft, collar)\n\
         gap2 = clearance(box(1, 1, 1), box(1, 1, 1, at=(4, 0, 0)))\n\
         area1 = section(shaft, 0.0)\n\
         area2 = section(box(2, 2, 2), 0.0)",
    )
    .unwrap();
    assert!(obs.text.contains("query: clearance(shaft, collar):"), "obs={}", obs.text);
    assert!(obs.text.contains("query: clearance(a, b):"), "obs={}", obs.text);
    assert!(obs.text.contains("query: section(shaft, z=0.000):"), "obs={}", obs.text);
    assert!(obs.text.contains("query: section(part, z=0.000):"), "obs={}", obs.text);

    // 5. at=[...] with 30 disjoint primitives (including an out-of-order point inside the union AABB!)
    // runs fast without false CSG unions.
    let mut s_batch = Scene::new();
    s_batch.strict_manifold = true;
    let script = "\
pts = [(10 * cos(2 * pi * i / 30), 10 * sin(2 * pi * i / 30), 0) for i in range(30)]\n\
pins = cyl(0.2, 1.0, segs=16, at=pts)";
    let t0 = Instant::now();
    let batch_obs = eval_script(&mut s_batch, Dialect::Pipe, script).unwrap();
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(batch_obs.ok, "{}", batch_obs.text);
    let inv = s_batch.get_invariants("pins").unwrap();
    assert_eq!(inv.components, 30);
    assert!(inv.watertight && inv.non_manifold_edges == 0);
    let limit_ms = if cfg!(debug_assertions) { 3000.0 } else { 500.0 };
    assert!(dt_ms < limit_ms, "30 disjoint at=[...] primitives took {dt_ms:.2}ms (limit {limit_ms:.1}ms)");
}
