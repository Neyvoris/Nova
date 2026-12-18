//! Input validation of both dialects: nothing the user typed may be dropped silently.
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};

fn pipe_err(src: &str) -> String {
    let mut s = Scene::new();
    s.strict_manifold = true;
    match eval_script(&mut s, Dialect::Pipe, src) {
        Ok(_) => panic!("expected an error for: {src}"),
        Err(e) => e,
    }
}

fn compact_err(src: &str) -> String {
    let mut s = Scene::new();
    s.strict_manifold = true;
    match eval_script(&mut s, Dialect::Compact, src) {
        Ok(_) => panic!("expected an error for: {src}"),
        Err(e) => e,
    }
}

#[test]
fn pipe_rejects_extra_positional_arguments() {
    for src in [
        "p = box(1,1,1,1,1)",
        "p = sphere(1,2,3,4,5)",
        "p = torus(2,0.5,16,9)",
        "p = box(1,1,1) | move(1,2,3,4)",
        "p = box(1,1,1) | scale(1,1,1,5)",
        "p = box(1,1,1) | rot(1,2,3,4)",
        "p = box(1,1,1) | shell(0.1, true, 0.3)",
        "p = box(1,1,1) | inset(top, 0.1, 0.2, 0.3)",
        "p = box(1,1,1) | subsurf(1,false,3)",
        "p = box(1,1,1) | decimate(0.5, 3, 4)",
        "p = box(1,1,1) | cut(box(0.5,0.5,2), box(0.2,0.2,3))",
        "p = move(box(1,1,1), 1, 2, 3, 4)",
    ] {
        let e = pipe_err(src);
        assert!(e.contains("positional argument"), "{src} -> {e}");
        assert!(e.lines().count() == 1, "one-line message expected: {e}");
    }
    // The message names the command and lists what it accepts.
    let e = pipe_err("p = box(1,1,1) | shell(0.1, true, 0.3)");
    assert!(e.contains("shell()") && e.contains("at most 2") && e.contains("open_top"), "{e}");
}

#[test]
fn pipe_valid_forms_from_the_spec_evaluate() {
    for src in [
        "p = box(1,2,3)",
        "p = box(2)",
        "p = cyl(1,2,16)",
        "p = cyl(1,2,segs=6,axis=x)",
        "p = cone(1,0.5,2)",
        "p = sphere(1)",
        "p = torus(2,0.5)",
        "p = pipe(1,0.8,2)",
        "p = revolve([(0,0),(1,0),(0.5,1),(0,1)], segs=32)",
        "p = tube([(0,0,0),(1,0,0),(1,1,0)], r=0.08)",
        "p = extrude2d([(0,0),(1,0),(1,1),(0,1)], 0, 1)",
        "p = box(1,1,1) | move(1,2,3) | rot(0,0,45) | scale(2,2,2)",
        "p = box(1,1,1) | move((1,2,3))",
        "p = box(1,1,1) | shell(0.1, open_top=true)",
        "p = box(2,2,1) | inset(top, 0.2, depth=-0.2)",
        "p = box(2,2,1) | extrude(top, 0.5)",
        "p = box(1,1,1) | bevel(vertical, 0.1, segs=2)",
        "p = box(1,1,1) | mirror(x)",
        "p = box(1,1,1) | array(3, (2,0,0))",
        "p = box(1,1,1) | radial(4, r=2)",
        "p = box(1,1,1) | align(z, min, 0)",
        "p = box(2,2,2) | cut(cyl(0.5,3))",
        "p = cut(box(2,2,2), cyl(0.5,3))",
        "p = box(1,1,1) | subsurf(1)",
        "p = box(1,1,1) | mat(\"steel\", color=(0.5,0.5,0.5))",
        "p = text3d(\"AB-12\", height=0.5, depth=0.1)",
    ] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        if let Err(e) = eval_script(&mut s, Dialect::Pipe, src) {
            panic!("valid script rejected: {src} -> {e}");
        }
    }
}

#[test]
fn pipe_unknown_names_get_a_suggestion_and_the_accepted_list() {
    let e = pipe_err("p = bx(1,1,1)");
    assert!(e.contains("unknown function 'bx'") && e.contains("did you mean 'box'") && e.contains("accepted:"), "{e}");
    let e = pipe_err("p = box(1,1,1) | bevell(all, 0.1)");
    assert!(e.contains("unknown pipeline op 'bevell'") && e.contains("did you mean 'bevel'"), "{e}");
    assert!(e.contains("accepted:") && e.contains("bevel") && e.lines().count() == 1, "{e}");
    let e = pipe_err("p = box(1,1,1, foo=3)");
    assert!(e.contains("box()") && e.contains("unknown keyword argument 'foo'") && e.contains("valid:"), "{e}");
    let e = pipe_err("p = box(\"a\",1,1)");
    assert!(e.contains("box()") && e.contains("expected number"), "{e}");
    let e = pipe_err("p = cyl(1)");
    assert!(e.contains("cyl()") && e.contains("missing argument 'h'"), "{e}");
}

#[test]
fn pipe_surfaces_kernel_refusals_by_operation_name() {
    assert!(pipe_err("p = text3d(\"A\u{e7}\", height=0.5, depth=0.1)").contains("text3d: unsupported character"));
    assert!(pipe_err("p = revolve([(0,0),(1,0),(-0.5,1),(0,1)])").contains("negative radius"));
    assert!(pipe_err("p = box(2,2,1) | inset(top, 5)").contains("does not fit"));
    assert!(pipe_err("p = box(2,2,1) | inset(top, 0)").contains("inset: amount"));
    assert!(pipe_err("p = box(2,2,1) | extrude(top, -2)").contains("extrude:"));
    assert!(pipe_err("p = tube([(0,0,0),(1,0,0),(0,0.05,0)], r=0.2)").contains("tube:"));
    assert!(pipe_err("p = box(2,2,2) | cut(box(3,3,3))").contains("empty result"));
}

#[test]
fn compact_rejects_trailing_tokens_and_bad_enums() {
    for (src, needle) in [
        ("new a box 1 1 1\nmov a 1 2 3 4", "mov: unexpected trailing token '4'"),
        ("new a box 1 1 1\nscl a 1 2 3 4", "scl: unexpected trailing token"),
        ("new a box 1 1 1\nshl a 0.1 open extra", "shl: unexpected trailing token 'extra'"),
        ("new a box 1 1 1\nshl a 0.1 opn", "shl: expected open or closed"),
        ("new a box 1 1 1\nins a top 0.1 0.1 9", "ins: unexpected trailing token"),
        ("new a box 1 1 1\nsubdiv a 1 2", "subdiv: unexpected trailing token"),
        ("new a box 1 1 1\nsubdiv a -1", "subdiv: n must be a whole number"),
        ("new a box 1 1 1\nbev a all 0.1 2.5", "bev: segs must be a whole number"),
        ("new a box 1 1 1\nmir a xyz", "mir: invalid axis 'xyz'"),
        ("new a box 1 1 1\nmir a x y", "mir: unexpected trailing token"),
        ("new a box 1 1 1\nz0 a 1 2", "z0: unexpected trailing token"),
        ("new a box 1 1 1\nundo now", "undo: unexpected trailing token"),
        ("new a box 1 1 1 9", "unexpected trailing token '9'"),
        ("frob a 1", "unknown command 'frob' (accepted:"),
        ("new a bx 1 1 1", "unknown primitive 'bx'"),
    ] {
        let e = compact_err(src);
        assert!(e.contains(needle), "{src:?} -> {e}");
        assert!(e.lines().count() == 1, "one-line message expected: {e}");
    }
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Compact, "new a box 2 2 1\nmov a 1 2 3\nshl a 0.1 closed\nmir a x").unwrap();
}

#[test]
fn pipe_count_arguments_must_be_whole_and_non_negative() {
    for src in [
        "p = cyl(1,1,segs=-5)",
        "p = cyl(1,1,segs=12.5)",
        "p = cyl(1,1,12.5)",
        "p = box(1,1,1) | subsurf(-1)",
        "p = box(1,1,1) | subsurf(1.5)",
        "p = box(1,1,1) | array(2.5,(2,0,0))",
        "p = box(1,1,1) | radial(-2)",
        "p = box(1,1,1) | bevel(vertical, 0.1, segs=-3)",
        "p = box(1,1,1) | bevel(vertical, 0.1, segs=2.5)",
    ] {
        let e = pipe_err(src);
        assert!(e.contains("whole numbers"), "{src} -> {e}");
    }
}

#[test]
fn pipe_spec_kwargs_extrude2d_z0_and_readable_syntax_errors() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    // SPEC_PIPE short kwarg aliases must evaluate cleanly.
    eval_script(
        &mut s,
        Dialect::Pipe,
        "b = thread(r0=0.3, r1=0.4, pitch=0.15, turns=4)\nsection(p=b, z=0.0)\ndel(tag=\"b\")",
    )
    .unwrap();
    assert!(s.part_names().is_empty());

    // extrude2d(z0=..., z1=...) respects extrusion bounds without double-shifting Z.
    eval_script(
        &mut s,
        Dialect::Pipe,
        "e = extrude2d([(0,0),(1,0),(1,1),(0,1)], z0=5, z1=2)",
    )
    .unwrap();
    let bb = s.get_part("e").unwrap().aabb();
    assert!((bb.min.z - 2.0).abs() < 1e-9 && (bb.max.z - 5.0).abs() < 1e-9, "bbox={bb:?}");

    // Parser syntax errors use readable token descriptions, not internal enum names.
    let err = pipe_err("a = box(1, 1");
    assert!(err.contains("expected ')'") && err.contains("end of input"), "err={err}");
}
