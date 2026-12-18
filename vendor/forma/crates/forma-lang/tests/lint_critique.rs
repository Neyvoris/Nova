use forma_core::{ContactKind, LintOptions, Scene};
use forma_lang::{eval_script, Dialect};

fn eval_clean_scene(code: &str) -> Scene {
    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, code).expect("script failed");
    assert!(obs.ok, "script not ok:\n{}", obs.text);
    scene
}

#[test]
fn layer_a_lint_zero_false_positives_on_clean_solids_and_assemblies() {
    let clean_cases: &[(&str, &str)] = &[
        (
            "beveled_bracket",
            "p = box(4, 2, 0.5) | bevel(vertical, 0.2, segs=2) | cut(cyl(0.4, 2))",
        ),
        (
            "flush_stacked_assembly",
            "base = box(4, 4, 0.6, z0=0) | bevel(vertical, 0.2)\n\
             pillar = cyl(0.6, 2.0, segs=24) | on(base)",
        ),
        (
            "meshing_spur_gears_mm",
            "units(\"mm\")\n\
             m = 2.0\n\
             g1 = gear(16, module=m, h=8, bore=6)\n\
             g2 = gear(24, module=m, h=8, bore=8) | rot(0, 0, 180/24) | move(m*(16+24)/2, 0, 0)",
        ),
        (
            "pin_in_clearance_bore",
            "block = box(3, 3, 1) | cut(cyl(0.55, 2, segs=24))\n\
             pin = cyl(0.50, 1.4, segs=24)",
        ),
        (
            "flush_pin_in_exact_bore",
            "block = box(3, 3, 1) | cut(cyl(0.5, 2, segs=24))\n\
             pin = cyl(0.5, 1.4, segs=24)",
        ),
        (
            "hollow_shelled_cup",
            "cup = cyl(1.2, 2.4, segs=24) | shell(0.15, open_top=true)",
        ),
    ];

    for (name, code) in clean_cases {
        let scene = eval_clean_scene(code);
        let report = scene.lint(LintOptions::default());
        assert!(
            report.clean && report.findings.is_empty(),
            "false positive on clean case '{name}': {:?}",
            report.findings
        );
        assert!(
            report.critique_text().is_none(),
            "clean build '{name}' must emit 0 critique tokens, got: {:?}",
            report.critique_text()
        );
    }

    // Verify flush stacked assembly is classified as FlushContact, NOT Intersecting
    let stacked = eval_clean_scene(
        "base = box(4, 4, 0.6, z0=0)\n\
         pillar = cyl(0.6, 2.0, segs=24) | on(base)",
    );
    let rep = stacked.lint(LintOptions::default());
    assert_eq!(rep.contacts.len(), 1);
    assert_eq!(rep.contacts[0].kind, ContactKind::FlushContact);
}

#[test]
fn layer_a_lint_detects_all_failure_modes() {
    // 1. FLOATING_SHELL (disconnected component inside a single named part)
    let s_float = eval_clean_scene("a = box(1, 1, 1) | add(box(1, 1, 1, at=(4, 0, 0)))");
    let r_float = s_float.lint(LintOptions::default());
    assert!(!r_float.clean);
    assert!(
        r_float.findings.iter().any(|f| f.code == "FLOATING_SHELL"),
        "{:?}",
        r_float.findings
    );

    // 2. THIN_WALL (paper-thin wall relative to part diagonal)
    let s_thin = eval_clean_scene("sheet = box(10, 10, 0.02)");
    let r_thin = s_thin.lint(LintOptions::default());
    assert!(!r_thin.clean);
    assert!(
        r_thin.findings.iter().any(|f| f.code == "THIN_WALL"),
        "{:?}",
        r_thin.findings
    );

    // 3. EXTREME_ASPECT (needle / rod > 20:1)
    let s_aspect = eval_clean_scene("needle = box(25, 0.5, 0.5)");
    let r_aspect = s_aspect.lint(LintOptions::default());
    assert!(!r_aspect.clean);
    assert!(
        r_aspect.findings.iter().any(|f| f.code == "EXTREME_ASPECT"),
        "{:?}",
        r_aspect.findings
    );

    // 4. GRAZING_GAP (microscopic unintended air gap < 5e-4 * pair_diag)
    let s_gap = eval_clean_scene(
        "a = box(2, 2, 1, z0=0)\n\
         b = box(2, 2, 1, z0=1.0005)",
    );
    let r_gap = s_gap.lint(LintOptions::default());
    assert!(!r_gap.clean);
    assert!(
        r_gap.findings.iter().any(|f| f.code == "GRAZING_GAP"),
        "{:?}",
        r_gap.findings
    );
    assert_eq!(r_gap.contacts.len(), 1);
    assert_eq!(r_gap.contacts[0].kind, ContactKind::NearGap);

    // 5. PART_INTERSECTION (deep volumetric interpenetration, NOT flush contact)
    let s_clash = eval_clean_scene(
        "a = box(2, 2, 2, at=(0, 0, 0))\n\
         b = box(2, 2, 2, at=(1, 0, 0))",
    );
    let r_clash = s_clash.lint(LintOptions::default());
    assert!(!r_clash.clean);
    assert!(
        r_clash.findings.iter().any(|f| f.code == "PART_INTERSECTION"),
        "{:?}",
        r_clash.findings
    );
    assert_eq!(r_clash.contacts.len(), 1);
    assert_eq!(r_clash.contacts[0].kind, ContactKind::Intersecting);

    // 6. Oversized pin piercing through a smaller bore -> PART_INTERSECTION
    let s_pin_clash = eval_clean_scene(
        "block = box(3, 3, 1) | cut(cyl(0.4, 2, segs=24))\n\
         pin = cyl(0.6, 1.4, segs=24)",
    );
    let r_pin_clash = s_pin_clash.lint(LintOptions::default());
    assert!(
        r_pin_clash.findings.iter().any(|f| f.code == "PART_INTERSECTION"),
        "{:?}",
        r_pin_clash.findings
    );

    // 7. RAW_BOX is opt-in only (silent by default, reported when include_raw_box=true)
    let s_raw = eval_clean_scene("b = box(2, 2, 2)");
    assert!(s_raw.lint(LintOptions::default()).clean);
    let r_raw = s_raw.lint(LintOptions {
        include_raw_box: true,
        ..LintOptions::default()
    });
    assert!(!r_raw.clean);
    assert!(
        r_raw.findings.iter().any(|f| f.code == "RAW_BOX"),
        "{:?}",
        r_raw.findings
    );
    let critique = r_raw.critique_text().expect("expected critique lines");
    assert!(critique.contains("lint[INFO|RAW_BOX]: b:"), "{critique}");
}

#[test]
fn contacts_cover_transformed_instances_and_large_assemblies() {
    let mut code = String::from("body=box(3,3,3,at=(5,0,0))\n_pin=box(1,1,1)\ninst(_pin, at=(5,0,0), name=\"pin\")\n");
    for i in 0..64 {
        code.push_str(&format!("other{i}=box(1,1,1,at=({},0,0))\n", 20 + i * 2));
    }
    let report = eval_clean_scene(&code).lint(LintOptions::default());
    assert_eq!(report.contacts.len(), 1);
    assert_eq!(
        (&*report.contacts[0].a, &*report.contacts[0].b, report.contacts[0].kind),
        ("body", "pin", ContactKind::Intersecting)
    );
    assert!(!report.findings.iter().any(|f| f.code == "CONTACT_CHECK_INCOMPLETE"));

    let dense = eval_clean_scene("_p=box(1,1,1)\ninst(_p,at=[(0,3*i,0) for i in range(65)])");
    let report = dense.lint(LintOptions::default());
    assert!(!report.clean);
    assert!(report.findings.iter().any(|f| f.code == "CONTACT_CHECK_INCOMPLETE"));
}
