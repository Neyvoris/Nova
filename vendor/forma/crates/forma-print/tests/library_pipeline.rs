use forma_core::export::export_mesh_bytes;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cone};
use forma_print::{
    default_material_for_printer, export_step_mm_bytes, get_material, get_printer,
    list_heat_inserts, list_materials, list_printers, load_forma_script, load_input_or_inline,
    load_input_path, load_mesh_bytes, parse_tech, DfmCheckStatus, DfmOptions, Export3mfOptions,
    Tech, UnitMode,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("{prefix}_{}_{}", std::process::id(), id));
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        Self { path: dir }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct ZipEntryMeta {
    method: u16,
    comp_size: u32,
    uncomp_size: u32,
    crc32: u32,
}

fn parse_zip_central_directory(zip_bytes: &[u8]) -> BTreeMap<String, ZipEntryMeta> {
    let eocd_pos = zip_bytes
        .windows(4)
        .rposition(|w| w == [0x50, 0x4b, 0x05, 0x06])
        .expect("missing ZIP EOCD");
    let total_entries = u16::from_le_bytes([zip_bytes[eocd_pos + 10], zip_bytes[eocd_pos + 11]]) as usize;
    let cd_size = u32::from_le_bytes([
        zip_bytes[eocd_pos + 12],
        zip_bytes[eocd_pos + 13],
        zip_bytes[eocd_pos + 14],
        zip_bytes[eocd_pos + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        zip_bytes[eocd_pos + 16],
        zip_bytes[eocd_pos + 17],
        zip_bytes[eocd_pos + 18],
        zip_bytes[eocd_pos + 19],
    ]) as usize;
    assert!(cd_offset + cd_size <= eocd_pos, "corrupt ZIP CD bounds");

    let mut pos = cd_offset;
    let mut map = BTreeMap::new();
    for _ in 0..total_entries {
        assert_eq!(&zip_bytes[pos..pos + 4], &[0x50, 0x4b, 0x01, 0x02], "invalid CD sig");
        let method = u16::from_le_bytes([zip_bytes[pos + 10], zip_bytes[pos + 11]]);
        let crc32 = u32::from_le_bytes([
            zip_bytes[pos + 16],
            zip_bytes[pos + 17],
            zip_bytes[pos + 18],
            zip_bytes[pos + 19],
        ]);
        let comp_size = u32::from_le_bytes([
            zip_bytes[pos + 20],
            zip_bytes[pos + 21],
            zip_bytes[pos + 22],
            zip_bytes[pos + 23],
        ]);
        let uncomp_size = u32::from_le_bytes([
            zip_bytes[pos + 24],
            zip_bytes[pos + 25],
            zip_bytes[pos + 26],
            zip_bytes[pos + 27],
        ]);
        let fname_len = u16::from_le_bytes([zip_bytes[pos + 28], zip_bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([zip_bytes[pos + 30], zip_bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([zip_bytes[pos + 32], zip_bytes[pos + 33]]) as usize;
        let lfh_offset = u32::from_le_bytes([
            zip_bytes[pos + 42],
            zip_bytes[pos + 43],
            zip_bytes[pos + 44],
            zip_bytes[pos + 45],
        ]) as usize;
        assert_eq!(&zip_bytes[lfh_offset..lfh_offset + 4], &[0x50, 0x4b, 0x03, 0x04], "invalid LFH sig");
        let name = std::str::from_utf8(&zip_bytes[pos + 46..pos + 46 + fname_len])
            .expect("UTF-8 ZIP filename")
            .to_string();
        map.insert(
            name,
            ZipEntryMeta {
                method,
                comp_size,
                uncomp_size,
                crc32,
            },
        );
        pos += 46 + fname_len + extra_len + comment_len;
    }
    assert_eq!(pos, cd_offset + cd_size);
    map
}

fn check_png_valid(png: &[u8]) -> (u32, u32) {
    assert!(png.len() >= 33);
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png[12..16], b"IHDR");
    assert!(png.windows(4).any(|w| w == b"IDAT"));
    assert!(png.windows(4).any(|w| w == b"IEND"));
    let w = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let h = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    (w, h)
}

#[test]
fn test_all_18_printers_and_9_materials_matrix() {
    let printers = list_printers(None);
    assert_eq!(printers.len(), 18);
    let materials = list_materials(None);
    assert_eq!(materials.len(), 9);
    assert_eq!(parse_tech("fdm").unwrap(), Tech::Fdm);
    assert_eq!(parse_tech("sla").unwrap(), Tech::Msla);
    assert_eq!(parse_tech("msla").unwrap(), Tech::Msla);
    assert_eq!(parse_tech("sls").unwrap(), Tech::Sls);
    assert!(parse_tech("binder_jet").is_err());

    let loaded = load_forma_script("part = box(0.04, 0.03, 0.02, z0=0)", "box_m").unwrap();
    let unit = loaded.resolve_units_and_scale(UnitMode::Auto, None).unwrap();
    assert!((unit.scale_to_mm - 1000.0).abs() < 1e-9);
    let mm_input = loaded.scaled_to_mm(unit.scale_to_mm);

    for printer in &printers {
        let mat = default_material_for_printer(printer);
        let rep = mm_input.audit(printer, mat, &DfmOptions::default());
        assert!(
            rep.printable,
            "printer {} + {} failed clean box: {:?}",
            printer.id, mat.id, rep.issues
        );
    }

    // Compatible pairings across all 9 materials
    let compat_pairs = [
        ("bambu_x1c", "PLA"),
        ("bambu_x1c", "PETG"),
        ("bambu_x1c", "ABS"),
        ("bambu_x1c", "ASA"),
        ("bambu_x1c", "TPU"),
        ("bambu_x1c", "PA_CF"),
        ("elegoo_saturn_4_ultra", "RESIN_STD"),
        ("elegoo_saturn_4_ultra", "RESIN_TOUGH"),
        ("formlabs_fuse_1p", "SLS_PA12"),
    ];
    for (pid, mid) in compat_pairs {
        let p = get_printer(pid).unwrap();
        let m = get_material(mid).unwrap();
        let rep = mm_input.audit(p, m, &DfmOptions::default());
        assert!(rep.printable, "{pid} + {mid} should be printable: {:?}", rep.issues);
    }

    // Incompatible pairings: enclosure/hardened warnings & cross-tech failures
    let a1_mini = get_printer("bambu_a1_mini").unwrap();
    let abs = get_material("ABS").unwrap();
    let pacf = get_material("PA_CF").unwrap();
    assert_eq!(
        mm_input
            .audit(a1_mini, abs, &DfmOptions::default())
            .checks
            .get("material_and_swaps")
            .copied(),
        Some(DfmCheckStatus::Warn)
    );
    assert_eq!(
        mm_input
            .audit(a1_mini, pacf, &DfmOptions::default())
            .checks
            .get("material_and_swaps")
            .copied(),
        Some(DfmCheckStatus::Warn)
    );

    let mars5 = get_printer("elegoo_mars_5_ultra").unwrap();
    let pla = get_material("PLA").unwrap();
    let rep_pla_sla = mm_input.audit(mars5, pla, &DfmOptions::default());
    assert!(!rep_pla_sla.printable);
    assert_eq!(
        rep_pla_sla.checks.get("material_and_swaps").copied(),
        Some(DfmCheckStatus::Fail)
    );

    let p1s = get_printer("bambu_p1s").unwrap();
    let pa12 = get_material("SLS_PA12").unwrap();
    let rep_sls_fdm = mm_input.audit(p1s, pa12, &DfmOptions::default());
    assert!(!rep_sls_fdm.printable);
    assert_eq!(
        rep_sls_fdm.checks.get("material_and_swaps").copied(),
        Some(DfmCheckStatus::Fail)
    );
}

#[test]
fn test_cnc_kitchen_m2_to_m5_heat_insert_bosses() {
    let inserts = list_heat_inserts();
    assert_eq!(inserts.len(), 6);
    let voron = get_printer("voron_24_300").unwrap();
    let abs = get_material("ABS").unwrap();

    for spec in inserts {
        let outer_r_m = (spec.min_boss_od_mm * 0.5) / 1000.0;
        let pilot_r_m = (spec.pilot_hole_mm * 0.5) / 1000.0;
        let total_h_mm = spec.blind_depth_mm + 2.0;
        let total_h_m = total_h_mm / 1000.0;
        let hole_h_m = spec.blind_depth_mm / 1000.0;
        let hole_z0_m = (total_h_mm - spec.blind_depth_mm) / 1000.0;

        let script = format!(
            "boss = cyl({outer_r_m:.6}, {total_h_m:.6}, segs=48, z0=0) | cut(cyl({pilot_r_m:.6}, {hole_h_m:.6}, segs=48, at=(0, 0, {hole_z0_m:.6})))"
        );
        let loaded = load_forma_script(&script, spec.id).unwrap();
        let unit = loaded.resolve_units_and_scale(UnitMode::Meters, None).unwrap();
        let mm = loaded.scaled_to_mm(unit.scale_to_mm);
        let rep = mm.audit(voron, abs, &DfmOptions::default());
        assert_eq!(
            rep.checks.get("watertight").copied(),
            Some(DfmCheckStatus::Pass),
            "insert {} boss not watertight",
            spec.id
        );
        assert_eq!(
            rep.checks.get("wall_thickness").copied(),
            Some(DfmCheckStatus::Pass),
            "insert {} boss wall thickness failed: {:?}",
            spec.id,
            rep.issues
        );
        assert!(
            rep.printable,
            "insert {} boss not printable: {:?}",
            spec.id, rep.issues
        );
        assert!(
            (rep.stats.size_mm[2] - total_h_mm).abs() < 0.1,
            "insert {} height mismatch: {}",
            spec.id,
            rep.stats.size_mm[2]
        );
    }
}

#[test]
fn test_unit_bridge_and_input_formats_stl_obj_glb_forma() {
    let dir = TempDirGuard::new("lib_units_formats");
    let mut box_mm = make_box(40.0, 30.0, 20.0, 1);
    box_mm.translate(Vec3::new(0.0, 0.0, 10.0));

    let stl_bytes = export_mesh_bytes(&box_mm, "stl").unwrap();
    let obj_bytes = export_mesh_bytes(&box_mm, "obj").unwrap();
    let glb_bytes =
        forma_core::export::write_glb_bytes_with_unit(&box_mm, true, forma_core::Unit::Millimeter)
            .unwrap();

    let stl_path = dir.join("box.stl");
    let obj_path = dir.join("box.obj");
    let glb_path = dir.join("box.glb");
    let forma_m_path = dir.join("box_m.forma");
    let forma_mm_path = dir.join("box_mm.forma");

    std::fs::write(&stl_path, &stl_bytes).unwrap();
    std::fs::write(&obj_path, &obj_bytes).unwrap();
    std::fs::write(&glb_path, &glb_bytes).unwrap();
    std::fs::write(&forma_m_path, "b = box(0.04, 0.03, 0.02, z0=0)").unwrap();
    std::fs::write(&forma_mm_path, "b = box(40, 30, 20, z0=0)").unwrap();

    // Direct load_mesh_bytes & load_input_path for STL, OBJ, GLB, FORMA
    for (label, loaded) in [
        ("stl_bytes", load_mesh_bytes(&stl_bytes, "stl", "b").unwrap()),
        ("obj_bytes", load_mesh_bytes(&obj_bytes, "obj", "b").unwrap()),
        ("glb_bytes", load_mesh_bytes(&glb_bytes, "glb", "b").unwrap()),
        ("stl_file", load_input_path(stl_path.to_str().unwrap()).unwrap()),
        ("obj_file", load_input_path(obj_path.to_str().unwrap()).unwrap()),
        ("glb_file", load_input_path(glb_path.to_str().unwrap()).unwrap()),
        ("forma_m_file", load_input_path(forma_m_path.to_str().unwrap()).unwrap()),
    ] {
        let unit = loaded.resolve_units_and_scale(UnitMode::Auto, None).unwrap();
        let mm = loaded.scaled_to_mm(unit.scale_to_mm);
        let sz = mm.aabb().size();
        assert!(
            (sz.x - 40.0).abs() < 0.2 && (sz.y - 30.0).abs() < 0.2 && (sz.z - 20.0).abs() < 0.2,
            "{label} size mismatch: {:?}",
            sz
        );
    }

    // --unit mm on mm-authored .forma
    let forma_mm = load_input_path(forma_mm_path.to_str().unwrap()).unwrap();
    let u_mm = forma_mm.resolve_units_and_scale(UnitMode::Millimeters, None).unwrap();
    assert!((u_mm.scale_to_mm - 1.0).abs() < 1e-9);
    let sz_mm = forma_mm.scaled_to_mm(u_mm.scale_to_mm).aabb().size();
    assert!((sz_mm.x - 40.0).abs() < 0.1 && (sz_mm.y - 30.0).abs() < 0.1 && (sz_mm.z - 20.0).abs() < 0.1);

    // --unit m --scale 2.0 must compose (1000 * 2.0 = 2000.0 -> 80x60x40 mm)
    let forma_m = load_input_or_inline(forma_m_path.to_str().unwrap()).unwrap();
    let u_scaled = forma_m.resolve_units_and_scale(UnitMode::Meters, Some(2.0)).unwrap();
    assert!((u_scaled.scale_to_mm - 2000.0).abs() < 1e-9);
    let sz_scaled = forma_m.scaled_to_mm(u_scaled.scale_to_mm).aabb().size();
    assert!(
        (sz_scaled.x - 80.0).abs() < 0.1
            && (sz_scaled.y - 60.0).abs() < 0.1
            && (sz_scaled.z - 40.0).abs() < 0.1
    );

    // Sub-meter STL auto-inference -> 1000x
    let mut sub_m = make_box(0.04, 0.03, 0.02, 1);
    sub_m.translate(Vec3::new(0.0, 0.0, 0.01));
    let sub_stl = export_mesh_bytes(&sub_m, "stl").unwrap();
    let loaded_sub = load_mesh_bytes(&sub_stl, "stl", "sub").unwrap();
    let u_sub = loaded_sub.resolve_units_and_scale(UnitMode::Auto, None).unwrap();
    assert!((u_sub.scale_to_mm - 1000.0).abs() < 1e-9);
    let sz_sub = loaded_sub.scaled_to_mm(u_sub.scale_to_mm).aabb().size();
    assert!((sz_sub.x - 40.0).abs() < 0.1 && (sz_sub.y - 30.0).abs() < 0.1 && (sz_sub.z - 20.0).abs() < 0.1);

    // Inline Forma-Pipe fallback vs missing file error
    let inline = load_input_or_inline("x = box(0.02, 0.02, 0.02, z0=0)").unwrap();
    assert_eq!(inline.part_count(), 1);
    let inline_bare = load_input_or_inline("box(0.02, 0.02, 0.02, z0=0)").unwrap();
    assert_eq!(inline_bare.part_count(), 1);
    let inline_multi = load_input_or_inline("a = box(0.02, 0.02, 0.02, z0=0)\na").unwrap();
    assert_eq!(inline_multi.part_count(), 1);
    let inline_comment_ext =
        load_input_or_inline("box(0.02, 0.02, 0.02, z0=0) # save as part.stl").unwrap();
    assert!(inline_comment_ext.is_forma_source);
    assert_eq!(inline_comment_ext.part_count(), 1);
    let inline_pipe_comment_ext =
        load_input_or_inline("box(0.02, 0.02, 0.02, z0=0) | mat(\"steel\") # part.stl").unwrap();
    assert!(inline_pipe_comment_ext.is_forma_source);
    assert_eq!(inline_pipe_comment_ext.part_count(), 1);

    for missing in [
        "/nonexistent/part.stl",
        "box(1,1,1).stl",
        "/nonexistent/part=1.stl",
        "missing_dir/file",
        "./missing_box(1).forma",
    ] {
        let err = load_input_or_inline(missing).expect_err(&format!("expected Io error for {missing}"));
        assert!(
            matches!(err, forma_print::PrintError::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::NotFound),
            "expected NotFound for '{missing}', got: {err}"
        );
    }
    assert!(load_input_or_inline("-").is_err());

    // Empty export extension reports '<none>' rather than '.'
    let p1s = get_printer("bambu_p1s").unwrap();
    let pla = get_material("PLA").unwrap();
    let noext_err = inline_bare
        .scaled_to_mm(1000.0)
        .export_to_format_bytes("", p1s, pla, &Export3mfOptions::default())
        .unwrap_err();
    assert!(
        noext_err.to_string().contains("unsupported output format '<none>'"),
        "unexpected error: {noext_err}"
    );
}

#[test]
fn test_all_9_dfm_checks_pass_and_fail_e2e() {
    let x1c = get_printer("bambu_x1c").unwrap();
    let p1s = get_printer("bambu_p1s").unwrap();
    let a1_mini = get_printer("bambu_a1_mini").unwrap();
    let a1 = get_printer("bambu_a1").unwrap();
    let mk4s = get_printer("prusa_mk4s").unwrap();
    let xl = get_printer("prusa_xl").unwrap();
    let h2d_single = get_printer("bambu_h2d_single").unwrap();
    let h2d_dual = get_printer("bambu_h2d_dual").unwrap();
    let fuse = get_printer("formlabs_fuse_1p").unwrap();
    let pla = get_material("PLA").unwrap();
    let pa12 = get_material("SLS_PA12").unwrap();

    // 1. Watertight / manifold (open mesh fails, closed passes)
    let mut open_box = make_box(30.0, 30.0, 20.0, 1);
    open_box.translate(Vec3::new(0.0, 0.0, 10.0));
    open_box.faces.pop();
    let open_stl = export_mesh_bytes(&open_box, "stl").unwrap();
    let open_loaded = load_mesh_bytes(&open_stl, "stl", "open").unwrap();
    let open_rep = open_loaded.audit(x1c, pla, &DfmOptions::default());
    assert_eq!(open_rep.checks.get("watertight").copied(), Some(DfmCheckStatus::Fail));
    assert!(!open_rep.printable);

    // 2. Build volume + exclusion zones
    let cutter = load_forma_script("p = box(0.254, 0.254, 0.010, z0=0)", "cutter").unwrap();
    let cutter_mm = cutter.scaled_to_mm(1000.0);
    let cutter_rep = cutter_mm.audit(p1s, pla, &DfmOptions::default());
    assert_eq!(cutter_rep.checks.get("build_volume").copied(), Some(DfmCheckStatus::Fail));

    let span = load_forma_script("p = box(0.320, 0.040, 0.020, z0=0)", "span").unwrap();
    let span_mm = span.scaled_to_mm(1000.0);
    assert_eq!(
        span_mm.audit(h2d_single, pla, &DfmOptions::default()).checks.get("build_volume").copied(),
        Some(DfmCheckStatus::Pass)
    );
    assert_eq!(
        span_mm.audit(h2d_dual, pla, &DfmOptions::default()).checks.get("build_volume").copied(),
        Some(DfmCheckStatus::Fail)
    );

    // 3. Overhangs: 68 deg cone fails a1_mini, passes SLS; 48 deg cone warns a1, passes mk4s with 55 deg
    let mut cone70 = make_cone(5.0, 30.0, 10.0, 32, 1);
    cone70.translate(Vec3::new(0.0, 0.0, 5.0));
    let cone70_stl = export_mesh_bytes(&cone70, "stl").unwrap();
    let cone70_loaded = load_mesh_bytes(&cone70_stl, "stl", "cone70").unwrap();
    assert_eq!(
        cone70_loaded.audit(a1_mini, pla, &DfmOptions::default()).checks.get("overhangs").copied(),
        Some(DfmCheckStatus::Fail)
    );
    assert_eq!(
        cone70_loaded.audit(fuse, pa12, &DfmOptions::default()).checks.get("overhangs").copied(),
        Some(DfmCheckStatus::Pass)
    );

    let mut cone48 = make_cone(10.0, 21.1, 10.0, 32, 1);
    cone48.translate(Vec3::new(0.0, 0.0, 5.0));
    let cone48_stl = export_mesh_bytes(&cone48, "stl").unwrap();
    let cone48_loaded = load_mesh_bytes(&cone48_stl, "stl", "cone48").unwrap();
    assert_ne!(
        cone48_loaded.audit(a1, pla, &DfmOptions::default()).checks.get("overhangs").copied(),
        Some(DfmCheckStatus::Pass)
    );
    let mk4s_opts = DfmOptions {
        overhang_deg: Some(55.0),
        ..Default::default()
    };
    assert_eq!(
        cone48_loaded.audit(mk4s, pla, &mk4s_opts).checks.get("overhangs").copied(),
        Some(DfmCheckStatus::Pass)
    );

    // 4. Floating islands
    let island = load_forma_script(
        "p = box(0.04, 0.04, 0.01, z0=0) | add(box(0.01, 0.01, 0.01, at=(0, 0, 0.03)))",
        "island",
    )
    .unwrap();
    let island_rep = island.scaled_to_mm(1000.0).audit(x1c, pla, &DfmOptions::default());
    assert_eq!(
        island_rep.checks.get("floating_islands").copied(),
        Some(DfmCheckStatus::Fail)
    );

    // 5. Bridges vs unsupported ceilings
    let arch_12 = load_forma_script(
        "p = box(0.010, 0.020, 0.020, at=(-0.011, 0, 0), z0=0) | add(box(0.010, 0.020, 0.020, at=(0.011, 0, 0), z0=0)) | add(box(0.032, 0.020, 0.005, z0=0.019))",
        "arch12",
    )
    .unwrap();
    assert_eq!(
        arch_12.scaled_to_mm(1000.0).audit(x1c, pla, &DfmOptions::default()).checks.get("bridges").copied(),
        Some(DfmCheckStatus::Pass)
    );

    let cantilever = load_forma_script(
        "p = box(0.010, 0.020, 0.022, at=(-0.013, 0, 0), z0=0) | add(box(0.010, 0.020, 0.022, at=(0.013, 0, 0), z0=0)) | add(box(0.062, 0.020, 0.004, at=(0.013, 0, 0), z0=0.021))",
        "cantilever",
    )
    .unwrap();
    assert_eq!(
        cantilever.scaled_to_mm(1000.0).audit(a1_mini, pla, &DfmOptions::default()).checks.get("bridges").copied(),
        Some(DfmCheckStatus::Fail)
    );

    // 6. Wall thickness (0.3 mm fails, 2.0 mm passes)
    let thin = load_forma_script("p = box(0.03, 0.03, 0.02, z0=0) | shell(0.0003, open_top=true)", "thin").unwrap();
    assert_eq!(
        thin.scaled_to_mm(1000.0).audit(x1c, pla, &DfmOptions::default()).checks.get("wall_thickness").copied(),
        Some(DfmCheckStatus::Fail)
    );
    let thick = load_forma_script("p = box(0.03, 0.03, 0.02, z0=0) | shell(0.002, open_top=true)", "thick").unwrap();
    assert_eq!(
        thick.scaled_to_mm(1000.0).audit(x1c, pla, &DfmOptions::default()).checks.get("wall_thickness").copied(),
        Some(DfmCheckStatus::Pass)
    );

    // 7. Bed adhesion & tipping stability
    let tip = load_forma_script(
        "p = box(0.010, 0.010, 0.040, at=(0, 0, 0), z0=0) | add(box(0.060, 0.010, 0.010, at=(0.025, 0, 0), z0=0.035))",
        "tip",
    )
    .unwrap();
    let tip_mm = tip.scaled_to_mm(1000.0);
    assert_eq!(
        tip_mm.audit(a1_mini, pla, &DfmOptions::default()).checks.get("bed_adhesion").copied(),
        Some(DfmCheckStatus::Fail)
    );
    assert_eq!(
        tip_mm.audit(fuse, pa12, &DfmOptions::default()).checks.get("bed_adhesion").copied(),
        Some(DfmCheckStatus::Pass)
    );

    // 8. Multi-part scene clearance (colliding fails, 0.3 mm fails SLS < 0.5 mm, 0.8 mm passes SLS)
    let collide = load_forma_script(
        "a = box(0.03, 0.03, 0.02, z0=0)\nb = box(0.03, 0.03, 0.02, at=(0.01, 0, 0), z0=0)",
        "collide",
    )
    .unwrap();
    assert_eq!(
        collide.scaled_to_mm(1000.0).audit(x1c, pla, &DfmOptions::default()).checks.get("clearance").copied(),
        Some(DfmCheckStatus::Fail)
    );
    let gap_03 = load_forma_script(
        "a = box(0.03, 0.03, 0.02, z0=0)\nb = box(0.03, 0.03, 0.02, at=(0.0303, 0, 0), z0=0)",
        "gap03",
    )
    .unwrap();
    assert_ne!(
        gap_03.scaled_to_mm(1000.0).audit(fuse, pa12, &DfmOptions::default()).checks.get("clearance").copied(),
        Some(DfmCheckStatus::Pass)
    );
    let gap_08 = load_forma_script(
        "a = box(0.03, 0.03, 0.02, z0=0)\nb = box(0.03, 0.03, 0.02, at=(0.0308, 0, 0), z0=0)",
        "gap08",
    )
    .unwrap();
    assert_eq!(
        gap_08.scaled_to_mm(1000.0).audit(fuse, pa12, &DfmOptions::default()).checks.get("clearance").copied(),
        Some(DfmCheckStatus::Pass)
    );

    // 9. AMS swaps & purge mass (Prusa XL toolchanger < Bambu X1C AMS)
    let ams = load_forma_script(
        "combo = (box(0.03, 0.03, 0.01, z0=0) | mat(\"red\", color=(0.9,0.1,0.1))) | add(box(0.02, 0.02, 0.01, z0=0.009) | mat(\"blue\", color=(0.1,0.2,0.9))) | add(box(0.01, 0.01, 0.01, z0=0.018) | mat(\"white\", color=(0.95,0.95,0.95)))",
        "ams",
    )
    .unwrap();
    let ams_mm = ams.scaled_to_mm(1000.0);
    let rep_x1c = ams_mm.audit(x1c, pla, &DfmOptions::default());
    let rep_xl = ams_mm.audit(xl, pla, &DfmOptions::default());
    assert_eq!(rep_x1c.stats.unique_materials, 3);
    assert!(rep_x1c.stats.ams_swap_count > 0);
    assert!(rep_xl.stats.purge_mass_g < rep_x1c.stats.purge_mass_g);
}

#[test]
fn test_heatmap_orient_3mf_deflate_and_step_e2e() {
    let x1c = get_printer("bambu_x1c").unwrap();
    let p1s = get_printer("bambu_p1s").unwrap();
    let pla = get_material("PLA").unwrap();

    // 1. Heatmap PNG comparison (clean vs failing)
    let clean = load_forma_script("b = box(0.04, 0.03, 0.02, z0=0)", "clean")
        .unwrap()
        .scaled_to_mm(1000.0);
    let clean_rep = clean.audit(x1c, pla, &DfmOptions::default());
    let clean_png = clean.render_heatmap_png(&clean_rep, 256).unwrap();
    assert_eq!(check_png_valid(&clean_png), (256, 256));

    let bad = load_forma_script(
        "part = box(0.012, 0.030, 0.030, z0=0) | add(box(0.060, 0.060, 0.008, z0=0.028))",
        "t_bracket",
    )
    .unwrap()
    .scaled_to_mm(1000.0);
    let bad_rep = bad.audit(x1c, pla, &DfmOptions::default());
    assert!(!bad_rep.printable);
    let bad_png = bad.render_heatmap_png(&bad_rep, 256).unwrap();
    assert_eq!(check_png_valid(&bad_png), (256, 256));
    assert_ne!(clean_png, bad_png);

    // 2. Auto-orient flips upside-down T-bracket cleanly to z0=0 & printable
    let (oriented, orient_res) = bad.auto_orient_mm(x1c, pla, &DfmOptions::default()).unwrap();
    assert!(orient_res.rotated_from_input);
    assert!(orient_res.report.printable);
    assert!(oriented.aabb().min.z.abs() < 1e-6);

    // 3. Multi-part rigid auto_orient_mm preserves 2 parts + inter-part clearance
    let multi = load_forma_script(
        "base = box(0.012, 0.030, 0.030, at=(-0.05, 0, 0), z0=0) | add(box(0.060, 0.060, 0.008, at=(-0.05, 0, 0.028))) | mat(\"dark\", color=(0.2,0.2,0.25))\nlid = box(0.060, 0.050, 0.006, at=(0.05, 0, 0), z0=0) | mat(\"orange\", color=(0.95,0.4,0.1))",
        "enclosure",
    )
    .unwrap()
    .scaled_to_mm(1000.0);
    assert_eq!(multi.part_count(), 2);
    let before_rep = multi.audit(p1s, pla, &DfmOptions::default());
    let (multi_oriented, multi_orient_res) = multi.auto_orient_mm(p1s, pla, &DfmOptions::default()).unwrap();
    assert_eq!(multi_oriented.part_count(), 2);
    assert!(multi_oriented.aabb().min.z.abs() < 1e-6);
    assert_eq!(
        before_rep.stats.min_part_clearance_mm.is_some(),
        multi_orient_res.report.stats.min_part_clearance_mm.is_some()
    );
    if let (Some(c0), Some(c1)) = (
        before_rep.stats.min_part_clearance_mm,
        multi_orient_res.report.stats.min_part_clearance_mm,
    ) {
        assert!((c0 - c1).abs() < 0.05, "rigid multi-part orient altered clearance: {c0} vs {c1}");
    }

    // 4. Multi-part multi-color .3mf Deflate export & mm .step export
    let opts_3mf = Export3mfOptions {
        part_name: "enclosure".into(),
        scale_to_mm: 1.0,
        modifier_parts: vec!["lid".into()],
        ..Default::default()
    };
    let bytes_3mf = multi_oriented.export_3mf(p1s, pla, &opts_3mf).unwrap();
    let entries = parse_zip_central_directory(&bytes_3mf);
    assert_eq!(entries.len(), 8);
    for req in [
        "[Content_Types].xml",
        "_rels/.rels",
        "3D/3dmodel.model",
        "Metadata/model_settings.config",
        "Metadata/project_settings.config",
        "Metadata/plate_1.json",
        "Metadata/Slic3r_PE_model.config",
        "Metadata/plate_1.png",
    ] {
        let meta = entries.get(req).unwrap_or_else(|| panic!("missing {req}"));
        assert_eq!(meta.method, 8, "{req} must use Deflate method 8");
        assert!(meta.comp_size > 0 && meta.uncomp_size > 0);
        assert_ne!(meta.crc32, 0);
    }

    let step_bytes = export_step_mm_bytes(&multi_oriented.to_merged_mesh()).unwrap();
    let step_str = std::str::from_utf8(&step_bytes).unwrap();
    assert!(step_str.starts_with("ISO-10303-21;"));
    assert!(step_str.contains("SI_UNIT(.MILLI.,.METRE.)"));
    assert!(step_str.contains("CLOSED_SHELL"));
    assert!(step_str.contains("MANIFOLD_SOLID_BREP"));
    assert!(step_str.trim_end().ends_with("END-ISO-10303-21;"));
}
