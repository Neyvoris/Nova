use forma_core::export::write_glb_bytes;
use forma_core::import::read_glb_bytes;
use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};
use std::io::Write;
use std::process::{Command, Stdio};

fn parse_glb_json(glb: &[u8]) -> serde_json::Value {
    assert!(glb.len() >= 20, "GLB too short");
    assert_eq!(&glb[0..4], b"glTF");
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    serde_json::from_slice(&glb[20..20 + json_len]).expect("valid GLB JSON chunk")
}

fn srgb_to_linear_ref(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[test]
fn test_material_srgb_linear_roundtrip_and_translucency_emissive_glb() {
    let script = r#"
        roof = box(4, 3, 0.2, z0=2.0)
          | mat("slate_roof", color=(0.20, 0.22, 0.25), roughness=0.7)
        steam = sphere(0.4, at=(0, 0, 1.0))
          | mat("steam", color=(0.95, 0.96, 1.0), alpha=0.25, roughness=0.9, double_sided=true)
        water = box(2, 2, 0.3, at=(0, 0, 0.15))
          | mat("onsen_water", color=(0.35, 0.68, 0.78, 0.85), roughness=0.1, transmission=0.85, ior=1.33)
        lantern = box(0.3, 0.3, 0.4, at=(2.5, 0, 0.8))
          | mat("shoji_glow", color=(0.95, 0.88, 0.72), emissive=(1.0, 0.75, 0.40), emissive_strength=2.5)
        mist = sphere(0.25, at=(0.5, 0, 1.5)) | color(1.0, 1.0, 1.0, 0.35)
    "#;

    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, script).expect("eval material scene");
    assert!(obs.ok, "{}", obs.text);

    // 1. Default metallic is 0.0 (dielectric) when omitted
    let roof = scene.get_part("roof").unwrap();
    assert_eq!(roof.materials.len(), 1);
    assert!((roof.materials[0].metallic - 0.0).abs() < 1e-6);
    assert!((roof.materials[0].color[0] - 0.20).abs() < 1e-6);

    // 2. Single-mesh GLB converts sRGB -> linear and round-trips back to sRGB
    let roof_glb = write_glb_bytes(roof, true).unwrap();
    let roof_json = parse_glb_json(&roof_glb);
    let bcf = roof_json["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
        .as_array()
        .unwrap();
    assert!(
        (bcf[0].as_f64().unwrap() as f32 - srgb_to_linear_ref(0.20)).abs() < 1e-5,
        "baseColorFactor[0] must be linearized: got {:?}",
        bcf[0]
    );
    assert!(roof_json["materials"][0].get("alphaMode").is_none());

    let imported_roof = read_glb_bytes(&roof_glb).unwrap();
    assert!((imported_roof.materials[0].color[0] - 0.20).abs() < 1e-4);
    assert!((imported_roof.materials[0].color[1] - 0.22).abs() < 1e-4);
    assert!((imported_roof.materials[0].color[2] - 0.25).abs() < 1e-4);
    assert!((imported_roof.materials[0].color[3] - 1.0).abs() < 1e-4);

    // 3. Multi-node scene GLB emits alphaMode=BLEND, doubleSided, emissive, transmission, ior, and extensionsUsed
    let scene_glb = scene.export_scene_glb_bytes(true).unwrap();
    let scene_json = parse_glb_json(&scene_glb);
    let mats = scene_json["materials"].as_array().unwrap();
    let find_mat = |name: &str| {
        mats.iter()
            .find(|m| m["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("missing material '{name}' in {mats:?}"))
    };

    let steam_m = find_mat("steam");
    assert_eq!(steam_m["alphaMode"].as_str(), Some("BLEND"));
    assert_eq!(steam_m["doubleSided"].as_bool(), Some(true));
    assert!(
        (steam_m["pbrMetallicRoughness"]["baseColorFactor"][3].as_f64().unwrap() - 0.25).abs() < 1e-5
    );

    let water_m = find_mat("onsen_water");
    assert_eq!(water_m["alphaMode"].as_str(), Some("BLEND"));
    assert!(
        (water_m["extensions"]["KHR_materials_transmission"]["transmissionFactor"]
            .as_f64()
            .unwrap()
            - 0.85)
            .abs()
            < 1e-5
    );
    assert!(
        (water_m["extensions"]["KHR_materials_ior"]["ior"].as_f64().unwrap() - 1.33).abs() < 1e-5
    );

    let lantern_m = find_mat("shoji_glow");
    let em = lantern_m["emissiveFactor"].as_array().unwrap();
    assert!((em[1].as_f64().unwrap() as f32 - srgb_to_linear_ref(0.75)).abs() < 1e-5);
    assert!(
        (lantern_m["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"]
            .as_f64()
            .unwrap()
            - 2.5)
            .abs()
            < 1e-5
    );

    let exts_used: Vec<&str> = scene_json["extensionsUsed"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(exts_used.contains(&"KHR_materials_transmission"));
    assert!(exts_used.contains(&"KHR_materials_ior"));
    assert!(exts_used.contains(&"KHR_materials_emissive_strength"));

    // 4. Round-trip import of steam, water, lantern materials preserves all fields
    let steam_glb = write_glb_bytes(scene.get_part("steam").unwrap(), true).unwrap();
    let imp_steam = read_glb_bytes(&steam_glb).unwrap();
    assert!((imp_steam.materials[0].color[3] - 0.25).abs() < 1e-4);
    assert!(imp_steam.materials[0].double_sided);

    let water_glb = write_glb_bytes(scene.get_part("water").unwrap(), true).unwrap();
    let imp_water = read_glb_bytes(&water_glb).unwrap();
    assert!((imp_water.materials[0].transmission - 0.85).abs() < 1e-4);
    assert!((imp_water.materials[0].ior - 1.33).abs() < 1e-4);

    let lantern_glb = write_glb_bytes(scene.get_part("lantern").unwrap(), true).unwrap();
    let imp_lantern = read_glb_bytes(&lantern_glb).unwrap();
    assert!((imp_lantern.materials[0].emissive[1] - 0.75).abs() < 1e-4);
    assert!((imp_lantern.materials[0].emissive_strength - 2.5).abs() < 1e-4);

    // 5. color(r,g,b,a) shorthand sets alpha & metallic=0
    let mist = scene.get_part("mist").unwrap();
    assert!((mist.materials[0].color[3] - 0.35).abs() < 1e-6);
    assert!((mist.materials[0].metallic - 0.0).abs() < 1e-6);

    // 6. Software renderer handles translucent + emissive scene cleanly
    let png = scene.render_preview_scene_bytes(256).unwrap();
    assert!(png.len() > 1000 && &png[0..8] == b"\x89PNG\r\n\x1a\n");
}

#[test]
fn test_non_glb_multi_part_scene_exports() {
    let script = r#"
        units("mm")
        base = box(40, 40, 5, z0=0)
        pillar = cyl(4, 20, segs=16, at=(0, 0, 15))
        cap = box(12, 12, 4, z0=25)
    "#;
    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, script).expect("eval multi-part scene");
    assert!(obs.ok, "{}", obs.text);

    // 1. OBJ multi-object export preserves named parts with `o <name>`
    let obj_bytes = scene.export_scene_bytes("obj").unwrap();
    let obj_text = String::from_utf8(obj_bytes).unwrap();
    assert!(obj_text.contains("o base\n"), "OBJ missing base group");
    assert!(obj_text.contains("o pillar\n"), "OBJ missing pillar group");
    assert!(obj_text.contains("o cap\n"), "OBJ missing cap group");

    // 2. 3MF multi-object export emits separate <object> & <item> entries + millimeter unit
    let threemf_bytes = scene.export_scene_bytes("3mf").unwrap();
    let threemf_text = String::from_utf8_lossy(&threemf_bytes);
    assert!(threemf_text.contains(r#"unit="millimeter""#));
    assert!(threemf_text.contains(r#"name="base""#));
    assert!(threemf_text.contains(r#"name="pillar""#));
    assert!(threemf_text.contains(r#"name="cap""#));
    assert!(threemf_text.contains(r#"<item objectid="3"/>"#));

    // 3. Binary STL combines all 3 parts (triangle count > single part)
    let single_stl = scene
        .export_mesh_bytes(scene.get_part("base").unwrap(), "stl")
        .unwrap();
    let scene_stl = scene.export_scene_bytes("stl").unwrap();
    let single_tris =
        u32::from_le_bytes([single_stl[80], single_stl[81], single_stl[82], single_stl[83]]);
    let scene_tris =
        u32::from_le_bytes([scene_stl[80], scene_stl[81], scene_stl[82], scene_stl[83]]);
    assert!(
        scene_tris > single_tris * 3,
        "scene STL must contain all parts: scene_tris={scene_tris}, single_tris={single_tris}"
    );

    // 4. STEP multi-solid export contains 3 MANIFOLD_SOLID_BREP solids in forma_scene
    let step_bytes = scene.export_scene_bytes("step").unwrap();
    let step_text = String::from_utf8(step_bytes).unwrap();
    assert!(step_text.contains("SI_UNIT(.MILLI.,.METRE.)"));
    assert!(step_text.contains("MANIFOLD_SOLID_BREP('base'"));
    assert!(step_text.contains("MANIFOLD_SOLID_BREP('pillar'"));
    assert!(step_text.contains("MANIFOLD_SOLID_BREP('cap'"));
    assert!(step_text.contains("ADVANCED_BREP_SHAPE_REPRESENTATION('forma_scene'"));
}

#[test]
fn test_native_cli_multipart_scene_ergonomics_and_spec() {
    assert!(SPEC_PIPE.contains("--scene"), "SPEC_PIPE must mention CLI --scene");
    assert!(SPEC_PIPE.contains("alpha="), "SPEC_PIPE must document alpha=");
    assert!(SPEC_PIPE.contains("emissive="), "SPEC_PIPE must document emissive=");
    assert!(SPEC_PIPE.contains("transmission="), "SPEC_PIPE must document transmission=");
    let scene_spec = spec_topic("scene").unwrap();
    assert!(scene_spec.contains("--scene"));
    assert!(scene_spec.contains(".obj"));
    assert!(scene_spec.contains(".3mf"));
    assert!(scene_spec.contains(".step"));

    let bin = env!("CARGO_BIN_EXE_forma");
    let help = Command::new(bin).arg("--help").output().expect("forma --help");
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("KEY OPTIONS:") && help_text.contains("--scene"));

    let dir = std::env::temp_dir().join(format!("forma_cli_scene_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let script = r#"
        floor = box(4, 4, 0.2, z0=0) | mat("wood", color=(0.24, 0.16, 0.10))
        steam = sphere(0.5, at=(0, 0, 1.2)) | mat("steam", color=(1, 1, 1), alpha=0.25)
    "#;

    // 1. Omitting --scene on a multi-part export emits a clear NOTE on stderr
    let single_glb = dir.join("single.glb");
    let mut child = Command::new(bin)
        .args(["eval", "--out", single_glb.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma");
    child.stdin.as_mut().unwrap().write_all(script.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("NOTE:") && stderr.contains("--scene"),
        "expected --scene hint on stderr, got: {stderr}"
    );

    // 2. Passing --scene with .obj + --render exports all parts silently (no NOTE)
    let scene_obj = dir.join("scene.obj");
    let scene_png = dir.join("scene.png");
    let mut child2 = Command::new(bin)
        .args([
            "eval",
            "--scene",
            "--out",
            scene_obj.to_str().unwrap(),
            "--render",
            scene_png.to_str().unwrap(),
            "--view",
            "iso",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma --scene");
    child2.stdin.as_mut().unwrap().write_all(script.as_bytes()).unwrap();
    let out2 = child2.wait_with_output().unwrap();
    assert!(out2.status.success(), "stderr={}", String::from_utf8_lossy(&out2.stderr));
    assert!(
        String::from_utf8_lossy(&out2.stderr).trim().is_empty(),
        "unexpected stderr with --scene: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let obj_text = std::fs::read_to_string(&scene_obj).unwrap();
    assert!(obj_text.contains("o floor") && obj_text.contains("o steam"));
    assert!(std::fs::metadata(&scene_png).unwrap().len() > 500);

    let _ = std::fs::remove_dir_all(&dir);
}
