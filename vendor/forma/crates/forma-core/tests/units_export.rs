use forma_core::export::{
    export_mesh_bytes, export_mesh_bytes_with_unit, write_3mf_bytes, write_3mf_bytes_with_unit, write_step_bytes,
    write_step_bytes_with_unit,
};
use forma_core::math::Vec3;
use forma_core::{PolyMesh, Scene, Unit};

/// A 100 x 50 x 20 box centred on the origin, authored in whatever unit the caller declares.
fn slab() -> PolyMesh {
    forma_core::primitives::make_box(100.0, 50.0, 20.0, 1)
}

/// 3MF is written with stored (uncompressed) ZIP entries, so the model XML is searchable verbatim.
fn model_xml(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn max_3mf_coord(xml: &str, axis: char) -> f64 {
    let key = format!("{axis}=\"");
    xml.split("<vertex ")
        .skip(1)
        .map(|v| {
            let start = v.find(&key).expect("vertex axis attr") + key.len();
            let end = start + v[start..].find('"').expect("closing quote");
            v[start..end].parse::<f64>().expect("valid vertex coord")
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn threemf_declares_unit_and_keeps_model_coordinates() {
    let cases = [
        (Unit::Millimeter, "millimeter"),
        (Unit::Centimeter, "centimeter"),
        (Unit::Meter, "meter"),
        (Unit::Micrometer, "micron"),
        (Unit::Inch, "inch"),
        (Unit::Foot, "foot"),
    ];
    for (unit, name) in cases {
        let xml = model_xml(&write_3mf_bytes_with_unit(&slab(), unit).unwrap());
        assert!(xml.contains(&format!("<model unit=\"{name}\"")), "unit {unit:?} -> {name} missing");
        // No hidden rescaling: a 100-wide box centred on 0 reaches x=50 whatever unit is declared.
        assert!((max_3mf_coord(&xml, 'x') - 50.0).abs() < 1e-9);
        assert!((max_3mf_coord(&xml, 'z') - 10.0).abs() < 1e-9);
    }
}

#[test]
fn step_declares_si_prefix_for_metric_units() {
    let cases = [
        (Unit::Millimeter, "SI_UNIT(.MILLI.,.METRE.)"),
        (Unit::Centimeter, "SI_UNIT(.CENTI.,.METRE.)"),
        (Unit::Micrometer, "SI_UNIT(.MICRO.,.METRE.)"),
        (Unit::Meter, "SI_UNIT($,.METRE.)"),
    ];
    for (unit, needle) in cases {
        let step = String::from_utf8(write_step_bytes_with_unit(&slab(), unit).unwrap()).unwrap();
        let line = step.lines().find(|l| l.starts_with("#9=")).unwrap();
        assert!(line.contains("LENGTH_UNIT()") && line.contains(needle), "unit {unit:?}: {line}");
        // Coordinates are model units, unscaled.
        assert!(step.contains("CARTESIAN_POINT('',(50.00000000,25.00000000,10.00000000))"));
    }
}

#[test]
fn step_declares_conversion_based_unit_for_imperial() {
    for (unit, name, mm) in [(Unit::Inch, "INCH", "25.4"), (Unit::Foot, "FOOT", "304.8")] {
        let step = String::from_utf8(write_step_bytes_with_unit(&slab(), unit).unwrap()).unwrap();
        assert!(step.contains(&format!("#9=(CONVERSION_BASED_UNIT('{name}',#14)LENGTH_UNIT()NAMED_UNIT(#15));")));
        assert!(step.contains(&format!("#14=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({mm}),#16);")));
        assert!(step.contains("#16=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));"));
    }
}

#[test]
fn step_distance_accuracy_is_physically_constant() {
    // 1e-6 m == 1e-3 mm
    let mm = String::from_utf8(write_step_bytes_with_unit(&slab(), Unit::Millimeter).unwrap()).unwrap();
    assert!(mm.contains("LENGTH_MEASURE(1.000000E-3),#9,'distance_accuracy_value'"), "{mm}");
    let m = String::from_utf8(write_step_bytes_with_unit(&slab(), Unit::Meter).unwrap()).unwrap();
    assert!(m.contains("LENGTH_MEASURE(1.000000E-6),#9,'distance_accuracy_value'"));
}

#[test]
fn default_exports_stay_metres() {
    let m = slab();
    let three = model_xml(&write_3mf_bytes(&m).unwrap());
    assert!(three.contains("<model unit=\"meter\""));
    let step = String::from_utf8(write_step_bytes(&m).unwrap()).unwrap();
    assert!(step.contains("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));"));
    assert_eq!(Scene::new().unit, Unit::Meter);
    for ext in ["glb", "obj", "stl", "3mf", "step"] {
        assert_eq!(
            export_mesh_bytes(&m, ext).unwrap(),
            export_mesh_bytes_with_unit(&m, ext, Unit::Meter).unwrap(),
            "default `.{ext}` export must equal explicit metre export"
        );
    }
    let svg_mm = forma_core::render::render_blueprint_svg_string_with_unit(&m, "slab", Unit::Millimeter).unwrap();
    assert!(svg_mm.contains("100.000 mm"), "expected mm dimensions in blueprint SVG");
    assert!(svg_mm.contains("mm^3"), "expected mm^3 volume in blueprint SVG");
    assert!(!svg_mm.contains("100.000 m<"), "blueprint SVG must not label mm dimensions as metres");
}

fn glb_json(glb: &[u8]) -> serde_json::Value {
    let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    serde_json::from_slice(&glb[20..20 + jlen]).expect("valid glb json")
}

fn glb_position_extent(glb: &[u8]) -> [f64; 3] {
    let gltf = glb_json(glb);
    let min = gltf["accessors"][0]["min"]
        .as_array()
        .expect("accessor min array");
    let max = gltf["accessors"][0]["max"]
        .as_array()
        .expect("accessor max array");
    [0, 1, 2].map(|k| {
        max[k].as_f64().expect("max coord") - min[k].as_f64().expect("min coord")
    })
}

#[test]
fn single_part_glb_preserves_the_selected_name_in_bytes_and_on_disk() {
    let mut scene = Scene::new();
    let first = "first \"part\"";
    scene.set_part(first, slab()).unwrap();
    scene.set_part("last", slab()).unwrap();

    let path = std::env::temp_dir().join(format!("forma-named-part-{}.glb", std::process::id()));
    for (part, name) in [(None, "last"), (Some(first), first)] {
        let bytes = scene.export_part_glb_bytes(part).unwrap();
        let json = glb_json(&bytes);
        assert_eq!(json["nodes"][0]["name"], name);
        assert_eq!(json["meshes"][0]["name"], name);

        scene.export(&path, part).unwrap();
        let file_bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(file_bytes, bytes);
    }
}

#[test]
fn glb_is_scaled_to_metres_because_gltf_is_defined_in_metres() {
    // 100 x 50 x 20 mm == 0.1 x 0.05 x 0.02 m. glTF is Y-up: extent = [x, z, y].
    let mm = export_mesh_bytes_with_unit(&slab(), "glb", Unit::Millimeter).unwrap();
    let e = glb_position_extent(&mm);
    assert!((e[0] - 0.1).abs() < 1e-6 && (e[1] - 0.02).abs() < 1e-6 && (e[2] - 0.05).abs() < 1e-6, "{e:?}");

    let inch = export_mesh_bytes_with_unit(&slab(), "glb", Unit::Inch).unwrap();
    assert!((glb_position_extent(&inch)[0] - 2.54).abs() < 1e-5);

    let m = export_mesh_bytes_with_unit(&slab(), "glb", Unit::Meter).unwrap();
    assert!((glb_position_extent(&m)[0] - 100.0).abs() < 1e-4);
}

#[test]
fn glb_import_converts_metres_back_to_the_scene_unit() {
    // A .glb written in a mm/inch scene must load back at its authored size.
    for unit in [Unit::Millimeter, Unit::Inch, Unit::Meter] {
        let mut s = Scene::new();
        s.unit = unit;
        let glb = s.export_mesh_bytes(&slab(), "glb").unwrap();
        s.insert_asset("slab.glb", glb);
        let size = s.load_asset_mesh("slab.glb").unwrap().aabb().size();
        assert!(
            (size.x - 100.0).abs() < 1e-4 && (size.y - 50.0).abs() < 1e-4 && (size.z - 20.0).abs() < 1e-4,
            "{unit:?}: {size:?}"
        );
    }

    // STL/OBJ carry no unit, so they load back unchanged in any scene unit.
    let mut s = Scene::new();
    s.unit = Unit::Millimeter;
    for ext in ["stl", "obj"] {
        let key = format!("slab.{ext}");
        s.insert_asset(key.clone(), export_mesh_bytes(&slab(), ext).unwrap());
        let size = s.load_asset_mesh(&key).unwrap().aabb().size();
        assert!((size.x - 100.0).abs() < 1e-4, "{ext}: {size:?}");
    }
}

#[test]
fn stl_and_obj_have_no_unit_field_and_keep_model_units() {
    let mm_stl = export_mesh_bytes_with_unit(&slab(), "stl", Unit::Millimeter).unwrap();
    assert_eq!(mm_stl, export_mesh_bytes(&slab(), "stl").unwrap());
    let obj = String::from_utf8(export_mesh_bytes_with_unit(&slab(), "obj", Unit::Millimeter).unwrap()).unwrap();
    assert!(obj.contains("v 50") || obj.contains("v -50"), "OBJ should keep raw model units: {obj}");
}

#[test]
fn scene_unit_flows_through_export_and_snapshots() {
    let mut s = Scene::new();
    s.add_box("case", 100.0, 50.0, 20.0, Vec3::ZERO).unwrap();
    s.unit = Unit::Millimeter;
    s.checkpoint("mm");
    assert!(s.observe(0.0, None).text.contains("unit=mm"));

    let dir = std::env::temp_dir();
    let p3 = dir.join("forma_units_scene.3mf");
    let ps = dir.join("forma_units_scene.step");
    s.export(&p3, None).unwrap();
    s.export(&ps, None).unwrap();
    assert!(model_xml(&std::fs::read(&p3).unwrap()).contains("<model unit=\"millimeter\""));
    assert!(std::fs::read_to_string(&ps).unwrap().contains("SI_UNIT(.MILLI.,.METRE.)"));

    let mesh = s.merged_mesh(None).unwrap();
    assert_eq!(
        s.export_mesh_bytes(&mesh, "3mf").unwrap(),
        write_3mf_bytes_with_unit(&mesh, Unit::Millimeter).unwrap()
    );

    // Changing the unit is undoable / rolled back together with the geometry it describes.
    s.push_undo();
    s.unit = Unit::Inch;
    s.undo().unwrap();
    assert_eq!(s.unit, Unit::Millimeter);
    s.unit = Unit::Meter;
    s.rollback("mm").unwrap();
    assert_eq!(s.unit, Unit::Millimeter);

    let scene_glb = s.export_scene_glb_bytes(true).unwrap();
    assert!((glb_position_extent(&scene_glb)[0] - 0.1).abs() < 1e-6);
}
