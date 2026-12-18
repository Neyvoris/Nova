use forma_core::math::Vec3;
use forma_core::{Material, Scene, SceneError};

/// Minimal RFC 1951 fixed-Huffman + PNG Sub-filter RGB decoder matching `forma_core::render`.
fn decode_png_rgb(png: &[u8]) -> (u32, u32, Vec<u8>) {
    assert!(png.len() > 33, "PNG too short");
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10], "invalid PNG signature");

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut idat = Vec::new();
    let mut saw_iend = false;

    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes(png[pos..pos + 4].try_into().expect("4-byte chunk len")) as usize;
        let tag = &png[pos + 4..pos + 8];
        let data = &png[pos + 8..pos + 8 + len];
        pos += 12 + len;
        match tag {
            b"IHDR" => {
                assert_eq!(len, 13);
                width = u32::from_be_bytes(data[0..4].try_into().expect("4-byte width"));
                height = u32::from_be_bytes(data[4..8].try_into().expect("4-byte height"));
                assert_eq!(data[8], 8, "expected 8-bit depth");
                assert_eq!(data[9], 2, "expected truecolor RGB");
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_iend, "missing IEND chunk");
    assert!(width > 0 && height > 0, "invalid PNG dimensions");
    assert!(idat.len() >= 6, "IDAT zlib stream too short");
    assert_eq!(idat[0], 0x78);

    // Bit reader over deflate payload (skip 2-byte zlib header, leave 4-byte adler32)
    struct BitReader<'a> {
        data: &'a [u8],
        bit_pos: usize,
    }
    impl<'a> BitReader<'a> {
        fn read_bit(&mut self) -> u32 {
            let byte = self.data[self.bit_pos / 8];
            let bit = (byte >> (self.bit_pos % 8)) & 1;
            self.bit_pos += 1;
            bit as u32
        }
        fn read_bits_lsb(&mut self, n: u8) -> u32 {
            let mut v = 0u32;
            for i in 0..n {
                v |= self.read_bit() << i;
            }
            v
        }
        fn read_bits_msb(&mut self, n: u8) -> u32 {
            let mut v = 0u32;
            for _ in 0..n {
                v = (v << 1) | self.read_bit();
            }
            v
        }
        fn read_fixed_lit(&mut self) -> u16 {
            let c7 = self.read_bits_msb(7);
            if c7 <= 0b001_0111 {
                return (256 + c7) as u16;
            }
            let c8 = (c7 << 1) | self.read_bit();
            if (0x30..=0xBF).contains(&c8) {
                return (c8 - 0x30) as u16;
            }
            if (0xC0..=0xC7).contains(&c8) {
                return (280 + (c8 - 0xC0)) as u16;
            }
            let c9 = (c8 << 1) | self.read_bit();
            assert!((0x190..=0x1FF).contains(&c9), "invalid fixed Huffman code {c9:#x}");
            (144 + (c9 - 0x190)) as u16
        }
    }

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
        1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
        12, 13, 13,
    ];

    let mut br = BitReader {
        data: &idat[2..idat.len() - 4],
        bit_pos: 0,
    };
    let mut raw = Vec::with_capacity((height as usize) * (1 + width as usize * 3));
    loop {
        let bfinal = br.read_bit();
        let btype = br.read_bits_lsb(2);
        assert_eq!(btype, 1, "expected fixed Huffman deflate block");
        loop {
            let sym = br.read_fixed_lit();
            if sym < 256 {
                raw.push(sym as u8);
            } else if sym == 256 {
                break;
            } else {
                let li = (sym - 257) as usize;
                let length = LEN_BASE[li] + br.read_bits_lsb(LEN_EXTRA[li]) as usize;
                let di = br.read_bits_msb(5) as usize;
                let dist = DIST_BASE[di] + br.read_bits_lsb(DIST_EXTRA[di]) as usize;
                for _ in 0..length {
                    let b = raw[raw.len() - dist];
                    raw.push(b);
                }
            }
        }
        if bfinal == 1 {
            break;
        }
    }

    let row_bytes = width as usize * 3;
    let stride = 1 + row_bytes;
    assert_eq!(raw.len(), height as usize * stride, "unexpected decoded scanline byte count");

    let mut rgb = vec![0u8; height as usize * row_bytes];
    for y in 0..height as usize {
        let filter = raw[y * stride];
        let src = &raw[y * stride + 1..y * stride + stride];
        let dst = &mut rgb[y * row_bytes..(y + 1) * row_bytes];
        match filter {
            0 => dst.copy_from_slice(src),
            1 => {
                for x in 0..row_bytes {
                    let left = if x >= 3 { dst[x - 3] } else { 0 };
                    dst[x] = src[x].wrapping_add(left);
                }
            }
            other => panic!("unexpected PNG filter type {other}"),
        }
    }
    (width, height, rgb)
}

fn make_two_colored_parts_scene() -> Scene {
    let mut scene = Scene::new();
    scene
        .add_box("part_red", 2.0, 2.0, 2.0, Vec3::new(-3.0, 0.0, 0.0))
        .expect("add part_red");
    let mut red_mesh = (**scene.get_part("part_red").expect("get part_red")).clone();
    red_mesh.assign_material(
        Material {
            name: "red".into(),
            color: [0.95, 0.12, 0.12, 1.0],
            metallic: 0.1,
            roughness: 0.5,
            ..Default::default()
        },
        None,
    );
    scene.set_part("part_red", red_mesh).expect("set part_red");

    scene
        .add_box("part_green", 2.0, 2.0, 2.0, Vec3::new(3.0, 0.0, 0.0))
        .expect("add part_green");
    let mut green_mesh = (**scene.get_part("part_green").expect("get part_green")).clone();
    green_mesh.assign_material(
        Material {
            name: "green".into(),
            color: [0.12, 0.90, 0.18, 1.0],
            metallic: 0.1,
            roughness: 0.5,
            ..Default::default()
        },
        None,
    );
    scene
        .set_part("part_green", green_mesh)
        .expect("set part_green");
    scene
}

#[test]
fn scalar_persistence_and_transactional_restore() {
    let mut scene = Scene::new();
    assert!(scene.scalars().is_empty());
    assert_eq!(scene.get_scalar("r"), None);

    scene.set_scalar("r", 12.5);
    scene.set_scalar("teeth", 24.0);
    assert_eq!(scene.get_scalar("r"), Some(12.5));
    assert_eq!(scene.get_scalar("teeth"), Some(24.0));
    assert_eq!(scene.scalars().len(), 2);

    // Checkpoint saves scalars alongside scene geometry
    scene.checkpoint("v1");

    // Mutate, add, and overwrite scalars after checkpoint
    scene.set_scalar("r", 99.0);
    scene.set_scalar("pitch", 2.0);
    assert_eq!(scene.get_scalar("r"), Some(99.0));
    assert_eq!(scene.get_scalar("pitch"), Some(2.0));

    // Rollback restores exact scalar map from checkpoint
    scene.rollback("v1").unwrap();
    assert_eq!(scene.get_scalar("r"), Some(12.5));
    assert_eq!(scene.get_scalar("teeth"), Some(24.0));
    assert_eq!(scene.get_scalar("pitch"), None);
    assert_eq!(scene.scalars().len(), 2);

    // Undo after rollback restores pre-rollback scalar state
    scene.undo().unwrap();
    assert_eq!(scene.get_scalar("r"), Some(99.0));
    assert_eq!(scene.get_scalar("pitch"), Some(2.0));

    // push_undo + clear_scalars + undo restores scalars
    scene.push_undo();
    scene.clear_scalars();
    assert!(scene.scalars().is_empty());
    assert_eq!(scene.get_scalar("r"), None);

    scene.undo().unwrap();
    assert_eq!(scene.get_scalar("r"), Some(99.0));
    assert_eq!(scene.get_scalar("teeth"), Some(24.0));
    assert_eq!(scene.get_scalar("pitch"), Some(2.0));
}

#[test]
fn merged_scene_mesh_preserves_materials_and_bbox() {
    let empty = Scene::new();
    assert!(matches!(empty.merged_scene_mesh(), Err(SceneError::EmptyScene)));

    let scene = make_two_colored_parts_scene();

    // Default single-part merged_mesh(None) only returns last modified part ("part_green")
    let last_only = scene.merged_mesh(None).unwrap();
    let last_bb = last_only.aabb();
    assert!((last_bb.min.x - 2.0).abs() < 1e-6);
    assert!((last_bb.max.x - 4.0).abs() < 1e-6);

    // merged_scene_mesh() combines both parts and preserves both materials
    let merged = scene.merged_scene_mesh().unwrap();
    let bb = merged.aabb();
    assert!((bb.min.x - (-4.0)).abs() < 1e-6, "min.x={}", bb.min.x);
    assert!((bb.max.x - 4.0).abs() < 1e-6, "max.x={}", bb.max.x);
    assert!((bb.min.y - (-1.0)).abs() < 1e-6);
    assert!((bb.max.y - 1.0).abs() < 1e-6);
    assert!((bb.min.z - (-1.0)).abs() < 1e-6);
    assert!((bb.max.z - 1.0).abs() < 1e-6);

    assert_eq!(merged.materials.len(), 2, "expected 2 distinct materials");
    let red_id = merged.materials.iter().position(|m| m.name == "red").expect("red material missing") as u16;
    let green_id = merged.materials.iter().position(|m| m.name == "green").expect("green material missing") as u16;
    assert_ne!(red_id, green_id);

    let red_faces = merged.faces.iter().filter(|f| f.mat_id == red_id).count();
    let green_faces = merged.faces.iter().filter(|f| f.mat_id == green_id).count();
    assert_eq!(red_faces, 6);
    assert_eq!(green_faces, 6);
}

#[test]
fn render_preview_scene_and_bytes_contain_both_part_colors() {
    let scene = make_two_colored_parts_scene();

    // In-memory bytes API
    let png_bytes = scene.render_preview_scene_bytes(256).unwrap();
    let (w, h, rgb) = decode_png_rgb(&png_bytes);
    assert_eq!((w, h), (256, 256));

    let mut red_pixels = 0usize;
    let mut green_pixels = 0usize;
    for px in rgb.chunks_exact(3) {
        let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
        if r - g > 60 && r - b > 60 {
            red_pixels += 1;
        }
        if g - r > 60 && g - b > 60 {
            green_pixels += 1;
        }
    }
    assert!(
        red_pixels > 50,
        "expected red pixels from part_red in scene render, got {red_pixels}"
    );
    assert!(
        green_pixels > 50,
        "expected green pixels from part_green in scene render, got {green_pixels}"
    );

    // File output API writes a valid PNG containing both colors
    let tmp_path = std::env::temp_dir().join(format!(
        "forma_mcp_ergonomics_scene_{}.png",
        std::process::id()
    ));
    scene.render_preview_scene(&tmp_path, 256).unwrap();
    let disk_bytes = std::fs::read(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    let (dw, dh, drgb) = decode_png_rgb(&disk_bytes);
    assert_eq!((dw, dh), (256, 256));
    let disk_red = drgb
        .chunks_exact(3)
        .filter(|px| px[0] as i32 - px[1] as i32 > 60 && px[0] as i32 - px[2] as i32 > 60)
        .count();
    let disk_green = drgb
        .chunks_exact(3)
        .filter(|px| px[1] as i32 - px[0] as i32 > 60 && px[1] as i32 - px[2] as i32 > 60)
        .count();
    assert!(disk_red > 50, "expected red pixels in disk PNG, got {disk_red}");
    assert!(disk_green > 50, "expected green pixels in disk PNG, got {disk_green}");
}

#[test]
fn export_blueprint_svg_scene_spans_all_parts() {
    let scene = make_two_colored_parts_scene();
    let svg = scene.export_blueprint_svg_scene_string().unwrap();
    assert!(svg.starts_with("<svg "), "invalid SVG header");
    assert!(svg.trim_end().ends_with("</svg>"), "missing SVG closing tag");
    assert!(svg.contains("forma_scene"), "expected scene title in blueprint");
    assert!(svg.contains("SIZE: 8.000 x 2.000 x 2.000 m"), "expected combined bbox in blueprint");
    assert!(svg.contains("VOL:  16.0000 m^3"), "expected combined volume in blueprint");

    let tmp_svg = std::env::temp_dir().join(format!(
        "forma_mcp_ergonomics_scene_{}.svg",
        std::process::id()
    ));
    scene.export_blueprint_svg_scene(&tmp_svg).unwrap();
    let disk_svg = std::fs::read_to_string(&tmp_svg).unwrap();
    let _ = std::fs::remove_file(&tmp_svg);
    assert!(disk_svg.starts_with("<svg "), "invalid disk SVG header");
    assert!(disk_svg.contains("forma_scene"), "expected scene title in disk SVG");
    assert!(disk_svg.contains("SIZE: 8.000 x 2.000 x 2.000 m"), "expected combined bbox in disk SVG");
    assert_eq!(disk_svg.len(), svg.len());
}

#[test]
fn scene_revision_staleness_and_view_bytes_helpers() {
    let mut scene = Scene::new();
    assert_eq!(scene.revision(), 0);
    assert!(!scene.is_stale_since_render());
    assert!(!scene.is_stale_since_export());
    assert_eq!(scene.sync_status(true), None);

    scene.add_box("a", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    let rev1 = scene.revision();
    assert!(rev1 > 0);
    scene.mark_rendered();
    scene.mark_exported();
    assert!(!scene.is_stale_since_render());
    assert!(!scene.is_stale_since_export());
    assert_eq!(scene.sync_status(true), None);

    // Aborted transaction restores revision so staleness stays false
    let tx = scene.begin_transaction();
    scene.add_box("b", 1.0, 1.0, 1.0, Vec3::new(3.0, 0.0, 0.0)).unwrap();
    assert!(scene.is_stale_since_render());
    scene.abort_transaction(tx);
    assert_eq!(scene.revision(), rev1);
    assert!(!scene.is_stale_since_render());
    assert!(!scene.is_stale_since_export());

    // Checkpoint + edit + rollback keeps revision monotonic (stale relative to earlier render)
    scene.checkpoint("v1");
    scene.add_box("b", 1.0, 1.0, 1.0, Vec3::new(3.0, 0.0, 0.0)).unwrap();
    let rev2 = scene.revision();
    assert!(rev2 > rev1);
    assert!(scene.is_stale_since_render());
    assert!(scene.is_stale_since_export());
    scene.mark_rendered();
    assert!(!scene.is_stale_since_render());
    scene.rollback("v1").unwrap();
    assert!(scene.revision() > rev2);
    assert!(scene.is_stale_since_render());

    // Single-part drill-down and named view-bytes rendering
    let part_report = scene.observe_part("a").unwrap();
    assert!(part_report.contains("- a:"), "{part_report}");
    assert!(part_report.contains("sync: rev=r"), "{part_report}");
    assert!(matches!(scene.observe_part("nope"), Err(SceneError::UnknownPart(..))));

    for view in ["quad", "front", "back", "right", "left", "top", "iso"] {
        let single_png = scene.render_preview_view_bytes(Some("a"), 128, view).unwrap();
        let (w, h, _) = decode_png_rgb(&single_png);
        assert_eq!((w, h), (128, 128));

        let scene_png = scene.render_preview_scene_view_bytes(128, view).unwrap();
        let (sw, sh, _) = decode_png_rgb(&scene_png);
        assert_eq!((sw, sh), (128, 128));
    }
    assert!(scene.render_preview_view_bytes(Some("a"), 128, "invalid_view").is_err());
}
