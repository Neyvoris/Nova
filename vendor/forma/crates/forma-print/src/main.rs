//! forma-print: CLI and opt-in MCP binary for 3D printing DFM audit,
//! orientation, diagnostic heatmaps, and slicer-ready .3mf / .step export.

use forma_print::{
    default_material_for_printer, get_material, get_printer, list_heat_inserts, list_materials,
    list_printers, load_input_path, mcp, parse_tech, DfmCheckStatus, DfmOptions, DfmReport,
    Export3mfOptions, MaterialProfile, OrientCandidate, PrintError, PrinterProfile, Tech,
    UnitMode, UnitScale, DEFAULT_PRINTER_ID,
};
use serde::Serialize;
use std::path::Path;
use std::process;

enum ExitCode {
    Ok = 0,
    RuntimeErr = 1,
    UsageErr = 2,
    DfmFail = 3,
}

struct CliErr {
    code: ExitCode,
    message: String,
}

impl CliErr {
    fn usage(msg: impl Into<String>) -> Self {
        Self {
            code: ExitCode::UsageErr,
            message: msg.into(),
        }
    }

    fn from_print_error(err: PrintError) -> Self {
        let code = match &err {
            PrintError::UnknownPrinter(_)
            | PrintError::UnknownMaterial(_)
            | PrintError::UnknownHeatInsert(_)
            | PrintError::InvalidUnit(_) => ExitCode::UsageErr,
            PrintError::InvalidMesh(_)
            | PrintError::Render(_)
            | PrintError::Export(_)
            | PrintError::Scene(_)
            | PrintError::Lang(_)
            | PrintError::Io(_) => ExitCode::RuntimeErr,
        };
        Self {
            code,
            message: err.to_string(),
        }
    }
}

impl From<PrintError> for CliErr {
    fn from(err: PrintError) -> Self {
        Self::from_print_error(err)
    }
}

fn print_help() {
    println!(
        "forma-print {} — pure-Rust 3D printing DFM audit, orientation & .3mf/.step export\n\
         \n\
         USAGE:\n\
           forma-print check <input|-> [--printer <id>] [--material <id>] [--unit m|mm|auto] [--scale <f64>] [--heatmap <path.png>] [--skip-wall-thickness] [--layer-height <f64>] [--nozzle <f64>] [--json]\n\
           forma-print orient <input|-> [--printer <id>] [--material <id>] [--unit m|mm|auto] [--scale <f64>] [--layer-height <f64>] [--nozzle <f64>] [--out <path>] [--json]\n\
           forma-print export <input|-> --out <path.(3mf|step|stl|obj|glb)> [--printer <id>] [--material <id>] [--unit m|mm|auto] [--scale <f64>] [--layer-height <f64>] [--nozzle <f64>] [--orient] [--no-thumbnail] [--modifier <part>] [--json]\n\
           forma-print profiles [--tech fdm|sla|msla|sls] [--json]\n\
           forma-print --mcp\n\
           forma-print --version\n\
           forma-print --help",
        env!("CARGO_PKG_VERSION")
    );
}

#[derive(Serialize)]
struct CheckJson<'a> {
    #[serde(flatten)]
    report: &'a DfmReport,
    unit: &'a UnitScale,
    ams_swaps: usize,
    purge_grams: f64,
}

#[derive(Serialize)]
struct OrientJson<'a> {
    printer_id: &'a str,
    material_id: &'a str,
    unit: &'a UnitScale,
    rotated_from_input: bool,
    candidates_evaluated: usize,
    best: &'a OrientCandidate,
    report: &'a DfmReport,
    ams_swaps: usize,
    purge_grams: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    out_path: Option<String>,
    candidates: &'a [OrientCandidate],
}

#[derive(Serialize)]
struct ExportJson<'a> {
    ok: bool,
    out: &'a str,
    format: &'a str,
    bytes: usize,
    printer_id: &'a str,
    material_id: &'a str,
    oriented: bool,
    unit: &'a UnitScale,
    parts: usize,
    bbox_min_mm: [f64; 3],
    bbox_max_mm: [f64; 3],
    size_mm: [f64; 3],
}

#[derive(Serialize)]
struct ProfilesJson {
    printers: Vec<&'static PrinterProfile>,
    materials: Vec<&'static MaterialProfile>,
    heat_inserts: &'static [forma_print::HeatInsertSpec],
}

struct CommonFlags {
    input: Option<String>,
    printer: String,
    material: Option<String>,
    unit: UnitMode,
    scale: Option<f64>,
    json: bool,
    layer_height: Option<f64>,
    nozzle: Option<f64>,
}

impl Default for CommonFlags {
    fn default() -> Self {
        Self {
            input: None,
            printer: DEFAULT_PRINTER_ID.to_string(),
            material: None,
            unit: UnitMode::Auto,
            scale: None,
            json: false,
            layer_height: None,
            nozzle: None,
        }
    }
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (arg, None),
    }
}

fn next_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    inline: Option<&'a str>,
    flag: &str,
) -> Result<&'a str, CliErr> {
    if let Some(v) = inline {
        *idx += 1;
        return Ok(v);
    }
    if *idx + 1 >= args.len() {
        return Err(CliErr::usage(format!("{flag} requires a value")));
    }
    let val = args[*idx + 1].as_str();
    *idx += 2;
    Ok(val)
}

fn parse_pos_f64(raw: &str, flag: &str) -> Result<f64, CliErr> {
    let val: f64 = raw
        .parse()
        .map_err(|_| CliErr::usage(format!("{flag} requires a valid number, got '{raw}'")))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(CliErr::usage(format!(
            "{flag} must be finite and > 0, got {raw}"
        )));
    }
    Ok(val)
}

fn parse_bounded_f64(raw: &str, flag: &str, min: f64, max: f64) -> Result<f64, CliErr> {
    let val = parse_pos_f64(raw, flag)?;
    if val < min || val > max {
        return Err(CliErr::usage(format!(
            "{flag} must be in [{min}, {max}] mm, got {raw}"
        )));
    }
    Ok(val)
}

fn parse_common_flag(
    flag: &str,
    inline: Option<&str>,
    args: &[String],
    idx: &mut usize,
    common: &mut CommonFlags,
) -> Result<bool, CliErr> {
    match flag {
        "--printer" => {
            common.printer = next_value(args, idx, inline, flag)?.to_string();
            Ok(true)
        }
        "--material" => {
            common.material = Some(next_value(args, idx, inline, flag)?.to_string());
            Ok(true)
        }
        "--unit" => {
            let v = next_value(args, idx, inline, flag)?;
            common.unit = UnitMode::parse(v)?;
            Ok(true)
        }
        "--scale" => {
            let v = next_value(args, idx, inline, flag)?;
            common.scale = Some(parse_pos_f64(v, flag)?);
            Ok(true)
        }
        "--layer-height" => {
            let v = next_value(args, idx, inline, flag)?;
            common.layer_height = Some(parse_bounded_f64(v, flag, 0.005, 1.2)?);
            Ok(true)
        }
        "--nozzle" => {
            let v = next_value(args, idx, inline, flag)?;
            common.nozzle = Some(parse_bounded_f64(v, flag, 0.05, 5.0)?);
            Ok(true)
        }
        "--json" => {
            if inline.is_some() {
                return Err(CliErr::usage("--json does not take a value"));
            }
            common.json = true;
            *idx += 1;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn resolve_printer_and_material(
    printer_id: &str,
    material_id: Option<&str>,
) -> Result<(&'static PrinterProfile, &'static MaterialProfile), CliErr> {
    let printer =
        get_printer(printer_id).ok_or_else(|| PrintError::UnknownPrinter(printer_id.into()))?;
    let material = match material_id {
        Some(m) => get_material(m).ok_or_else(|| PrintError::UnknownMaterial(m.into()))?,
        None => default_material_for_printer(printer),
    };
    Ok((printer, material))
}

fn status_tag(status: DfmCheckStatus) -> &'static str {
    match status {
        DfmCheckStatus::Pass => "pass",
        DfmCheckStatus::Warn => "warn",
        DfmCheckStatus::Fail => "fail",
        DfmCheckStatus::Skipped => "skipped",
    }
}

fn run_check(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut common = CommonFlags::default();
    let mut heatmap_path: Option<String> = None;
    let mut skip_wall_thickness = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        if parse_common_flag(flag, inline, args, &mut i, &mut common)? {
            continue;
        }
        match flag {
            "--heatmap" => {
                heatmap_path = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--skip-wall-thickness" => {
                if inline.is_some() {
                    return Err(CliErr::usage("--skip-wall-thickness does not take a value"));
                }
                skip_wall_thickness = true;
                i += 1;
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!("unknown flag '{raw}' for check")));
            }
            _ => {
                if common.input.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected positional argument '{raw}'"
                    )));
                }
                common.input = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let input_arg = common
        .input
        .as_deref()
        .ok_or_else(|| CliErr::usage("missing <input> path (or '-' for stdin)"))?;
    let (printer, material) =
        resolve_printer_and_material(&common.printer, common.material.as_deref())?;

    let loaded = load_input_path(input_arg)?;
    let unit = loaded.resolve_units_and_scale(common.unit, common.scale)?;
    let mm_input = loaded.try_scaled_to_mm(unit.scale_to_mm)?;

    let opts = DfmOptions {
        layer_height_mm: common.layer_height,
        nozzle_mm: common.nozzle,
        skip_wall_thickness,
        ..Default::default()
    };
    let report = mm_input.audit(printer, material, &opts);

    if let Some(ref hm) = heatmap_path {
        let png = mm_input.render_heatmap_png(&report, 512)?;
        std::fs::write(hm, &png).map_err(PrintError::Io)?;
    }

    if common.json {
        let payload = CheckJson {
            report: &report,
            unit: &unit,
            ams_swaps: report.stats.ams_swap_count,
            purge_grams: report.stats.purge_mass_g,
        };
        let s = serde_json::to_string_pretty(&payload)
            .map_err(|e| PrintError::Export(format!("json serialization failed: {e}")))?;
        println!("{s}");
    } else {
        let verdict = if report.printable { "PASS" } else { "FAIL" };
        println!(
            "{verdict} printer={} material={} size={:.1}x{:.1}x{:.1}mm vol={:.2}cm3 mass={:.1}g time={:.1}min swaps={} purge={:.2}g",
            report.printer_id,
            report.material_id,
            report.stats.size_mm[0],
            report.stats.size_mm[1],
            report.stats.size_mm[2],
            report.stats.volume_cm3,
            report.stats.total_mass_g,
            report.stats.total_time_min,
            report.stats.ams_swap_count,
            report.stats.purge_mass_g
        );
        for (name, st) in &report.checks {
            println!("  check {name}: {}", status_tag(*st));
        }
        for iss in &report.issues {
            println!("  [{:?}] {}: {}", iss.severity, iss.check, iss.message);
        }
        if let Some(ref hm) = heatmap_path {
            println!("  heatmap: {hm}");
        }
    }

    if report.printable {
        Ok(ExitCode::Ok)
    } else {
        Ok(ExitCode::DfmFail)
    }
}

fn run_orient(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut common = CommonFlags::default();
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        if parse_common_flag(flag, inline, args, &mut i, &mut common)? {
            continue;
        }
        match flag {
            "--out" | "-o" => {
                out_path = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!("unknown flag '{raw}' for orient")));
            }
            _ => {
                if common.input.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected positional argument '{raw}'"
                    )));
                }
                common.input = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let input_arg = common
        .input
        .as_deref()
        .ok_or_else(|| CliErr::usage("missing <input> path (or '-' for stdin)"))?;
    let (printer, material) =
        resolve_printer_and_material(&common.printer, common.material.as_deref())?;

    let loaded = load_input_path(input_arg)?;
    let unit = loaded.resolve_units_and_scale(common.unit, common.scale)?;
    let mm_input = loaded.try_scaled_to_mm(unit.scale_to_mm)?;

    let dfm_opts = DfmOptions {
        layer_height_mm: common.layer_height,
        nozzle_mm: common.nozzle,
        ..Default::default()
    };
    let (oriented, orient_res) = mm_input.auto_orient_mm(printer, material, &dfm_opts)?;

    if let Some(ref out_str) = out_path {
        let p = Path::new(out_str);
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        let opts_3mf = Export3mfOptions {
            part_name: oriented.source_label.clone(),
            scale_to_mm: 1.0,
            layer_height_mm: common.layer_height,
            nozzle_mm: common.nozzle,
            ..Default::default()
        };
        let bytes = oriented.export_to_format_bytes(ext, printer, material, &opts_3mf)?;
        std::fs::write(p, &bytes).map_err(PrintError::Io)?;
    }

    if common.json {
        let payload = OrientJson {
            printer_id: printer.id,
            material_id: material.id,
            unit: &unit,
            rotated_from_input: orient_res.rotated_from_input,
            candidates_evaluated: orient_res.candidates_evaluated,
            best: &orient_res.best,
            report: &orient_res.report,
            ams_swaps: orient_res.report.stats.ams_swap_count,
            purge_grams: orient_res.report.stats.purge_mass_g,
            out_path,
            candidates: &orient_res.candidates,
        };
        let s = serde_json::to_string_pretty(&payload)
            .map_err(|e| PrintError::Export(format!("json serialization failed: {e}")))?;
        println!("{s}");
    } else {
        println!(
            "ORIENT printer={} material={} rotated={} source={} score={:.3} rot_deg=[{:.1},{:.1},{:.1}] overhang_mm2={:.2} bed_mm2={:.2} printable={}",
            printer.id,
            material.id,
            orient_res.rotated_from_input,
            orient_res.best.source,
            orient_res.best.score,
            orient_res.best.rotation_deg[0],
            orient_res.best.rotation_deg[1],
            orient_res.best.rotation_deg[2],
            orient_res.best.overhang_area_mm2,
            orient_res.best.bed_contact_area_mm2,
            orient_res.report.printable
        );
        if let Some(ref p) = out_path {
            println!("  out: {p}");
        }
    }

    Ok(ExitCode::Ok)
}

fn run_export(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut common = CommonFlags::default();
    let mut out_path: Option<String> = None;
    let mut orient = false;
    let mut include_thumbnail = true;
    let mut modifier_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        if parse_common_flag(flag, inline, args, &mut i, &mut common)? {
            continue;
        }
        match flag {
            "--out" | "-o" => {
                out_path = Some(next_value(args, &mut i, inline, flag)?.to_string());
            }
            "--orient" => {
                if inline.is_some() {
                    return Err(CliErr::usage("--orient does not take a value"));
                }
                orient = true;
                i += 1;
            }
            "--no-thumbnail" => {
                if inline.is_some() {
                    return Err(CliErr::usage("--no-thumbnail does not take a value"));
                }
                include_thumbnail = false;
                i += 1;
            }
            "--modifier" => {
                modifier_parts.push(next_value(args, &mut i, inline, flag)?.to_string());
            }
            _ if raw != "-" && raw.starts_with('-') => {
                return Err(CliErr::usage(format!("unknown flag '{raw}' for export")));
            }
            _ => {
                if common.input.is_some() {
                    return Err(CliErr::usage(format!(
                        "unexpected positional argument '{raw}'"
                    )));
                }
                common.input = Some(raw.to_string());
                i += 1;
            }
        }
    }

    let input_arg = common
        .input
        .as_deref()
        .ok_or_else(|| CliErr::usage("missing <input> path (or '-' for stdin)"))?;
    let out_str = out_path
        .as_deref()
        .ok_or_else(|| CliErr::usage("export requires --out <path>"))?;
    let (printer, material) =
        resolve_printer_and_material(&common.printer, common.material.as_deref())?;

    let loaded = load_input_path(input_arg)?;
    let unit = loaded.resolve_units_and_scale(common.unit, common.scale)?;
    let mm_input = loaded.try_scaled_to_mm(unit.scale_to_mm)?;

    let target = if orient {
        let dfm_opts = DfmOptions {
            layer_height_mm: common.layer_height,
            nozzle_mm: common.nozzle,
            ..Default::default()
        };
        let (oriented, _) = mm_input.auto_orient_mm(printer, material, &dfm_opts)?;
        oriented
    } else {
        mm_input
    };

    let p = Path::new(out_str);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let opts_3mf = Export3mfOptions {
        part_name: target.source_label.clone(),
        scale_to_mm: 1.0,
        layer_height_mm: common.layer_height,
        nozzle_mm: common.nozzle,
        modifier_parts,
        include_thumbnail,
    };

    let bytes = target.export_to_format_bytes(&ext, printer, material, &opts_3mf)?;
    std::fs::write(p, &bytes).map_err(PrintError::Io)?;

    let bb = target.aabb();
    let sz = bb.size();
    if common.json {
        let payload = ExportJson {
            ok: true,
            out: out_str,
            format: &ext,
            bytes: bytes.len(),
            printer_id: printer.id,
            material_id: material.id,
            oriented: orient,
            unit: &unit,
            parts: target.part_count(),
            bbox_min_mm: bb.min.to_array(),
            bbox_max_mm: bb.max.to_array(),
            size_mm: sz.to_array(),
        };
        let s = serde_json::to_string_pretty(&payload)
            .map_err(|e| PrintError::Export(format!("json serialization failed: {e}")))?;
        println!("{s}");
    } else {
        println!(
            "OK exported '{}' ({} bytes, format={}, parts={}, size={:.1}x{:.1}x{:.1}mm, oriented={})",
            out_str,
            bytes.len(),
            ext,
            target.part_count(),
            sz.x,
            sz.y,
            sz.z,
            orient
        );
    }

    Ok(ExitCode::Ok)
}

fn run_profiles(args: &[String]) -> Result<ExitCode, CliErr> {
    let mut tech: Option<Tech> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline) = split_flag(raw);
        match flag {
            "--tech" => {
                let v = next_value(args, &mut i, inline, flag)?;
                tech = Some(parse_tech(v)?);
            }
            "--json" => {
                if inline.is_some() {
                    return Err(CliErr::usage("--json does not take a value"));
                }
                as_json = true;
                i += 1;
            }
            _ => {
                return Err(CliErr::usage(format!("unknown argument '{raw}' for profiles")));
            }
        }
    }

    let printers = list_printers(tech);
    let materials = list_materials(tech);
    let heat_inserts = list_heat_inserts();

    if as_json {
        let payload = ProfilesJson {
            printers,
            materials,
            heat_inserts,
        };
        let s = serde_json::to_string_pretty(&payload)
            .map_err(|e| PrintError::Export(format!("json serialization failed: {e}")))?;
        println!("{s}");
    } else {
        println!("Printers ({}):", printers.len());
        for p in &printers {
            println!(
                "  {:<22} {:?} {:?} {:.1}x{:.1}x{:.1}mm nozzle={:.2}mm",
                p.id,
                p.tech,
                p.kinematics,
                p.build_volume_mm[0],
                p.build_volume_mm[1],
                p.build_volume_mm[2],
                p.default_nozzle_mm
            );
        }
        println!("Materials ({}):", materials.len());
        for m in &materials {
            println!(
                "  {:<12} {:?} density={:.2}g/cm3 overhang<={:.0}deg min_wall={:.2}mm",
                m.id, m.tech, m.density_g_cm3, m.max_overhang_deg, m.min_wall_mm
            );
        }
        println!("Heat-Set Inserts ({}):", heat_inserts.len());
        for h in heat_inserts {
            println!(
                "  {:<10} pilot={:.1}mm depth={:.1}mm min_boss={:.1}mm",
                h.id, h.pilot_hole_mm, h.blind_depth_mm, h.min_boss_od_mm
            );
        }
    }

    Ok(ExitCode::Ok)
}

fn run() -> Result<ExitCode, CliErr> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return Ok(ExitCode::Ok);
    }

    match args[0].as_str() {
        "-V" | "--version" | "version" => {
            println!("forma-print {}", env!("CARGO_PKG_VERSION"));
            Ok(ExitCode::Ok)
        }
        "--mcp" => {
            if args.len() > 1 {
                return Err(CliErr::usage("--mcp does not take extra arguments"));
            }
            mcp::run_mcp_stdio()?;
            Ok(ExitCode::Ok)
        }
        "check" => run_check(&args[1..]),
        "orient" => run_orient(&args[1..]),
        "export" => run_export(&args[1..]),
        "profiles" => run_profiles(&args[1..]),
        other => Err(CliErr::usage(format!(
            "unknown subcommand '{other}'. Run `forma-print --help`."
        ))),
    }
}

fn main() {
    match run() {
        Ok(code) => {
            if !matches!(code, ExitCode::Ok) {
                process::exit(code as i32);
            }
        }
        Err(err) => {
            eprintln!("ERR: {}", err.message);
            process::exit(err.code as i32);
        }
    }
}
