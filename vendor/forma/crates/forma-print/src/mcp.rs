//! Opt-in JSON-RPC 2.0 stdio MCP server for `forma-print` (`391` `o200k` tokens).

use crate::dfm::{DfmCheckStatus, DfmIssue, DfmOptions, DfmReport, PrintStats};
use crate::export_3mf::Export3mfOptions;
use crate::orient::OrientCandidate;
use crate::profiles::{
    default_material_for_printer, get_material, get_printer, list_heat_inserts, list_materials,
    list_printers, MaterialProfile, PrinterProfile,
};
use crate::units::{UnitMode, UnitScale};
use crate::{load_input_or_inline, parse_tech, LoadedInput, PrintError, DEFAULT_PRINTER_ID};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;

pub fn tools_list_json() -> Value {
    json!([
        {
            "name": "print_check",
            "description": "Audit 3D printability (9 DFM checks) on .forma/.stl/.obj/.glb or Forma-Pipe script; optional heatmap PNG.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "printer": { "type": "string" },
                    "material": { "type": "string" },
                    "unit": { "type": "string", "enum": ["auto", "m", "mm"] },
                    "scale": { "type": "number" },
                    "heatmap_out": { "type": "string" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "print_prep",
            "description": "Auto-orient part for minimal overhangs/islands and bed stability; optional oriented mesh or heatmap PNG.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "printer": { "type": "string" },
                    "material": { "type": "string" },
                    "unit": { "type": "string", "enum": ["auto", "m", "mm"] },
                    "scale": { "type": "number" },
                    "out": { "type": "string" },
                    "heatmap_out": { "type": "string" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "print_export",
            "description": "Export mm-scaled Deflate .3mf (slicer configs + thumbnail), .step, .stl, .obj, or .glb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string" },
                    "printer": { "type": "string" },
                    "material": { "type": "string" },
                    "unit": { "type": "string", "enum": ["auto", "m", "mm"] },
                    "scale": { "type": "number" },
                    "orient": { "type": "boolean" }
                },
                "required": ["input", "out"]
            }
        },
        {
            "name": "print_profiles",
            "description": "List built-in FDM/MSLA/SLS printers, materials, and M2-M5 heat-set inserts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tech": { "type": "string", "enum": ["fdm", "sla", "msla", "sls"] }
                }
            }
        }
    ])
}

#[derive(Serialize)]
struct McpCheckOutput {
    printable: bool,
    printer_id: String,
    material_id: String,
    part_count: usize,
    unit_scale: UnitScale,
    checks: BTreeMap<String, DfmCheckStatus>,
    issues: Vec<DfmIssue>,
    stats: PrintStats,
    ams_swaps: usize,
    purge_grams: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    heatmap_out: Option<String>,
}

impl McpCheckOutput {
    fn from_report(
        report: DfmReport,
        part_count: usize,
        unit_scale: UnitScale,
        heatmap_out: Option<String>,
    ) -> Self {
        let ams_swaps = report.stats.ams_swap_count;
        let purge_grams = report.stats.purge_mass_g;
        Self {
            printable: report.printable,
            printer_id: report.printer_id,
            material_id: report.material_id,
            part_count,
            unit_scale,
            checks: report.checks,
            issues: report.issues,
            stats: report.stats,
            ams_swaps,
            purge_grams,
            heatmap_out,
        }
    }
}

#[derive(Serialize)]
struct McpPrepOutput {
    rotated_from_input: bool,
    candidates_evaluated: usize,
    best: OrientCandidate,
    top_candidates: Vec<OrientCandidate>,
    report: McpCheckOutput,
    #[serde(skip_serializing_if = "Option::is_none")]
    out: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    heatmap_out: Option<String>,
}

#[derive(Serialize)]
struct McpExportOutput {
    ok: bool,
    out: String,
    format: String,
    bytes: usize,
    printer_id: String,
    material_id: String,
    oriented: bool,
    unit_scale: UnitScale,
    parts: usize,
    bbox_min_mm: [f64; 3],
    bbox_max_mm: [f64; 3],
    size_mm: [f64; 3],
}

fn opt_str_arg<'a>(args: &'a Value, keys: &[&str]) -> std::result::Result<Option<&'a str>, String> {
    for &k in keys {
        if let Some(v) = args.get(k) {
            if v.is_null() {
                continue;
            }
            let s = v
                .as_str()
                .ok_or_else(|| format!("'{k}' must be a string"))?;
            return Ok(Some(s));
        }
    }
    Ok(None)
}

fn opt_nonempty_str_arg<'a>(
    args: &'a Value,
    keys: &[&str],
    field_name: &str,
) -> std::result::Result<Option<&'a str>, String> {
    match opt_str_arg(args, keys)? {
        Some(s) if s.trim().is_empty() => Err(format!("'{field_name}' must not be empty")),
        other => Ok(other),
    }
}

fn opt_f64_arg(args: &Value, key: &str) -> std::result::Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_f64()
                .ok_or_else(|| format!("'{key}' must be a positive finite number"))?;
            if !n.is_finite() || n <= 0.0 {
                return Err(format!("'{key}' must be finite and > 0, got {n}"));
            }
            Ok(Some(n))
        }
    }
}

fn opt_bool_arg(args: &Value, key: &str, default: bool) -> std::result::Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("'{key}' must be a boolean")),
    }
}

struct CommonResolved {
    loaded_mm: LoadedInput,
    unit_scale: UnitScale,
    printer: &'static PrinterProfile,
    material: &'static MaterialProfile,
}

fn resolve_common(args: &Value) -> std::result::Result<CommonResolved, String> {
    let input = opt_str_arg(args, &["input", "path", "file", "code", "script"])?
        .ok_or_else(|| "missing 'input' string".to_string())?;
    let printer_id = opt_str_arg(args, &["printer", "printer_id", "profile"])?.unwrap_or(DEFAULT_PRINTER_ID);
    let printer = get_printer(printer_id)
        .ok_or_else(|| PrintError::UnknownPrinter(printer_id.to_string()).to_string())?;
    let material = match opt_str_arg(args, &["material", "material_id", "filament"])? {
        Some(mid) => get_material(mid)
            .ok_or_else(|| PrintError::UnknownMaterial(mid.to_string()).to_string())?,
        None => default_material_for_printer(printer),
    };
    let unit_mode = match opt_str_arg(args, &["unit", "units"])? {
        Some(u) => UnitMode::parse(u).map_err(|e| e.to_string())?,
        None => UnitMode::Auto,
    };
    let scale_mult = opt_f64_arg(args, "scale")?;

    let loaded = load_input_or_inline(input).map_err(|e| e.to_string())?;
    let unit_scale = loaded
        .resolve_units_and_scale(unit_mode, scale_mult)
        .map_err(|e| e.to_string())?;
    let loaded_mm = loaded
        .try_scaled_to_mm(unit_scale.scale_to_mm)
        .map_err(|e| e.to_string())?;

    Ok(CommonResolved {
        loaded_mm,
        unit_scale,
        printer,
        material,
    })
}

fn handle_print_check(args: &Value) -> (bool, String) {
    let resolved = match resolve_common(args) {
        Ok(r) => r,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let heatmap_out = match opt_nonempty_str_arg(args, &["heatmap_out"], "heatmap_out") {
        Ok(v) => v.map(str::to_string),
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let report = resolved
        .loaded_mm
        .audit(resolved.printer, resolved.material, &DfmOptions::default());

    if let Some(ref hm_path) = heatmap_out {
        match resolved.loaded_mm.render_heatmap_png(&report, 512) {
            Ok(png) => {
                if let Err(e) = std::fs::write(hm_path, &png) {
                    return (true, format!("ERR: failed writing heatmap '{hm_path}': {e}"));
                }
            }
            Err(e) => return (true, format!("ERR: {e}")),
        }
    }

    let out = McpCheckOutput::from_report(
        report,
        resolved.loaded_mm.part_count(),
        resolved.unit_scale,
        heatmap_out,
    );
    match serde_json::to_string_pretty(&out) {
        Ok(text) => (false, text),
        Err(e) => (true, format!("ERR: json serialization failed: {e}")),
    }
}

fn handle_print_prep(args: &Value) -> (bool, String) {
    let resolved = match resolve_common(args) {
        Ok(r) => r,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let out_path = match opt_nonempty_str_arg(args, &["out", "output", "out_path"], "out") {
        Ok(v) => v.map(str::to_string),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let heatmap_out = match opt_nonempty_str_arg(args, &["heatmap_out"], "heatmap_out") {
        Ok(v) => v.map(str::to_string),
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let (oriented, mut orient_res) = match resolved.loaded_mm.auto_orient_mm(
        resolved.printer,
        resolved.material,
        &DfmOptions::default(),
    ) {
        Ok(v) => v,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    if let Some(ref path_str) = out_path {
        let p = Path::new(path_str);
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        let opts_3mf = Export3mfOptions {
            part_name: oriented.source_label.clone(),
            scale_to_mm: 1.0,
            ..Default::default()
        };
        match oriented.export_to_format_bytes(ext, resolved.printer, resolved.material, &opts_3mf) {
            Ok(bytes) => {
                if let Err(e) = std::fs::write(p, &bytes) {
                    return (true, format!("ERR: failed writing '{path_str}': {e}"));
                }
            }
            Err(e) => return (true, format!("ERR: {e}")),
        }
    }

    if let Some(ref hm_path) = heatmap_out {
        match oriented.render_heatmap_png(&orient_res.report, 512) {
            Ok(png) => {
                if let Err(e) = std::fs::write(hm_path, &png) {
                    return (true, format!("ERR: failed writing heatmap '{hm_path}': {e}"));
                }
            }
            Err(e) => return (true, format!("ERR: {e}")),
        }
    }

    let top_candidates: Vec<OrientCandidate> =
        orient_res.candidates.drain(..).take(5).collect();
    let report = McpCheckOutput::from_report(
        orient_res.report,
        oriented.part_count(),
        resolved.unit_scale,
        heatmap_out.clone(),
    );
    let out = McpPrepOutput {
        rotated_from_input: orient_res.rotated_from_input,
        candidates_evaluated: orient_res.candidates_evaluated,
        best: orient_res.best,
        top_candidates,
        report,
        out: out_path,
        heatmap_out,
    };
    match serde_json::to_string_pretty(&out) {
        Ok(text) => (false, text),
        Err(e) => (true, format!("ERR: json serialization failed: {e}")),
    }
}

fn handle_print_export(args: &Value) -> (bool, String) {
    let out_path = match opt_nonempty_str_arg(args, &["out", "output", "out_path"], "out") {
        Ok(Some(v)) => v.to_string(),
        Ok(None) => return (true, "ERR: missing 'out' path".into()),
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let orient = match opt_bool_arg(args, "orient", false) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let resolved = match resolve_common(args) {
        Ok(r) => r,
        Err(e) => return (true, format!("ERR: {e}")),
    };

    let target = if orient {
        match resolved.loaded_mm.auto_orient_mm(
            resolved.printer,
            resolved.material,
            &DfmOptions::default(),
        ) {
            Ok((oriented, _)) => oriented,
            Err(e) => return (true, format!("ERR: {e}")),
        }
    } else {
        resolved.loaded_mm
    };

    let p = Path::new(&out_path);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let opts_3mf = Export3mfOptions {
        part_name: target.source_label.clone(),
        scale_to_mm: 1.0,
        ..Default::default()
    };

    let bytes = match target.export_to_format_bytes(&ext, resolved.printer, resolved.material, &opts_3mf) {
        Ok(b) => b,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    if let Err(e) = std::fs::write(p, &bytes) {
        return (true, format!("ERR: failed writing '{out_path}': {e}"));
    }

    let bb = target.aabb();
    let sz = bb.size();
    let out = McpExportOutput {
        ok: true,
        out: out_path,
        format: ext,
        bytes: bytes.len(),
        printer_id: resolved.printer.id.to_string(),
        material_id: resolved.material.id.to_string(),
        oriented: orient,
        unit_scale: resolved.unit_scale,
        parts: target.part_count(),
        bbox_min_mm: bb.min.to_array(),
        bbox_max_mm: bb.max.to_array(),
        size_mm: sz.to_array(),
    };
    match serde_json::to_string_pretty(&out) {
        Ok(text) => (false, text),
        Err(e) => (true, format!("ERR: json serialization failed: {e}")),
    }
}

fn handle_print_profiles(args: &Value) -> (bool, String) {
    let tech = match opt_str_arg(args, &["tech", "technology"]) {
        Ok(Some(t)) => match parse_tech(t) {
            Ok(parsed) => Some(parsed),
            Err(e) => return (true, format!("ERR: {e}")),
        },
        Ok(None) => None,
        Err(e) => return (true, format!("ERR: {e}")),
    };
    let payload = json!({
        "printers": list_printers(tech),
        "materials": list_materials(tech),
        "heat_inserts": list_heat_inserts(),
    });
    match serde_json::to_string_pretty(&payload) {
        Ok(text) => (false, text),
        Err(e) => (true, format!("ERR: json serialization failed: {e}")),
    }
}

fn handle_tool_call(name: &str, args: &Value) -> (bool, String) {
    if !args.is_object() {
        return (true, "ERR: 'arguments' must be an object".into());
    }
    match name {
        "print_check" => handle_print_check(args),
        "print_prep" => handle_print_prep(args),
        "print_export" => handle_print_export(args),
        "print_profiles" => handle_print_profiles(args),
        other => (true, format!("ERR: unknown tool '{other}'")),
    }
}

pub fn handle_jsonrpc_value(req: &Value) -> Option<Value> {
    let Some(obj) = req.as_object() else {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": {
                "code": -32600,
                "message": "invalid request: expected JSON object"
            }
        }));
    };
    let id = obj.get("id").cloned()?;
    let method = obj.get("method").and_then(Value::as_str).unwrap_or("");

    let resp = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "forma-print-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        }),
        "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": tools_list_json() }
        }),
        "tools/call" => {
            let Some(params) = obj.get("params").and_then(Value::as_object) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32602,
                        "message": "invalid params: expected object"
                    }
                }));
            };
            let Some(name) = params
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32602,
                        "message": "invalid params: missing non-empty tool 'name'"
                    }
                }));
            };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(v) => v.clone(),
            };
            let (is_err, text) = handle_tool_call(name, &args);
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{ "type": "text", "text": text }],
                    "isError": is_err
                }
            })
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("method not found: {method}")
            }
        }),
    };
    Some(resp)
}

pub fn handle_jsonrpc_request(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let req: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => {
            let err = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {
                    "code": -32700,
                    "message": format!("parse error: {e}")
                }
            });
            return Some(err.to_string());
        }
    };
    handle_jsonrpc_value(&req).map(|v| v.to_string())
}

pub fn run_mcp_stdio() -> crate::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        if let Some(resp) = handle_jsonrpc_request(&line) {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}
