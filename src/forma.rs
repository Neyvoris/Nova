//! Inert MCP RPC payloads. This library never launches or installs Forma.
use std::io;

fn invalid(msg: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidInput, msg) }

fn rpc(id: u64, method: &str, params: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{params}}}"#)
}

pub fn initialize(id: u64) -> String {
    rpc(id, "initialize", r#"{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"nova","version":"0.1.0"}}"#)
}
pub const INITIALIZED: &str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
pub fn tools_list(id: u64) -> String { rpc(id, "tools/list", "{}") }
pub fn inspect(id: u64) -> String {
    rpc(id, "tools/call", r#"{"name":"inspect","arguments":{"lint":true}}"#)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportKind { Stl, ThreeMf, Glb }

pub fn export(id: u64, stem: &str, kind: ExportKind, scene: bool) -> io::Result<String> {
    if stem.is_empty() || stem.len() > 64 || !stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
        return Err(invalid("export label must be 1-64 letters, digits, hyphens or underscores"));
    }
    let upper = stem.to_ascii_uppercase();
    if matches!(upper.as_str(), "CON" | "NUL" | "PRN" | "AUX")
        || (upper.len() == 4 && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && matches!(upper.as_bytes()[3], b'0'..=b'9')) {
        return Err(invalid("reserved Windows basename"));
    }
    let suffix = match kind { ExportKind::Stl => "stl", ExportKind::ThreeMf => "3mf", ExportKind::Glb => "glb" };
    // Connection owner must choose a dedicated, sandboxed working directory and
    // verify the destination isn't an existing file or redirect before sending.
    let params = format!(r#"{{"name":"export","arguments":{{"path":"{stem}.{suffix}","scene":{scene}}}}}"#);
    Ok(rpc(id, "tools/call", &params))
}
