//! A small MCP client (stdio, JSON-RPC 2.0, newline-delimited) for Nova's agent.
//!
//! Servers come from `chat\mcp.json` next to the app, or else FastAgent's
//! `mcp.json`, in the usual {"mcpServers": {name: {command, args, cwd, env}}} shape.
//! A server starts on first use and stays running.

use crate::agent::{parse_json, quote, Json};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::Mutex;
use std::time::Duration;

#[derive(Clone)]
pub struct Spec {
    pub name: String,
    pub description: String,
    command: String,
    args: Vec<String>,
    cwd: Option<String>,
    env: Vec<(String, String)>,
}

struct Server {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    lines: Receiver<String>,
    next: u64,
}

static SERVERS: Mutex<Option<HashMap<String, Server>>> = Mutex::new(None);

fn config_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(found) = exe.ancestors().map(|d| d.join("chat").join("mcp.json")).find(|p| p.exists()) {
            paths.push(found);
        }
    }
    paths.push(PathBuf::from(r"G:\FastAgent\FastAgent-github-105\mcp.json"));
    paths
}

/// Servers in the config, with one-line descriptions.
pub fn specs() -> Vec<Spec> {
    let Some(text) = config_paths().iter().find_map(|p| std::fs::read_to_string(p).ok()) else {
        return Vec::new();
    };
    let Some(root) = parse_json(text.trim_start_matches('\u{feff}')) else {
        return Vec::new();
    };
    let Some(Json::Obj(servers)) = root.get("mcpServers") else {
        return Vec::new();
    };
    let strings = |v: Option<&Json>| match v {
        Some(Json::Arr(items)) => items.iter().filter_map(|i| i.str().map(str::to_string)).collect(),
        _ => Vec::new(),
    };
    servers
        .iter()
        .filter_map(|(name, spec)| {
            let command = spec.get("command")?.str()?.to_string();
            if matches!(spec.get("disabled"), Some(Json::Bool(true))) {
                return None;
            }
            let env = match spec.get("env") {
                Some(Json::Obj(vars)) => vars
                    .iter()
                    .filter_map(|(k, v)| Some((k.clone(), v.str()?.to_string())))
                    .collect(),
                _ => Vec::new(),
            };
            Some(Spec {
                name: name.clone(),
                description: spec
                    .get("description")
                    .and_then(Json::str)
                    .unwrap_or("")
                    .chars()
                    .take(110)
                    .collect(),
                command,
                args: strings(spec.get("args")),
                cwd: spec.get("cwd").and_then(Json::str).map(str::to_string),
                env,
            })
        })
        .collect()
}

fn start(spec: &Spec) -> Result<Server, String> {
    use std::os::windows::process::CommandExt;
    let mut command = std::process::Command::new(&spec.command);
    command
        .args(&spec.args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .creation_flags(0x0800_0000);
    if let Some(cwd) = &spec.cwd {
        command.current_dir(cwd);
    } else if let Some(dir) = Path::new(&spec.command).parent().filter(|d| d.exists()) {
        command.current_dir(dir);
    }
    for (k, v) in &spec.env {
        command.env(k, v);
    }
    let mut child = command.spawn().map_err(|e| format!("{}: {e}", spec.command))?;
    let stdin = child.stdin.take().ok_or("no stdin")?;
    let stdout = child.stdout.take().ok_or("no stdout")?;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let mut server = Server { child, stdin, lines: rx, next: 1 };
    request(
        &mut server,
        "initialize",
        r#"{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"nova-desktop","version":"0.1"}}"#,
        Duration::from_secs(60),
    )?;
    let _ = writeln!(server.stdin, r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#);
    let _ = server.stdin.flush();
    Ok(server)
}

fn request(server: &mut Server, method: &str, params: &str, wait: Duration) -> Result<Json, String> {
    let id = server.next;
    server.next += 1;
    writeln!(server.stdin, r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{params}}}"#)
        .and_then(|_| server.stdin.flush())
        .map_err(|e| format!("server closed: {e}"))?;
    let deadline = std::time::Instant::now() + wait;
    loop {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        let line = match server.lines.recv_timeout(left) {
            Ok(line) => line,
            Err(RecvTimeoutError::Timeout) => return Err(format!("{method}: no answer in {} s", wait.as_secs())),
            Err(RecvTimeoutError::Disconnected) => return Err("server exited".into()),
        };
        let Some(message) = parse_json(&line) else { continue };
        if !matches!(message.get("id"), Some(Json::Num(n)) if *n as u64 == id) {
            continue; // notifications, logs, other ids
        }
        if let Some(error) = message.get("error") {
            let text = error.get("message").and_then(Json::str).unwrap_or("error");
            return Err(text.to_string());
        }
        return Ok(message.get("result").cloned().unwrap_or(Json::Null));
    }
}

fn with_server<T>(name: &str, f: impl FnOnce(&mut Server) -> Result<T, String>) -> Result<T, String> {
    let mut guard = SERVERS.lock().map_err(|_| "mcp lock poisoned")?;
    let servers = guard.get_or_insert_with(HashMap::new);
    let alive = servers
        .get_mut(name)
        .is_some_and(|s| matches!(s.child.try_wait(), Ok(None)));
    if !alive {
        let spec = specs()
            .into_iter()
            .find(|s| s.name == name)
            .ok_or_else(|| {
                let names: Vec<String> = specs().into_iter().map(|s| s.name).collect();
                format!("нет MCP-сервера \"{name}\"; есть: {}", names.join(", "))
            })?;
        servers.insert(name.to_string(), start(&spec)?);
    }
    let server = servers.get_mut(name).ok_or("server missing")?;
    let result = f(server);
    if result.is_err() && !matches!(server.child.try_wait(), Ok(None)) {
        servers.remove(name);
    }
    result
}

/// `mcp_tools`: the server's tools with their argument names.
pub fn tools(server: &str) -> String {
    let result = with_server(server, |s| request(s, "tools/list", "{}", Duration::from_secs(60)));
    match result {
        Ok(list) => {
            let mut out = format!("инструменты сервера {server}:");
            if let Some(Json::Arr(tools)) = list.get("tools") {
                for tool in tools {
                    let name = tool.get("name").and_then(Json::str).unwrap_or("?");
                    let description: String = tool
                        .get("description")
                        .and_then(Json::str)
                        .unwrap_or("")
                        .chars()
                        .take(150)
                        .collect();
                    let mut params = Vec::new();
                    if let Some(Json::Obj(props)) = tool.get("inputSchema").and_then(|s| s.get("properties")) {
                        for (key, schema) in props {
                            let kind = schema.get("type").and_then(Json::str).unwrap_or("any");
                            params.push(format!("{key}: {kind}"));
                        }
                    }
                    let _ = write!(out, "\n- {name} {{{}}}: {description}", params.join(", "));
                }
            }
            out
        }
        Err(error) => format!("error: {error}"),
    }
}

/// `mcp`: calls one tool. Pictures are saved and read with OCR so Nova can use them.
pub fn call(server: &str, tool: &str, arguments: &Json) -> String {
    let arguments = match arguments {
        Json::Obj(_) => arguments.to_json(),
        _ => "{}".into(),
    };
    let params = format!(r#"{{"name":{},"arguments":{arguments}}}"#, quote(tool));
    let result = with_server(server, |s| request(s, "tools/call", &params, Duration::from_secs(180)));
    let result = match result {
        Ok(result) => result,
        Err(error) => return format!("error: {error}"),
    };
    let mut out = String::new();
    if matches!(result.get("isError"), Some(Json::Bool(true))) {
        out.push_str("error: ");
    }
    if let Some(Json::Arr(items)) = result.get("content") {
        for item in items {
            match item.get("type").and_then(Json::str) {
                Some("text") => {
                    out.push_str(item.get("text").and_then(Json::str).unwrap_or(""));
                    out.push('\n');
                }
                Some("image") => {
                    let data = item.get("data").and_then(Json::str).unwrap_or("");
                    let ext = match item.get("mimeType").and_then(Json::str) {
                        Some("image/jpeg") => "jpg",
                        _ => "png",
                    };
                    let path = crate::desktop::work_dir().join(format!(
                        "mcp-{}.{ext}",
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_millis())
                            .unwrap_or(0)
                    ));
                    match base64(data).map(|bytes| std::fs::write(&path, bytes)) {
                        Some(Ok(())) => {
                            out.push_str(&crate::desktop::describe_image(&path, 80));
                            out.push('\n');
                        }
                        _ => out.push_str("(картинка не сохранилась)\n"),
                    }
                }
                Some(other) => {
                    let _ = writeln!(out, "({other})");
                }
                None => {}
            }
        }
    }
    if out.trim().is_empty() {
        out = "готово (пустой ответ)".into();
    }
    out
}

fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0;
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return None,
        } as u32;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Some(out)
}

/// Stops every server (on exit).
pub fn shutdown() {
    if let Ok(mut guard) = SERVERS.lock() {
        if let Some(servers) = guard.as_mut() {
            for server in servers.values_mut() {
                let _ = server.child.kill();
            }
        }
    }
}
