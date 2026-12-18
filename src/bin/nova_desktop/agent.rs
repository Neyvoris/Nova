//! Nova's local agent: a short system prompt, the Qwen/Hermes tool-call format
//! (`<tool_call>{"name": .., "arguments": {..}}</tool_call>`) and the PC tools.
//!
//! The prompt is kept small and stable so the bridge's prefix reuse prefills it
//! once; the parts that change (folder, mode) come last.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// First character of a transcript entry that holds a tool result.
pub const TOOL_MARK: char = '\u{1}';
/// Tool calls allowed for one user message.
pub const MAX_STEPS: u32 = 16;
const MAX_OUTPUT: usize = 3000;

pub fn system_prompt(workspace: &Path, write: bool, sandbox: bool, studio: &str, servers: &str) -> String {
    let mode = if write {
        "Работа: you may change files, run commands and control the PC"
    } else {
        "План: read-only; look and plan, change nothing"
    };
    let place = if sandbox {
        format!(
            "Project: {} — folder {}\nYou work only inside this project folder. Paths outside it are refused, \
and PC control (open, screen, click, type, key, scroll) is off. Use list_dir to see its files.",
            workspace.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            workspace.display(),
        )
    } else {
        format!("Workspace: {} (whole PC allowed)", workspace.display())
    };
    format!(
        "You are Nova, an AI agent running locally on the user's Windows PC. \
Be direct and brief. Answer in the user's language.

To act, reply with exactly one tool call and nothing after it:
<tool_call>
<function=read_file>
<parameter=path>src/main.rs</parameter>
</function>
</tool_call>
The result comes back in <tool_response>. Then continue: another call, or the final answer.

Files and commands:
- list_dir {{path}}: folder contents
- read_file {{path, start?, lines?}}: text lines; pictures and videos are shown to you (plus the text on them)
- search {{pattern, path?}}: find text in files under a folder
- write_file {{path, content}} / edit_file {{path, old, new}}: create a file / replace one exact unique piece
- run {{command}}: PowerShell in the workspace, 60 s limit
PC control (the user sees it):
- open {{target}}: open a site, file, folder or program (youtube.com, notepad, C:\\file.pdf)
- screen {{}}: you see a screenshot + the text on screen with x y positions; call it after every action to check
- click {{text}} or {{x, y}} (+ double?, button?), type {{text}}, key {{keys}} (ctrl+l, enter), scroll {{amount}}, wait {{seconds}}
MCP servers: mcp_tools {{server}} lists a server's tools, mcp {{server, tool, arguments}} calls one.
{servers}

Rules:
- Relative paths are inside the workspace. Look before you change; read a file before editing it.
- Files the user sends appear as [файл] path: open them with read_file (pictures and videos too).
- Make the smallest change that does the job. Never touch files outside the workspace unless asked.
- If a tool fails, read the error and fix the call; do not repeat the same failing call.
- Context is limited: take only what you need (search first, read_file with start/lines), never re-read a file or re-take a screen you already have.
- If the request is vague, ask one short question first (e.g. on YouTube: which video?).
- To find a video: open https://www.youtube.com/results?search_query=..., then screen, then click its title.
- You can see pictures, screenshots and video frames (shapes, colours, layout), and you also get the text on them with positions.
- Questions that need no PC access get a plain answer, no tools.
- When done, say briefly what you did or found.

{studio}

{place}
Mode: {mode}"
    )
}

// ------------------------------------------------------------------ JSON

#[derive(Clone, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: u8) -> bool {
        self.ws();
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: u32) -> Option<Json> {
        if depth > 32 {
            return None;
        }
        self.ws();
        match *self.s.get(self.i)? {
            b'{' => {
                self.i += 1;
                let mut fields = Vec::new();
                if self.eat(b'}') {
                    return Some(Json::Obj(fields));
                }
                loop {
                    self.ws();
                    let key = self.string()?;
                    if !self.eat(b':') {
                        return None;
                    }
                    fields.push((key, self.value(depth + 1)?));
                    if self.eat(b',') {
                        continue;
                    }
                    return self.eat(b'}').then_some(Json::Obj(fields));
                }
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                if self.eat(b']') {
                    return Some(Json::Arr(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    if self.eat(b',') {
                        continue;
                    }
                    return self.eat(b']').then_some(Json::Arr(items));
                }
            }
            b'"' => self.string().map(Json::Str),
            b't' if self.s[self.i..].starts_with(b"true") => {
                self.i += 4;
                Some(Json::Bool(true))
            }
            b'f' if self.s[self.i..].starts_with(b"false") => {
                self.i += 5;
                Some(Json::Bool(false))
            }
            b'n' if self.s[self.i..].starts_with(b"null") => {
                self.i += 4;
                Some(Json::Null)
            }
            _ => {
                let start = self.i;
                while self.i < self.s.len()
                    && matches!(self.s[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    self.i += 1;
                }
                std::str::from_utf8(&self.s[start..self.i]).ok()?.parse().ok().map(Json::Num)
            }
        }
    }

    fn string(&mut self) -> Option<String> {
        if self.s.get(self.i) != Some(&b'"') {
            return None;
        }
        self.i += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = *self.s.get(self.i)?;
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).ok(),
                b'\\' => {
                    let e = *self.s.get(self.i)?;
                    self.i += 1;
                    match e {
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let mut code = self.hex4()?;
                            if (0xD800..0xDC00).contains(&code)
                                && self.s.get(self.i..self.i + 2) == Some(b"\\u")
                            {
                                self.i += 2;
                                let low = self.hex4()?;
                                code = 0x10000 + ((code - 0xD800) << 10) + (low.wrapping_sub(0xDC00) & 0x3FF);
                            }
                            let ch = char::from_u32(code).unwrap_or('\u{FFFD}');
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
    }

    fn hex4(&mut self) -> Option<u32> {
        let text = std::str::from_utf8(self.s.get(self.i..self.i + 4)?).ok()?;
        self.i += 4;
        u32::from_str_radix(text, 16).ok()
    }
}

pub fn parse_json(text: &str) -> Option<Json> {
    Parser { s: text.as_bytes(), i: 0 }.value(0)
}

pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl Json {
    pub fn to_json(&self) -> String {
        match self {
            Json::Null => "null".into(),
            Json::Bool(b) => b.to_string(),
            Json::Num(n) if n.fract() == 0.0 && n.abs() < 1e15 => format!("{}", *n as i64),
            Json::Num(n) => n.to_string(),
            Json::Str(s) => quote(s),
            Json::Arr(items) => format!("[{}]", items.iter().map(Json::to_json).collect::<Vec<_>>().join(",")),
            Json::Obj(fields) => format!(
                "{{{}}}",
                fields
                    .iter()
                    .map(|(k, v)| format!("{}:{}", quote(k), v.to_json()))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
}

// ------------------------------------------------------------------ calls

#[derive(Clone, Debug)]
pub struct Call {
    pub name: String,
    pub args: Vec<(String, Json)>,
}

impl Call {
    pub fn text(&self, key: &str) -> Option<String> {
        self.args.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            Json::Str(s) => Some(s.clone()),
            Json::Num(n) => Some(n.to_string()),
            Json::Bool(b) => Some(b.to_string()),
            _ => None,
        })
    }

    pub fn int(&self, key: &str) -> Option<i32> {
        self.args.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            Json::Num(n) => Some(*n as i32),
            Json::Str(s) => s.trim().parse::<f64>().ok().map(|n| n as i32),
            _ => None,
        })
    }

    fn number(&self, key: &str) -> Option<usize> {
        self.args.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            Json::Num(n) if *n >= 0.0 => Some(*n as usize),
            Json::Str(s) => s.trim().parse().ok(),
            _ => None,
        })
    }

    /// Short label for the transcript card: "read_file · src/main.rs".
    pub fn label(&self) -> String {
        let detail = ["path", "command", "pattern", "target", "text", "keys", "tool", "server"]
            .iter()
            .find_map(|key| self.text(key))
            .unwrap_or_default();
        let detail: String = detail.lines().next().unwrap_or("").chars().take(90).collect();
        if detail.is_empty() {
            self.name.clone()
        } else {
            format!("{} · {detail}", self.name)
        }
    }

    pub fn writes(&self) -> bool {
        matches!(
            self.name.as_str(),
            "write_file" | "edit_file" | "run" | "open" | "click" | "type" | "key" | "scroll"
        )
    }
}

/// Byte range of the first tool call in a reply (to the end if unclosed).
/// Accepts `<tool_call>{json}</tool_call>` and the Qwen-coder form
/// `<function=name><parameter=key>value</parameter></function>`, with or
/// without a `<tool_call>` wrapper.
pub fn find_call(reply: &str) -> Option<(usize, usize)> {
    let wrapped = reply.find("<tool_call>");
    let bare = reply.find("<function=");
    let start = match (wrapped, bare) {
        (Some(a), Some(b)) => a.min(b),
        (a, b) => a.or(b)?,
    };
    let rest = &reply[start..];
    let end = if let Some(e) = rest.find("</tool_call>") {
        start + e + "</tool_call>".len()
    } else if let Some(e) = rest.find("</function>") {
        start + e + "</function>".len()
    } else {
        reply.len()
    };
    Some((start, end))
}

/// `<function=name><parameter=key>value</parameter>...</function>`.
fn parse_xml_call(inner: &str) -> Option<Call> {
    let at = inner.find("<function=")? + "<function=".len();
    let rest = &inner[at..];
    let close = rest.find('>')?;
    let name = rest[..close].trim().trim_matches('"').to_string();
    let mut body = &rest[close + 1..];
    let mut args = Vec::new();
    while let Some(p) = body.find("<parameter=") {
        body = &body[p + "<parameter=".len()..];
        let Some(gt) = body.find('>') else { break };
        let key = body[..gt].trim().trim_matches('"').to_string();
        body = &body[gt + 1..];
        let stop = body
            .find("</parameter>")
            .or_else(|| body.find("<parameter="))
            .or_else(|| body.find("</function>"))
            .unwrap_or(body.len());
        let raw = body[..stop].trim_matches(|c| c == '\n' || c == '\r');
        let value = match raw.trim() {
            t if t.starts_with('{') || t.starts_with('[') => {
                parse_json(t).unwrap_or_else(|| Json::Str(raw.to_string()))
            }
            _ => Json::Str(raw.to_string()),
        };
        args.push((key, value));
        body = &body[stop..];
    }
    (!name.is_empty()).then_some(Call { name, args })
}

pub fn parse_call(reply: &str) -> Option<Result<Call, String>> {
    let (start, end) = find_call(reply)?;
    let inner = &reply[start..end];
    if inner.contains("<function=") {
        return Some(parse_xml_call(inner).ok_or_else(|| {
            "tool call is malformed; use <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>".to_string()
        }));
    }
    let inner = inner
        .trim_start_matches("<tool_call>")
        .trim_end_matches("</tool_call>")
        .trim();
    let inner = inner.trim_start_matches("```json").trim_start_matches("```").trim_end_matches("```").trim();
    let Some(Json::Obj(fields)) = parse_json(inner) else {
        return Some(Err("tool call is not valid JSON; use {\"name\": ..., \"arguments\": {...}}".into()));
    };
    let get = |key: &str| fields.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone());
    let Some(Json::Str(name)) = get("name") else {
        return Some(Err("tool call has no \"name\"".into()));
    };
    let args = match get("arguments").or_else(|| get("parameters")) {
        Some(Json::Obj(args)) => args,
        Some(Json::Str(text)) => match parse_json(&text) {
            Some(Json::Obj(args)) => args,
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    Some(Ok(Call { name, args }))
}

// ------------------------------------------------------------------ tools

pub fn resolve(path: &str, workspace: &Path) -> PathBuf {
    let path = path.trim().trim_matches('"');
    let p = Path::new(path);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        workspace.join(p)
    }
}

/// Path with `.` and `..` folded away, lower-case, for comparisons.
fn norm(p: &Path) -> String {
    use std::path::Component;
    let mut parts: Vec<String> = Vec::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if parts.len() > 1 {
                    parts.pop();
                }
            }
            other => parts.push(other.as_os_str().to_string_lossy().replace('/', "\\")),
        }
    }
    let mut text = parts.join("\\").replace("\\\\", "\\").to_lowercase();
    while text.ends_with('\\') {
        text.pop();
    }
    text
}

pub fn inside(path: &Path, workspace: &Path) -> bool {
    let (p, w) = (norm(path), norm(workspace));
    p == w || p.starts_with(&format!("{w}\\"))
}

/// Text for a Yes/No confirmation, when the call needs one.
pub fn confirmation(call: &Call, workspace: &Path) -> Option<String> {
    match call.name.as_str() {
        "run" => Some(format!(
            "Nova хочет выполнить команду PowerShell в папке\n{}\n\n{}\n\nРазрешить?",
            workspace.display(),
            call.text("command").unwrap_or_default()
        )),
        "write_file" | "edit_file" => {
            let path = resolve(&call.text("path").unwrap_or_default(), workspace);
            (!inside(&path, workspace)).then(|| {
                format!(
                    "Nova хочет изменить файл вне рабочей папки:\n{}\n\nРазрешить?",
                    path.display()
                )
            })
        }
        _ => None,
    }
}

fn clip(mut text: String) -> String {
    let total = text.chars().count();
    if total > MAX_OUTPUT {
        // Head and tail: command output ends with the errors and totals.
        let head: String = text.chars().take(MAX_OUTPUT * 2 / 3).collect();
        let tail: String = text.chars().skip(total - MAX_OUTPUT / 3).collect();
        text = format!("{head}\n… (пропущено {} символов из {total}) …\n{tail}", total - MAX_OUTPUT);
    }
    text
}

/// Runs a tool call and returns the text that goes back to the model.
pub fn execute(call: &Call, workspace: &Path, write: bool, sandbox: bool) -> String {
    if call.writes() && !write {
        return "error: режим План — только чтение. Опиши план изменений; пользователь может включить режим Работа.".into();
    }
    if sandbox {
        if matches!(call.name.as_str(), "open" | "screen" | "click" | "type" | "key" | "scroll") {
            return "error: в проекте управление ПК выключено. Работай с файлами проекта или попроси пользователя выйти из проекта.".into();
        }
        if let Some(p) = call.text("path") {
            if !inside(&resolve(&p, workspace), workspace) {
                return format!(
                    "error: {p} вне проекта. Доступна только папка проекта {}; пользователь может добавить нужный файл в проект.",
                    workspace.display()
                );
            }
        }
    }
    let path = || resolve(&call.text("path").unwrap_or_else(|| ".".into()), workspace);
    let result = match call.name.as_str() {
        "list_dir" => list_dir(&path(), workspace),
        "read_file" => match crate::desktop::inspect(&path()) {
            Some(seen) => Ok(seen),
            None => read_file(&path(), call.number("start").unwrap_or(1), call.number("lines").unwrap_or(120)),
        },
        "screen" => Ok(crate::desktop::screen()),
        "open" => match call.text("target").or_else(|| call.text("url")).or_else(|| call.text("path")) {
            Some(target) => Ok(crate::desktop::open(&target)),
            None => Err("open needs \"target\"".into()),
        },
        "click" => Ok(crate::desktop::click(
            call.int("x"),
            call.int("y"),
            call.text("text").or_else(|| call.text("target")),
            &call.text("button").unwrap_or_default(),
            matches!(call.text("double").as_deref(), Some("true")),
        )),
        "type" => match call.text("text") {
            Some(text) => Ok(crate::desktop::type_text(&text)),
            None => Err("type needs \"text\"".into()),
        },
        "key" => match call.text("keys").or_else(|| call.text("key")) {
            Some(keys) => Ok(crate::desktop::key(&keys)),
            None => Err("key needs \"keys\"".into()),
        },
        "scroll" => Ok(crate::desktop::scroll(call.int("amount").unwrap_or(3))),
        "wait" => {
            let seconds = call.int("seconds").unwrap_or(2).clamp(1, 30);
            std::thread::sleep(Duration::from_secs(seconds as u64));
            Ok(format!("подождал {seconds} с"))
        }
        "mcp_tools" => match call.text("server") {
            Some(server) => Ok(crate::mcp::tools(&server)),
            None => Err("mcp_tools needs \"server\"".into()),
        },
        "mcp" => match (call.text("server"), call.text("tool")) {
            (Some(server), Some(tool)) => {
                let arguments = call
                    .args
                    .iter()
                    .find(|(k, _)| k == "arguments")
                    .map(|(_, v)| match v {
                        Json::Str(text) => parse_json(text).unwrap_or(Json::Obj(Vec::new())),
                        other => other.clone(),
                    })
                    .unwrap_or(Json::Obj(Vec::new()));
                Ok(crate::mcp::call(&server, &tool, &arguments))
            }
            _ => Err("mcp needs \"server\" and \"tool\"".into()),
        },
        "search" => match call.text("pattern") {
            Some(pattern) if !pattern.is_empty() => search(&path(), &pattern, workspace),
            _ => Err("search needs \"pattern\"".into()),
        },
        "write_file" => match call.text("content") {
            Some(content) => write_file(&path(), &content),
            None => Err("write_file needs \"content\"".into()),
        },
        "edit_file" => match (call.text("old"), call.text("new")) {
            (Some(old), Some(new)) => edit_file(&path(), &old, &new),
            _ => Err("edit_file needs \"old\" and \"new\"".into()),
        },
        "run" => match call.text("command") {
            Some(command) => run(&command, workspace),
            None => Err("run needs \"command\"".into()),
        },
        other => Err(format!(
            "unknown tool \"{other}\"; tools: list_dir, read_file, search, write_file, edit_file, run, open, screen, click, type, key, scroll, wait, mcp_tools, mcp"
        )),
    };
    clip(match result {
        Ok(text) => text,
        Err(error) => format!("error: {error}"),
    })
}

fn shown(path: &Path, workspace: &Path) -> String {
    path.strip_prefix(workspace)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| path.display().to_string())
}

fn list_dir(path: &Path, workspace: &Path) -> Result<String, String> {
    let entries = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        match entry.metadata() {
            Ok(meta) if meta.is_dir() => dirs.push(format!("{name}/")),
            Ok(meta) => files.push(format!("{name}  ({})", size(meta.len()))),
            Err(_) => files.push(name),
        }
    }
    dirs.sort_by_key(|d| d.to_lowercase());
    files.sort_by_key(|f| f.to_lowercase());
    let total = dirs.len() + files.len();
    let mut out = format!("{} — {} папок, {} файлов\n", shown(path, workspace), dirs.len(), files.len());
    for line in dirs.iter().chain(&files).take(80) {
        out.push_str(line);
        out.push('\n');
    }
    if total > 80 {
        let _ = writeln!(out, "… и ещё {}", total - 80);
    }
    Ok(out)
}

fn size(bytes: u64) -> String {
    match bytes {
        b if b >= 1 << 30 => format!("{:.1} ГБ", b as f64 / (1u64 << 30) as f64),
        b if b >= 1 << 20 => format!("{:.1} МБ", b as f64 / (1u64 << 20) as f64),
        b if b >= 1 << 10 => format!("{:.1} КБ", b as f64 / 1024.0),
        b => format!("{b} Б"),
    }
}

fn read_text(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.is_dir() {
        return Err(format!("{} is a folder; use list_dir", path.display()));
    }
    if meta.len() > 8 << 20 {
        return Err(format!("{} is {} — too large to read", path.display(), size(meta.len())));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.iter().take(4096).filter(|&&b| b == 0).count() > 2 {
        return Err(format!("{} looks binary", path.display()));
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn read_file(path: &Path, start: usize, lines: usize) -> Result<String, String> {
    let text = read_text(path)?;
    let start = start.max(1);
    let lines = lines.clamp(1, 400);
    let all: Vec<&str> = text.lines().collect();
    let mut out = String::new();
    for (i, line) in all.iter().enumerate().skip(start - 1).take(lines) {
        let _ = writeln!(out, "{:>5}| {}", i + 1, line.trim_end_matches('\r'));
    }
    let end = (start - 1 + lines).min(all.len());
    if end < all.len() {
        let _ = writeln!(out, "… строки {start}-{end} из {}; продолжить: start={}", all.len(), end + 1);
    }
    if out.is_empty() {
        out = format!("(пусто; в файле {} строк)", all.len());
    }
    Ok(out)
}

fn search(root: &Path, pattern: &str, workspace: &Path) -> Result<String, String> {
    const SKIP: [&str; 9] = [".git", "node_modules", "target", "__pycache__", ".venv", "venv", "dist", "build", ".vs"];
    let needle = pattern.to_lowercase();
    let mut hits = Vec::new();
    let mut scanned = 0;
    let mut stack = vec![(root.to_path_buf(), 0)];
    let started = Instant::now();
    while let Some((dir, depth)) = stack.pop() {
        if hits.len() >= 60 || scanned > 6000 || started.elapsed() > Duration::from_secs(8) {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_lowercase();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                if depth < 8 && !SKIP.contains(&name.as_str()) {
                    stack.push((path, depth + 1));
                }
                continue;
            }
            if name.contains(&needle) {
                hits.push(format!("{} (имя файла)", shown(&path, workspace)));
            }
            if meta.len() > 2 << 20 {
                continue;
            }
            scanned += 1;
            let Ok(bytes) = std::fs::read(&path) else { continue };
            if bytes.iter().take(2048).any(|&b| b == 0) {
                continue;
            }
            let text = String::from_utf8_lossy(&bytes);
            for (i, line) in text.lines().enumerate() {
                if line.to_lowercase().contains(&needle) {
                    let line: String = line.trim().chars().take(160).collect();
                    hits.push(format!("{}:{}: {line}", shown(&path, workspace), i + 1));
                    if hits.len() >= 60 {
                        break;
                    }
                }
            }
        }
    }
    if root.is_file() {
        return read_text(root).map(|text| {
            text.lines()
                .enumerate()
                .filter(|(_, l)| l.to_lowercase().contains(&needle))
                .take(60)
                .map(|(i, l)| format!("{}: {}", i + 1, l.trim()))
                .collect::<Vec<_>>()
                .join("\n")
        });
    }
    Ok(if hits.is_empty() {
        format!("ничего не найдено по \"{pattern}\" в {}", shown(root, workspace))
    } else {
        hits.join("\n")
    })
}

fn write_file(path: &Path, content: &str) -> Result<String, String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let existed = path.exists();
    std::fs::write(path, content).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!(
        "{} {} ({} строк)",
        if existed { "перезаписан" } else { "создан" },
        path.display(),
        content.lines().count()
    ))
}

fn edit_file(path: &Path, old: &str, new: &str) -> Result<String, String> {
    let text = read_text(path)?;
    let crlf = text.contains("\r\n");
    let (old, new) = if crlf && !text.contains(old) {
        (old.replace("\r\n", "\n").replace('\n', "\r\n"), new.replace("\r\n", "\n").replace('\n', "\r\n"))
    } else {
        (old.to_string(), new.to_string())
    };
    if old.is_empty() {
        return Err("\"old\" is empty".into());
    }
    match text.matches(&old).count() {
        0 => Err(format!("\"old\" text not found in {}; read the file and copy it exactly", path.display())),
        1 => {
            let updated = text.replacen(&old, &new, 1);
            std::fs::write(path, &updated).map_err(|e| format!("{}: {e}", path.display()))?;
            let line = text[..text.find(&old).unwrap_or(0)].lines().count().max(1);
            Ok(format!("изменён {} (строка {line})", path.display()))
        }
        n => Err(format!("\"old\" text found {n} times in {}; include more surrounding lines", path.display())),
    }
}

fn run(command: &str, workspace: &Path) -> Result<String, String> {
    use std::io::Read;
    use std::os::windows::process::CommandExt;
    let script = format!(
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; {command}"
    );
    let mut child = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", &script])
        .current_dir(workspace)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .creation_flags(0x0800_0000)
        .spawn()
        .map_err(|e| format!("powershell: {e}"))?;
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    let out = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(s) = stdout.as_mut() {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let err = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(s) = stderr.as_mut() {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if started.elapsed() < Duration::from_secs(60) => {
                std::thread::sleep(Duration::from_millis(50))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let stdout = String::from_utf8_lossy(&out.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&err.join().unwrap_or_default()).into_owned();
    let mut text = match status {
        Some(status) => format!("exit {}\n", status.code().unwrap_or(-1)),
        None => "остановлено: команда работала дольше 60 с\n".into(),
    };
    text.push_str(stdout.trim_end());
    if !stderr.trim().is_empty() {
        text.push_str("\n[stderr]\n");
        text.push_str(stderr.trim_end());
    }
    Ok(text)
}
