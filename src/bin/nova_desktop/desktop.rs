//! Nova's hands and eyes on the PC: screen capture, Windows OCR (chat\nova_see.ps1),
//! mouse and keyboard through SendInput, and opening apps, sites and files.
//!
//! "Seeing" means the preview picture (sent to the model as an image through the
//! bridge's vision encoder) plus OCR text with pixel positions for clicking.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

type Handle = isize;

#[repr(C)]
struct BitmapInfoHeader {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bit_count: u16,
    compression: u32,
    size_image: u32,
    x_ppm: i32,
    y_ppm: i32,
    clr_used: u32,
    clr_important: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MouseInput {
    dx: i32,
    dy: i32,
    data: u32,
    flags: u32,
    time: u32,
    extra: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KeyInput {
    vk: u16,
    scan: u16,
    flags: u32,
    time: u32,
    extra: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
union InputUnion {
    mouse: MouseInput,
    key: KeyInput,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Input {
    kind: u32,
    u: InputUnion,
}

#[link(name = "user32")]
extern "system" {
    fn GetDC(hwnd: Handle) -> Handle;
    fn ReleaseDC(hwnd: Handle, dc: Handle) -> i32;
    fn GetSystemMetrics(index: i32) -> i32;
    fn SetCursorPos(x: i32, y: i32) -> i32;
    fn SendInput(count: u32, inputs: *const Input, size: i32) -> u32;
    fn EnumWindows(proc: unsafe extern "system" fn(Handle, isize) -> i32, data: isize) -> i32;
    fn IsWindowVisible(hwnd: Handle) -> i32;
    fn GetWindowTextW(hwnd: Handle, out: *mut u16, count: i32) -> i32;
    fn GetForegroundWindow() -> Handle;
}

#[link(name = "gdi32")]
extern "system" {
    fn CreateCompatibleDC(dc: Handle) -> Handle;
    fn CreateCompatibleBitmap(dc: Handle, w: i32, h: i32) -> Handle;
    fn SelectObject(dc: Handle, obj: Handle) -> Handle;
    fn BitBlt(dst: Handle, x: i32, y: i32, w: i32, h: i32, src: Handle, sx: i32, sy: i32, rop: u32) -> i32;
    fn GetDIBits(dc: Handle, bmp: Handle, start: u32, lines: u32, bits: *mut u8, info: *mut BitmapInfoHeader, usage: u32) -> i32;
    fn DeleteObject(obj: Handle) -> i32;
    fn DeleteDC(dc: Handle) -> i32;
}

/// Text lines the last `screen` call found: (x, y, w, h, text) in screen pixels.
static LAST_SCREEN: Mutex<Vec<(i32, i32, i32, i32, String)>> = Mutex::new(Vec::new());

pub fn work_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("nova_agent");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn see_script() -> PathBuf {
    let relative = Path::new("chat").join("nova_see.ps1");
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.ancestors().map(|d| d.join(&relative)).find(|p| p.exists()))
        .unwrap_or_else(|| PathBuf::from(r"chat\nova_see.ps1"))
}

/// Saves the whole primary screen as a 24-bit BMP.
fn capture(path: &Path) -> Result<(i32, i32), String> {
    unsafe {
        let w = GetSystemMetrics(0);
        let h = GetSystemMetrics(1);
        let screen = GetDC(0);
        if screen == 0 {
            return Err("no screen DC".into());
        }
        let dc = CreateCompatibleDC(screen);
        let bmp = CreateCompatibleBitmap(screen, w, h);
        let old = SelectObject(dc, bmp);
        BitBlt(dc, 0, 0, w, h, screen, 0, 0, 0x00CC_0020 | 0x4000_0000);
        SelectObject(dc, old);
        let stride = ((w * 3 + 3) & !3) as usize;
        let mut pixels = vec![0u8; stride * h as usize];
        let mut info = BitmapInfoHeader {
            size: 40,
            width: w,
            height: h,
            planes: 1,
            bit_count: 24,
            compression: 0,
            size_image: pixels.len() as u32,
            x_ppm: 0,
            y_ppm: 0,
            clr_used: 0,
            clr_important: 0,
        };
        let got = GetDIBits(screen, bmp, 0, h as u32, pixels.as_mut_ptr(), &mut info, 0);
        DeleteObject(bmp);
        DeleteDC(dc);
        ReleaseDC(0, screen);
        if got == 0 {
            return Err("screen capture failed".into());
        }
        let mut file = Vec::with_capacity(54 + pixels.len());
        file.extend_from_slice(b"BM");
        file.extend_from_slice(&((54 + pixels.len()) as u32).to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&54u32.to_le_bytes());
        let header = std::slice::from_raw_parts((&info as *const BitmapInfoHeader).cast::<u8>(), 40);
        file.extend_from_slice(header);
        file.extend_from_slice(&pixels);
        std::fs::write(path, file).map_err(|e| e.to_string())?;
        Ok((w, h))
    }
}

/// OCR of any picture plus a chat preview; returns (preview, size, lines).
pub fn look(image: &Path, preview: &Path) -> Result<((i32, i32), Vec<(i32, i32, i32, i32, String)>), String> {
    use std::os::windows::process::CommandExt;
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(see_script())
        .arg(image)
        .arg(preview)
        .creation_flags(0x0800_0000)
        .output()
        .map_err(|e| format!("powershell: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut size = (0, 0);
    let mut lines = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("size ") {
            let mut it = rest.split_whitespace().filter_map(|n| n.parse().ok());
            size = (it.next().unwrap_or(0), it.next().unwrap_or(0));
        } else if let Some((nums, words)) = line.split_once('|') {
            let n: Vec<i32> = nums.split_whitespace().filter_map(|n| n.parse().ok()).collect();
            if n.len() == 4 {
                lines.push((n[0], n[1], n[2], n[3], words.trim().to_string()));
            }
        }
    }
    if size == (0, 0) {
        let error = String::from_utf8_lossy(&out.stderr);
        return Err(format!("не удалось открыть картинку: {}", error.trim()));
    }
    Ok((size, lines))
}

fn stamp() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// Text and preview of a picture, as a tool result.
pub fn describe_image(path: &Path, limit: usize) -> String {
    let preview = work_dir().join(format!("view-{}.bmp", stamp()));
    match look(path, &preview) {
        Ok(((w, h), lines)) => {
            let mut out = format!("[image] {}\nкартинка {w}x{h}, ", preview.display());
            if lines.is_empty() {
                out.push_str("текста на картинке нет");
            } else {
                // Plain lines: positions only matter on the screen, and every
                // extra token here is prefill time.
                let _ = write!(out, "текст ({} строк):", lines.len());
                for (_, _, _, _, text) in lines.iter().take(limit) {
                    let _ = write!(out, "\n{text}");
                }
            }
            out
        }
        Err(error) => format!("error: {error}"),
    }
}

fn windows() -> Vec<String> {
    unsafe extern "system" fn each(hwnd: Handle, data: isize) -> i32 {
        let list = &mut *(data as *mut Vec<String>);
        if IsWindowVisible(hwnd) != 0 {
            let mut buf = [0u16; 200];
            let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 200);
            if n > 0 {
                let title = String::from_utf16_lossy(&buf[..n as usize]);
                if !matches!(title.as_str(), "Program Manager" | "Settings" | "Параметры") && !list.contains(&title) {
                    list.push(title);
                }
            }
        }
        1
    }
    let mut list: Vec<String> = Vec::new();
    unsafe { EnumWindows(each, &mut list as *mut _ as isize) };
    list.truncate(8);
    for title in list.iter_mut() {
        if title.chars().count() > 60 {
            *title = title.chars().take(60).collect::<String>() + "…";
        }
    }
    list
}

fn foreground() -> String {
    unsafe {
        let hwnd = GetForegroundWindow();
        let mut buf = [0u16; 200];
        let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 200);
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }
}

/// Screenshot + OCR: what Nova sees on the screen now.
pub fn screen() -> String {
    let shot = work_dir().join("screen.bmp");
    let preview = work_dir().join(format!("screen-{}.bmp", stamp()));
    let (w, h) = match capture(&shot) {
        Ok(size) => size,
        Err(error) => return format!("error: {error}"),
    };
    let lines = match look(&shot, &preview) {
        Ok((_, lines)) => lines,
        Err(error) => return format!("error: {error}"),
    };
    let mut out = format!(
        "[image] {}\nэкран {w}x{h}; активное окно: {}\nокна: {}\nтекст на экране (x y: текст; кликать можно по координатам или по тексту):",
        preview.display(),
        foreground(),
        windows().join(" | ")
    );
    for (x, y, lw, lh, text) in lines.iter().take(70) {
        let _ = write!(out, "\n{} {}: {text}", x + lw / 2, y + lh / 2);
    }
    if let Ok(mut last) = LAST_SCREEN.lock() {
        *last = lines;
    }
    out
}

fn send(inputs: &[Input]) {
    unsafe {
        SendInput(inputs.len() as u32, inputs.as_ptr(), std::mem::size_of::<Input>() as i32);
    }
}

fn mouse(flags: u32, data: u32) -> Input {
    Input {
        kind: 0,
        u: InputUnion {
            mouse: MouseInput { dx: 0, dy: 0, data, flags, time: 0, extra: 0 },
        },
    }
}

fn key_input(vk: u16, scan: u16, flags: u32) -> Input {
    Input {
        kind: 1,
        u: InputUnion {
            key: KeyInput { vk, scan, flags, time: 0, extra: 0 },
        },
    }
}

/// Finds on-screen text from the last `screen` call (exact, then partial match).
fn find_text(target: &str) -> Option<(i32, i32, String)> {
    let needle = target.trim().to_lowercase();
    let lines = LAST_SCREEN.lock().ok()?.clone();
    let center = |l: &(i32, i32, i32, i32, String)| (l.0 + l.2 / 2, l.1 + l.3 / 2, l.4.clone());
    lines
        .iter()
        .find(|l| l.4.to_lowercase() == needle)
        .or_else(|| lines.iter().find(|l| l.4.to_lowercase().contains(&needle)))
        .or_else(|| {
            // Every word of the target appears in the line.
            lines.iter().find(|l| {
                let text = l.4.to_lowercase();
                needle.split_whitespace().all(|w| text.contains(w))
            })
        })
        .map(center)
}

pub fn click(x: Option<i32>, y: Option<i32>, text: Option<String>, button: &str, double: bool) -> String {
    let (x, y, what) = match (x, y, text) {
        (Some(x), Some(y), _) => (x, y, format!("{x},{y}")),
        (_, _, Some(text)) => match find_text(&text) {
            Some((x, y, found)) => (x, y, format!("\"{found}\" ({x},{y})")),
            None => {
                return format!("error: текст \"{text}\" не найден на последнем снимке экрана; вызови screen и проверь, что он виден")
            }
        },
        _ => return "error: click needs x and y, or text".into(),
    };
    let (down, up) = if button == "right" { (0x0008, 0x0010) } else { (0x0002, 0x0004) };
    unsafe { SetCursorPos(x, y) };
    std::thread::sleep(Duration::from_millis(60));
    let times = if double { 2 } else { 1 };
    for _ in 0..times {
        send(&[mouse(down, 0), mouse(up, 0)]);
        std::thread::sleep(Duration::from_millis(70));
    }
    std::thread::sleep(Duration::from_millis(500));
    format!("клик {what}{}", if double { " (двойной)" } else { "" })
}

pub fn type_text(text: &str) -> String {
    let mut inputs = Vec::new();
    for unit in text.encode_utf16() {
        if unit == '\n' as u16 {
            inputs.push(key_input(0x0D, 0, 0));
            inputs.push(key_input(0x0D, 0, 2));
            continue;
        }
        // KEYEVENTF_UNICODE, then KEYUP
        inputs.push(key_input(0, unit, 0x0004));
        inputs.push(key_input(0, unit, 0x0004 | 0x0002));
    }
    for chunk in inputs.chunks(64) {
        send(chunk);
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(300));
    format!("напечатано {} символов", text.chars().count())
}

fn vk(name: &str) -> Option<u16> {
    let n = name.trim().to_lowercase();
    Some(match n.as_str() {
        "ctrl" | "control" => 0x11,
        "shift" => 0x10,
        "alt" => 0x12,
        "win" | "windows" | "meta" | "cmd" => 0x5B,
        "enter" | "return" => 0x0D,
        "esc" | "escape" => 0x1B,
        "tab" => 0x09,
        "space" => 0x20,
        "backspace" => 0x08,
        "delete" | "del" => 0x2E,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "up" | "arrowup" => 0x26,
        "down" | "arrowdown" => 0x28,
        "left" | "arrowleft" => 0x25,
        "right" | "arrowright" => 0x27,
        "f5" => 0x74,
        "f11" => 0x7A,
        _ if n.len() == 1 => {
            let c = n.chars().next()?.to_ascii_uppercase();
            if c.is_ascii_alphanumeric() {
                c as u16
            } else {
                return None;
            }
        }
        _ if n.starts_with('f') => 0x6F + n[1..].parse::<u16>().ok().filter(|k| (1..=12).contains(k))?,
        _ => return None,
    })
}

/// "ctrl+l", "enter", "alt+f4"...
pub fn key(combo: &str) -> String {
    let keys: Vec<&str> = combo.split('+').collect();
    let mut codes = Vec::new();
    for k in &keys {
        match vk(k) {
            Some(code) => codes.push(code),
            None => return format!("error: неизвестная клавиша \"{k}\""),
        }
    }
    let mut inputs: Vec<Input> = codes.iter().map(|&c| key_input(c, 0, 0)).collect();
    inputs.extend(codes.iter().rev().map(|&c| key_input(c, 0, 2)));
    send(&inputs);
    std::thread::sleep(Duration::from_millis(400));
    format!("нажато {combo}")
}

pub fn scroll(amount: i32) -> String {
    // Positive = down, in wheel notches.
    send(&[mouse(0x0800, (-amount * 120) as u32)]);
    std::thread::sleep(Duration::from_millis(400));
    format!("прокрутка {amount}")
}

/// Opens a site, file, folder or program with its default handler (visible to the user).
pub fn open(target: &str) -> String {
    use std::os::windows::process::CommandExt;
    let target = target.trim();
    let looks_like_site = !target.contains('\\')
        && !target.contains(' ')
        && target.contains('.')
        && !target.contains("://")
        && !Path::new(target).exists();
    let target = if looks_like_site { format!("https://{target}") } else { target.to_string() };
    let started = std::process::Command::new("cmd")
        .args(["/c", "start", ""])
        .arg(&target)
        .creation_flags(0x0800_0000)
        .spawn();
    match started {
        Ok(_) => {
            std::thread::sleep(Duration::from_millis(2500));
            format!("открыто: {target}. Вызови screen, чтобы посмотреть, что на экране.")
        }
        Err(error) => format!("error: {error}"),
    }
}

/// Picture, video or other file sent by the user: what Nova can tell about it.
pub fn inspect(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" | "bmp" | "gif" | "webp" | "tif" | "tiff" => Some(describe_image(path, 80)),
        "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v" => Some(video(path)),
        _ => None,
    }
}

fn ffmpeg(tool: &str) -> Option<PathBuf> {
    let exe = format!("{tool}.exe");
    std::env::var_os("PATH")
        .into_iter()
        .flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>())
        .map(|d| d.join(&exe))
        .chain([
            PathBuf::from(r"C:\ffmpeg\bin").join(&exe),
            PathBuf::from(r"G:\tools\ffmpeg\bin").join(&exe),
        ])
        .find(|p| p.exists())
}

/// Video: length from ffprobe and the text on 4 frames.
fn video(path: &Path) -> String {
    use std::os::windows::process::CommandExt;
    let Some(ffmpeg_exe) = ffmpeg("ffmpeg") else {
        return format!("видео {}: ffmpeg не найден, кадры прочитать нельзя", path.display());
    };
    let mut duration = 0.0f64;
    if let Some(probe) = ffmpeg("ffprobe") {
        if let Ok(out) = std::process::Command::new(probe)
            .args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"])
            .arg(path)
            .creation_flags(0x0800_0000)
            .output()
        {
            duration = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap_or(0.0);
        }
    }
    let mut out = format!("видео {}, длина {:.0} с", path.display(), duration);
    let frames = 4;
    for i in 0..frames {
        let at = if duration > 0.0 { duration * (i as f64 + 0.5) / frames as f64 } else { i as f64 * 5.0 };
        let frame = work_dir().join(format!("frame-{}-{i}.png", stamp()));
        let ok = std::process::Command::new(&ffmpeg_exe)
            .args(["-v", "error", "-y", "-ss", &format!("{at:.2}"), "-i"])
            .arg(path)
            .args(["-frames:v", "1"])
            .arg(&frame)
            .creation_flags(0x0800_0000)
            .status()
            .is_ok_and(|s| s.success());
        if ok {
            let _ = write!(out, "\n\nкадр на {at:.0} с:\n{}", describe_image(&frame, 25));
        }
    }
    out
}
