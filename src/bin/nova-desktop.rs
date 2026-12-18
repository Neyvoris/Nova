#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(not(windows))]
fn main() {
    eprintln!("Nova Desktop requires Windows.");
}

#[cfg(windows)]
fn main() {
    std::process::exit(windows::run());
}

#[cfg(windows)]
#[path = "nova_desktop/cad.rs"]
mod cad;

#[cfg(windows)]
#[path = "nova_desktop/art.rs"]
mod art;

#[cfg(windows)]
#[path = "nova_desktop/studio_chat.rs"]
mod studio_chat;

#[cfg(windows)]
#[path = "nova_desktop/agent.rs"]
mod agent;

#[cfg(windows)]
#[path = "nova_desktop/desktop.rs"]
mod desktop;

#[cfg(windows)]
#[path = "nova_desktop/mcp.rs"]
mod mcp;

#[cfg(windows)]
mod windows {
    use crate::art::{self, Icon};
    use crate::{agent, mcp};
    use crate::cad::{
        Command as CadCommand, Event as CadEvent, Format, Part, Shape, ViewMesh, Worker,
    };
    use crate::studio_chat::{self, Model, Reply, ReplyEnd};
    use std::{
        cell::RefCell,
        mem::{size_of, zeroed},
        ptr::{null, null_mut},
    };
    use std::{collections::VecDeque, sync::mpsc::TryRecvError};
    type Handle = isize;
    type Hwnd = Handle;
    type Hdc = Handle;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Point {
        x: i32,
        y: i32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        l: i32,
        t: i32,
        r: i32,
        b: i32,
    }
    fn rect(x: i32, y: i32, w: i32, h: i32) -> Rect {
        Rect {
            l: x,
            t: y,
            r: x + w,
            b: y + h,
        }
    }
    #[repr(C)]
    struct WndClass {
        style: u32,
        proc: Option<unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize>,
        cls_extra: i32,
        wnd_extra: i32,
        instance: Handle,
        icon: Handle,
        cursor: Handle,
        brush: Handle,
        menu: *const u16,
        name: *const u16,
    }
    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        point: Point,
        private: u32,
    }
    #[repr(C)]
    struct Paint {
        dc: Hdc,
        erase: i32,
        region: Rect,
        restore: i32,
        inc_update: i32,
        reserved: [u8; 32],
    }
    #[repr(C)]
    struct DrawItem {
        kind: u32,
        id: u32,
        item: u32,
        action: u32,
        state: u32,
        hwnd: Hwnd,
        dc: Hdc,
        rect: Rect,
        data: usize,
    }
    #[repr(C)]
    struct MinMax {
        reserved: Point,
        max_size: Point,
        max_pos: Point,
        min_track: Point,
        max_track: Point,
    }
    #[repr(C)]
    struct Memory {
        cb: u32,
        page_faults: u32,
        peak_ws: usize,
        ws: usize,
        peak_paged: usize,
        paged: usize,
        peak_nonpaged: usize,
        nonpaged: usize,
        pagefile: usize,
        peak_pagefile: usize,
        private_bytes: usize,
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(class: *const WndClass) -> u16;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, w: usize, l: isize) -> isize;
        fn CreateWindowExW(
            ex: u32,
            class: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: Hwnd,
            menu: Handle,
            instance: Handle,
            param: *mut core::ffi::c_void,
        ) -> Hwnd;
        fn GetMessageW(msg: *mut Msg, hwnd: Hwnd, min: u32, max: u32) -> i32;
        fn TranslateMessage(msg: *const Msg) -> i32;
        fn DispatchMessageW(msg: *const Msg) -> isize;
        fn IsDialogMessageW(hwnd: Hwnd, msg: *mut Msg) -> i32;
        fn PostQuitMessage(exit: i32);
        fn PostMessageW(hwnd: Hwnd, msg: u32, w: usize, l: isize) -> i32;
        fn ShowWindow(hwnd: Hwnd, cmd: i32) -> i32;
        fn GetClientRect(hwnd: Hwnd, out: *mut Rect) -> i32;
        fn BeginPaint(hwnd: Hwnd, ps: *mut Paint) -> Hdc;
        fn EndPaint(hwnd: Hwnd, ps: *const Paint) -> i32;
        fn FillRect(dc: Hdc, rect: *const Rect, brush: Handle) -> i32;
        fn DrawTextW(dc: Hdc, text: *const u16, chars: i32, rect: *mut Rect, flags: u32) -> i32;
        fn RedrawWindow(hwnd: Hwnd, update: *const Rect, region: Handle, flags: u32) -> i32;
        fn CreateIconFromResourceEx(
            bits: *const u8,
            size: u32,
            icon: i32,
            version: u32,
            width: i32,
            height: i32,
            flags: u32,
        ) -> Handle;
        fn DestroyIcon(icon: Handle) -> i32;
        fn InvalidateRect(hwnd: Hwnd, rect: *const Rect, erase: i32) -> i32;
        fn LoadCursorW(inst: Handle, name: *const u16) -> Handle;
        fn MoveWindow(hwnd: Hwnd, x: i32, y: i32, w: i32, h: i32, repaint: i32) -> i32;
        fn SendMessageW(hwnd: Hwnd, msg: u32, w: usize, l: isize) -> isize;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> Handle;
        fn GetCurrentProcess() -> Handle;
        fn K32GetProcessMemoryInfo(process: Handle, out: *mut Memory, size: u32) -> i32;
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn CreateSolidBrush(color: u32) -> Handle;
        fn DeleteObject(obj: Handle) -> i32;
        fn SelectObject(dc: Hdc, obj: Handle) -> Handle;
        fn SetTextColor(dc: Hdc, color: u32) -> u32;
        fn SetBkMode(dc: Hdc, mode: i32) -> i32;
        fn SetBkColor(dc: Hdc, color: u32) -> u32;
        fn CreateFontW(
            h: i32,
            w: i32,
            esc: i32,
            ori: i32,
            weight: i32,
            italic: u32,
            underline: u32,
            strike: u32,
            charset: u32,
            out: u32,
            clip: u32,
            quality: u32,
            pitch: u32,
            face: *const u16,
        ) -> Handle;
        fn GetStockObject(index: i32) -> Handle;
    }
    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(hwnd: Hwnd, attribute: u32, value: *const i32, size: u32) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetWindowTextW(hwnd: Hwnd, out: *mut u16, count: i32) -> i32;
        fn SetWindowTextW(hwnd: Hwnd, value: *const u16) -> i32;
        fn GetFocus() -> Hwnd;
        fn SetFocus(hwnd: Hwnd) -> Hwnd;
        fn GetKeyState(key: i32) -> i16;
        fn EnableWindow(hwnd: Hwnd, enabled: i32) -> i32;
        fn SetCapture(hwnd: Hwnd) -> Hwnd;
        fn ReleaseCapture() -> i32;
        fn ScreenToClient(hwnd: Hwnd, point: *mut Point) -> i32;
        fn GetDpiForWindow(hwnd: Hwnd) -> u32;
        fn GetDpiForSystem() -> u32;
        fn SystemParametersInfoW(action: u32, param: u32, data: *mut c_void, flags: u32) -> i32;
        fn SetProcessDpiAwarenessContext(context: Handle) -> i32;
        fn AdjustWindowRectExForDpi(
            rect: *mut Rect,
            style: u32,
            menu: i32,
            ex: u32,
            dpi: u32,
        ) -> i32;
        fn TrackMouseEvent(event: *mut MouseTrack) -> i32;
        fn SetTimer(hwnd: Hwnd, id: usize, ms: u32, proc: *const c_void) -> usize;
        fn KillTimer(hwnd: Hwnd, id: usize) -> i32;
        fn PrintWindow(hwnd: Hwnd, dc: Hdc, flags: u32) -> i32;
        fn ClientToScreen(hwnd: Hwnd, point: *mut Point) -> i32;
        fn SetLayeredWindowAttributes(hwnd: Hwnd, key: u32, alpha: u8, flags: u32) -> i32;
        fn SetWindowPos(hwnd: Hwnd, after: Hwnd, x: i32, y: i32, w: i32, h: i32, flags: u32)
            -> i32;
        fn GetDC(hwnd: Hwnd) -> Hdc;
        fn ReleaseDC(hwnd: Hwnd, dc: Hdc) -> i32;
        fn UpdateWindow(hwnd: Hwnd) -> i32;
        fn IsIconic(hwnd: Hwnd) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn GetTextFaceW(dc: Hdc, count: i32, out: *mut u16) -> i32;
    }

    #[repr(C)]
    struct MouseTrack {
        size: u32,
        flags: u32,
        hwnd: Hwnd,
        hover: u32,
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(dc: Hdc) -> Hdc;
        fn CreateCompatibleBitmap(dc: Hdc, width: i32, height: i32) -> Handle;
        fn DeleteDC(dc: Hdc) -> i32;
        fn BitBlt(
            dst: Hdc,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            src: Hdc,
            sx: i32,
            sy: i32,
            rop: u32,
        ) -> i32;
        fn CreatePen(style: i32, width: i32, color: u32) -> Handle;
        fn Polyline(dc: Hdc, points: *const Point, count: i32) -> i32;
        fn Polygon(dc: Hdc, points: *const Point, count: i32) -> i32;
        fn SaveDC(dc: Hdc) -> i32;
        fn RestoreDC(dc: Hdc, saved: i32) -> i32;
        fn IntersectClipRect(dc: Hdc, l: i32, t: i32, r: i32, b: i32) -> i32;
    }

    #[link(name = "comctl32")]
    extern "system" {
        fn SetWindowSubclass(hwnd: Hwnd, proc: Subclass, id: usize, data: usize) -> i32;
        fn RemoveWindowSubclass(hwnd: Hwnd, proc: Subclass, id: usize) -> i32;
        fn DefSubclassProc(hwnd: Hwnd, msg: u32, w: usize, l: isize) -> isize;
    }

    type Subclass = unsafe extern "system" fn(Hwnd, u32, usize, isize, usize, usize) -> isize;

    #[derive(Clone, Copy)]
    struct Palette {
        bg: u32,
        nav: u32,
        panel: u32,
        active: u32,
        border: u32,
        ink: u32,
        muted: u32,
        accent: u32,
        tint: u32,
        primary: u32,
        primary_hot: u32,
        on_primary: u32,
        /// Second gradient stop, paired with `primary`.
        accent2: u32,
        shadow: u32,
        dark: bool,
    }

    // Calm, warm neutrals in the style of modern chat apps; Nova's violet stays
    // the only accent.
    const LIGHT: Palette = Palette {
        bg: 0xFAF9F7,
        nav: 0xF2F1ED,
        panel: 0xFFFFFF,
        active: 0xEAE8E3,
        border: 0xE2DFD8,
        ink: 0x1F1E1C,
        muted: 0x6F6C66,
        accent: 0x5E4FD8,
        tint: 0xECE9FB,
        primary: 0x6553F0,
        primary_hot: 0x5341DB,
        on_primary: 0xFFFFFF,
        accent2: 0x2FA7E8,
        shadow: 0x2A2620,
        dark: false,
    };

    const DARK: Palette = Palette {
        bg: 0x212121,
        nav: 0x181818,
        panel: 0x2C2C2C,
        active: 0x333333,
        border: 0x3A3A3A,
        ink: 0xECECEC,
        muted: 0x9B9B9B,
        accent: 0xA99EFF,
        tint: 0x2E2A45,
        primary: 0x7563FF,
        primary_hot: 0x8A7BFF,
        on_primary: 0xFFFFFF,
        accent2: 0x3FB8F0,
        shadow: 0x000000,
        dark: true,
    };

    /// Code blocks in replies use a dark panel in both themes.
    const CODE_BG: u32 = 0x1E1F24;
    const CODE_BAR: u32 = 0x2A2B31;
    const CODE_INK: u32 = 0xE6E6E6;

    const PLOT: u32 = 0x0F121B;
    const PLOT_BAR: u32 = 0x151A26;
    const PLOT_LINE: u32 = 0x252C3D;
    const PLOT_INK: u32 = 0xE8ECF3;
    const PLOT_MUTED: u32 = 0x8E98AE;

    const HEADER_HEIGHT: i32 = 64;
    const FOOTER_HEIGHT: i32 = 30;
    const COMPOSER_HEIGHT: i32 = 116;

    thread_local! {
        /// True while the chat page has no messages (composer centred).
        static CENTERED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
        /// Height of the drawn transcript, for clamping the wheel scroll.
        static CONTENT: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
        /// Copy buttons drawn under replies: (logical rect, index in talk).
        static COPY_HITS: RefCell<Vec<(Rect, usize)>> = const { RefCell::new(Vec::new()) };
    }
    const NFONTS: usize = 12;
    const ANIM_TIMER: usize = 1;

    const WINDOW: u32 = 0x02CF0000;
    const EDIT_MULTI: u32 = 0x00010000 | 0x0004 | 0x0040 | 0x1000;
    const MAX_DRAFTS: usize = 6;
    /// Chats kept in the sidebar (and on disk).
    const MAX_CHATS: usize = 300;
    const CHAT: usize = 0;
    const MODELS: usize = 1;
    const STUDIO: usize = 2;
    const MONITOR: usize = 3;
    const SETTINGS: usize = 4;
    const NEW: usize = 5;
    const DRAFT: usize = 6;
    const FOCUS: usize = 12;
    const SEND: usize = 13;
    const REFRESH: usize = 14;
    const MODE: usize = 15;
    const FONT: usize = 16;
    const ROTATE: usize = 17;
    const INSPECT: usize = 18;
    const STL: usize = 19;
    const MF: usize = 20;
    const GLB: usize = 21;
    const NOTES: usize = 22;
    const DIM: usize = 23;
    const HISTORY: usize = 26;
    const START_PLAN: usize = 27;
    const START_CODE: usize = 28;
    const BUILD_PART: usize = 29;
    const THEME: usize = 30;
    const MODEL_TOP: usize = 31;
    const SHAPE_BOX: usize = 32;
    const SHAPE_CYLINDER: usize = 33;
    const SHAPE_CONE: usize = 34;
    const TRANSCRIPT: usize = 35;
    const START_ENGINE: usize = 36;
    const FOLDER: usize = 37;
    const ATTACH: usize = 38;
    const MODE_CHIP: usize = 39;
    const COUNT: usize = 40;
    const CAD_UPDATED: u32 = 0x8001;
    /// Posted by the chat threads: w = 0 new reply text, w = 1 engine status.
    const CHAT_UPDATED: u32 = 0x8002;
    const STARTERS: [(&str, &str, &str); 2] = [
        (
            "Составить план",
            "Разбить задачу на шаги",
            "Помоги составить план по задаче:\r\n",
        ),
        (
            "Разобрать код",
            "Понять, как он работает",
            "Объясни, как работает этот код:\r\n",
        ),
    ];

    const BASE: usize = 100;
    const PAGES: [&str; 5] = ["Чат", "Модели", "3D-студия", "Монитор", "Настройки"];
    const SYMBOLS: [Icon; 5] = [
        Icon::Chat,
        Icon::Library,
        Icon::Cube,
        Icon::Activity,
        Icon::Sliders,
    ];
    const SHAPES: [(Shape, Icon); 3] = [
        (Shape::Box, Icon::Cube),
        (Shape::Cylinder, Icon::Cylinder),
        (Shape::Cone, Icon::Cone),
    ];

    struct Studio {
        dimensions: [Option<f64>; 3],
        shape: Shape,
        yaw: f32,
        pitch: f32,
        zoom: f32,
        drag: Option<Point>,

        worker: Option<Worker>,
        ready: bool,
        busy: Option<CadCommand>,
        mesh: Option<ViewMesh>,
        model_view: bool,
        queued_model: Option<Model>,
        journal: VecDeque<String>,
        close_when_idle: bool,
    }

    impl Default for Studio {
        fn default() -> Self {
            Self {
                dimensions: [Some(60.0), Some(40.0), Some(24.0)],
                shape: Shape::Box,
                yaw: 0.65,
                pitch: 0.47,
                zoom: 1.0,
                drag: None,
                worker: None,
                ready: false,
                busy: None,
                mesh: None,
                model_view: false,
                queued_model: None,
                journal: VecDeque::new(),
                close_when_idle: false,
            }
        }
    }

    impl Studio {
        fn part(&self) -> Option<Part> {
            Part::from_fields(self.shape, self.dimensions)
        }

        fn current(&self) -> bool {
            self.mesh
                .as_ref()
                .is_some_and(|mesh| match mesh.part {
                    Some(part) => Some(part) == self.part(),
                    None => self.model_view,
                })
        }

        fn status(&self) -> &'static str {
            if self.close_when_idle {
                "Завершение экспорта"
            } else if self.busy.is_some() {
                "Forma · выполняется"
            } else if self.ready {
                "Forma · готова"
            } else if self.worker.is_some() {
                "Forma · запуск"
            } else {
                "Forma · недоступна"
            }
        }

        fn record(&mut self, title: &str, body: &str) {
            const MAX_ENTRIES: usize = 24;
            const MAX_RESPONSE: usize = 1100;
            let response = body
                .chars()
                .take(MAX_RESPONSE)
                .collect::<String>()
                .replace("\r\n", "\n")
                .replace('\n', "\r\n");
            let clipped = if body.chars().nth(MAX_RESPONSE).is_some() {
                "\r\n…"
            } else {
                ""
            };
            self.journal
                .push_front(format!("{title}\r\n{response}{clipped}"));
            self.journal.truncate(MAX_ENTRIES);
        }
    }

    /// Animation clock. Every value eases toward a target derived from `State`;
    /// the timer runs only while something is still moving.
    struct Anim {
        enabled: bool,
        running: bool,
        last: Option<Instant>,
        phase: f32,
        hover: [f32; COUNT],
        toggle: [f32; COUNT],
        focus: f32,
        mesh: f32,
        monitor: f32,
        view: Option<([f32; 3], f32)>,
        fade: f32,
        overlay: Hwnd,
        snapshot: Option<(Hdc, Handle, Handle)>,
    }

    impl Default for Anim {
        fn default() -> Self {
            Self {
                enabled: true,
                running: false,
                last: None,
                phase: 0.0,
                hover: [0.0; COUNT],
                toggle: [0.0; COUNT],
                focus: 0.0,
                mesh: 1.0,
                monitor: 1.0,
                view: None,
                fade: 1.0,
                overlay: 0,
                snapshot: None,
            }
        }
    }

    #[derive(Default)]
    struct Draft {
        input: String,
        talk: Vec<(bool, String)>,
        /// Speed line shown under a reply: (index in `talk`, text).
        meta: Vec<(usize, String)>,
        /// Project folder the chat works in; None = the whole PC.
        project: Option<std::path::PathBuf>,
        /// Context tokens this chat used at its last request.
        ctx: usize,
        /// Summary of talk[..base] after an automatic compaction; the model
        /// then sees the summary plus talk[base..]. The window shows it all.
        summary: Option<String>,
        base: usize,
    }

    struct PendingChat {
        draft: usize,
        retried: bool,
        /// Tool calls made for the current user message.
        steps: u32,
        /// The running request writes a summary, not a reply.
        compacting: bool,
    }

    struct State {
        page: usize,
        theme: Palette,
        controls: [Hwnd; COUNT],
        drafts: Vec<Draft>,
        draft: usize,
        editing: String,
        build: bool,
        large: bool,
        studio: Studio,
        memory: Option<Result<Sample, u32>>,
        dpi: i32,
        fonts: [Handle; NFONTS],
        brush: Handle,
        panel_brush: Handle,
        view_brush: Handle,
        hover: Hwnd,
        focused: bool,
        anim: Anim,
        pending: Option<PendingChat>,
        /// Transcript scroll, in logical pixels up from the newest message.
        scroll: i32,
        /// Reply whose text was just copied, for the "Скопировано" note.
        copied: Option<(usize, Instant)>,
        /// Folder the agent works in.
        workspace: std::path::PathBuf,
        /// The workspace is a project: the agent is locked inside it.
        sandbox: bool,
        /// Folder for chats without a project.
        home: std::path::PathBuf,
        /// Saved project folders, in sidebar order.
        projects: Vec<std::path::PathBuf>,
        /// Tool running now, shown under the typing dots.
        working: Option<String>,
        /// Summary text streamed while compacting.
        compact_buf: String,
    }

    impl State {
        fn talk(&self) -> &[(bool, String)] {
            &self.drafts[self.draft].talk
        }

        fn empty_chat(&self) -> bool {
            self.editing.trim().is_empty() && self.talk().is_empty()
        }

        fn draft_title(&self, index: usize) -> String {
            let draft = &self.drafts[index];
            let text = if let Some((_, first)) = draft.talk.first() {
                first
            } else if index == self.draft {
                &self.editing
            } else {
                &draft.input
            };
            draft_title(text, index)
        }

        fn can_send(&self) -> bool {
            self.page == CHAT
                && self.pending.is_none()
                && !self.editing.trim().is_empty()
                && ENGINE.load(std::sync::atomic::Ordering::Relaxed) == 2
        }
    }

    struct Sample {
        pid: u32,
        working: usize,
        peak: usize,
        private: usize,
        at: Instant,
    }

    impl Default for State {
        fn default() -> Self {
            let drafts = load_chats();
            let draft = drafts.len() - 1;
            let (home, _) = load_workspace();
            Self {
                page: CHAT,
                theme: LIGHT,
                controls: [0; COUNT],
                drafts,
                draft,
                editing: String::new(),
                build: false,
                large: false,
                studio: Studio::default(),
                memory: None,
                dpi: 96,
                fonts: [0; NFONTS],
                brush: 0,
                panel_brush: 0,
                view_brush: 0,
                hover: 0,
                focused: false,
                anim: Anim::default(),
                pending: None,
                scroll: 0,
                copied: None,
                workspace: home.clone(),
                sandbox: false,
                home,
                projects: load_projects(),
                working: None,
                compact_buf: String::new(),
            }
        }
    }

    // ------------------------------------------------------------ chat bridge
    // The engine runs in `chat/nova_chat.py` (Start-Nova-Chat.cmd) on
    // 127.0.0.1:18790. Threads only touch these statics and PostMessageW.

    const BRIDGE: &str = "127.0.0.1:18790";
    /// 0 offline, 1 loading, 2 ready, 3 error.
    static ENGINE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    enum ChatEnd {
        Text,
        Model(Model),
        InvalidModel(&'static str),
    }

    static STREAM: std::sync::Mutex<(String, Option<ChatEnd>)> =
        std::sync::Mutex::new((String::new(), None));

    fn engine_label(busy: bool) -> &'static str {
        if busy {
            return "Nova отвечает…";
        }
        match ENGINE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => "движок загружается",
            2 => "движок готов",
            3 => "ошибка движка",
            _ => "движок отключён",
        }
    }

    /// When the app last started the bridge; while it boots, "offline" reads as loading.
    static LAUNCHED: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    /// Speed line for the reply that just finished, read from the bridge's /metrics.
    static STATS: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    /// Tokens in the engine after the last finished request (prompt + reply).
    static USED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    /// Context size the bridge runs with (from /health).
    static CTX_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(65536);

    fn bridge_script() -> std::path::PathBuf {
        let relative = std::path::Path::new("chat").join("Start-Nova-Chat.cmd");
        std::env::current_exe()
            .ok()
            .and_then(|exe| {
                exe.ancestors()
                    .map(|dir| dir.join(&relative))
                    .find(|path| path.exists())
            })
            .unwrap_or_else(|| std::path::PathBuf::from(r"chat\Start-Nova-Chat.cmd"))
    }

    /// Starts `chat\Start-Nova-Chat.cmd` hidden. The bridge outlives the app,
    /// so the model stays loaded for the next window.
    fn start_bridge(hwnd: Hwnd) {
        use std::os::windows::process::CommandExt;
        if ENGINE.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            return;
        }
        if let Ok(mut launched) = LAUNCHED.lock() {
            if launched.is_some_and(|at| at.elapsed().as_secs() < 30) {
                return;
            }
            *launched = Some(std::time::Instant::now());
        }
        let script = bridge_script();
        let started = std::process::Command::new("cmd")
            .arg("/c")
            .arg(&script)
            .current_dir(script.parent().unwrap_or(std::path::Path::new(".")))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            // CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB
            .creation_flags(0x0800_0000 | 0x0000_0200 | 0x0100_0000)
            .spawn()
            .or_else(|_| {
                std::process::Command::new("cmd")
                    .arg("/c")
                    .arg(&script)
                    .current_dir(script.parent().unwrap_or(std::path::Path::new(".")))
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .creation_flags(0x0800_0000 | 0x0000_0200)
                    .spawn()
            });
        let status = if started.is_ok() { 1 } else { 3 };
        ENGINE.store(status, std::sync::atomic::Ordering::Relaxed);
        unsafe { PostMessageW(hwnd, CHAT_UPDATED, 1, 0) };
    }

    fn json_number(text: &str, key: &str) -> Option<f64> {
        let at = text.find(&format!("\"{key}\":"))? + key.len() + 3;
        let rest = text[at..].trim_start();
        let end = rest
            .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | 'E' | '+')))
            .unwrap_or(rest.len());
        rest[..end].parse().ok()
    }

    /// "19.8 ток/с · 177 токенов · промпт 395 ток/с" from the last finished request.
    fn fetch_stats() -> Option<String> {
        use std::io::Read;
        let mut stream = http("GET", "/metrics", "").ok()?;
        stream.set_read_timeout(Some(std::time::Duration::from_secs(2))).ok()?;
        let mut reply = String::new();
        stream.read_to_string(&mut reply).ok()?;
        let latest = &reply[reply.find("\"latest\"")?..];
        let used = json_number(latest, "prompt_tokens").unwrap_or(0.0)
            + json_number(latest, "decode_tokens").unwrap_or(0.0);
        USED.store(used as usize, std::sync::atomic::Ordering::Relaxed);
        let mut parts = Vec::new();
        if let Some(tps) = json_number(latest, "decode_tps") {
            parts.push(format!("{tps:.1} ток/с"));
        }
        if let Some(tokens) = json_number(latest, "decode_tokens") {
            parts.push(format!("{tokens:.0} токенов"));
        }
        if let Some(tps) = json_number(latest, "prefill_tps") {
            parts.push(format!("промпт {tps:.0} ток/с"));
        }
        (!parts.is_empty()).then(|| parts.join(" · "))
    }

    fn json_string(text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 2);
        out.push('"');
        for ch in text.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => {}
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    fn http(method: &str, path: &str, body: &str) -> std::io::Result<std::net::TcpStream> {
        use std::io::Write;
        let address = BRIDGE.parse().expect("valid address");
        let mut stream =
            std::net::TcpStream::connect_timeout(&address, std::time::Duration::from_millis(800))?;
        stream.set_write_timeout(Some(std::time::Duration::from_secs(3)))?;
        write!(
            stream,
            "{method} {path} HTTP/1.0\r\nHost: {BRIDGE}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )?;
        Ok(stream)
    }

    /// Polls the bridge's /health every 2 s and reports status changes.
    fn watch_engine(hwnd: Hwnd) {
        std::thread::spawn(move || loop {
            use std::io::Read;
            let status = http("GET", "/health", "")
                .and_then(|mut s| {
                    s.set_read_timeout(Some(std::time::Duration::from_secs(3)))?;
                    let mut reply = String::new();
                    s.read_to_string(&mut reply)?;
                    Ok(reply)
                })
                .map(|reply| {
                    // NOVA_DESKTOP_CONTEXT pretends a smaller context (tests compaction).
                    let pretend = std::env::var("NOVA_DESKTOP_CONTEXT").ok().and_then(|v| v.parse::<f64>().ok());
                    if let Some(max) = pretend.or_else(|| json_number(&reply, "context")) {
                        CTX_MAX.store(max as usize, std::sync::atomic::Ordering::Relaxed);
                    }
                    if reply.contains("\"ready\"") {
                        2
                    } else if reply.contains("\"loading\"") {
                        1
                    } else {
                        3
                    }
                })
                .unwrap_or(0);
            // The bridge needs a few seconds to open its port after a launch.
            let booting = LAUNCHED
                .lock()
                .ok()
                .and_then(|at| *at)
                .is_some_and(|at| at.elapsed().as_secs() < 25);
            let status = if status == 0 && booting { 1 } else { status };
            let old = ENGINE.swap(status, std::sync::atomic::Ordering::Relaxed);
            if old != status {
                unsafe { PostMessageW(hwnd, CHAT_UPDATED, 1, 0) };
            }
            std::thread::sleep(std::time::Duration::from_secs(2));
        });
    }

    /// Streams one reply from the bridge into STREAM.
    fn ask_engine(hwnd: Hwnd, body: String) {
        std::thread::spawn(move || {
            use std::io::Read;
            let push = |text: &str, end: Option<ChatEnd>| {
                if let Ok(mut s) = STREAM.lock() {
                    s.0.push_str(text);
                    if end.is_some() {
                        s.1 = end;
                    }
                }
                unsafe { PostMessageW(hwnd, CHAT_UPDATED, 0, 0) };
            };
            let mut stream = match http("POST", "/nova/chat", &body) {
                Ok(stream) => stream,
                Err(error) => {
                    push(
                        &format!("[движок недоступен ({error}). Нажмите «Запустить движок» под полем ввода.]"),
                        Some(ChatEnd::Text),
                    );
                    return;
                }
            };
            if let Err(error) = stream.set_read_timeout(Some(std::time::Duration::from_secs(600))) {
                push(&format!("[ошибка соединения: {error}]"), Some(ChatEnd::Text));
                return;
            }
            let mut raw = Vec::new();
            let mut header_done = false;
            let mut received_text = false;
            let mut reply = Reply::default();
            let mut chunk = [0u8; 4096];
            loop {
                let n = match stream.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(error) => {
                        push(&format!("\n[обрыв связи: {error}]"), Some(ChatEnd::Text));
                        return;
                    }
                };
                raw.extend_from_slice(&chunk[..n]);
                if !header_done {
                    let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
                        if raw.len() > 8192 {
                            push("[некорректный ответ движка]", Some(ChatEnd::Text));
                            return;
                        }
                        continue;
                    };
                    if !raw.starts_with(b"HTTP/1.0 200 ") && !raw.starts_with(b"HTTP/1.1 200 ") {
                        let status = raw[..end].split(|&b| b == b'\r').next().unwrap_or_default();
                        push(
                            &format!("[ошибка движка: {}]", String::from_utf8_lossy(status)),
                            Some(ChatEnd::Text),
                        );
                        return;
                    }
                    raw.drain(..end + 4);
                    header_done = true;
                }
                let valid = match std::str::from_utf8(&raw) {
                    Ok(text) => text.len(),
                    Err(error) => error.valid_up_to(),
                };
                if valid > 0 {
                    if let Some(text) = reply.push(&String::from_utf8_lossy(&raw[..valid])) {
                        push(&text, None);
                    }
                    raw.drain(..valid);
                    received_text = true;
                }
            }
            if !header_done || (!received_text && raw.is_empty()) {
                push("[движок не вернул ответ]", Some(ChatEnd::Text));
                return;
            }
            if !raw.is_empty() {
                if let Some(text) = reply.push(&String::from_utf8_lossy(&raw)) {
                    push(&text, None);
                }
            }
            // The bridge records the request's speed right after the stream closes.
            std::thread::sleep(std::time::Duration::from_millis(200));
            if let Ok(mut stats) = STATS.lock() {
                *stats = fetch_stats();
            }
            match reply.finish() {
                ReplyEnd::Text(text) => push(&text, Some(ChatEnd::Text)),
                ReplyEnd::Model(model) => push("", Some(ChatEnd::Model(model))),
                ReplyEnd::InvalidModel(reason) => push("", Some(ChatEnd::InvalidModel(reason))),
            }
        });
    }

    fn transcript_text(talk: &[(bool, String)]) -> String {
        let mut out = String::new();
        for (user, text) in talk {
            out.push_str(if *user { "Вы\r\n" } else { "Nova\r\n" });
            let body = if text.is_empty() { "…" } else { text.trim_end() };
            out.push_str(&body.replace("\r\n", "\n").replace('\n', "\r\n"));
            out.push_str("\r\n\r\n");
        }
        out
    }

    unsafe fn show_transcript() {
        let (edit, text) = STATE.with(|s| {
            let s = s.borrow();
            (s.controls[TRANSCRIPT], transcript_text(s.talk()))
        });
        SetWindowTextW(edit, wide(&text).as_ptr());
        SendMessageW(edit, 0x0115, 7, 0); // WM_VSCROLL SB_BOTTOM
    }

    unsafe fn sync_send() {
        let (send, can) = STATE.with(|s| {
            let s = s.borrow();
            (s.controls[SEND], s.can_send() || (s.page == CHAT && s.pending.is_some()))
        });
        EnableWindow(send, i32::from(can));
        InvalidateRect(send, null(), 0);
    }

    /// MCP servers listed in the agent prompt (read once, so the prompt stays stable and cached).
    fn server_lines() -> &'static str {
        static LINES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        LINES.get_or_init(|| {
            mcp::specs()
                .iter()
                .map(|s| {
                    if s.description.is_empty() {
                        format!("- {}", s.name)
                    } else {
                        format!("- {}: {}", s.name, s.description)
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
        })
    }

    /// Folder of a chat, and whether it is a locked project.
    fn place_of(s: &State, index: usize) -> (std::path::PathBuf, bool) {
        match s.drafts.get(index).and_then(|d| d.project.clone()) {
            Some(project) => (project, true),
            None => (s.home.clone(), false),
        }
    }

    fn system_for(s: &State, index: usize) -> String {
        let (folder, sandbox) = place_of(s, index);
        agent::system_prompt(&folder, s.build, sandbox, studio_chat::SYSTEM_PROMPT, server_lines())
    }

    /// Points the composer chips at the open chat's folder.
    fn apply_place(s: &mut State) {
        let (folder, sandbox) = place_of(s, s.draft);
        s.workspace = folder;
        s.sandbox = sandbox;
    }

    fn chats_file() -> std::path::PathBuf {
        nova_dir().join("chats.json")
    }

    /// Saved chats plus a fresh empty one at the end (the open chat).
    fn load_chats() -> Vec<Draft> {
        let mut drafts = Vec::new();
        if let Some(agent::Json::Arr(items)) =
            std::fs::read_to_string(chats_file()).ok().and_then(|t| agent::parse_json(&t))
        {
            for item in items {
                let project = item
                    .get("project")
                    .and_then(|p| p.str())
                    .map(std::path::PathBuf::from)
                    .filter(|p| p.is_dir());
                let mut talk = Vec::new();
                if let Some(agent::Json::Arr(turns)) = item.get("talk") {
                    for turn in turns {
                        if let agent::Json::Arr(pair) = turn {
                            if let [agent::Json::Bool(user), agent::Json::Str(text)] = pair.as_slice() {
                                talk.push((*user, text.clone()));
                            }
                        }
                    }
                }
                let ctx = match item.get("ctx") {
                    Some(agent::Json::Num(n)) => *n as usize,
                    _ => 0,
                };
                let summary = item.get("summary").and_then(|t| t.str()).map(str::to_string);
                let base = match item.get("base") {
                    Some(agent::Json::Num(n)) => (*n as usize).min(talk.len()),
                    _ => 0,
                };
                if !talk.is_empty() {
                    drafts.push(Draft { input: String::new(), talk, meta: Vec::new(), project, ctx, summary, base });
                }
            }
        }
        drafts.truncate(MAX_CHATS - 1);
        drafts.push(Draft::default());
        drafts
    }

    fn save_chats(s: &State) {
        let items: Vec<String> = s
            .drafts
            .iter()
            .filter(|d| !d.talk.is_empty())
            .map(|d| {
                let talk: Vec<String> = d
                    .talk
                    .iter()
                    .map(|(user, text)| format!("[{user},{}]", agent::quote(text)))
                    .collect();
                let project = match &d.project {
                    Some(p) => agent::quote(&p.display().to_string()),
                    None => "null".into(),
                };
                let summary = match &d.summary {
                    Some(text) => agent::quote(text),
                    None => "null".into(),
                };
                format!(
                    "{{\"project\":{project},\"ctx\":{},\"summary\":{summary},\"base\":{},\"talk\":[{}]}}",
                    d.ctx,
                    d.base,
                    talk.join(",")
                )
            })
            .collect();
        let _ = std::fs::create_dir_all(nova_dir());
        let _ = std::fs::write(chats_file(), format!("[{}]", items.join(",\n")));
    }

    fn workspace_file() -> std::path::PathBuf {
        nova_dir().join("workspace.txt")
    }

    /// Saved folder, and whether it is a project (second line "project").
    fn load_workspace() -> (std::path::PathBuf, bool) {
        let text = std::fs::read_to_string(workspace_file()).unwrap_or_default();
        let mut lines = text.lines();
        let folder = lines
            .next()
            .map(|line| std::path::PathBuf::from(line.trim()))
            .filter(|path| path.is_dir());
        let project = folder.is_some() && lines.next().map(str::trim) == Some("project");
        let folder = folder
            .or_else(|| std::env::var_os("USERPROFILE").map(std::path::PathBuf::from))
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\"));
        (folder, project)
    }

    fn save_workspace(path: &std::path::Path, project: bool) {
        let file = workspace_file();
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let text = format!("{}{}", path.display(), if project { "\nproject" } else { "" });
        let _ = std::fs::write(file, text.as_bytes());
    }

    fn chat_request(system: &str, talk: &[(bool, String)], repair: Option<&str>) -> String {
        let mut prompt = system.to_owned();
        if let Some(reason) = repair {
            prompt.push_str("\nПредыдущая попытка построения не удалась. Исправь схему модели для последнего запроса и выведи её целиком. ");
            prompt.push_str(reason);
        }
        let mut body = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}}",
            json_string(&prompt)
        );
        // Pictures (`[image] <file>` lines from tools and attachments) are sent
        // as real images for the most recent turns that have them; older turns
        // keep only their text so the context stays small.
        const PICTURE_TURNS: usize = 2;
        const PICTURES_MAX: usize = 6;
        let with_pictures: Vec<usize> = talk
            .iter()
            .enumerate()
            .filter(|(_, (user, text))| *user && text.lines().any(|l| l.starts_with("[image] ")))
            .map(|(i, _)| i)
            .collect();
        let recent = &with_pictures[with_pictures.len().saturating_sub(PICTURE_TURNS)..];
        let mut pictures_left = PICTURES_MAX;
        for (index, (user, text)) in talk.iter().enumerate() {
            // Tool results go back as user turns in the Qwen/Hermes format.
            let content = match text.strip_prefix(agent::TOOL_MARK) {
                Some(result) => format!("<tool_response>\n{}\n</tool_response>", result.trim_end()),
                None => text.clone(),
            };
            let pictures: Vec<&str> = if recent.contains(&index) {
                content
                    .lines()
                    .filter_map(|l| l.strip_prefix("[image] "))
                    .map(str::trim)
                    .filter(|path| std::path::Path::new(path).exists())
                    .collect()
            } else {
                Vec::new()
            };
            let content_json = if pictures.is_empty() || pictures_left == 0 {
                json_string(&content)
            } else {
                let mut parts = String::from("[");
                for path in pictures.iter().take(pictures_left) {
                    parts.push_str(&format!(
                        "{{\"type\":\"image_url\",\"image_url\":{{\"url\":{}}}}},",
                        json_string(path)
                    ));
                    pictures_left -= 1;
                }
                parts.push_str(&format!("{{\"type\":\"text\",\"text\":{}}}]", json_string(&content)));
                parts
            };
            body.push_str(&format!(
                ",{{\"role\":\"{}\",\"content\":{}}}",
                if *user { "user" } else { "assistant" },
                content_json
            ));
        }
        let temperature = if repair.is_some() { "0" } else { "0.6" };
        body.push_str(&format!("],\"max_tokens\":2048,\"temperature\":{temperature}}}"));
        body
    }

    /// Compaction starts when the chat would pass this share of the context.
    const COMPACT_AT: f32 = 0.80;
    const COMPACTING: &str = "Сжимаю контекст…";
    const COMPACT_PROMPT: &str = "[Система Nova] Контекст почти заполнен. Сожми весь разговор выше в сводку, \
по которой ты продолжишь работу без потерь: цель пользователя и его просьбы; важные факты, решения и \
договорённости; пути к файлам и папкам, команды, найденные ошибки; что уже сделано; что осталось и \
какой шаг текущий. Пиши кратко, списком, на языке пользователя. Только сводка: без вызова инструментов.";

    /// What the model sees: the summary (if any) and the talk after it.
    fn model_talk(d: &Draft) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        if let Some(summary) = &d.summary {
            out.push((
                true,
                format!("[Сводка: начало разговора сжато, чтобы освободить контекст]\n{summary}"),
            ));
            out.push((false, "Понял, продолжаю с учётом сводки.".into()));
        }
        out.extend(d.talk[d.base.min(d.talk.len())..].iter().cloned());
        out
    }

    /// True when the next request would pass COMPACT_AT of the context.
    fn needs_compact(d: &Draft) -> bool {
        let max = CTX_MAX.load(std::sync::atomic::Ordering::Relaxed);
        let fresh = d.talk.last().map_or(0, |(_, text)| text.len() / 3);
        d.ctx > 0
            && (d.ctx + fresh + 2048) as f32 > COMPACT_AT * max as f32
            && d.talk.len() > d.base + 2
    }

    fn request_for(d: &Draft, system: &str, compact: bool) -> String {
        let mut talk = model_talk(d);
        if compact {
            talk.push((true, COMPACT_PROMPT.into()));
        }
        chat_request(system, &talk, None)
    }

    unsafe fn send_message(hwnd: Hwnd) {
        if STATE.with(|s| s.borrow().pending.is_some()) {
            // The send button is a stop button while Nova works.
            STOP_AGENT.store(true, std::sync::atomic::Ordering::Relaxed);
            STATE.with(|s| s.borrow_mut().working = Some("останавливаюсь после этого шага…".into()));
            InvalidateRect(hwnd, null(), 0);
            return;
        }
        STOP_AGENT.store(false, std::sync::atomic::Ordering::Relaxed);
        let started = STATE.with(|s| {
            let mut s = s.borrow_mut();
            if !s.can_send() {
                return None;
            }
            let text = s.editing.trim().to_string();
            let index = s.draft;
            let system = system_for(&s, index);
            s.drafts[index].talk.push((true, text));
            let compact = needs_compact(&s.drafts[index]);
            let body = request_for(&s.drafts[index], &system, compact);
            s.drafts[index].talk.push((false, String::new()));
            s.pending = Some(PendingChat { draft: index, retried: false, steps: 0, compacting: compact });
            if compact {
                s.compact_buf.clear();
                s.working = Some(COMPACTING.into());
            }
            s.editing.clear();
            s.scroll = 0;
            Some((body, s.controls[FOCUS]))
        });
        let Some((body, edit)) = started else {
            return;
        };
        if let Ok(mut s) = STREAM.lock() {
            *s = (String::new(), None);
        }
        SetWindowTextW(edit, wide("").as_ptr());
        STATE.with(|s| save_chats(&s.borrow()));
        ask_engine(hwnd, body);
        sync_captions();
        sync_send();
        relayout(hwnd);
        show_transcript();
        SetFocus(edit);
        kick(hwnd);
    }

    /// Result of the tool running on a worker thread.
    static TOOL_RESULT: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    /// Set by the stop button: the agent ends before its next tool call.
    static STOP_AGENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// Nova minimized itself so the agent can see and use the screen.
    static AGENT_HID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    fn on_screen(call: &agent::Call) -> bool {
        matches!(call.name.as_str(), "screen" | "click" | "type" | "key" | "scroll" | "open")
    }

    unsafe fn chat_updated(hwnd: Hwnd, status: bool) {
        if !status {
            let (text, end) = match STREAM.lock() {
                Ok(mut s) => (std::mem::take(&mut s.0), s.1.take()),
                Err(_) => (String::new(), Some(ChatEnd::Text)),
            };
            let stop = STOP_AGENT.load(std::sync::atomic::Ordering::Relaxed);
            let (visible, tool, finished, resend) = STATE.with(|s| {
                let mut s = s.borrow_mut();
                let Some(index) = s.pending.as_ref().map(|pending| pending.draft) else {
                    return (false, None, false, None);
                };
                if s.pending.as_ref().is_some_and(|p| p.compacting) {
                    // The summary streams aside; the chat keeps its typing dots.
                    s.compact_buf.push_str(&text);
                    if !matches!(&end, Some(ChatEnd::Text)) {
                        return (false, None, false, None);
                    }
                    let mut summary = std::mem::take(&mut s.compact_buf);
                    if let Some((start, _)) = agent::find_call(&summary) {
                        summary.truncate(start);
                    }
                    let summary = summary.trim().to_string();
                    let system = system_for(&s, index);
                    let d = &mut s.drafts[index];
                    // Keep the message that triggered it (user text or tool result).
                    d.base = d.talk.len().saturating_sub(2);
                    d.summary = Some(if summary.is_empty() { "(сводка не получилась)".into() } else { summary });
                    d.ctx = d.summary.as_ref().map_or(0, |t| t.len() / 3);
                    let mut view = model_talk(d);
                    view.pop(); // the empty reply placeholder
                    let body = chat_request(&system, &view, None);
                    if let Some(pending) = s.pending.as_mut() {
                        pending.compacting = false;
                    }
                    s.working = None;
                    return (s.page == CHAT && index == s.draft, None, false, Some(body));
                }
                if let Some((false, reply)) = s.drafts[index].talk.last_mut() {
                    reply.push_str(&text);
                }
                let mut tool = None;
                let mut finished = false;
                if matches!(&end, Some(ChatEnd::Text)) {
                    s.drafts[index].ctx = USED.load(std::sync::atomic::Ordering::Relaxed);
                    let steps = s.pending.as_ref().map_or(0, |p| p.steps);
                    let call = match s.drafts[index].talk.last_mut() {
                        Some((false, reply)) => agent::find_call(reply).and_then(|(_, end)| {
                            let parsed = agent::parse_call(reply);
                            // Anything written after the call is a guess at its result.
                            reply.truncate(end);
                            parsed
                        }),
                        _ => None,
                    };
                    match call {
                        Some(call) if !stop && steps < agent::MAX_STEPS => {
                            if let Some(pending) = s.pending.as_mut() {
                                pending.steps += 1;
                            }
                            tool = Some(call);
                        }
                        _ => {
                            s.pending = None;
                            s.working = None;
                            finished = true;
                            let stats = STATS.lock().ok().and_then(|mut stats| stats.take());
                            let draft = &mut s.drafts[index];
                            if let (Some(stats), Some(last)) = (stats, draft.talk.len().checked_sub(1)) {
                                draft.meta.retain(|(at, _)| *at != last);
                                draft.meta.push((last, stats));
                            }
                        }
                    }
                }
                (s.page == CHAT && index == s.draft, tool, finished, None)
            });
            if let Some(body) = resend {
                STATE.with(|s| save_chats(&s.borrow()));
                if let Ok(mut stream) = STREAM.lock() {
                    *stream = (String::new(), None);
                }
                ask_engine(hwnd, body);
                show_transcript();
                kick(hwnd);
                InvalidateRect(hwnd, null(), 0);
                return;
            }
            if visible && (!text.is_empty() || end.is_some()) {
                show_transcript();
            }
            if finished {
                STATE.with(|s| save_chats(&s.borrow()));
                STOP_AGENT.store(false, std::sync::atomic::Ordering::Relaxed);
                if AGENT_HID.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    // Back in front with the answer (or the agent's question).
                    ShowWindow(hwnd, 9);
                    SetForegroundWindow(hwnd);
                }
            }
            if let Some(call) = tool {
                begin_tool(hwnd, call);
                sync_send();
                InvalidateRect(hwnd, null(), 0);
                return;
            }
            match end {
                Some(ChatEnd::Model(model)) => begin_chat_model(hwnd, model),
                Some(ChatEnd::InvalidModel(reason)) => {
                    if !retry_chat_model(hwnd, reason) {
                        finish_chat_model(hwnd, Err(reason.into()));
                    }
                }
                Some(ChatEnd::Text) => {}
                None => {
                    // Streaming text: repaint the transcript and keep the dots moving.
                    kick(hwnd);
                    InvalidateRect(hwnd, null(), 0);
                    return;
                }
            }
        }
        sync_send();
        if status {
            // The engine button appears or hides with the engine state.
            sync_captions();
            relayout(hwnd);
            kick(hwnd);
        }
        InvalidateRect(hwnd, null(), 0);
    }

    unsafe fn begin_tool(hwnd: Hwnd, call: Result<agent::Call, String>) {
        let (workspace, write, sandbox) = STATE.with(|s| {
            let s = s.borrow();
            let index = s.pending.as_ref().map_or(s.draft, |p| p.draft);
            let (folder, sandbox) = place_of(&s, index);
            (folder, s.build, sandbox)
        });
        let call = match call {
            Ok(call) => call,
            Err(error) => {
                finish_tool(hwnd, format!("error: {error}"));
                return;
            }
        };
        // No Yes/No dialogs: in Работа the agent acts on its own (the user
        // asked for that). План stays read-only, and projects stay locked.
        let hide = on_screen(&call) && !sandbox && (write || !call.writes()) && IsIconic(hwnd) == 0;
        if hide {
            // Out of the way, so screenshots and clicks reach the other windows.
            AGENT_HID.store(true, std::sync::atomic::Ordering::Relaxed);
            ShowWindow(hwnd, 6);
        }
        STATE.with(|s| s.borrow_mut().working = Some(call.label()));
        kick(hwnd);
        InvalidateRect(hwnd, null(), 0);
        std::thread::spawn(move || {
            if hide {
                std::thread::sleep(std::time::Duration::from_millis(450));
            }
            let result = agent::execute(&call, &workspace, write, sandbox);
            if let Ok(mut slot) = TOOL_RESULT.lock() {
                *slot = Some(result);
            }
            PostMessageW(hwnd, CHAT_UPDATED, 2, 0);
        });
    }

    unsafe fn tool_done(hwnd: Hwnd) {
        let result = TOOL_RESULT.lock().ok().and_then(|mut r| r.take());
        if let Some(result) = result {
            finish_tool(hwnd, result);
        }
    }

    /// Adds a tool result to the transcript and lets the model continue.
    unsafe fn finish_tool(hwnd: Hwnd, result: String) {
        let body = STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.working = None;
            let index = s.pending.as_ref()?.draft;
            let system = system_for(&s, index);
            s.drafts[index].talk.push((true, format!("{}{}", agent::TOOL_MARK, result)));
            let compact = needs_compact(&s.drafts[index]);
            let body = request_for(&s.drafts[index], &system, compact);
            s.drafts[index].talk.push((false, String::new()));
            if compact {
                if let Some(pending) = s.pending.as_mut() {
                    pending.compacting = true;
                }
                s.compact_buf.clear();
                s.working = Some(COMPACTING.into());
            }
            Some(body)
        });
        if let Some(body) = body {
            if let Ok(mut stream) = STREAM.lock() {
                *stream = (String::new(), None);
            }
            ask_engine(hwnd, body);
        }
        show_transcript();
        kick(hwnd);
        InvalidateRect(hwnd, null(), 0);
    }

    thread_local! { static STATE: RefCell<State> = RefCell::new(State::default()); }

    use std::{ffi::c_void, time::Instant};

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcessId() -> u32;
        fn GetLastError() -> u32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    fn color(v: u32) -> u32 {
        ((v & 255) << 16) | (v & 0xFF00) | ((v >> 16) & 255)
    }

    /// Blend two 0xRRGGBB colors; `t` = 0 gives `a`, 1 gives `b`.
    fn mix(a: u32, b: u32, t: f32) -> u32 {
        let t = t.clamp(0.0, 1.0);
        let channel = |shift: u32| {
            let x = ((a >> shift) & 255) as f32;
            let y = ((b >> shift) & 255) as f32;
            ((x + (y - x) * t).round() as u32) << shift
        };
        channel(16) | channel(8) | channel(0)
    }

    fn ease_out(t: f32) -> f32 {
        1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
    }

    fn ease_in_out(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        if t < 0.5 {
            4.0 * t * t * t
        } else {
            1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
        }
    }

    fn ease_back(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0) - 1.0;
        1.0 + 2.70158 * t * t * t + 1.70158 * t * t
    }

    fn inflate(r: Rect, n: i32) -> Rect {
        Rect {
            l: r.l - n,
            t: r.t - n,
            r: r.r + n,
            b: r.b + n,
        }
    }

    fn scale(n: i32, dpi: i32) -> i32 {
        (n * dpi + 48) / 96
    }

    fn scaled(r: Rect, dpi: i32) -> Rect {
        Rect {
            l: scale(r.l, dpi),
            t: scale(r.t, dpi),
            r: scale(r.r, dpi),
            b: scale(r.b, dpi),
        }
    }

    fn control_rect(r: Rect, inset: i32) -> Rect {
        rect(
            r.l + inset,
            r.t + inset,
            r.r - r.l - 2 * inset,
            r.b - r.t - 2 * inset,
        )
    }

    #[derive(Clone, Copy)]
    struct Layout {
        w: i32,
        h: i32,
        side: i32,
        x: i32,
        width: i32,
        composer: Rect,
        view: Rect,
        panel: Rect,
    }

    impl Layout {
        fn new(w: i32, h: i32) -> Self {
            let side = if w >= 1000 { 248 } else { 204 };
            let room = w - side;
            let width = (room - 64).clamp(440, 980);
            let x = side + (room - width) / 2;
            let chat_w = width.min(760);
            // A new chat shows the composer mid-screen under the greeting; once
            // messages exist it docks at the bottom.
            let composer_y = if CENTERED.with(|c| c.get()) {
                (HEADER_HEIGHT + (h - FOOTER_HEIGHT - HEADER_HEIGHT) * 2 / 5).max(HEADER_HEIGHT + 130)
            } else {
                h - FOOTER_HEIGHT - 20 - COMPOSER_HEIGHT
            };
            let composer = rect(
                x + (width - chat_w) / 2,
                composer_y,
                chat_w,
                COMPOSER_HEIGHT,
            );
            let panel_w = if room >= 780 { 286 } else { 235 };
            let panel = rect(
                side,
                HEADER_HEIGHT,
                panel_w,
                h - HEADER_HEIGHT - FOOTER_HEIGHT,
            );
            let view = rect(
                panel.r,
                HEADER_HEIGHT,
                w - panel.r,
                h - HEADER_HEIGHT - FOOTER_HEIGHT,
            );
            Self {
                w,
                h,
                side,
                x,
                width,
                composer,
                view,
                panel,
            }
        }

        fn footer(self) -> i32 {
            self.h - FOOTER_HEIGHT
        }

        /// Top of the greeting on an empty chat.
        fn chat_start(self) -> i32 {
            self.composer.t - 96
        }

        /// Area repainted by the breathing logo on the empty chat.
        fn hero(self) -> Rect {
            let c = self.composer;
            let cx = (c.l + c.r) / 2;
            rect(cx - 260, self.chat_start() - 40, 520, 130)
        }

        /// Scrolling message column above the composer.
        fn messages(self) -> Rect {
            let c = self.composer;
            rect(c.l - 24, HEADER_HEIGHT, c.r - c.l + 48, c.t - HEADER_HEIGHT - 6)
        }

        fn status_pill(self) -> Rect {
            rect(self.w - 270, 16, 200, 32)
        }

        fn viewport(self) -> Rect {
            let v = self.view;
            rect(v.l + 1, v.t + 55, v.r - v.l - 1, v.b - v.t - 208)
        }
    }

    unsafe fn window_layout(hwnd: Hwnd, dpi: i32) -> Layout {
        let mut r = Rect::default();
        GetClientRect(hwnd, &mut r);
        Layout::new(r.r * 96 / dpi, r.b * 96 / dpi)
    }

    struct Canvas {
        dc: Hdc,
        dpi: i32,
        fonts: [Handle; NFONTS],
        theme: Palette,
    }

    impl Canvas {
        fn f(&self) -> f32 {
            self.dpi as f32 / 96.0
        }

        fn bounds(&self, r: Rect) -> [f32; 4] {
            let f = self.f();
            [
                r.l as f32 * f,
                r.t as f32 * f,
                (r.r - r.l) as f32 * f,
                (r.b - r.t) as f32 * f,
            ]
        }

        fn at(&self, x: f32, y: f32) -> (f32, f32) {
            (x * self.f(), y * self.f())
        }

        unsafe fn alpha(&self, r: Rect, value: u32, alpha: f32, radius: i32) {
            let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            if a > 0 {
                art::rounded_alpha(self.dc, self.bounds(r), radius as f32 * self.f(), value, a);
            }
        }

        unsafe fn gradient(&self, r: Rect, radius: i32, from: u32, to: u32) {
            art::rounded_gradient(self.dc, self.bounds(r), radius as f32 * self.f(), from, to);
        }

        /// Soft layered drop shadow; `lift` 0..1 deepens it.
        unsafe fn shadow(&self, r: Rect, radius: i32, lift: f32) {
            let p = self.theme;
            let base = if p.dark { 0.22 } else { 0.05 };
            for (spread, dy, weight) in [(0, 1, 1.0), (2, 3, 0.6), (5, 6 + (4.0 * lift) as i32, 0.35)] {
                let s = rect(
                    r.l - spread,
                    r.t - spread + dy,
                    r.r - r.l + 2 * spread,
                    r.b - r.t + 2 * spread,
                );
                self.alpha(s, p.shadow, (base + 0.05 * lift) * weight, radius + spread);
            }
        }

        unsafe fn glow(&self, x: f32, y: f32, radius: f32, value: u32, strength: f32) {
            art::glow(self.dc, self.at(x, y), radius * self.f(), value, strength);
        }

        unsafe fn star(&self, x: f32, y: f32, radius: f32, from: u32, to: u32, rotation: f32) {
            art::star(self.dc, self.at(x, y), radius * self.f(), from, to, rotation);
        }

        unsafe fn arc(&self, x: f32, y: f32, radius: f32, start: f32, sweep: f32, value: u32) {
            art::arc(
                self.dc,
                self.at(x, y),
                radius * self.f(),
                start,
                sweep,
                value,
                2.0 * self.f(),
            );
        }

        unsafe fn dot(&self, x: f32, y: f32, radius: f32, value: u32, alpha: f32) {
            let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            art::circle(self.dc, self.at(x, y), radius * self.f(), value, a);
        }

        unsafe fn ring(&self, x: f32, y: f32, radius: f32, value: u32, alpha: f32) {
            let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            art::ring(self.dc, self.at(x, y), radius * self.f(), value, a, 1.5 * self.f());
        }

        /// Gradient badge holding the Nova sparkle.
        unsafe fn logo(&self, r: Rect, radius: i32) {
            let p = self.theme;
            self.gradient(r, radius, p.primary, p.accent2);
            let size = (r.r - r.l) as f32;
            self.star(
                (r.l + r.r) as f32 / 2.0 - size * 0.04,
                (r.t + r.b) as f32 / 2.0 + size * 0.04,
                size * 0.30,
                0xFFFFFF,
                0xE6E2FF,
                0.0,
            );
        }

        /// Icon on a tinted rounded square.
        unsafe fn badge(&self, r: Rect, glyph: Icon, size: i32) {
            self.rounded(r, self.theme.tint, 10);
            self.icon(glyph, r, size, self.theme.accent);
        }

        /// Keyboard key chip; returns the x after it.
        unsafe fn keycap(&self, x: i32, y: i32, label: &str) -> i32 {
            let w = 10 + 7 * label.chars().count() as i32;
            let r = rect(x, y, w, 18);
            self.box_(r, self.theme.panel, 5);
            self.center(0, self.theme.muted, r, label);
            x + w
        }
        unsafe fn solid(&self, r: Rect, value: u32) {
            let brush = CreateSolidBrush(color(value));
            if brush != 0 {
                FillRect(self.dc, &scaled(r, self.dpi), brush);
                DeleteObject(brush);
            }
        }

        unsafe fn rounded_shape(&self, r: Rect, value: u32, radius: i32, stroke: Option<f32>) {
            let dpi = self.dpi as f32 / 96.0;
            let bounds = [
                r.l as f32,
                r.t as f32,
                (r.r - r.l) as f32,
                (r.b - r.t) as f32,
            ]
            .map(|n| n * dpi);
            art::rounded(
                self.dc,
                bounds,
                radius as f32 * dpi,
                value,
                stroke.map(|n| n * dpi),
            );
        }

        unsafe fn rounded(&self, r: Rect, value: u32, radius: i32) {
            self.rounded_shape(r, value, radius, None);
        }

        unsafe fn box_(&self, r: Rect, value: u32, radius: i32) {
            self.rounded(r, value, radius);
            self.rounded_shape(control_rect(r, 1), self.theme.border, radius - 1, Some(1.0));
        }

        unsafe fn text(&self, font: usize, value: u32, r: Rect, text: &str, align: u32) {
            let mut r = scaled(r, self.dpi);
            let text = wide(text);
            let old = if self.fonts[font] == 0 {
                0
            } else {
                SelectObject(self.dc, self.fonts[font])
            };
            SetBkMode(self.dc, 1);
            SetTextColor(self.dc, color(value));
            DrawTextW(
                self.dc,
                text.as_ptr(),
                (text.len() - 1) as i32,
                &mut r,
                align | 0x800,
            );
            if old != 0 {
                SelectObject(self.dc, old);
            }
        }

        /// Wrapped size of `text` in `font` within `width` (logical px).
        unsafe fn measure(&self, font: usize, text: &str, width: i32) -> (i32, i32) {
            if text.is_empty() {
                return (0, 0);
            }
            let mut r = rect(0, 0, scale(width, self.dpi), 0);
            let text = wide(text);
            let old = if self.fonts[font] == 0 {
                0
            } else {
                SelectObject(self.dc, self.fonts[font])
            };
            // DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX | DT_EXPANDTABS | DT_EDITCONTROL
            DrawTextW(self.dc, text.as_ptr(), (text.len() - 1) as i32, &mut r, 0x400 | 0x10 | 0x800 | 0x40 | 0x2000);
            if old != 0 {
                SelectObject(self.dc, old);
            }
            let back = |n: i32| (n * 96 + self.dpi - 1) / self.dpi;
            (back(r.r - r.l), back(r.b - r.t))
        }

        /// Draws wrapped text at the top-left of `r`.
        unsafe fn wrapped(&self, font: usize, value: u32, r: Rect, text: &str) {
            self.text(font, value, r, text, 0x10 | 0x40 | 0x2000);
        }

        unsafe fn row(&self, font: usize, value: u32, r: Rect, text: &str) {
            self.text(font, value, r, text, 0x8024);
        }

        unsafe fn center(&self, font: usize, value: u32, r: Rect, text: &str) {
            self.text(font, value, r, text, 0x8025);
        }

        unsafe fn focus_ring(&self, r: Rect, value: u32) {
            self.rounded_shape(control_rect(r, 2), value, 9, Some(1.6));
        }

        unsafe fn rule(&self, x: i32, y: i32, w: i32) {
            self.solid(rect(x, y, w, 1), self.theme.border);
        }

        unsafe fn icon(&self, glyph: Icon, r: Rect, size: i32, value: u32) {
            let factor = self.dpi as f32 / 96.0;
            let center = (
                (r.l + r.r) as f32 * factor / 2.0,
                (r.t + r.b) as f32 * factor / 2.0,
            );
            glyph.draw(self.dc, center, size as f32 * factor, value);
        }

        unsafe fn path(&self, points: &[(f32, f32)], stroke: u32, fill: Option<u32>) {
            let points: Vec<Point> = points
                .iter()
                .map(|&(x, y)| Point {
                    x: (x * self.dpi as f32 / 96.0).round() as i32,
                    y: (y * self.dpi as f32 / 96.0).round() as i32,
                })
                .collect();
            let pen = CreatePen(0, scale(1, self.dpi).max(1), color(stroke));
            if pen == 0 {
                return;
            }
            let old_pen = SelectObject(self.dc, pen);
            if let Some(value) = fill {
                let brush = CreateSolidBrush(color(value));
                if brush != 0 {
                    let old_brush = SelectObject(self.dc, brush);
                    Polygon(self.dc, points.as_ptr(), points.len() as i32);
                    SelectObject(self.dc, old_brush);
                    DeleteObject(brush);
                }
            } else {
                Polyline(self.dc, points.as_ptr(), points.len() as i32);
            }
            SelectObject(self.dc, old_pen);
            DeleteObject(pen);
        }
    }

    fn draft_title(text: &str, index: usize) -> String {
        match text.lines().map(str::trim).find(|line| !line.is_empty()) {
            Some(line) => line.chars().take(54).collect(),
            None => if index == 0 { "Новый чат".into() } else { format!("Новый чат {}", index + 1) },
        }
    }

    /// Bottom row of the composer: (engine chip, attach, folder, mode).
    fn composer_row(c: Rect) -> (Rect, Rect, Rect, Rect) {
        let width = c.r - c.l;
        let chip_w = (width - 366).clamp(100, 220);
        let y = c.b - 42;
        let chip = rect(c.l + 12, y, chip_w, 30);
        let attach = rect(chip.r + 8, y, 32, 30);
        let folder = rect(attach.r + 8, y, 150, 30);
        let mode = rect(folder.r + 8, y, 92, 30);
        (chip, attach, folder, mode)
    }

    fn placements(
        g: Layout,
        page: usize,
        count: usize,
        empty: bool,
        talk: bool,
        shape: Option<Shape>,
    ) -> [Option<Rect>; COUNT] {
        let c = g.composer;
        let p = g.panel;
        let v = g.view;
        let mut r = [None; COUNT];
        for (i, id) in [CHAT, STUDIO, MONITOR, SETTINGS].into_iter().enumerate() {
            r[id] = Some(rect(12, g.footer() - 160 + i as i32 * 38, g.side - 24, 34));
        }
        r[MODELS] = Some(rect(12, g.footer() - 228, g.side - 24, 58));
        r[NEW] = Some(rect(16, 76, g.side - 32, 40));
        r[THEME] = Some(rect(g.w - 56, 16, 32, 32));
        let _ = count;
        match page {
            CHAT => {
                let row_w = (c.r - c.l).min(580);
                let start_x = c.l + (c.r - c.l - row_w) / 2;
                if empty && !talk {
                    let card_w = (row_w - 12) / 2;
                    let y = c.b + 18;
                    r[START_PLAN] = Some(rect(start_x, y, card_w, 64));
                    r[START_CODE] = Some(rect(start_x + card_w + 12, y, card_w, 64));
                }
                r[MODEL_TOP] = Some(rect(g.w - 262, 16, 196, 32));
                r[FOCUS] = Some(rect(c.l + 18, c.t + 14, c.r - c.l - 36, c.b - c.t - 64));
                r[SEND] = Some(rect(c.r - 48, c.b - 44, 34, 34));
                let row = composer_row(c);
                r[ATTACH] = Some(row.1);
                if matches!(ENGINE.load(std::sync::atomic::Ordering::Relaxed), 0 | 3) {
                    r[START_ENGINE] = Some(rect(row.2.l, row.2.t, 168, 30));
                } else {
                    r[FOLDER] = Some(row.2);
                    r[MODE_CHIP] = Some(row.3);
                }
            }
            MONITOR => r[REFRESH] = Some(rect(g.x + g.width - 156, 92, 156, 36)),
            SETTINGS => {
                r[MODE] = Some(rect(g.x + g.width - 230, 188, 208, 36));
                r[FONT] = Some(rect(g.x + g.width - 230, 280, 208, 36));
            }
            STUDIO => {
                let left = p.l + 18;
                let usable = p.r - left - 18;
                let col = (usable + 8) / 3;
                r[ROTATE] = Some(rect(v.r - 120, v.t + 12, 100, 31));
                for (i, slot) in r[SHAPE_BOX..=SHAPE_CONE].iter_mut().enumerate() {
                    *slot = Some(rect(left + i as i32 * col, p.t + 88, col - 8, 41));
                }
                if let Some(shape) = shape {
                    for (i, label) in shape.fields().into_iter().enumerate() {
                        if label.is_some() {
                            let column = match (shape, i) {
                                (Shape::Cylinder, 2) => 1,
                                _ => i as i32,
                            };
                            r[DIM + i] = Some(rect(left + 8 + column * col, p.t + 181, col - 23, 23));
                        }
                    }
                    r[BUILD_PART] = Some(rect(left, p.t + 223, usable, 35));
                }
                r[NOTES] = Some(rect(left + 8, p.t + 306, usable - 16, 43));
                r[INSPECT] = Some(rect(left, p.t + 394, usable, 32));
                for (i, slot) in r[STL..=GLB].iter_mut().enumerate() {
                    *slot = Some(rect(left + i as i32 * col, p.t + 434, col - 8, 32));
                }
                r[HISTORY] = Some(rect(v.l + 16, v.b - 121, v.r - v.l - 32, 105));
            }
            _ => {}
        }
        r
    }

    unsafe fn relayout(hwnd: Hwnd) {
        let (page, dpi, controls, count, empty, talk, shape) = STATE.with(|s| {
            let s = s.borrow();
            (
                s.page,
                s.dpi,
                s.controls,
                s.drafts.len(),
                s.empty_chat(),
                !s.talk().is_empty(),
                (!s.studio.model_view).then_some(s.studio.shape),
            )
        });
        CENTERED.with(|c| c.set(!talk));
        let g = window_layout(hwnd, dpi);
        // Keep the last meaningful layout during minimization.
        if g.w < 700 || g.h < 570 {
            return;
        }
        let bounds = placements(g, page, count, empty, talk, shape);
        for (&control, bounds) in controls.iter().zip(bounds) {
            if let Some(bounds) = bounds {
                let b = scaled(bounds, dpi);
                MoveWindow(control, b.l, b.t, b.r - b.l, b.b - b.t, 0);
                ShowWindow(control, 5);
            } else {
                ShowWindow(control, 0);
            }
        }
        // Native EDIT controls retain a cached background and text drawing area.
        // Include erase and children when switching pages or palettes.
        RedrawWindow(hwnd, null(), 0, 0x0001 | 0x0004 | 0x0080);
    }

    unsafe fn render(hwnd: Hwnd, dc: Hdc) {
        STATE.with(|state| {
            let s = state.borrow();
            let c = Canvas {
                dc,
                dpi: s.dpi,
                fonts: s.fonts,
                theme: s.theme,
            };
            let g = window_layout(hwnd, s.dpi);
            let p = c.theme;
            c.solid(rect(0, 0, g.w + 1, g.h + 1), p.bg);
            if g.w < 700 || g.h < 570 {
                return;
            }

            // Sidebar: brand, drafts heading, divider above the model card.
            c.solid(rect(0, 0, g.side, g.h), p.nav);
            c.solid(rect(g.side - 1, 0, 1, g.h), p.border);
            c.logo(rect(18, 17, 34, 34), 10);
            c.row(9, p.ink, rect(62, 13, g.side - 76, 24), "Nova");
            c.row(0, p.muted, rect(62, 35, g.side - 76, 18), "Локальный ассистент");
            draw_side(&c, &s, g.side, g.footer() - 250);
            c.solid(rect(16, g.footer() - 242, g.side - 32, 1), p.border);

            // Header: page badge and title on the canvas colour.
            let bar_x = g.side + 24;
            let name = if s.page == CHAT {
                s.draft_title(s.draft)
            } else {
                PAGES[s.page].into()
            };
            c.badge(rect(bar_x, 16, 32, 32), SYMBOLS[s.page], 18);
            c.row(
                9,
                p.ink,
                rect(bar_x + 44, 0, g.w - bar_x - 330, HEADER_HEIGHT),
                &name,
            );
            c.solid(
                rect(g.side, HEADER_HEIGHT - 1, g.w - g.side, 1),
                mix(p.bg, p.border, 0.8),
            );
            if s.page == STUDIO {
                let st = g.status_pill();
                let ready = s.studio.ready;
                c.box_(st, if ready { p.tint } else { p.panel }, 16);
                let cx = st.l as f32 + 18.0;
                let cy = (st.t + st.b) as f32 / 2.0;
                let working =
                    s.studio.busy.is_some() || (!ready && s.studio.worker.is_some());
                if working && s.anim.enabled {
                    c.ring(cx, cy, 6.0, p.muted, 0.35);
                    c.arc(cx, cy, 6.0, (s.anim.phase * 420.0) % 360.0, 110.0, p.accent);
                } else {
                    let led = if ready { p.accent } else { p.muted };
                    if ready {
                        c.dot(cx, cy, 7.0, led, 0.22);
                    }
                    c.dot(cx, cy, 3.5, led, 1.0);
                }
                c.row(
                    11,
                    if ready { p.accent } else { p.muted },
                    rect(st.l + 32, st.t, st.r - st.l - 40, st.b - st.t),
                    s.studio.status(),
                );
            }

            // Footer: product name and keyboard hints as key caps.
            c.solid(rect(0, g.footer(), g.w, FOOTER_HEIGHT), p.nav);
            c.rule(0, g.footer(), g.w);
            c.row(
                0,
                p.muted,
                rect(22, g.footer(), g.side - 32, FOOTER_HEIGHT),
                "Nova Desktop · 0.1",
            );
            let ky = g.footer() + 6;
            if s.page == STUDIO {
                c.row(
                    0,
                    p.muted,
                    rect(g.side + 24, g.footer(), g.w - g.side - 48, FOOTER_HEIGHT),
                    "Forma 0.4.5  ·  размеры в миллиметрах",
                );
            } else {
                let mut x = c.keycap(g.side + 24, ky, "F1–F5") + 7;
                c.row(0, p.muted, rect(x, g.footer(), 70, FOOTER_HEIGHT), "разделы");
                x += 74;
                x = c.keycap(x, ky, "Ctrl+N") + 7;
                c.row(0, p.muted, rect(x, g.footer(), 80, FOOTER_HEIGHT), "новый чат");
            }
            let fy = (g.footer() + FOOTER_HEIGHT / 2) as f32;
            let status = engine_label(s.pending.is_some());
            let status_ink = if ENGINE.load(std::sync::atomic::Ordering::Relaxed) == 2 {
                p.accent
            } else {
                p.muted
            };
            c.dot((g.w - 180) as f32, fy, 3.0, status_ink, 0.9);
            c.row(
                0,
                p.muted,
                rect(g.w - 170, g.footer(), 154, FOOTER_HEIGHT),
                status,
            );

            match s.page {
                CHAT => draw_chat(&c, g, &s),
                MODELS => draw_models(&c, g),
                STUDIO => draw_studio(&c, g, &s.studio, s.anim.mesh),
                MONITOR => draw_monitor(&c, g, s.memory.as_ref(), s.anim.monitor),
                SETTINGS => draw_settings(&c, g),
                _ => {}
            }
        });
    }

    unsafe fn heading(c: &Canvas, g: Layout, title: &str, subtitle: &str) {
        c.row(3, c.theme.ink, rect(g.x, 86, g.width - 180, 34), title);
        c.row(1, c.theme.muted, rect(g.x, 120, g.width - 180, 22), subtitle);
    }

    #[repr(C)]
    #[derive(Default)]
    struct SystemTime {
        year: u16,
        month: u16,
        weekday: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        millis: u16,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLocalTime(out: *mut SystemTime);
    }

    fn greeting() -> &'static str {
        let mut now = SystemTime::default();
        unsafe { GetLocalTime(&mut now) };
        match now.hour {
            5..=11 => "Доброе утро",
            12..=17 => "Добрый день",
            18..=22 => "Добрый вечер",
            _ => "Доброй ночи",
        }
    }

    /// A reply split into prose and fenced code: (is_code, language, text).
    fn segments(text: &str) -> Vec<(bool, String, String)> {
        let mut out = Vec::new();
        let mut code = false;
        let mut lang = String::new();
        let mut buf = String::new();
        let flush = |out: &mut Vec<(bool, String, String)>, code: bool, lang: &str, buf: &mut String| {
            let body = if code {
                buf.trim_end_matches(['\r', '\n']).to_string()
            } else {
                buf.trim_matches(['\r', '\n', ' ']).to_string()
            };
            if !body.is_empty() || code {
                out.push((code, lang.to_string(), body));
            }
            buf.clear();
        };
        for line in text.split('\n') {
            let line = line.trim_end_matches('\r');
            if let Some(rest) = line.trim_start().strip_prefix("```") {
                flush(&mut out, code, &lang, &mut buf);
                code = !code;
                lang = if code { rest.trim().to_string() } else { String::new() };
                continue;
            }
            if code {
                buf.push_str(line);
            } else {
                // Light markdown cleanup: headings and bold markers read as plain text.
                let trimmed = line.trim_start();
                let line = if trimmed.starts_with('#') {
                    trimmed.trim_start_matches('#').trim_start().to_string()
                } else {
                    line.replace("**", "")
                };
                buf.push_str(&line);
            }
            buf.push_str("\r\n");
        }
        flush(&mut out, code, &lang, &mut buf);
        out
    }

    thread_local! {
        /// Preview pictures already loaded: path -> (HBITMAP, width, height).
        static THUMBS: RefCell<std::collections::HashMap<String, (Handle, i32, i32)>> =
            RefCell::new(std::collections::HashMap::new());
    }

    #[repr(C)]
    struct BitmapInfo {
        kind: i32,
        width: i32,
        height: i32,
        stride: i32,
        planes: u16,
        bits: u16,
        data: *mut c_void,
    }

    #[link(name = "user32")]
    extern "system" {
        fn LoadImageW(instance: Handle, name: *const u16, kind: u32, w: i32, h: i32, flags: u32) -> Handle;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn GetObjectW(object: Handle, size: i32, out: *mut c_void) -> i32;
        fn SetStretchBltMode(dc: Hdc, mode: i32) -> i32;
        fn StretchBlt(dst: Hdc, x: i32, y: i32, w: i32, h: i32, src: Hdc, sx: i32, sy: i32, sw: i32, sh: i32, rop: u32) -> i32;
    }

    unsafe fn thumb(path: &str) -> Option<(Handle, i32, i32)> {
        THUMBS.with(|cache| {
            if let Some(&found) = cache.borrow().get(path) {
                return Some(found);
            }
            // IMAGE_BITMAP, LR_LOADFROMFILE | LR_CREATEDIBSECTION
            let bitmap = LoadImageW(0, wide(path).as_ptr(), 0, 0, 0, 0x10 | 0x2000);
            if bitmap == 0 {
                return None;
            }
            let mut info: BitmapInfo = zeroed();
            GetObjectW(bitmap, size_of::<BitmapInfo>() as i32, (&mut info as *mut BitmapInfo).cast());
            let entry = (bitmap, info.width, info.height.abs());
            cache.borrow_mut().insert(path.to_string(), entry);
            Some(entry)
        })
    }

    /// Draws a preview picture scaled into `r` (logical px).
    unsafe fn picture(c: &Canvas, r: Rect, bitmap: Handle, bw: i32, bh: i32) {
        let dst = scaled(r, c.dpi);
        let source = CreateCompatibleDC(c.dc);
        if source == 0 {
            return;
        }
        let old = SelectObject(source, bitmap);
        SetStretchBltMode(c.dc, 4); // HALFTONE
        StretchBlt(c.dc, dst.l, dst.t, dst.r - dst.l, dst.b - dst.t, source, 0, 0, bw, bh, 0x00CC_0020);
        SelectObject(source, old);
        DeleteDC(source);
    }

    fn tool_icon(name: &str) -> Icon {
        match name {
            "screen" | "click" | "type" | "key" | "scroll" | "wait" => Icon::Activity,
            "open" => Icon::ChevronRight,
            "run" => Icon::Code,
            "mcp" | "mcp_tools" => Icon::Cpu,
            "write_file" | "edit_file" => Icon::Draft,
            _ => Icon::Library,
        }
    }

    /// Agent step: "read_file · src/main.rs" as a small pill.
    unsafe fn call_card(c: &Canvas, x: i32, y: i32, w: i32, call: &str, draw: bool) -> i32 {
        let p = c.theme;
        let (name, label) = match agent::parse_call(call) {
            Some(Ok(call)) => (call.name.clone(), call.label()),
            _ => ("?".into(), "неверный вызов инструмента".into()),
        };
        let (tw, _) = c.measure(0, &label, w - 60);
        let card = rect(x, y, (tw + 46).min(w), 28);
        if draw {
            c.rounded(card, mix(p.bg, p.active, 0.8), 14);
            c.icon(tool_icon(&name), rect(card.l + 8, y, 18, 28), 14, p.accent);
            c.row(0, p.ink, rect(card.l + 30, y, card.r - card.l - 36, 28), &label);
        }
        card.b - y
    }

    /// A tool result under the step: preview pictures and the first lines of text.
    unsafe fn result_card(c: &Canvas, x: i32, y: i32, w: i32, result: &str, draw: bool) -> i32 {
        let p = c.theme;
        let mut yy = y;
        let mut lines = Vec::new();
        for line in result.lines() {
            if let Some(path) = line.strip_prefix("[image] ") {
                if let Some((bitmap, bw, bh)) = thumb(path.trim()) {
                    let max_w = w.min(440);
                    let scale = (max_w as f32 / bw.max(1) as f32).min(250.0 / bh.max(1) as f32);
                    let (iw, ih) = ((bw as f32 * scale) as i32, (bh as f32 * scale) as i32);
                    let frame = rect(x, yy, iw, ih);
                    if draw {
                        c.shadow(frame, 10, 0.3);
                        picture(c, frame, bitmap, bw, bh);
                        c.rounded_shape(frame, p.border, 2, Some(1.0));
                    }
                    yy += ih + 8;
                }
            } else if !line.trim().is_empty() {
                lines.push(line);
            }
        }
        if lines.is_empty() {
            return yy - y;
        }
        let shown = lines.len().min(5);
        let mut text = lines[..shown]
            .iter()
            .map(|l| l.chars().take(140).collect::<String>())
            .collect::<Vec<_>>()
            .join("\r\n");
        if lines.len() > shown {
            text.push_str(&format!("\r\n… ещё {} строк", lines.len() - shown));
        }
        let error = result.trim_start().starts_with("error");
        let (_, th) = c.measure(8, &text, w - 24);
        let card = rect(x, yy, w, th + 16);
        if draw {
            let fill = if error { mix(p.bg, 0xD9534F, 0.10) } else { mix(p.bg, p.active, 0.45) };
            c.rounded(card, fill, 10);
            c.wrapped(8, if error { 0xC0443F } else { p.muted }, rect(x + 12, yy + 8, w - 24, th + 4), &text);
        }
        card.b - y
    }

    /// Lays out (and with `draw`, paints) the transcript from `top`; returns its height.
    unsafe fn layout_talk(c: &Canvas, s: &State, col: Rect, top: i32, draw: bool) -> i32 {
        let p = c.theme;
        let body = if s.large { 5 } else { 1 };
        let width = col.r - col.l;
        let talk = s.talk();
        let meta = &s.drafts[s.draft].meta;
        let pending = s.pending.as_ref().is_some_and(|pending| pending.draft == s.draft);
        let phase = if s.anim.enabled { s.anim.phase } else { 0.0 };
        let x = col.l + 40;
        let w = col.r - x;
        let mut y = top;
        let cut = s.drafts[s.draft].summary.as_ref().map(|_| s.drafts[s.draft].base);
        for (index, (user, text)) in talk.iter().enumerate() {
            if cut == Some(index) {
                if draw {
                    let mid = y + 14;
                    c.solid(rect(col.l, mid, (width - 240) / 2, 1), p.border);
                    c.solid(rect(col.r - (width - 240) / 2, mid, (width - 240) / 2, 1), p.border);
                    c.center(0, p.muted, rect(col.l + (width - 240) / 2, y, 240, 28), "Контекст сжат · Nova помнит сводку");
                }
                y += 28 + 18;
            }
            if let Some(result) = text.strip_prefix(agent::TOOL_MARK).filter(|_| *user) {
                y += result_card(c, x, y, w, result, draw) + 10;
                continue;
            }
            if *user {
                let max = (width as f32 * 0.78) as i32 - 32;
                let clean = text.trim().replace("\r\n", "\n").replace('\n', "\r\n");
                let (tw, th) = c.measure(body, &clean, max);
                let bubble = rect(col.r - tw - 32, y, tw + 32, th + 22);
                if draw {
                    c.rounded(bubble, p.active, 18);
                    c.wrapped(body, p.ink, rect(bubble.l + 16, y + 11, tw + 2, th + 4), &clean);
                }
                y = bubble.b + 26;
                continue;
            }
            // Agent steps after a tool result continue the same answer under one avatar.
            let continued = index > 0 && talk[index - 1].1.starts_with(agent::TOOL_MARK);
            if draw && !continued {
                c.logo(rect(col.l, y, 28, 28), 9);
            }
            let last = index + 1 == talk.len();
            let streaming = pending && last;
            if text.trim().is_empty() {
                if draw {
                    for i in 0..3 {
                        let t = ((phase * 5.0 - i as f32 * 0.7).sin() * 0.5 + 0.5).powf(1.5);
                        c.dot((x + 6 + i * 14) as f32, (y + 14) as f32 - 3.0 * t, 4.0, p.accent, 0.30 + 0.65 * t);
                    }
                    let pulse = (phase * 2.4).sin() * 0.5 + 0.5;
                    let label = match s.working.as_deref() {
                        Some(COMPACTING) if streaming => COMPACTING,
                        _ if continued => "Смотрю на результат…",
                        _ => "Думаю…",
                    };
                    c.row(0, mix(p.muted, p.accent, 0.5 * pulse), rect(x + 50, y, w - 50, 28), label);
                }
                y += 28 + 26;
                continue;
            }
            let (prose, call) = match agent::find_call(text) {
                Some((start, end)) => (&text[..start], Some(&text[start..end])),
                None => (text.as_str(), None),
            };
            let mut ty = y + 4;
            for (code, lang, part) in segments(prose) {
                if code {
                    let (_, th) = c.measure(8, &part, w - 28);
                    let block = rect(x, ty, w, 30 + th.max(16) + 22);
                    if draw {
                        c.rounded(block, CODE_BG, 12);
                        let bar = rect(x, ty, w, 30);
                        c.rounded(bar, CODE_BAR, 12);
                        c.solid(rect(x, ty + 18, w, 12), CODE_BAR);
                        let label = if lang.is_empty() { "код" } else { lang.as_str() };
                        c.row(0, 0xA0A0A8, rect(x + 14, ty, w - 28, 30), label);
                        c.wrapped(8, CODE_INK, rect(x + 14, ty + 41, w - 28, th + 4), &part);
                    }
                    ty = block.b + 12;
                } else {
                    let (_, th) = c.measure(body, &part, w);
                    if draw {
                        c.wrapped(body, p.ink, rect(x, ty, w, th + 4), &part);
                    }
                    ty += th + 12;
                }
            }
            if let Some(call) = call {
                ty += call_card(c, x, ty, w, call, draw) + 8;
                y = ty;
                if last && s.working.is_some() {
                    // The tool is running now.
                    if draw {
                        let cy = (y + 12) as f32;
                        c.ring((x + 9) as f32, cy, 6.0, p.muted, 0.3);
                        c.arc((x + 9) as f32, cy, 6.0, (phase * 400.0) % 360.0, 110.0, p.accent);
                        let pulse = (phase * 2.4).sin() * 0.5 + 0.5;
                        let label = s.working.as_deref().unwrap_or("");
                        c.row(0, mix(p.muted, p.accent, 0.6 * pulse), rect(x + 24, y, w - 24, 24), &format!("Выполняю: {label}"));
                    }
                    y += 34;
                }
                continue;
            }
            y = ty - 6;
            if !streaming {
                let copied = s
                    .copied
                    .is_some_and(|(at, when)| at == index && when.elapsed().as_secs_f32() < 1.6);
                let label = if copied { "Скопировано" } else { "Копировать" };
                let button = rect(x - 6, y, 96, 26);
                if draw {
                    c.icon(if copied { Icon::Check } else { Icon::Draft }, rect(button.l + 4, y, 16, 26), 13, p.muted);
                    c.row(0, p.muted, rect(button.l + 24, y, 80, 26), label);
                    if let Some((_, stats)) = meta.iter().find(|(at, _)| *at == index) {
                        c.row(0, p.muted, rect(button.r + 10, y, w - 120, 26), stats);
                    }
                    COPY_HITS.with(|hits| hits.borrow_mut().push((button, index)));
                }
                y += 26;
            }
            y += 26;
        }
        y - top
    }

    unsafe fn draw_chat(c: &Canvas, g: Layout, s: &State) {
        let r = g.composer;
        let width = r.r - r.l;
        let p = c.theme;
        COPY_HITS.with(|hits| hits.borrow_mut().clear());
        if s.talk().is_empty() {
            // Greeting above the centred composer.
            let y = g.chat_start();
            let title = greeting();
            let (tw, _) = c.measure(4, title, width);
            let total = 52 + 14 + tw;
            let lx = (r.l + r.r) / 2 - total / 2;
            let cx = (lx + 26) as f32;
            let cy = (y + 26) as f32;
            let (breathe, ping) = if s.anim.enabled {
                (
                    (s.anim.phase * 1.7).sin() * 0.5 + 0.5,
                    (s.anim.phase / 2.6).fract(),
                )
            } else {
                (0.5, 1.0)
            };
            c.glow(cx, cy, 56.0, p.primary, 0.16 + 0.14 * breathe);
            c.ring(cx, cy, 26.0 + 14.0 * ease_out(ping), p.accent, 0.40 * (1.0 - ping));
            c.logo(rect(lx, y, 52, 52), 16);
            c.row(4, p.ink, rect(lx + 66, y - 4, tw + 8, 60), title);
        } else {
            let area = g.messages();
            let col = rect(r.l, area.t, width, area.b - area.t);
            let height = layout_talk(c, s, col, 0, false);
            CONTENT.with(|h| h.set(height));
            let view = area.b - area.t - 36;
            let scroll = s.scroll.clamp(0, (height - view).max(0));
            let top = if height <= view {
                area.t + 24
            } else {
                area.b - 12 - height + scroll
            };
            let clip = scaled(area, c.dpi);
            let saved = SaveDC(c.dc);
            IntersectClipRect(c.dc, clip.l, clip.t, clip.r, clip.b);
            layout_talk(c, s, col, top, true);
            if saved != 0 {
                RestoreDC(c.dc, saved);
            }
            // Soft fade where messages slide under the header and composer.
            for i in 0..12 {
                let a = 1.0 - i as f32 / 12.0;
                c.alpha(rect(area.l, area.t + i, area.r - area.l, 1), p.bg, a, 0);
                c.alpha(rect(area.l, area.b - 1 - i, area.r - area.l, 1), p.bg, a, 0);
            }
            if scroll < height - view && height > view && s.scroll > 0 {
                // Jump-to-latest hint while scrolled up.
                let pill = rect((r.l + r.r) / 2 - 70, area.b - 40, 140, 28);
                c.shadow(pill, 14, 0.4);
                c.box_(pill, p.panel, 14);
                c.center(0, p.muted, pill, "↓ К последнему");
            }
        }

        let focus = ease_out(s.anim.focus);
        c.shadow(r, 24, 0.6 + focus);
        c.rounded(r, mix(p.border, p.accent, 0.55 * focus), 24);
        c.rounded(control_rect(r, 1), p.panel, 23);

        let status = ENGINE.load(std::sync::atomic::Ordering::Relaxed);
        let chip = composer_row(r).0;
        c.rounded(chip, p.bg, 15);
        let led = match status {
            2 => 0x2FA866,
            1 => 0xE0A030,
            3 => 0xD9534F,
            _ => p.muted,
        };
        if status == 1 && s.anim.enabled {
            c.ring((chip.l + 15) as f32, (chip.t + 15) as f32, 5.0, p.muted, 0.3);
            c.arc((chip.l + 15) as f32, (chip.t + 15) as f32, 5.0, (s.anim.phase * 420.0) % 360.0, 110.0, led);
        } else {
            c.dot((chip.l + 15) as f32, (chip.t + 15) as f32, 3.5, led, 1.0);
        }
        c.row(
            0,
            p.muted,
            rect(chip.l + 28, chip.t, chip.r - chip.l - 34, 30),
            &format!("Qwen4-35B-A3B · {}", engine_label(s.pending.is_some())),
        );
        // Context meter: ring + "3.2k / 64k · ост. 60.8k".
        {
            let max = CTX_MAX.load(std::sync::atomic::Ordering::Relaxed).max(1);
            let used = s.drafts[s.draft].ctx.min(max);
            let short = |n: usize| {
                if n >= 1024 && n % 1024 == 0 {
                    format!("{}k", n / 1024)
                } else if n >= 1000 {
                    let k = n as f32 / 1000.0;
                    if k >= 100.0 || k.fract() < 0.05 { format!("{k:.0}k") } else { format!("{k:.1}k") }
                } else {
                    n.to_string()
                }
            };
            let frac = used as f32 / max as f32;
            let tone = if frac > 0.9 { 0xD9534F } else if frac > 0.7 { 0xE0A030 } else { p.accent };
            let (cx, cy) = ((r.r - 66) as f32, (r.b - 27) as f32);
            c.ring(cx, cy, 7.0, p.muted, 0.35);
            if used > 0 {
                c.arc(cx, cy, 7.0, -90.0, (360.0 * frac).max(8.0), tone);
            }
            let room = r.r - 80 - composer_row(r).3.r;
            let label = if room >= 190 {
                format!("{} / {} · ост. {}", short(used), short(max), short(max - used))
            } else {
                format!("{} / {}", short(used), short(max))
            };
            if room >= 70 {
                c.text(0, if frac > 0.9 { tone } else { p.muted }, rect(r.r - 80 - room, r.b - 44, room, 34), &label, 0x8026);
            }
        }
        if s.talk().is_empty() {
            c.center(
                0,
                p.muted,
                rect(r.l, g.footer() - 30, width, 22),
                "Nova работает локально · ответы могут содержать ошибки",
            );
        }
    }

    unsafe fn detail(
        c: &Canvas,
        x: i32,
        y: i32,
        width: i32,
        glyph: Icon,
        label: &str,
        value: &str,
    ) {
        c.icon(glyph, rect(x, y, 20, 34), 17, c.theme.muted);
        c.row(1, c.theme.muted, rect(x + 30, y, width / 2 - 30, 34), label);
        c.text(
            2,
            c.theme.ink,
            rect(x + width / 2, y, width - width / 2, 34),
            value,
            0x8026,
        );
    }

    unsafe fn draw_models(c: &Canvas, g: Layout) {
        let p = c.theme;
        heading(c, g, "Модели", "Профиль локального движка");
        let card = rect(g.x, 164, g.width, 246);
        c.shadow(card, 18, 0.0);
        c.box_(card, p.panel, 18);
        c.logo(rect(g.x + 22, 186, 52, 52), 16);
        c.row(3, p.ink, rect(g.x + 90, 184, g.width - 112, 30), "Qwen4-35B-A3B");
        c.row(
            1,
            p.muted,
            rect(g.x + 90, 212, g.width - 112, 22),
            "Локальная языковая модель",
        );
        let mut x = g.x + 22;
        for tag in ["GGUF", "Q8_0", "MoE · 3B активных", "Uncensored"] {
            let w = 24 + 8 * tag.chars().count() as i32;
            let chip = rect(x, 254, w, 26);
            c.rounded(chip, p.tint, 13);
            c.center(11, p.accent, chip, tag);
            x += w + 8;
        }
        c.rule(g.x + 22, 298, g.width - 44);
        detail(
            c,
            g.x + 22,
            308,
            g.width - 44,
            Icon::Library,
            "Веса",
            "Файл не проверялся",
        );
        detail(
            c,
            g.x + 22,
            350,
            g.width - 44,
            Icon::Spark,
            "Генерация",
            engine_label(false),
        );
    }

    unsafe fn draw_settings(c: &Canvas, g: Layout) {
        let p = c.theme;
        heading(c, g, "Настройки", "Параметры текущей сессии Nova Desktop");
        for (i, (glyph, name, description)) in [
            (
                Icon::Sliders,
                "Режим агента",
                "План — только чтение · Работа — правки в папке",
            ),
            (Icon::Keyboard, "Размер текста", "Применяется к полям ввода"),
        ]
        .into_iter()
        .enumerate()
        {
            let y = 168 + i as i32 * 92;
            let card = rect(g.x, y, g.width, 76);
            c.box_(card, p.panel, 16);
            c.badge(rect(g.x + 18, y + 18, 40, 40), glyph, 20);
            c.row(2, p.ink, rect(g.x + 72, y + 14, g.width - 320, 26), name);
            c.row(
                0,
                p.muted,
                rect(g.x + 72, y + 38, g.width - 320, 22),
                description,
            );
        }
        let info = rect(g.x, 356, g.width, 48);
        c.rounded(info, p.tint, 14);
        c.icon(Icon::Info, rect(g.x + 14, 356, 24, 48), 19, p.accent);
        c.row(
            1,
            p.ink,
            rect(g.x + 48, 356, g.width - 64, 48),
            "Запуск движка: chat\\Start-Nova-Chat.cmd",
        );
    }

    unsafe fn draw_monitor(
        c: &Canvas,
        g: Layout,
        sample: Option<&Result<Sample, u32>>,
        progress: f32,
    ) {
        let p = c.theme;
        heading(c, g, "Монитор", "Снимок памяти процесса Nova Desktop");
        let data = sample.and_then(|sample| sample.as_ref().ok());
        let t = ease_out(progress);
        let w = (g.width - 24) / 3;
        let values = [
            (Icon::Activity, "Рабочий набор", data.map(|s| s.working), "ОЗУ процесса"),
            (
                Icon::Gauge,
                "Пик рабочего набора",
                data.map(|s| s.peak),
                "С момента запуска",
            ),
            (
                Icon::Cpu,
                "Частные байты",
                data.map(|s| s.private),
                "Выделенная память",
            ),
        ];
        let max = values
            .iter()
            .filter_map(|v| v.2)
            .max()
            .unwrap_or(1)
            .max(1) as f32;
        for (i, (glyph, label, bytes, note)) in values.into_iter().enumerate() {
            let x = g.x + i as i32 * (w + 12);
            let card = rect(x, 156, w, 140);
            c.box_(card, p.panel, 16);
            c.badge(rect(x + 16, 172, 32, 32), glyph, 17);
            c.row(0, p.muted, rect(x + 56, 172, w - 68, 32), label);
            let amount = bytes.map(|b| format!("{:.1} МиБ", b as f64 * t as f64 / 1_048_576.0));
            c.row(
                6,
                p.ink,
                rect(x + 16, 210, w - 32, 36),
                amount.as_deref().unwrap_or("—"),
            );
            let track = rect(x + 16, 254, w - 32, 6);
            c.rounded(track, p.active, 3);
            if let Some(b) = bytes {
                let fill = ((w - 32) as f32 * b as f32 / max * t) as i32;
                if fill > 6 {
                    c.gradient(rect(track.l, track.t, fill, 6), 3, p.primary, p.accent2);
                }
            }
            c.row(0, p.muted, rect(x + 16, 264, w - 32, 22), note);
        }
        let summary = match sample {
            Some(Ok(s)) => format!(
                "PID {}  ·  замер через {:.1} с после открытия интерфейса",
                s.pid,
                s.at.duration_since(*START.get_or_init(Instant::now))
                    .as_secs_f64()
            ),
            Some(Err(code)) => format!("Windows не вернула измерение  ·  код {code}"),
            None => "Снимок ещё не сделан".into(),
        };
        c.row(0, p.muted, rect(g.x + 4, 304, g.width, 24), &summary);
        let engine = rect(g.x, 340, g.width, 128);
        c.box_(engine, p.panel, 16);
        c.row(9, p.ink, rect(g.x + 22, 352, g.width - 44, 30), "Движок");
        detail(
            c,
            g.x + 22,
            388,
            g.width - 44,
            Icon::Gauge,
            "Скорость генерации",
            "Нет данных",
        );
        detail(
            c,
            g.x + 22,
            424,
            g.width - 44,
            Icon::Cpu,
            "Память модели / VRAM",
            "Нет данных",
        );
    }

    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

    unsafe fn draw_studio(c: &Canvas, g: Layout, studio: &Studio, intro: f32) {
        let v = g.view;
        let p = g.panel;
        let vw = v.r - v.l;
        let x = p.l + 18;
        let w = p.r - x - 18;
        let col = (w + 8) / 3;
        let colors = c.theme;

        c.solid(p, colors.panel);
        c.solid(v, PLOT);
        c.solid(rect(v.l, v.t, 1, v.b - v.t), colors.border);
        c.badge(rect(x, p.t + 16, 34, 34), Icon::Cube, 19);
        c.row(9, colors.ink, rect(x + 46, p.t + 14, w - 46, 22), "Forma");
        c.row(
            0,
            colors.muted,
            rect(x + 46, p.t + 34, w - 46, 18),
            "Геометрия детали",
        );
        c.rule(x, p.t + 141, w);
        if studio.model_view {
            if let Some(mesh) = &studio.mesh {
                c.row(7, colors.muted, rect(x, p.t + 146, w, 20), "МОДЕЛЬ ИЗ ЧАТА");
                c.row(
                    1,
                    colors.ink,
                    rect(x, p.t + 171, w, 24),
                    &format!("Вершины: {} · грани: {}", mesh.vertices.len(), mesh.faces.len()),
                );
            }
        } else {
            c.row(7, colors.muted, rect(x, p.t + 146, w, 20), "РАЗМЕРЫ, ММ");
            for (i, label) in studio.shape.fields().into_iter().enumerate() {
                if let Some(label) = label {
                    let column = match (studio.shape, i) {
                        (Shape::Cylinder, 2) => 1,
                        _ => i as i32,
                    };
                    let field = x + column * col;
                    c.row(0, colors.muted, rect(field, p.t + 164, col - 1, 15), label);
                    c.box_(rect(field, p.t + 178, col - 8, 32), colors.bg, 8);
                }
            }
            let hint = if studio.part().is_none() {
                "Проверьте размеры (1–999 мм)"
            } else if studio.mesh.is_some() && !studio.current() {
                "Есть неприменённые изменения"
            } else {
                ""
            };
            c.row(0, colors.accent, rect(x, p.t + 261, w, 20), hint);
        }
        c.row(7, colors.muted, rect(x, p.t + 281, w, 20), "ЗАМЕТКИ К ДЕТАЛИ");
        c.box_(rect(x, p.t + 302, w, 54), colors.bg, 12);
        c.rule(x, p.t + 369, w);
        c.row(
            7,
            colors.muted,
            rect(x, p.t + 372, w, 20),
            "ПРОВЕРКА И ЭКСПОРТ",
        );

        c.solid(rect(v.l + 1, v.t, vw - 1, 55), PLOT_BAR);
        c.icon(Icon::Cube, rect(v.l + 17, v.t, 23, 54), 19, PLOT_MUTED);
        c.row(2, PLOT_INK, rect(v.l + 50, v.t, vw - 176, 54), "Сцена");
        c.solid(rect(v.l + 1, v.t + 54, vw - 1, 1), PLOT_LINE);
        c.solid(rect(v.l + 1, v.b - 153, vw - 1, 1), PLOT_LINE);
        let plot = g.viewport();
        if let Some(mesh) = &studio.mesh {
            c.glow(
                ((plot.l + plot.r) / 2) as f32,
                ((plot.t + plot.b) / 2) as f32,
                ((plot.r - plot.l).min(plot.b - plot.t) / 2) as f32,
                c.theme.primary,
                0.10 * ease_out(intro),
            );
            draw_mesh(c, plot, mesh, studio.yaw, studio.pitch, studio.zoom, intro);
            c.row(
                0,
                PLOT_MUTED,
                rect(v.l + 17, plot.t + 9, vw - 34, 20),
                &mesh.title(),
            );
        } else {
            let label = if studio.busy.is_some() || !studio.ready && studio.worker.is_some() {
                "Forma открывает сцену…"
            } else {
                "Создайте деталь в панели Forma"
            };
            c.center(1, PLOT_MUTED, plot, label);
        }
        c.row(
            2,
            PLOT_INK,
            rect(v.l + 17, v.b - 146, vw - 34, 24),
            "Журнал операций",
        );
        if vw >= 475 {
            c.text(
                0,
                PLOT_MUTED,
                rect(v.l + 120, v.b - 146, vw - 136, 24),
                "Перетащите для вращения · колесо для масштаба",
                0x8026,
            );
        }
    }

    unsafe fn draw_mesh(
        c: &Canvas,
        r: Rect,
        mesh: &ViewMesh,
        yaw: f32,
        pitch: f32,
        zoom: f32,
        intro: f32,
    ) {
        let appear = ease_out(intro);
        let clip = scaled(r, c.dpi);
        let saved = SaveDC(c.dc);
        if saved == 0 {
            return;
        }
        IntersectClipRect(c.dc, clip.l, clip.t, clip.r, clip.b);
        let (sin, cos) = yaw.sin_cos();
        let (elevation, normal) = pitch.sin_cos();
        let width = (r.r - r.l) as f32;
        let height = (r.b - r.t) as f32;
        let view = |[x, y, z]: [f32; 3]| {
            let depth = x * sin + y * cos;
            [
                x * cos - y * sin,
                depth * elevation - z * normal,
                depth * normal + z * elevation,
            ]
        };
        let projected = mesh.vertices.iter().copied().map(view).collect::<Vec<_>>();
        let mut min = projected[0];
        let mut max = projected[0];
        for point in &projected {
            for axis in 0..2 {
                min[axis] = min[axis].min(point[axis]);
                max[axis] = max[axis].max(point[axis]);
            }
        }
        let unit = zoom
            * (0.86 + 0.14 * ease_back(intro))
            * (width * 0.65 / (max[0] - min[0])).min(height * 0.66 / (max[1] - min[1]));
        let origin = [
            r.l as f32 + width * 0.5 - (max[0] + min[0]) * unit * 0.5,
            r.t as f32 + height * 0.5 - (max[1] + min[1]) * unit * 0.5,
        ];
        let to_screen = |[x, y, _]: [f32; 3]| (origin[0] + unit * x, origin[1] + unit * y);
        let ground = mesh
            .vertices
            .iter()
            .map(|p| p[2])
            .fold(f32::INFINITY, f32::min);
        let step = (max[0] - min[0]).max(max[1] - min[1]) / 3.0;
        for i in -5..=5 {
            let k = step * i as f32;
            let extent = 5.0 * step;
            for ends in [
                [[k, -extent, ground], [k, extent, ground]],
                [[-extent, k, ground], [extent, k, ground]],
            ] {
                c.path(
                    &ends.map(|point| to_screen(view(point))),
                    mix(PLOT, 0x252D44, appear),
                    None,
                );
            }
        }
        let mut visible = Vec::new();
        for face in &mesh.faces {
            if view(face.normal)[2] <= 0.0001 {
                continue;
            }
            let depth = face.vertices.iter().map(|&i| projected[i][2]).sum::<f32>()
                / face.vertices.len() as f32;
            visible.push((depth, face));
        }
        visible.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, face) in visible {
            let points = face
                .vertices
                .iter()
                .map(|&i| to_screen(projected[i]))
                .collect::<Vec<_>>();
            let [x, y, z] = face.normal;
            let light = (0.25 * x - 0.45 * y + 0.85 * z).clamp(0.0, 1.0);
            let fill = (58 + (78.0 * light) as u32) << 16
                | (50 + (78.0 * light) as u32) << 8
                | (132 + (110.0 * light) as u32);
            c.path(
                &points,
                mix(PLOT, 0xC2B9FF, appear),
                Some(mix(PLOT, fill, appear)),
            );
        }

        let ax = (r.l + 25) as f32;
        let ay = (r.b - 28) as f32;
        for (label, x, y, color) in [
            ("X", ax + 17.0, ay + 7.0, 0xDF9688),
            ("Y", ax - 14.0, ay + 10.0, 0xA1C7A7),
            ("Z", ax, ay - 17.0, 0x9FBFE5),
        ] {
            c.path(&[(ax, ay), (x, y)], color, None);
            c.row(0, color, rect(x as i32 + 3, y as i32 - 7, 14, 14), label);
        }
        RestoreDC(c.dc, saved);
    }

    fn caption(id: usize, s: &State) -> String {
        match id {
            MODELS => "Модели · Qwen4-35B-A3B".into(),
            CHAT..=SETTINGS => PAGES[id].into(),
            NEW => if s.drafts.len() >= MAX_CHATS && empty_slot(s).is_none() {
                "Лимит чатов"
            } else {
                "Новый чат"
            }
            .into(),
            DRAFT..=11 if id - DRAFT < s.drafts.len() => s.draft_title(id - DRAFT),
            DRAFT..=11 => String::new(),
            START_PLAN | START_CODE => STARTERS[id - START_PLAN].0.into(),
            SEND => "Отправить".into(),
            FOLDER => {
                let name = project_name(&s.workspace);
                if s.sandbox { format!("Проект · {name}") } else { format!("{name} · весь ПК") }
            }
            ATTACH => "Прикрепить файлы".into(),
            MODE_CHIP => if s.build { "Работа" } else { "План" }.into(),
            START_ENGINE => if ENGINE.load(std::sync::atomic::Ordering::Relaxed) == 3 {
                "Перезапустить движок"
            } else {
                "Запустить движок"
            }
            .into(),
            BUILD_PART => if s.studio.mesh.is_some() {
                "Построить заново"
            } else {
                "Построить деталь"
            }
            .into(),
            THEME => if s.theme.dark {
                "Светлая тема"
            } else {
                "Тёмная тема"
            }
            .into(),
            MODEL_TOP => "Модели · Qwen4-35B-A3B".into(),
            SHAPE_BOX..=SHAPE_CONE => SHAPES[id - SHAPE_BOX].0.name().into(),
            REFRESH => "Снять замер".into(),
            MODE => if s.build { "Работа" } else { "План" }.into(),
            FONT => if s.large {
                "Крупный"
            } else {
                "Обычный"
            }
            .into(),
            ROTATE => "Сброс вида".into(),
            INSPECT => "Inspect".into(),
            STL => "STL".into(),
            MF => "3MF".into(),
            GLB => "GLB".into(),
            _ => String::new(),
        }
    }

    unsafe fn draw_button(d: &DrawItem) -> isize {
        let id = (d.id as usize).wrapping_sub(BASE);
        STATE.with(|s| {
            let s = s.borrow();
            if id >= COUNT {
                return 1;
            }
            let c = Canvas {
                dc: d.dc,
                dpi: s.dpi,
                fonts: s.fonts,
                theme: s.theme,
            };
            let p = c.theme;
            let b = rect(
                0,
                0,
                (d.rect.r * 96 + s.dpi / 2) / s.dpi,
                (d.rect.b * 96 + s.dpi / 2) / s.dpi,
            );
            let nav = id <= SETTINGS;
            let draft = (DRAFT..DRAFT + MAX_DRAFTS).contains(&id);
            let selected = id == s.page || (draft && s.page == CHAT && id == DRAFT + s.draft);
            let pressed = d.state & 1 != 0;
            let disabled = d.state & 4 != 0;
            let h = if disabled {
                0.0
            } else if pressed {
                1.0
            } else {
                s.anim.hover[id]
            };
            let surface = if id == ROTATE {
                PLOT_BAR
            } else if nav || draft || id == NEW {
                p.nav
            } else if matches!(id, MODEL_TOP | THEME | START_PLAN | START_CODE | REFRESH) {
                p.bg
            } else {
                p.panel
            };
            c.solid(b, surface);

            match id {
                MODELS => {
                    let on = if selected { 1.0 } else { h };
                    c.rounded(b, mix(p.border, p.accent, 0.7 * on), 14);
                    c.rounded(control_rect(b, 1), mix(p.panel, p.tint, on), 13);
                    c.logo(rect(11, (b.b - 34) / 2, 34, 34), 10);
                    c.row(2, p.ink, rect(55, 9, b.r - 62, 22), "Qwen4-35B-A3B");
                    c.row(
                        0,
                        p.muted,
                        rect(55, 30, b.r - 62, 18),
                        "Локальная модель · Q8_0",
                    );
                }
                MODEL_TOP => {
                    c.rounded(b, mix(p.border, p.accent, 0.7 * h), 16);
                    c.rounded(control_rect(b, 1), mix(p.panel, p.tint, h), 15);
                    c.star(19.0, b.b as f32 / 2.0, 7.0, p.primary, p.accent2, 0.0);
                    c.row(11, p.ink, rect(34, 0, b.r - 62, b.b), "Qwen4-35B-A3B");
                    c.icon(
                        Icon::ChevronRight,
                        rect(b.r - 28 + (3.0 * h) as i32, 0, 16, b.b),
                        14,
                        mix(p.muted, p.accent, h),
                    );
                }
                START_PLAN | START_CODE => {
                    let lift = (3.0 * ease_out(h)).round() as i32;
                    let card = rect(3, 4 - lift, b.r - 6, b.b - 12);
                    c.shadow(card, 16, h);
                    c.rounded(card, mix(p.border, p.accent, 0.7 * h), 16);
                    c.rounded(control_rect(card, 1), mix(p.panel, p.tint, 0.35 * h), 15);
                    let ch = card.b - card.t;
                    let glyph = if id == START_PLAN {
                        Icon::Plan
                    } else {
                        Icon::Code
                    };
                    c.badge(rect(card.l + 12, card.t + (ch - 36) / 2, 36, 36), glyph, 19);
                    let (title, subtitle, _) = STARTERS[id - START_PLAN];
                    c.row(2, p.ink, rect(card.l + 60, card.t + 7, card.r - 100, 22), title);
                    c.row(
                        0,
                        p.muted,
                        rect(card.l + 60, card.t + 28, card.r - 100, 18),
                        subtitle,
                    );
                    c.icon(
                        Icon::ChevronRight,
                        rect(card.r - 34 + (4.0 * h) as i32, card.t, 18, ch),
                        15,
                        mix(p.muted, p.accent, h),
                    );
                }
                NEW | BUILD_PART if !disabled => {
                    c.gradient(
                        b,
                        12,
                        mix(p.primary, p.primary_hot, h),
                        mix(p.accent2, p.primary_hot, 0.35 * h),
                    );
                    if id == NEW {
                        c.icon(Icon::Plus, rect(10, 0, 24, b.b), 18, p.on_primary);
                        c.row(2, p.on_primary, rect(40, 0, b.r - 100, b.b), &caption(id, &s));
                        c.text(
                            0,
                            mix(p.on_primary, p.primary, 0.3),
                            rect(b.r - 66, 0, 54, b.b),
                            "Ctrl+N",
                            0x8026,
                        );
                    } else {
                        c.center(2, p.on_primary, b, &caption(id, &s));
                    }
                }
                NEW => {
                    c.rounded(b, p.active, 12);
                    c.icon(Icon::Plus, rect(10, 0, 24, b.b), 18, p.muted);
                    c.row(2, p.muted, rect(40, 0, b.r - 46, b.b), &caption(id, &s));
                }
                id if nav || draft => {
                    if selected {
                        c.rounded(b, p.tint, 10);
                        c.rounded(rect(0, 8, 3, b.b - 16), p.accent, 2);
                    } else if h > 0.01 {
                        c.rounded(b, mix(p.nav, p.active, h), 10);
                    }
                    let ink = if selected {
                        p.accent
                    } else {
                        mix(p.muted, p.ink, if nav { 0.65 + 0.35 * h } else { 0.35 + 0.65 * h })
                    };
                    let nudge = (2.0 * h) as i32;
                    c.icon(
                        if nav { SYMBOLS[id] } else { Icon::Draft },
                        rect(11 + nudge, 0, 22, b.b),
                        if nav { 19 } else { 16 },
                        ink,
                    );
                    c.row(
                        if draft { 10 } else if selected { 2 } else { 1 },
                        ink,
                        rect(42 + nudge, 0, b.r - 80, b.b),
                        &caption(id, &s),
                    );
                    if nav {
                        c.text(
                            0,
                            mix(p.nav, p.muted, if selected { 0.9 } else { 0.45 + 0.55 * h }),
                            rect(b.r - 40, 0, 30, b.b),
                            &format!("F{}", id + 1),
                            0x8026,
                        );
                    }
                }
                SHAPE_BOX..=SHAPE_CONE => {
                    let (shape, icon) = SHAPES[id - SHAPE_BOX];
                    let active = !s.studio.model_view && s.studio.shape == shape;
                    if active {
                        c.rounded(b, mix(p.border, p.accent, 0.7), 12);
                        c.rounded(control_rect(b, 1), p.tint, 11);
                    } else {
                        c.rounded(b, mix(p.border, p.accent, 0.4 * h), 12);
                        c.rounded(control_rect(b, 1), mix(p.panel, p.active, h), 11);
                    }
                    let ink = if active {
                        p.accent
                    } else if disabled {
                        p.muted
                    } else {
                        mix(p.ink, p.accent, h)
                    };
                    c.icon(icon, rect(0, 3 - (2.0 * h) as i32, b.r, 21), 17, ink);
                    c.center(0, ink, rect(2, 22, b.r - 4, 17), shape.name());
                }
                THEME => {
                    if h > 0.01 {
                        c.rounded(b, mix(p.bg, p.active, h), 16);
                    }
                    c.icon(
                        if p.dark { Icon::Sun } else { Icon::Moon },
                        b,
                        19,
                        mix(p.muted, p.accent, h),
                    );
                }
                MODE | FONT => {
                    let t = ease_in_out(s.anim.toggle[id]);
                    let (left, right) = if id == MODE {
                        ("План", "Работа")
                    } else {
                        ("Обычный", "Крупный")
                    };
                    c.rounded(b, mix(p.active, p.border, 0.5 * h), 12);
                    let half = (b.r - 6) / 2;
                    let knob = rect(3 + (t * half as f32).round() as i32, 3, half, b.b - 6);
                    c.alpha(rect(knob.l, knob.t + 1, half, knob.b - knob.t), p.shadow, 0.12, 9);
                    c.gradient(knob, 9, p.primary, mix(p.primary, p.accent2, 0.6));
                    let on = |v: f32| mix(p.muted, p.on_primary, v);
                    c.center(11, on(1.0 - t), rect(3, 0, half, b.b), left);
                    c.center(11, on(t), rect(3 + half, 0, half, b.b), right);
                }
                ROTATE => {
                    c.rounded(b, mix(0x1C2232, 0x2A3247, h), 10);
                    let ink = if disabled { PLOT_MUTED } else { PLOT_INK };
                    c.icon(Icon::Rotate, rect(8, 0, 19, b.b), 16, ink);
                    c.row(0, ink, rect(31, 0, b.r - 36, b.b), &caption(id, &s));
                }
                FOLDER => {
                    c.rounded(b, mix(p.bg, p.tint, h), 15);
                    c.icon(Icon::Library, rect(8, 0, 18, b.b), 14, mix(p.muted, p.accent, h));
                    c.row(0, mix(p.muted, p.ink, 0.5 + 0.5 * h), rect(30, 0, b.r - 36, b.b), &caption(id, &s));
                }
                ATTACH => {
                    c.rounded(b, mix(p.bg, p.tint, h), 15);
                    c.icon(Icon::Paperclip, b, 15, mix(p.muted, p.accent, h));
                }
                MODE_CHIP => {
                    let work = s.build;
                    c.rounded(b, if work { mix(p.tint, p.accent, 0.15 * h) } else { mix(p.bg, p.active, h) }, 15);
                    let led = if work { p.accent } else { p.muted };
                    c.dot(14.0, b.b as f32 / 2.0, 3.5, led, 1.0);
                    c.row(11, if work { p.accent } else { p.muted }, rect(24, 0, b.r - 28, b.b), &caption(id, &s));
                }
                START_ENGINE => {
                    c.gradient(
                        b,
                        15,
                        mix(p.primary, p.primary_hot, h),
                        mix(p.accent2, p.primary_hot, 0.35 * h),
                    );
                    c.icon(Icon::Spark, rect(8, 0, 20, b.b), 14, p.on_primary);
                    c.row(11, p.on_primary, rect(30, 0, b.r - 34, b.b), &caption(id, &s));
                }
                SEND if s.pending.is_some() => {
                    c.rounded(b, mix(p.ink, p.accent, h), 18);
                    c.rounded(rect(b.r / 2 - 5, b.b / 2 - 5, 10, 10), p.panel, 2);
                }
                SEND => {
                    if disabled {
                        c.rounded(b, p.active, 18);
                        c.icon(Icon::ArrowUp, b, 18, p.muted);
                    } else {
                        c.gradient(b, 18, mix(p.primary, p.primary_hot, h), p.accent2);
                        c.icon(Icon::ArrowUp, b, 18, p.on_primary);
                    }
                }
                REFRESH => {
                    c.rounded(b, mix(p.border, p.accent, 0.7 * h), 12);
                    c.rounded(control_rect(b, 1), mix(p.panel, p.tint, h), 11);
                    let ink = mix(p.ink, p.accent, h);
                    c.icon(Icon::Rotate, rect(14, 0, 18, b.b), 16, ink);
                    c.row(2, ink, rect(40, 0, b.r - 48, b.b), &caption(id, &s));
                }
                _ => {
                    c.rounded(b, mix(p.border, p.accent, 0.6 * h), 10);
                    c.rounded(
                        control_rect(b, 1),
                        if disabled { p.bg } else { mix(p.bg, p.tint, h) },
                        9,
                    );
                    c.center(
                        2,
                        if disabled {
                            p.muted
                        } else {
                            mix(p.ink, p.accent, h)
                        },
                        rect(4, 0, b.r - 8, b.b),
                        &caption(id, &s),
                    );
                }
            }
            if d.state & 0x210 == 0x10 {
                let ring = if id == ROTATE {
                    PLOT_MUTED
                } else if matches!(id, NEW | BUILD_PART) && !disabled {
                    p.on_primary
                } else {
                    p.accent
                };
                c.focus_ring(b, ring);
            }
            1
        })
    }

    unsafe extern "system" fn button_proc(
        hwnd: Hwnd,
        msg: u32,
        w: usize,
        l: isize,
        id: usize,
        _: usize,
    ) -> isize {
        if msg == 0x0200 {
            let old = STATE.with(|s| {
                let mut s = s.borrow_mut();
                let old = s.hover;
                s.hover = hwnd;
                old
            });
            if old != hwnd {
                let mut tracking = MouseTrack {
                    size: size_of::<MouseTrack>() as u32,
                    flags: 2,
                    hwnd,
                    hover: 0,
                };
                TrackMouseEvent(&mut tracking);
                if old != 0 {
                    InvalidateRect(old, null(), 0);
                }
                InvalidateRect(hwnd, null(), 0);
            }
        } else if matches!(msg, 0x02A3 | 0x0082) || (msg == 0x0018 && w == 0) {
            STATE.with(|s| {
                let mut s = s.borrow_mut();
                if s.hover == hwnd {
                    s.hover = 0;
                }
            });
            if msg == 0x0082 {
                RemoveWindowSubclass(hwnd, button_proc, id);
            } else {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        DefSubclassProc(hwnd, msg, w, l)
    }

    unsafe fn control(hwnd: Hwnd, id: usize) -> Hwnd {
        let (class, flags, label) = match id {
            FOCUS | NOTES => ("EDIT", EDIT_MULTI, String::new()),
            HISTORY | TRANSCRIPT => ("EDIT", EDIT_MULTI | 0x0800 | 0x00200000, String::new()),
            DIM..=25 => (
                "EDIT",
                0x00010000 | 0x0080,
                ["60", "40", "24"][id - DIM].into(),
            ),
            _ => (
                "BUTTON",
                0x0001000B,
                STATE.with(|s| caption(id, &s.borrow())),
            ),
        };
        let child = CreateWindowExW(
            0,
            wide(class).as_ptr(),
            wide(&label).as_ptr(),
            0x40000000 | flags,
            0,
            0,
            10,
            10,
            hwnd,
            (BASE + id) as Handle,
            GetModuleHandleW(null()),
            null_mut(),
        );
        if child != 0 {
            if class == "BUTTON" {
                SetWindowSubclass(child, button_proc, 1, 0);
            } else {
                if id == FOCUS {
                    SetWindowSubclass(child, composer_proc, 2, 0);
                }
                let max = match id {
                    DIM..=25 => 7,
                    HISTORY => 32_000,
                    // 0 = the largest a multiline edit allows (~2 G chars).
                    _ => 0,
                };
                SendMessageW(child, 0x00C5, max, 0);
                SendMessageW(child, 0x00D3, 3, 0);
            }
        }
        child
    }

    unsafe fn set_fonts(dpi: i32) {
        let specs = [
            (12, 400, "Segoe UI"),
            (14, 400, "Segoe UI"),
            (14, 600, "Segoe UI"),
            (22, 650, "Segoe UI"),
            (34, 650, "Segoe UI"),
            (16, 400, "Segoe UI"),
            (23, 600, "Segoe UI"),
            (15, 400, "Segoe MDL2 Assets"),
            (12, 400, "Consolas"),
            (18, 650, "Segoe UI"),
            (13, 600, "Segoe UI"),
            (12, 600, "Segoe UI"),
        ];
        let fonts = specs.map(|(size, weight, face)| {
            CreateFontW(
                -scale(size, dpi),
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                1,
                0,
                0,
                4,
                0,
                wide(face).as_ptr(),
            )
        });
        let old = STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.dpi = dpi;
            std::mem::replace(&mut s.fonts, fonts)
        });
        set_edit_fonts();
        for font in old {
            if font != 0 {
                DeleteObject(font);
            }
        }
    }

    unsafe fn set_edit_fonts() {
        let (controls, fonts, large) = STATE.with(|s| {
            let s = s.borrow();
            (s.controls, s.fonts, s.large)
        });
        for i in [FOCUS, NOTES, DIM, DIM + 1, DIM + 2, HISTORY, TRANSCRIPT] {
            let font = match i {
                HISTORY if !large => fonts[8],
                DIM..=25 if !large => fonts[1],
                FOCUS | TRANSCRIPT if !large => fonts[1],
                NOTES if !large => fonts[0],
                _ => fonts[5],
            };
            if controls[i] != 0 {
                SendMessageW(controls[i], 0x0030, font as usize, 1);
            }
        }
    }

    unsafe fn read_text(hwnd: Hwnd, limit: usize) -> String {
        // Sized to the text, so long messages are read whole.
        let limit = limit.min(GetWindowTextLengthW(hwnd).max(0) as usize);
        let mut buf = vec![0u16; limit + 1];
        let count = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32).max(0) as usize;
        String::from_utf16_lossy(&buf[..count])
    }

    unsafe fn sync_captions() {
        let (captions, new, can_create) = STATE.with(|s| {
            let s = s.borrow();
            let ids = [NEW, MODE, FONT, THEME, BUILD_PART, START_ENGINE, FOLDER, MODE_CHIP].into_iter();
            let captions = ids
                .map(|id| (s.controls[id], caption(id, &s)))
                .collect::<Vec<_>>();
            (
                captions,
                s.controls[NEW],
                s.drafts.len() < MAX_CHATS || empty_slot(&s).is_some(),
            )
        });
        EnableWindow(new, i32::from(can_create));
        for (hwnd, caption) in captions {
            SetWindowTextW(hwnd, wide(&caption).as_ptr());
            InvalidateRect(hwnd, null(), 0);
        }
    }

    fn empty_slot(s: &State) -> Option<usize> {
        (0..s.drafts.len()).find(|&index| {
            let text = if index == s.draft {
                &s.editing
            } else {
                &s.drafts[index].input
            };
            text.trim().is_empty() && s.drafts[index].talk.is_empty()
        })
    }

    unsafe fn edit_changed(hwnd: Hwnd, id: usize, control: Hwnd) {
        match id {
            FOCUS => {
                let text = read_text(control, usize::MAX);
                let changed = STATE.with(|s| {
                    let mut s = s.borrow_mut();
                    let changed = s.editing.trim().is_empty() != text.trim().is_empty();
                    s.editing = text;
                    changed
                });
                // Clears or restores the placeholder.
                InvalidateRect(control, null(), 1);
                sync_captions();
                sync_send();
                if changed {
                    relayout(hwnd);
                } else {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
            DIM..=25 => {
                let text = read_text(control, 7);
                let dim = text.trim().replace(',', ".").parse::<f64>().ok();
                let (dpi, panel) = STATE.with(|s| {
                    let mut s = s.borrow_mut();
                    s.studio.dimensions[id - DIM] = dim;
                    (s.dpi, window_layout(hwnd, s.dpi).panel)
                });
                sync_studio_buttons();
                InvalidateRect(hwnd, &scaled(panel, dpi), 0);
            }
            _ => {}
        }
    }

    unsafe fn navigate_draft(index: Option<usize>) -> Hwnd {
        let selection = STATE.with(|s| {
            let mut s = s.borrow_mut();
            let old = s.draft;
            let editing = s.editing.clone();
            s.drafts[old].input = editing;
            let index = index.or_else(|| empty_slot(&s)).or_else(|| {
                if s.drafts.len() >= MAX_CHATS {
                    return None;
                }
                s.drafts.push(Draft::default());
                Some(s.drafts.len() - 1)
            });
            s.page = CHAT;
            let index = index.filter(|&index| index < s.drafts.len()).unwrap_or(old);
            s.draft = index;
            (
                s.controls[FOCUS],
                (index != old).then(|| s.drafts[index].input.clone()),
            )
        });
        if let (control, Some(text)) = &selection {
            SetWindowTextW(*control, wide(text).as_ptr());
            // Programmatic updates of a multiline edit can omit EN_CHANGE.
            STATE.with(|s| s.borrow_mut().editing = text.clone());
            SendMessageW(*control, 0x00B1, usize::MAX, -1);
        }
        selection.0
    }

    unsafe fn take_sample() {
        let mut m: Memory = zeroed();
        m.cb = size_of::<Memory>() as u32;
        let sample = if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut m, m.cb) != 0 {
            Ok(Sample {
                pid: GetCurrentProcessId(),
                working: m.ws,
                peak: m.peak_ws,
                private: m.private_bytes,
                at: Instant::now(),
            })
        } else {
            Err(GetLastError())
        };
        STATE.with(|s| s.borrow_mut().memory = Some(sample));
    }

    unsafe fn command(hwnd: Hwnd, id: usize) {
        let mut focus = 0;
        match id {
            CHAT..=SETTINGS => {
                STATE.with(|s| s.borrow_mut().page = id);
                focus = STATE.with(|s| s.borrow().controls[if id == CHAT { FOCUS } else { id }]);
                if id == STUDIO {
                    start_studio(hwnd);
                }
                if id == MONITOR && STATE.with(|s| s.borrow().memory.is_none()) {
                    take_sample();
                }
            }
            NEW => {
                if STATE.with(|s| {
                    let s = s.borrow();
                    s.drafts.len() >= MAX_CHATS && empty_slot(&s).is_none()
                }) {
                    return;
                }
                focus = navigate_draft(None);
                STATE.with(|s| {
                    let mut s = s.borrow_mut();
                    let index = s.draft;
                    s.drafts[index].project = None;
                    apply_place(&mut s);
                });
            }
            DRAFT..=11 => {
                focus = navigate_draft(Some(id - DRAFT));
                STATE.with(|s| apply_place(&mut s.borrow_mut()));
            }
            START_PLAN | START_CODE => {
                let edit = STATE.with(|s| {
                    let s = s.borrow();
                    (s.page == CHAT && s.empty_chat()).then_some(s.controls[FOCUS])
                });
                if let Some(edit) = edit {
                    let text = STARTERS[id - START_PLAN].2;
                    SetWindowTextW(edit, wide(text).as_ptr());
                    STATE.with(|s| s.borrow_mut().editing = text.into());
                    SendMessageW(edit, 0x00B1, text.encode_utf16().count(), -1);
                    focus = edit;
                }
            }
            SEND => {
                send_message(hwnd);
                return;
            }
            FOLDER => {
                let chip = STATE.with(|s| s.borrow().controls[FOLDER]);
                project_menu(hwnd, chip);
                focus = STATE.with(|s| s.borrow().controls[FOCUS]);
            }
            ATTACH => {
                let files = pick_files(hwnd);
                attach(hwnd, files);
                return;
            }
            MODE_CHIP => {
                STATE.with(|s| {
                    let mut s = s.borrow_mut();
                    s.build = !s.build;
                });
                focus = STATE.with(|s| s.borrow().controls[FOCUS]);
            }
            START_ENGINE => {
                if ENGINE.load(std::sync::atomic::Ordering::Relaxed) == 3 {
                    // The bridge answers but its engine died: a fresh launch replaces it.
                    ENGINE.store(0, std::sync::atomic::Ordering::Relaxed);
                    if let Ok(mut launched) = LAUNCHED.lock() {
                        *launched = None;
                    }
                }
                start_bridge(hwnd);
                kick(hwnd);
                focus = STATE.with(|s| s.borrow().controls[FOCUS]);
            }
            MODEL_TOP => {
                command(hwnd, MODELS);
                return;
            }
            THEME => {
                let palette = STATE.with(|s| if s.borrow().theme.dark { LIGHT } else { DARK });
                apply_palette(hwnd, palette);
            }
            SHAPE_BOX..=SHAPE_CONE => {
                let part = STATE.with(|s| {
                    let mut s = s.borrow_mut();
                    if !s.studio.ready || s.studio.busy.is_some() {
                        return None;
                    }
                    s.studio.model_view = false;
                    s.studio.shape = SHAPES[id - SHAPE_BOX].0;
                    s.studio.part()
                });
                sync_studio_buttons();
                if let Some(part) = part {
                    submit_cad(hwnd, CadCommand::Build(part));
                }
            }
            REFRESH => take_sample(),
            MODE => STATE.with(|s| {
                let mut s = s.borrow_mut();
                s.build = !s.build;
            }),
            FONT => {
                STATE.with(|s| {
                    let mut s = s.borrow_mut();
                    s.large = !s.large;
                });
                set_edit_fonts();
            }
            ROTATE => STATE.with(|s| {
                let mut s = s.borrow_mut();
                s.studio.yaw = 0.65;
                s.studio.pitch = 0.47;
                s.studio.zoom = 1.0;
            }),

            BUILD_PART | INSPECT..=GLB => {
                let action = match id {
                    BUILD_PART => STATE.with(|s| s.borrow().studio.part().map(CadCommand::Build)),
                    INSPECT => Some(CadCommand::Inspect),
                    STL => Some(CadCommand::Export(Format::Stl)),
                    MF => Some(CadCommand::Export(Format::ThreeMf)),
                    _ => Some(CadCommand::Export(Format::Glb)),
                };
                if let Some(action) = action {
                    submit_cad(hwnd, action);
                }
            }

            _ => return,
        }
        sync_captions();
        sync_send();
        relayout(hwnd);
        if id == CHAT || (NEW..FOCUS).contains(&id) {
            show_transcript();
        }
        if focus != 0 {
            SetFocus(focus);
        }
    }

    unsafe fn sync_studio_buttons() {
        let (handles, ready, valid, current, mesh) = STATE.with(|s| {
            let s = s.borrow();
            let studio = &s.studio;
            (
                s.controls,
                studio.ready && studio.busy.is_none(),
                !studio.model_view && studio.part().is_some(),
                studio.current(),
                studio.mesh.is_some(),
            )
        });
        EnableWindow(handles[BUILD_PART], i32::from(ready && valid));
        EnableWindow(handles[ROTATE], i32::from(mesh));
        EnableWindow(handles[INSPECT], i32::from(ready && mesh));
        for id in SHAPE_BOX..=SHAPE_CONE {
            EnableWindow(handles[id], i32::from(ready));
        }
        for id in [STL, MF, GLB] {
            EnableWindow(handles[id], i32::from(ready && current));
        }
    }

    unsafe fn refresh_studio(hwnd: Hwnd) {
        let (edit, text) = STATE.with(|s| {
            let s = s.borrow();
            let text = s
                .studio
                .journal
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .join("\r\n\r\n");
            (s.controls[HISTORY], text)
        });
        SetWindowTextW(edit, wide(&text).as_ptr());
        sync_studio_buttons();
        InvalidateRect(hwnd, null(), 0);
    }

    unsafe fn begin_chat_model(hwnd: Hwnd, model: Model) {
        let state = STATE.with(|s| {
            let s = s.borrow();
            (s.studio.ready, s.studio.busy.is_some() || s.studio.close_when_idle)
        });
        match state {
            (_, true) => finish_chat_model(
                hwnd,
                Err("Студия занята. Повтори запрос после завершения операции.".into()),
            ),
            (true, false) => submit_cad(hwnd, CadCommand::BuildModel(model)),
            (false, false) => {
                STATE.with(|s| s.borrow_mut().studio.queued_model = Some(model));
                start_studio(hwnd);
            }
        }
    }

    fn retry_chat_model(hwnd: Hwnd, reason: &str) -> bool {
        let body = STATE.with(|s| {
            let mut s = s.borrow_mut();
            let index = s.pending.as_ref()?.draft;
            let system = system_for(&s, index);
            let pending = s.pending.as_mut()?;
            if pending.retried {
                return None;
            }
            pending.retried = true;
            let index = pending.draft;
            let talk = model_talk(&s.drafts[index]);
            Some(chat_request(&system, &talk[..talk.len().saturating_sub(1)], Some(reason)))
        });
        if let Some(body) = body {
            ask_engine(hwnd, body);
            true
        } else {
            false
        }
    }

    unsafe fn finish_chat_model(hwnd: Hwnd, result: Result<(), String>) {
        let success = result.is_ok();
        let message = match result {
            Ok(()) => "Модель построена в Forma. Предпросмотр доступен в 3D-студии.".into(),
            Err(error) => format!("Не удалось построить модель в Forma. {error}"),
        };
        let (open, visible) = STATE.with(|s| {
            let mut s = s.borrow_mut();
            let Some(PendingChat { draft: index, .. }) = s.pending.take() else {
                return (false, false);
            };
            if let Some((false, reply)) = s.drafts[index].talk.last_mut() {
                *reply = message;
            }
            let active_chat = s.page == CHAT && index == s.draft;
            if success && active_chat {
                s.page = STUDIO;
            }
            (success && active_chat, !success && active_chat)
        });
        if visible {
            show_transcript();
        }
        sync_send();
        if success {
            relayout(hwnd);
            if open {
                SetFocus(STATE.with(|s| s.borrow().controls[STUDIO]));
            }
        }
        InvalidateRect(hwnd, null(), 0);
    }

    unsafe fn start_studio(hwnd: Hwnd) {
        if STATE.with(|s| s.borrow().studio.worker.is_some()) {
            return;
        }
        let worker = Worker::start(move || {
            // Posting a message wakes the UI; the CAD worker never borrows its state.
            PostMessageW(hwnd, CAD_UPDATED, 0, 0);
        });
        let failed_model = STATE.with(|s| {
            let mut s = s.borrow_mut();
            match worker {
                Ok(worker) => {
                    s.studio.worker = Some(worker);
                    None
                }
                Err(error) => {
                    let error = error.to_string();
                    s.studio.record("Не удалось запустить рабочий поток", &error);
                    s.studio.queued_model.take().map(|_| error)
                }
            }
        });
        refresh_studio(hwnd);
        if let Some(error) = failed_model {
            finish_chat_model(hwnd, Err(error));
        }
    }

    unsafe fn submit_cad(hwnd: Hwnd, command: CadCommand) {
        let from_chat = matches!(&command, CadCommand::BuildModel(_));
        let submitted = STATE.with(|s| {
            let mut s = s.borrow_mut();
            let studio = &mut s.studio;
            if !studio.ready || studio.busy.is_some() {
                return false;
            }
            match &command {
                CadCommand::Inspect if studio.mesh.is_none() => return false,
                CadCommand::Export(_) if !studio.current() => return false,
                _ => {}
            }
            if studio
                .worker
                .as_ref()
                .is_some_and(|worker| worker.submit(command.clone()))
            {
                studio.record(&command.title(), "Выполняется…");
                studio.busy = Some(command);
                true
            } else {
                studio.ready = false;
                studio.mesh = None;
                studio.worker = None;
                studio.record(
                    "Рабочий поток Forma завершён",
                    "Повторно откройте 3D-студию.",
                );
                false
            }
        });
        refresh_studio(hwnd);
        if from_chat && !submitted {
            finish_chat_model(hwnd, Err("Forma не приняла команду. Повтори запрос.".into()));
        }
    }

    unsafe fn update_cad(hwnd: Hwnd) {
        let (close, initial, model_result) = STATE.with(|s| {
            let mut s = s.borrow_mut();
            let studio = &mut s.studio;
            let mut initial = None;
            let mut model_result = None;
            while let Some(event) = studio.worker.as_ref().map(Worker::event) {
                match event {
                    Ok(CadEvent::Ready) => {
                        studio.ready = true;
                        initial = studio.queued_model.take().map(CadCommand::BuildModel)
                            .or_else(|| studio.part().map(CadCommand::Build));
                        studio.record("Forma 0.4.5", "Встроенное ядро инициализировало сцену.");
                    }
                    Ok(CadEvent::Completed(command, result)) => {
                        studio.busy = None;
                        studio.journal.pop_front(); // Replace the pending entry with its actual result.
                        let title = command.title();
                        let from_chat = matches!(&command, CadCommand::BuildModel(_));
                        match result {
                            Ok(report) => {
                                if let Some(mesh) = report.mesh {
                                    studio.mesh = Some(mesh);
                                    studio.model_view = from_chat;
                                }
                                if from_chat {
                                    model_result = Some(Ok(()));
                                }
                                studio.record(&title, &report.text);
                            }
                            Err(error) => {
                                studio.record(&title, &format!("Ошибка: {error}"));
                                if from_chat {
                                    model_result = Some(Err(error));
                                }
                            }
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        if matches!(studio.busy.take(), Some(CadCommand::BuildModel(_)))
                            || matches!(initial.take(), Some(CadCommand::BuildModel(_)))
                            || studio.queued_model.take().is_some()
                        {
                            model_result = Some(Err("Рабочий поток Forma завершился.".into()));
                        }
                        studio.ready = false;
                        studio.mesh = None;
                        studio.model_view = false;
                        studio.worker = None;
                        studio.record(
                            "Рабочий поток Forma завершён",
                            "Повторно откройте 3D-студию.",
                        );
                    }
                }
            }
            (
                studio.close_when_idle && studio.busy.is_none(),
                initial,
                model_result,
            )
        });
        if close {
            DefWindowProcW(hwnd, 0x0010, 0, 0);
        } else if let Some(command) = initial {
            submit_cad(hwnd, command);
        } else {
            refresh_studio(hwnd);
            if let Some(result) = model_result {
                if let Err(error) = &result {
                    if STATE.with(|s| s.borrow().studio.ready) && retry_chat_model(hwnd, error) {
                        return;
                    }
                }
                finish_chat_model(hwnd, result);
            }
        }
    }

    unsafe fn apply_palette(hwnd: Hwnd, theme: Palette) {
        let brushes = [theme.bg, theme.panel, PLOT].map(|value| CreateSolidBrush(color(value)));
        let old = STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.theme = theme;
            std::mem::replace(&mut s.brush, brushes[0])
        });
        let (old_panel, old_view) = STATE.with(|s| {
            let mut s = s.borrow_mut();
            (
                std::mem::replace(&mut s.panel_brush, brushes[1]),
                std::mem::replace(&mut s.view_brush, brushes[2]),
            )
        });
        for brush in [old, old_panel, old_view] {
            if brush != 0 {
                DeleteObject(brush);
            }
        }
        let dark = i32::from(theme.dark);
        DwmSetWindowAttribute(hwnd, 20, &dark, 4);
        for (attr, rgb) in [(34, theme.border), (35, theme.nav), (36, theme.ink)] {
            let value = color(rgb) as i32;
            DwmSetWindowAttribute(hwnd, attr, &value, 4);
        }
    }

    fn mouse_point(l: isize) -> Point {
        Point {
            x: l as i16 as i32,
            y: (l >> 16) as i16 as i32,
        }
    }

    fn contains(bounds: Rect, point: Point) -> bool {
        (bounds.l..bounds.r).contains(&point.x) && (bounds.t..bounds.b).contains(&point.y)
    }

    unsafe fn begin_orbit(hwnd: Hwnd, point: Point) -> bool {
        let drag = STATE.with(|s| {
            let mut s = s.borrow_mut();
            let view = scaled(window_layout(hwnd, s.dpi).viewport(), s.dpi);
            if s.page != STUDIO || s.studio.mesh.is_none() || !contains(view, point) {
                return false;
            }
            s.studio.drag = Some(point);
            true
        });
        if drag {
            SetCapture(hwnd);
        }
        drag
    }

    unsafe fn move_orbit(hwnd: Hwnd, point: Point) -> bool {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            let Some(previous) = s.studio.drag else {
                return false;
            };
            let factor = 0.009 * 96.0 / s.dpi as f32;
            s.studio.yaw = (s.studio.yaw + (point.x - previous.x) as f32 * factor)
                .rem_euclid(std::f32::consts::TAU);
            s.studio.pitch =
                (s.studio.pitch + (point.y - previous.y) as f32 * factor).clamp(0.10, 1.40);
            s.studio.drag = Some(point);
            let view = scaled(window_layout(hwnd, s.dpi).viewport(), s.dpi);
            InvalidateRect(hwnd, &view, 0);
            true
        })
    }

    unsafe fn zoom_view(hwnd: Hwnd, mut point: Point, delta: f32) -> bool {
        ScreenToClient(hwnd, &mut point);
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            let view = scaled(window_layout(hwnd, s.dpi).viewport(), s.dpi);
            if s.page != STUDIO || s.studio.mesh.is_none() || !contains(view, point) {
                return false;
            }
            s.studio.zoom = (s.studio.zoom * 1.14_f32.powf(delta / 120.0)).clamp(0.55, 2.8);
            InvalidateRect(hwnd, &view, 0);
            true
        })
    }

    #[link(name = "user32")]
    extern "system" {
        fn OpenClipboard(owner: Hwnd) -> i32;
        fn EmptyClipboard() -> i32;
        fn SetClipboardData(format: u32, data: Handle) -> Handle;
        fn CloseClipboard() -> i32;
        fn GetWindowTextLengthW(hwnd: Hwnd) -> i32;
        fn MessageBoxW(hwnd: Hwnd, text: *const u16, caption: *const u16, kind: u32) -> i32;
        fn SetForegroundWindow(hwnd: Hwnd) -> i32;
        fn CreatePopupMenu() -> Handle;
        fn AppendMenuW(menu: Handle, flags: u32, id: usize, text: *const u16) -> i32;
        fn TrackPopupMenu(menu: Handle, flags: u32, x: i32, y: i32, reserved: i32, hwnd: Hwnd, rect: *const c_void) -> i32;
        fn DestroyMenu(menu: Handle) -> i32;
        fn GetWindowRect(hwnd: Hwnd, rect: *mut [i32; 4]) -> i32;
    }

    // ------------------------------------------------------------ projects
    // A project is a folder the agent is locked into: file tools refuse paths
    // outside it and PC control is off. Files the user adds are copied in.

    fn nova_dir() -> std::path::PathBuf {
        // Processes started through WMI get no APPDATA; rebuild it from the profile.
        std::env::var_os("APPDATA")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .map(|home| std::path::PathBuf::from(home).join("AppData").join("Roaming"))
            })
            .unwrap_or_else(std::env::temp_dir)
            .join("Nova")
    }

    fn load_projects() -> Vec<std::path::PathBuf> {
        std::fs::read_to_string(nova_dir().join("projects.txt"))
            .unwrap_or_default()
            .lines()
            .map(|l| std::path::PathBuf::from(l.trim().trim_start_matches('\u{feff}')))
            .filter(|p| p.is_dir())
            .collect()
    }

    fn save_projects(list: &[std::path::PathBuf]) {
        let _ = std::fs::create_dir_all(nova_dir());
        let text: Vec<String> = list.iter().map(|p| p.display().to_string()).collect();
        let _ = std::fs::write(nova_dir().join("projects.txt"), text.join("\n"));
    }

    fn project_name(path: &std::path::Path) -> String {
        path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string())
    }

    /// Copies files into the project; returns their paths inside it.
    fn copy_into(project: &std::path::Path, files: &[std::path::PathBuf]) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for file in files {
            if agent::inside(file, project) {
                out.push(file.clone());
                continue;
            }
            let Some(name) = file.file_name() else { continue };
            let mut target = project.join(name);
            let stem = std::path::Path::new(name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let ext = std::path::Path::new(name).extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
            let mut n = 2;
            while target.exists() {
                target = project.join(format!("{stem} ({n}){ext}"));
                n += 1;
            }
            let copied = if file.is_dir() {
                copy_dir(file, &target).is_ok()
            } else {
                std::fs::copy(file, &target).is_ok()
            };
            if copied {
                out.push(target);
            }
        }
        out
    }

    fn copy_dir(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
        std::fs::create_dir_all(to)?;
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let target = to.join(entry.file_name());
            if entry.path().is_dir() {
                copy_dir(&entry.path(), &target)?;
            } else {
                std::fs::copy(entry.path(), target)?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ sidebar
    // Painted tree like Codex: loose chats, then projects with their chats.

    #[derive(Clone, Copy, PartialEq)]
    enum Side {
        Chat(usize),
        Project(usize),
        ProjectChat(usize),
        NewProject,
        /// "Показать больше" under a project; usize::MAX = loose chats.
        More(usize),
    }

    thread_local! {
        static SIDE_HITS: RefCell<Vec<(Rect, Side)>> = const { RefCell::new(Vec::new()) };
        static SIDE_HOVER: std::cell::Cell<Option<Side>> = const { std::cell::Cell::new(None) };
        static FOLDED: RefCell<Vec<std::path::PathBuf>> = const { RefCell::new(Vec::new()) };
        static SHOW_ALL: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    fn same_dir(a: &std::path::Path, b: &std::path::Path) -> bool {
        agent::inside(a, b) && agent::inside(b, a)
    }

    unsafe fn side_chat(c: &Canvas, s: &State, r: Rect, i: usize, hovered: bool) {
        let p = c.theme;
        let selected = s.page == CHAT && i == s.draft;
        if selected {
            c.rounded(r, p.tint, 10);
            c.rounded(rect(r.l, r.t + 8, 3, r.b - r.t - 16), p.accent, 2);
        } else if hovered {
            c.rounded(r, mix(p.nav, p.active, 1.0), 10);
        }
        let ink = if selected {
            p.accent
        } else if hovered {
            p.ink
        } else {
            mix(p.muted, p.ink, 0.6)
        };
        c.row(10, ink, rect(r.l + 12, r.t, r.r - r.l - 34, r.b - r.t), &s.draft_title(i));
        if s.pending.as_ref().is_some_and(|x| x.draft == i) {
            c.dot((r.r - 14) as f32, (r.t + r.b) as f32 / 2.0, 3.5, p.accent, 1.0);
        }
    }

    unsafe fn draw_side(c: &Canvas, s: &State, side: i32, bottom: i32) {
        let p = c.theme;
        let hover = SIDE_HOVER.with(|h| h.get());
        let hot = mix(p.nav, p.active, 1.0);
        let mut hits: Vec<(Rect, Side)> = Vec::new();
        let (x, w) = (12, side - 24);
        let mut y = 126;
        let fits = |y: i32, h: i32| y + h <= bottom;
        let visible = |i: usize| !s.drafts[i].talk.is_empty() || i == s.draft;

        // Chats without a project, newest first.
        let loose: Vec<usize> = (0..s.drafts.len())
            .rev()
            .filter(|&i| s.drafts[i].project.is_none() && visible(i))
            .collect();
        c.row(7, p.muted, rect(26, y, w - 14, 20), "ЧАТЫ");
        y += 24;
        let all = SHOW_ALL.with(|v| v.borrow().contains(&usize::MAX));
        for &i in loose.iter().take(if all { loose.len() } else { 5 }) {
            if !fits(y, 30) {
                break;
            }
            let r = rect(x, y, w, 29);
            side_chat(c, s, r, i, hover == Some(Side::Chat(i)));
            hits.push((r, Side::Chat(i)));
            y += 31;
        }
        if loose.len() > 5 && fits(y, 26) {
            let h = hover == Some(Side::More(usize::MAX));
            c.row(0, if h { p.ink } else { p.muted }, rect(x + 12, y, w - 12, 24), if all { "Свернуть" } else { "Показать больше" });
            hits.push((rect(x, y, w, 24), Side::More(usize::MAX)));
            y += 26;
        }

        // Projects, each with its chats.
        y += 12;
        if fits(y, 24) {
            c.row(7, p.muted, rect(26, y, w - 44, 20), "ПРОЕКТЫ");
            let plus = rect(x + w - 26, y - 3, 26, 26);
            let h = hover == Some(Side::NewProject);
            if h {
                c.rounded(plus, hot, 8);
            }
            c.icon(Icon::Plus, plus, 14, if h { p.accent } else { p.muted });
            hits.push((plus, Side::NewProject));
            y += 26;
        }
        if s.projects.is_empty() && fits(y, 24) {
            c.row(0, p.muted, rect(x + 12, y, w - 12, 22), "+ папка, где Nova будет работать");
        }
        for (pi, project) in s.projects.iter().enumerate() {
            if !fits(y, 30) {
                break;
            }
            let folded = FOLDED.with(|f| f.borrow().iter().any(|q| same_dir(q, project)));
            let row = rect(x, y, w, 29);
            let near = matches!(hover, Some(Side::Project(k)) | Some(Side::ProjectChat(k)) if k == pi);
            if near {
                c.rounded(row, hot, 10);
            }
            let here = s.page == CHAT && s.drafts[s.draft].project.as_deref().is_some_and(|q| same_dir(q, project));
            let ink = if here { p.accent } else { mix(p.muted, p.ink, 0.8) };
            c.icon(if folded { Icon::ChevronRight } else { Icon::Library }, rect(x + 8, y, 20, 29), 15, ink);
            c.row(1, ink, rect(x + 34, y, w - 66, 29), &project_name(project));
            if near {
                let plus = rect(x + w - 28, y + 2, 25, 25);
                let on = hover == Some(Side::ProjectChat(pi));
                if on {
                    c.rounded(plus, mix(hot, p.border, 0.5), 8);
                }
                c.icon(Icon::Plus, plus, 13, if on { p.accent } else { p.muted });
                hits.push((plus, Side::ProjectChat(pi)));
            }
            hits.push((row, Side::Project(pi)));
            y += 31;
            if folded {
                continue;
            }
            let chats: Vec<usize> = (0..s.drafts.len())
                .rev()
                .filter(|&i| visible(i) && s.drafts[i].project.as_deref().is_some_and(|q| same_dir(q, project)))
                .collect();
            let all = SHOW_ALL.with(|v| v.borrow().contains(&pi));
            for &i in chats.iter().take(if all { chats.len() } else { 4 }) {
                if !fits(y, 30) {
                    break;
                }
                let r = rect(x + 18, y, w - 18, 29);
                side_chat(c, s, r, i, hover == Some(Side::Chat(i)));
                hits.push((r, Side::Chat(i)));
                y += 31;
            }
            if chats.len() > 4 && fits(y, 26) {
                let h = hover == Some(Side::More(pi));
                c.row(0, if h { p.ink } else { p.muted }, rect(x + 30, y, w - 30, 24), if all { "Свернуть" } else { "Показать больше" });
                hits.push((rect(x + 18, y, w - 18, 24), Side::More(pi)));
                y += 26;
            }
            y += 4;
        }
        SIDE_HITS.with(|h| *h.borrow_mut() = hits);
    }

    fn side_hit(dpi: i32, point: Point) -> Option<Side> {
        let at = Point {
            x: point.x * 96 / dpi,
            y: point.y * 96 / dpi,
        };
        SIDE_HITS.with(|h| h.borrow().iter().find(|(r, _)| contains(*r, at)).map(|&(_, k)| k))
    }

    unsafe fn hover_side(hwnd: Hwnd, point: Point) -> bool {
        let dpi = STATE.with(|s| s.borrow().dpi);
        let hit = side_hit(dpi, point);
        if SIDE_HOVER.with(|h| h.replace(hit)) != hit {
            let side = window_layout(hwnd, dpi).side;
            InvalidateRect(hwnd, &scaled(rect(0, 0, side, 4000), dpi), 0);
        }
        false
    }

    unsafe fn click_side(hwnd: Hwnd, point: Point) -> bool {
        let dpi = STATE.with(|s| s.borrow().dpi);
        let Some(hit) = side_hit(dpi, point) else {
            return false;
        };
        let toggle = |list: &RefCell<Vec<usize>>, k: usize| {
            let mut list = list.borrow_mut();
            match list.iter().position(|&x| x == k) {
                Some(at) => {
                    list.remove(at);
                }
                None => list.push(k),
            }
        };
        match hit {
            Side::Chat(i) => {
                navigate_draft(Some(i));
                STATE.with(|s| apply_place(&mut s.borrow_mut()));
            }
            Side::NewProject => new_project(hwnd),
            Side::ProjectChat(pi) => {
                if let Some(project) = STATE.with(|s| s.borrow().projects.get(pi).cloned()) {
                    FOLDED.with(|f| f.borrow_mut().retain(|q| !same_dir(q, &project)));
                    set_place(project, true);
                }
            }
            Side::Project(pi) => {
                if let Some(project) = STATE.with(|s| s.borrow().projects.get(pi).cloned()) {
                    FOLDED.with(|f| {
                        let mut f = f.borrow_mut();
                        match f.iter().position(|q| same_dir(q, &project)) {
                            Some(at) => {
                                f.remove(at);
                            }
                            None => f.push(project),
                        }
                    });
                }
            }
            Side::More(k) => SHOW_ALL.with(|v| toggle(v, k)),
        }
        let focus = STATE.with(|s| s.borrow().controls[FOCUS]);
        sync_captions();
        sync_send();
        relayout(hwnd);
        show_transcript();
        InvalidateRect(hwnd, null(), 0);
        if matches!(hit, Side::Chat(_) | Side::ProjectChat(_) | Side::NewProject) {
            SetFocus(focus);
        }
        true
    }

    /// Puts the open chat in a project (or on the whole PC). A chat that
    /// already has messages keeps its place; a new chat is opened instead.
    unsafe fn set_place(folder: std::path::PathBuf, sandbox: bool) {
        let busy = STATE.with(|s| {
            let s = s.borrow();
            !s.talk().is_empty()
        });
        if busy {
            navigate_draft(None);
        }
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            let index = s.draft;
            if sandbox {
                s.drafts[index].project = Some(folder);
            } else {
                s.drafts[index].project = None;
                save_workspace(&folder, false);
                s.home = folder;
            }
            apply_place(&mut s);
        });
    }

    fn add_project(folder: &std::path::Path) {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            if !s.projects.iter().any(|p| agent::inside(p, folder) && agent::inside(folder, p)) {
                s.projects.push(folder.to_path_buf());
                save_projects(&s.projects);
            }
        });
    }

    unsafe fn new_project(hwnd: Hwnd) {
        if let Some(folder) = pick_folder(hwnd, "Папка проекта: Nova будет работать только в ней (можно создать новую)") {
            add_project(&folder);
            set_place(folder, true);
        }
    }

    /// The folder chip's menu: projects, new project, add files, whole PC.
    unsafe fn project_menu(hwnd: Hwnd, chip: Hwnd) {
        const NEW_PROJECT: usize = 1;
        const ADD_FILES: usize = 2;
        const OPEN_FOLDER: usize = 3;
        const WHOLE_PC: usize = 4;
        const FORGET: usize = 5;
        const FIRST: usize = 100;
        let (current, sandbox, projects) = STATE.with(|s| {
            let s = s.borrow();
            (s.workspace.clone(), s.sandbox, s.projects.clone())
        });
        let menu = CreatePopupMenu();
        for (i, project) in projects.iter().enumerate() {
            let on = sandbox && agent::inside(project, &current) && agent::inside(&current, project);
            let flags = if on { 0x8 } else { 0 }; // MF_CHECKED
            AppendMenuW(menu, flags, FIRST + i, wide(&format!("Проект: {}", project_name(project))).as_ptr());
        }
        if !projects.is_empty() {
            AppendMenuW(menu, 0x800, 0, null()); // separator
        }
        AppendMenuW(menu, 0, NEW_PROJECT, wide("Новый проект…").as_ptr());
        let in_project = if sandbox { 0 } else { 0x1 }; // MF_GRAYED
        AppendMenuW(menu, in_project, ADD_FILES, wide("Добавить файлы в проект…").as_ptr());
        AppendMenuW(menu, in_project, OPEN_FOLDER, wide("Открыть папку проекта").as_ptr());
        AppendMenuW(menu, in_project, FORGET, wide("Убрать проект из списка").as_ptr());
        AppendMenuW(menu, 0x800, 0, null());
        let whole = if sandbox { 0 } else { 0x8 };
        AppendMenuW(menu, whole, WHOLE_PC, wide("Весь компьютер (без проекта)…").as_ptr());
        let mut r = [0i32; 4];
        GetWindowRect(chip, &mut r);
        // TPM_RETURNCMD | TPM_BOTTOMALIGN: open upward from the chip.
        let picked = TrackPopupMenu(menu, 0x100 | 0x20, r[0], r[1] - 4, 0, hwnd, null()) as usize;
        DestroyMenu(menu);
        match picked {
            NEW_PROJECT => new_project(hwnd),
            ADD_FILES => {
                let files = pick_files(hwnd);
                attach(hwnd, files);
            }
            OPEN_FOLDER => {
                let _ = std::process::Command::new("explorer").arg(&current).spawn();
            }
            FORGET => {
                STATE.with(|s| {
                    let mut s = s.borrow_mut();
                    let same = |p: &std::path::Path| agent::inside(p, &current) && agent::inside(&current, p);
                    s.projects.retain(|p| !same(p));
                    save_projects(&s.projects);
                    for d in s.drafts.iter_mut() {
                        if d.project.as_deref().is_some_and(same) {
                            d.project = None;
                        }
                    }
                    apply_place(&mut s);
                    save_chats(&s);
                });
            }
            WHOLE_PC => {
                if let Some(folder) = pick_folder(hwnd, "Рабочая папка Nova (доступ ко всему ПК)") {
                    set_place(folder, false);
                }
            }
            i if i >= FIRST && i - FIRST < projects.len() => set_place(projects[i - FIRST].clone(), true),
            _ => {}
        }
        sync_captions();
        relayout(hwnd);
        InvalidateRect(hwnd, null(), 0);
    }

    #[link(name = "shell32")]
    extern "system" {
        fn DragAcceptFiles(hwnd: Hwnd, accept: i32);
        fn DragQueryFileW(drop: Handle, index: u32, out: *mut u16, count: u32) -> u32;
        fn DragFinish(drop: Handle);
        fn SHBrowseForFolderW(info: *mut BrowseInfo) -> *mut c_void;
        fn SHGetPathFromIDListW(list: *const c_void, out: *mut u16) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, flags: u32) -> i32;
        fn CoTaskMemFree(memory: *mut c_void);
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(info: *mut OpenFileName) -> i32;
    }

    #[repr(C)]
    struct BrowseInfo {
        owner: Hwnd,
        root: *const c_void,
        display: *mut u16,
        title: *const u16,
        flags: u32,
        callback: usize,
        lparam: isize,
        image: i32,
    }

    #[repr(C)]
    struct OpenFileName {
        size: u32,
        owner: Hwnd,
        instance: Handle,
        filter: *const u16,
        custom_filter: *mut u16,
        max_custom_filter: u32,
        filter_index: u32,
        file: *mut u16,
        max_file: u32,
        file_title: *mut u16,
        max_file_title: u32,
        initial_dir: *const u16,
        title: *const u16,
        flags: u32,
        file_offset: u16,
        file_extension: u16,
        default_ext: *const u16,
        cust_data: isize,
        hook: usize,
        template: *const u16,
        reserved: *mut c_void,
        reserved2: u32,
        flags_ex: u32,
    }

    unsafe fn pick_folder(hwnd: Hwnd, title: &str) -> Option<std::path::PathBuf> {
        let mut display = [0u16; 260];
        let title = wide(title);
        let mut info = BrowseInfo {
            owner: hwnd,
            root: null(),
            display: display.as_mut_ptr(),
            title: title.as_ptr(),
            flags: 0x1 | 0x40, // BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE
            callback: 0,
            lparam: 0,
            image: 0,
        };
        let list = SHBrowseForFolderW(&mut info);
        if list.is_null() {
            return None;
        }
        let mut path = [0u16; 1024];
        let ok = SHGetPathFromIDListW(list, path.as_mut_ptr()) != 0;
        CoTaskMemFree(list);
        let len = path.iter().position(|&c| c == 0).unwrap_or(0);
        (ok && len > 0).then(|| std::path::PathBuf::from(String::from_utf16_lossy(&path[..len])))
    }

    unsafe fn pick_files(hwnd: Hwnd) -> Vec<std::path::PathBuf> {
        let mut buffer = vec![0u16; 32 * 1024];
        let filter: Vec<u16> = "Все файлы\0*.*\0Картинки\0*.png;*.jpg;*.jpeg;*.bmp;*.gif;*.webp\0Видео\0*.mp4;*.mkv;*.webm;*.mov;*.avi\0\0"
            .encode_utf16()
            .collect();
        let title = wide("Файлы для Nova");
        let mut info: OpenFileName = zeroed();
        info.size = size_of::<OpenFileName>() as u32;
        info.owner = hwnd;
        info.filter = filter.as_ptr();
        info.filter_index = 1;
        info.file = buffer.as_mut_ptr();
        info.max_file = buffer.len() as u32;
        info.title = title.as_ptr();
        info.flags = 0x200 | 0x80000 | 0x1000 | 0x800; // multi-select, explorer, must exist
        if GetOpenFileNameW(&mut info) == 0 {
            return Vec::new();
        }
        let parts: Vec<String> = buffer
            .split(|&c| c == 0)
            .take_while(|part| !part.is_empty())
            .map(String::from_utf16_lossy)
            .collect();
        match parts.as_slice() {
            [] => Vec::new(),
            [single] => vec![std::path::PathBuf::from(single)],
            [dir, files @ ..] => files.iter().map(|f| std::path::Path::new(dir).join(f)).collect(),
        }
    }

    /// Adds "[файл] path" lines to the message box.
    unsafe fn attach(hwnd: Hwnd, files: Vec<std::path::PathBuf>) {
        if files.is_empty() {
            return;
        }
        // In a project the files are copied in, so the agent can reach them.
        let (project, sandbox) = STATE.with(|s| {
            let s = s.borrow();
            (s.workspace.clone(), s.sandbox)
        });
        let files = if sandbox { copy_into(&project, &files) } else { files };
        if files.is_empty() {
            return;
        }
        let edit = STATE.with(|s| s.borrow().controls[FOCUS]);
        let mut text = read_text(edit, usize::MAX);
        if !text.is_empty() && !text.ends_with('\n') {
            text.push_str("\r\n");
        }
        for file in files {
            let shown = match file.strip_prefix(&project) {
                Ok(rel) if sandbox => rel.display().to_string(),
                _ => file.display().to_string(),
            };
            text.push_str(&format!("[файл] {shown}\r\n"));
        }
        SetWindowTextW(edit, wide(&text).as_ptr());
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.page = CHAT;
            s.editing = text.clone();
        });
        SendMessageW(edit, 0x00B1, usize::MAX, -1);
        SetFocus(edit);
        sync_send();
        relayout(hwnd);
    }

    unsafe fn dropped(hwnd: Hwnd, drop: Handle) {
        let count = DragQueryFileW(drop, u32::MAX, null_mut(), 0);
        let mut files = Vec::new();
        for i in 0..count.min(32) {
            let mut buf = [0u16; 1024];
            let n = DragQueryFileW(drop, i, buf.as_mut_ptr(), buf.len() as u32) as usize;
            if n > 0 {
                files.push(std::path::PathBuf::from(String::from_utf16_lossy(&buf[..n])));
            }
        }
        DragFinish(drop);
        attach(hwnd, files);
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalAlloc(flags: u32, bytes: usize) -> Handle;
        fn GlobalLock(memory: Handle) -> *mut c_void;
        fn GlobalUnlock(memory: Handle) -> i32;
        fn GlobalFree(memory: Handle) -> Handle;
    }

    unsafe fn copy_text(hwnd: Hwnd, text: &str) -> bool {
        let text: Vec<u16> = text
            .replace("\r\n", "\n")
            .replace('\n', "\r\n")
            .encode_utf16()
            .chain([0])
            .collect();
        if OpenClipboard(hwnd) == 0 {
            return false;
        }
        EmptyClipboard();
        let memory = GlobalAlloc(0x0002, text.len() * 2); // GMEM_MOVEABLE
        let mut done = false;
        if memory != 0 {
            let target = GlobalLock(memory) as *mut u16;
            if !target.is_null() {
                std::ptr::copy_nonoverlapping(text.as_ptr(), target, text.len());
                GlobalUnlock(memory);
                done = SetClipboardData(13, memory) != 0; // CF_UNICODETEXT
            }
            if !done {
                GlobalFree(memory);
            }
        }
        CloseClipboard();
        done
    }

    /// Mouse wheel over the chat transcript.
    unsafe fn scroll_chat(hwnd: Hwnd, delta: i32) -> bool {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            if s.page != CHAT || s.talk().is_empty() {
                return false;
            }
            let g = window_layout(hwnd, s.dpi);
            let area = g.messages();
            let max = (CONTENT.with(|h| h.get()) - (area.b - area.t - 36)).max(0);
            s.scroll = (s.scroll + delta * 72 / 120).clamp(0, max);
            InvalidateRect(hwnd, &scaled(area, s.dpi), 0);
            true
        })
    }

    /// Copy buttons under replies and the jump-to-latest pill.
    unsafe fn click_chat(hwnd: Hwnd, point: Point) -> bool {
        let (dpi, page) = STATE.with(|s| {
            let s = s.borrow();
            (s.dpi, s.page)
        });
        if page != CHAT {
            return false;
        }
        let at = Point {
            x: point.x * 96 / dpi,
            y: point.y * 96 / dpi,
        };
        let g = window_layout(hwnd, dpi);
        let area = g.messages();
        if !contains(area, at) {
            return false;
        }
        let pill = rect((g.composer.l + g.composer.r) / 2 - 70, area.b - 40, 140, 28);
        let scrolled = STATE.with(|s| s.borrow().scroll > 0);
        if scrolled && contains(pill, at) {
            STATE.with(|s| s.borrow_mut().scroll = 0);
            InvalidateRect(hwnd, null(), 0);
            return true;
        }
        let hit = COPY_HITS.with(|hits| {
            hits.borrow()
                .iter()
                .find(|(r, _)| contains(*r, at))
                .map(|&(_, index)| index)
        });
        let Some(index) = hit else {
            return false;
        };
        let text = STATE.with(|s| s.borrow().talk().get(index).map(|(_, text)| text.clone()));
        if let Some(text) = text {
            if copy_text(hwnd, text.trim()) {
                STATE.with(|s| s.borrow_mut().copied = Some((index, Instant::now())));
                InvalidateRect(hwnd, null(), 0);
                kick(hwnd);
            }
        }
        true
    }

    /// Draws a muted placeholder in the empty message box.
    unsafe extern "system" fn composer_proc(
        hwnd: Hwnd,
        msg: u32,
        w: usize,
        l: isize,
        id: usize,
        _: usize,
    ) -> isize {
        let result = DefSubclassProc(hwnd, msg, w, l);
        if msg == 0x000F && GetWindowTextLengthW(hwnd) == 0 {
            let dc = GetDC(hwnd);
            if dc != 0 {
                let (font, ink) = STATE.with(|s| match s.try_borrow() {
                    Ok(s) => (s.fonts[if s.large { 5 } else { 1 }], s.theme.muted),
                    Err(_) => (0, 0x8C8A84),
                });
                let mut r = Rect::default();
                GetClientRect(hwnd, &mut r);
                r.l += 2;
                r.t += 1;
                let old = SelectObject(dc, font);
                SetBkMode(dc, 1);
                SetTextColor(dc, color(ink));
                let label = match ENGINE.load(std::sync::atomic::Ordering::Relaxed) {
                    2 => "Напишите сообщение для Nova…",
                    1 => "Движок загружается — можно начать писать…",
                    _ => "Запустите движок, чтобы начать разговор…",
                };
                let text = wide(label);
                DrawTextW(dc, text.as_ptr(), (text.len() - 1) as i32, &mut r, 0x10 | 0x800);
                SelectObject(dc, old);
                ReleaseDC(hwnd, dc);
            }
        } else if msg == 0x0082 {
            RemoveWindowSubclass(hwnd, composer_proc, id);
        }
        result
    }

    /// Windows "Show animations in Windows" (SPI_GETCLIENTAREAANIMATION).
    unsafe fn motion_enabled() -> bool {
        let mut on: i32 = 1;
        if SystemParametersInfoW(0x1042, 0, (&mut on as *mut i32).cast(), 0) == 0 {
            return true;
        }
        on != 0
    }

    /// Starts the animation clock if it is idle.
    unsafe fn kick(hwnd: Hwnd) {
        let start = STATE.with(|s| {
            let mut s = s.borrow_mut();
            if s.anim.running {
                return false;
            }
            s.anim.running = true;
            s.anim.last = Some(Instant::now());
            true
        });
        if start {
            SetTimer(hwnd, ANIM_TIMER, 15, null());
            tick(hwnd);
        }
    }

    fn approach(value: &mut f32, target: f32, rate: f32, dt: f32) -> bool {
        if *value == target {
            return false;
        }
        *value += (target - *value) * (1.0 - (-rate * dt).exp());
        if (*value - target).abs() < 0.004 {
            *value = target;
        }
        true
    }

    /// Advances every animation one frame and repaints only what moved.
    unsafe fn tick(hwnd: Hwnd) {
        let now = Instant::now();
        let iconic = IsIconic(hwnd) != 0;
        let mut controls = Vec::new();
        let mut areas = Vec::new();
        let mut overlay = None;
        let mut finished_fade = false;
        let (running, dpi) = STATE.with(|state| {
            let mut guard = state.borrow_mut();
            let s = &mut *guard;
            let enabled = s.anim.enabled;
            // With animations off every value snaps to its target in one step.
            let dt = if enabled {
                s.anim
                    .last
                    .map_or(0.0, |last| now.duration_since(last).as_secs_f32())
                    .min(0.05)
            } else {
                10.0
            };
            s.anim.last = Some(now);
            let g = window_layout(hwnd, s.dpi);
            let mut active = false;

            for id in 0..COUNT {
                let control = s.controls[id];
                let target = f32::from(control != 0 && s.hover == control);
                if approach(&mut s.anim.hover[id], target, 16.0, dt) {
                    controls.push(control);
                }
                active |= s.anim.hover[id] != target;
            }
            for (id, on) in [(MODE, s.build), (FONT, s.large)] {
                let target = f32::from(on);
                if approach(&mut s.anim.toggle[id], target, 13.0, dt) {
                    controls.push(s.controls[id]);
                }
                active |= s.anim.toggle[id] != target;
            }
            let target = f32::from(s.focused);
            if approach(&mut s.anim.focus, target, 14.0, dt) && s.page == CHAT {
                areas.push(inflate(g.composer, 8));
            }
            active |= s.anim.focus != target;

            if s.anim.mesh < 1.0 {
                s.anim.mesh = (s.anim.mesh + dt / 0.55).min(1.0);
                if s.page == STUDIO {
                    areas.push(g.viewport());
                }
                active = true;
            }
            if s.anim.monitor < 1.0 {
                s.anim.monitor = (s.anim.monitor + dt / 0.8).min(1.0);
                if s.page == MONITOR {
                    areas.push(rect(g.x, 150, g.width, 160));
                }
                active = true;
            }
            if let Some((from, t)) = s.anim.view {
                let t = (t + dt / 0.42).min(1.0);
                let e = ease_in_out(t);
                let tau = std::f32::consts::TAU;
                let mut turn = (0.65 - from[0]).rem_euclid(tau);
                if turn > tau / 2.0 {
                    turn -= tau;
                }
                s.studio.yaw = (from[0] + turn * e).rem_euclid(tau);
                s.studio.pitch = from[1] + (0.47 - from[1]) * e;
                s.studio.zoom = from[2] + (1.0 - from[2]) * e;
                s.anim.view = (t < 1.0).then_some((from, t));
                areas.push(g.viewport());
                active = true;
            }
            if s.anim.fade < 1.0 {
                s.anim.fade = (s.anim.fade + dt / 0.24).min(1.0);
                let alpha = (255.0 * (1.0 - ease_out(s.anim.fade))).round() as u8;
                overlay = Some((s.anim.overlay, alpha));
                finished_fade = s.anim.fade >= 1.0;
                active = true;
            }

            let hero = s.page == CHAT && s.talk().is_empty();
            let spinner = s.page == STUDIO
                && (s.studio.busy.is_some() || (!s.studio.ready && s.studio.worker.is_some()));
            // Typing dots while a reply is pending, the engine chip while it loads,
            // and the "Скопировано" note until it expires.
            let typing = s.page == CHAT && s.pending.is_some() && !hero;
            let loading = s.page == CHAT
                && ENGINE.load(std::sync::atomic::Ordering::Relaxed) == 1;
            let copied = s.page == CHAT
                && s.copied.is_some_and(|(_, at)| at.elapsed().as_secs_f32() < 1.8);
            if enabled && !iconic && (hero || spinner || typing || loading || copied) {
                s.anim.phase += dt;
                if hero {
                    areas.push(g.hero());
                }
                if typing || copied {
                    areas.push(g.messages());
                }
                if loading {
                    areas.push(rect(g.composer.l, g.composer.b - 46, 260, 40));
                }
                if spinner {
                    areas.push(g.status_pill());
                }
                active = true;
            }
            if !active {
                s.anim.running = false;
            }
            (active, s.dpi)
        });
        for control in controls {
            if control != 0 {
                InvalidateRect(control, null(), 0);
            }
        }
        for area in areas {
            InvalidateRect(hwnd, &scaled(area, dpi), 0);
        }
        if let Some((window, alpha)) = overlay {
            if window != 0 {
                SetLayeredWindowAttributes(window, 0, alpha, 2);
            }
        }
        if finished_fade {
            end_fade();
        }
        if !running {
            KillTimer(hwnd, ANIM_TIMER);
        }
    }

    /// Freezes the current frame in a layered overlay that then fades out,
    /// cross-fading every surface, native edits included, into the new state.
    unsafe fn begin_fade(hwnd: Hwnd) {
        let (enabled, overlay) = STATE.with(|s| {
            let s = s.borrow();
            (s.anim.enabled, s.anim.overlay)
        });
        if !enabled || overlay == 0 || IsIconic(hwnd) != 0 {
            return;
        }
        end_fade();
        let mut r = Rect::default();
        GetClientRect(hwnd, &mut r);
        if r.r <= 0 || r.b <= 0 {
            return;
        }
        let screen = GetDC(hwnd);
        if screen == 0 {
            return;
        }
        let dc = CreateCompatibleDC(screen);
        let bitmap = if dc != 0 {
            CreateCompatibleBitmap(screen, r.r, r.b)
        } else {
            0
        };
        ReleaseDC(hwnd, screen);
        if bitmap == 0 {
            if dc != 0 {
                DeleteDC(dc);
            }
            return;
        }
        let old = SelectObject(dc, bitmap);
        // PW_CLIENTONLY | PW_RENDERFULLCONTENT
        if PrintWindow(hwnd, dc, 3) == 0 {
            SelectObject(dc, old);
            DeleteObject(bitmap);
            DeleteDC(dc);
            return;
        }
        let mut origin = Point::default();
        ClientToScreen(hwnd, &mut origin);
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.anim.snapshot = Some((dc, bitmap, old));
            s.anim.fade = 0.0;
        });
        SetLayeredWindowAttributes(overlay, 0, 255, 2);
        SetWindowPos(overlay, 0, origin.x, origin.y, r.r, r.b, 0x0010 | 0x0040);
        InvalidateRect(overlay, null(), 0);
        UpdateWindow(overlay);
        kick(hwnd);
    }

    unsafe fn end_fade() {
        let (overlay, snapshot) = STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.anim.fade = 1.0;
            (s.anim.overlay, s.anim.snapshot.take())
        });
        if overlay != 0 {
            ShowWindow(overlay, 0);
        }
        if let Some((dc, bitmap, old)) = snapshot {
            SelectObject(dc, old);
            DeleteObject(bitmap);
            DeleteDC(dc);
        }
    }

    unsafe extern "system" fn overlay_proc(hwnd: Hwnd, msg: u32, w: usize, l: isize) -> isize {
        match msg {
            0x000F => {
                let mut paint: Paint = zeroed();
                let dc = BeginPaint(hwnd, &mut paint);
                if dc != 0 {
                    if let Some((source, _, _)) = STATE.with(|s| s.borrow().anim.snapshot) {
                        let mut r = Rect::default();
                        GetClientRect(hwnd, &mut r);
                        BitBlt(dc, 0, 0, r.r, r.b, source, 0, 0, 0x00CC0020);
                    }
                }
                EndPaint(hwnd, &paint);
                0
            }
            0x0014 => 1,
            0x0084 => -1,
            0x0021 => 3,
            _ => DefWindowProcW(hwnd, msg, w, l),
        }
    }

    unsafe fn paint_window(hwnd: Hwnd) {
        let mut paint: Paint = zeroed();
        let dc = BeginPaint(hwnd, &mut paint);
        if dc == 0 {
            return;
        }
        let mut r = Rect::default();
        GetClientRect(hwnd, &mut r);
        let buffer = CreateCompatibleDC(dc);
        let bitmap = if buffer != 0 {
            CreateCompatibleBitmap(dc, r.r, r.b)
        } else {
            0
        };
        if bitmap != 0 {
            let old = SelectObject(buffer, bitmap);
            render(hwnd, buffer);
            let area = paint.region;
            BitBlt(
                dc,
                area.l,
                area.t,
                area.r - area.l,
                area.b - area.t,
                buffer,
                area.l,
                area.t,
                0x00CC0020,
            );
            SelectObject(buffer, old);
            DeleteObject(bitmap);
        } else {
            render(hwnd, dc);
        }
        if buffer != 0 {
            DeleteDC(buffer);
        }
        EndPaint(hwnd, &paint);
    }

    unsafe extern "system" fn wnd(hwnd: Hwnd, msg: u32, w: usize, l: isize) -> isize {
        match msg {
            0x0001 => {
                let mut controls = [0; COUNT];
                for id in [NEW]
                    .into_iter()
                    .chain(DRAFT..DRAFT + MAX_DRAFTS)
                    .chain([MODELS, CHAT, STUDIO, MONITOR, SETTINGS, MODEL_TOP, THEME])
                    .chain([
                        START_PLAN,
                        START_CODE,
                        FOCUS,
                        SEND,
                        START_ENGINE,
                        FOLDER,
                        ATTACH,
                        MODE_CHIP,
                        TRANSCRIPT,
                        REFRESH,
                        MODE,
                        FONT,
                        ROTATE,
                        SHAPE_BOX,
                        SHAPE_CYLINDER,
                        SHAPE_CONE,
                        DIM,
                        DIM + 1,
                        DIM + 2,
                        BUILD_PART,
                        NOTES,
                        INSPECT,
                        STL,
                        MF,
                        GLB,
                        HISTORY,
                    ])
                {
                    controls[id] = control(hwnd, id);
                }
                if controls.contains(&0) {
                    return -1;
                }
                STATE.with(|s| s.borrow_mut().controls = controls);
                DragAcceptFiles(hwnd, 1);
                apply_palette(hwnd, LIGHT);
                set_fonts((GetDpiForWindow(hwnd) as i32).max(96));
                sync_send();
                sync_studio_buttons();
                relayout(hwnd);
                0
            }
            0x0005 => {
                if w != 1 {
                    relayout(hwnd);
                }
                0
            }
            0x000F => {
                paint_window(hwnd);
                0
            }
            0x0014 => 1,
            0x0024 if l != 0 => {
                let dpi = (GetDpiForWindow(hwnd) as i32).max(96);
                let mut r = rect(0, 0, scale(740, dpi), scale(580, dpi));
                AdjustWindowRectExForDpi(&mut r, WINDOW, 0, 0, dpi as u32);
                let min_max = &mut *(l as *mut MinMax);
                min_max.min_track.x = r.r - r.l;
                min_max.min_track.y = r.b - r.t;
                0
            }
            0x002B if l != 0 => draw_button(&*(l as *const DrawItem)),
            0x0133 | 0x0138 => {
                let (controls, theme, brush, panel, view) = STATE.with(|s| {
                    let s = s.borrow();
                    (s.controls, s.theme, s.brush, s.panel_brush, s.view_brush)
                });
                let background = match l {
                    child if child == controls[FOCUS] => Some((theme.panel, theme.ink, panel)),
                    child if child == controls[HISTORY] => Some((PLOT, PLOT_INK, view)),
                    child if child == controls[TRANSCRIPT]
                        || controls[NOTES..HISTORY].contains(&child) =>
                    {
                        Some((theme.bg, theme.ink, brush))
                    }
                    _ => None,
                };
                if let Some((background, foreground, brush)) = background {
                    SetTextColor(w as Hdc, color(foreground));
                    SetBkColor(w as Hdc, color(background));
                    return brush;
                }
                DefWindowProcW(hwnd, msg, w, l)
            }

            0x0111 => {
                let id = (w & 0xFFFF).wrapping_sub(BASE);
                if id >= COUNT {
                    return DefWindowProcW(hwnd, msg, w, l);
                }
                match w >> 16 {
                    0 => command(hwnd, id),
                    0x0300 => edit_changed(hwnd, id, l),
                    _ => {}
                }
                0
            }
            0x02E0 if l != 0 => {
                set_fonts(((w & 0xFFFF) as i32).max(96));
                let r = *(l as *const Rect);
                MoveWindow(hwnd, r.l, r.t, r.r - r.l, r.b - r.t, 1);
                relayout(hwnd);
                0
            }
            0x0233 => {
                dropped(hwnd, w as Handle);
                0
            }
            CAD_UPDATED => {
                update_cad(hwnd);
                0
            }
            CHAT_UPDATED => {
                if w == 2 {
                    tool_done(hwnd);
                } else {
                    chat_updated(hwnd, w == 1);
                }
                0
            }
            0x0201 if begin_orbit(hwnd, mouse_point(l)) => 0,
            0x0200 if move_orbit(hwnd, mouse_point(l)) => 0,
            0x0202 | 0x0215 => {
                let was_dragging = STATE.with(|s| s.borrow_mut().studio.drag.take().is_some());
                if was_dragging && msg == 0x0202 {
                    ReleaseCapture();
                }
                DefWindowProcW(hwnd, msg, w, l)
            }
            0x020A if zoom_view(hwnd, mouse_point(l), ((w >> 16) as i16) as f32) => 0,
            0x020A if scroll_chat(hwnd, ((w >> 16) as i16) as i32) => 0,
            0x0201 if click_side(hwnd, mouse_point(l)) => 0,
            0x0200 if hover_side(hwnd, mouse_point(l)) => 0,
            0x0201 if click_chat(hwnd, mouse_point(l)) => 0,
            0x0010
                if STATE
                    .with(|s| matches!(s.borrow().studio.busy, Some(CadCommand::Export(_)))) =>
            {
                STATE.with(|s| s.borrow_mut().studio.close_when_idle = true);
                InvalidateRect(hwnd, null(), 0);
                0
            }
            0x0002 => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, w, l),
        }
    }

    pub fn run() -> i32 {
        unsafe {
            START.get_or_init(Instant::now);
            CoInitializeEx(null_mut(), 2);
            let Some(_art) = art::Runtime::start() else {
                return 4;
            };
            SetProcessDpiAwarenessContext(-4);
            let instance = GetModuleHandleW(null());
            let class = wide("NovaDesktopWorkspace");
            let icon = include_bytes!("nova_desktop/app-icon.png");
            let icon = CreateIconFromResourceEx(
                icon.as_ptr(),
                icon.len() as u32,
                1,
                0x00030000,
                32,
                32,
                0,
            );
            let window_class = WndClass {
                style: 3,
                proc: Some(wnd),
                cls_extra: 0,
                wnd_extra: 0,
                instance,
                icon,
                cursor: LoadCursorW(0, 32512usize as *const u16),
                brush: 0,
                menu: null(),
                name: class.as_ptr(),
            };
            if RegisterClassW(&window_class) == 0 {
                return 1;
            }
            let dpi = (GetDpiForSystem() as i32).max(96);
            let mut work = Rect::default();
            let (mut width, mut height) = (scale(1160, dpi), scale(760, dpi));
            if SystemParametersInfoW(0x0030, 0, (&mut work as *mut Rect).cast(), 0) != 0 {
                width = width.min(work.r - work.l);
                height = height.min(work.b - work.t);
            }
            let win = CreateWindowExW(
                0,
                class.as_ptr(),
                wide("Nova").as_ptr(),
                WINDOW,
                i32::MIN,
                i32::MIN,
                width,
                height,
                0,
                0,
                instance,
                null_mut::<c_void>(),
            );
            if win == 0 {
                return 2;
            }
            ShowWindow(win, 5);
            SetFocus(STATE.with(|s| s.borrow().controls[FOCUS]));
            watch_engine(win);
            // Open the engine with the app: if the bridge is not up after the first
            // health check, start it in the background.
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(1500));
                if ENGINE.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                    start_bridge(win);
                }
            });
            let mut msg: Msg = zeroed();
            let code = loop {
                let next = GetMessageW(&mut msg, 0, 0, 0);
                if next <= 0 {
                    break if next < 0 { 3 } else { msg.wparam as i32 };
                }
                if msg.message == 0x0100 {
                    match msg.wparam {
                        key @ 0x70..=0x74 => {
                            command(win, key - 0x70);
                            continue;
                        }
                        0x4E if GetKeyState(0x11) < 0 => {
                            command(win, NEW);
                            continue;
                        }
                        0x0D => {
                            let focused = GetFocus();
                            if GetKeyState(0x10) >= 0
                                && STATE.with(|s| s.borrow().controls[FOCUS] == focused)
                            {
                                send_message(win);
                                continue;
                            }
                            let is_button = STATE.with(|s| {
                                let s = s.borrow();
                                s.controls[..FOCUS].contains(&focused)
                                    || s.controls[SEND..NOTES].contains(&focused)
                                    || s.controls[START_PLAN..=START_CODE].contains(&focused)
                                    || s.controls[BUILD_PART..TRANSCRIPT].contains(&focused)
                            });
                            if is_button {
                                SendMessageW(focused, 0x00F5, 0, 0);
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                if IsDialogMessageW(win, &mut msg) == 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            };
            STATE.with(|s| {
                let mut s = s.borrow_mut();
                for object in s
                    .fonts
                    .into_iter()
                    .chain([s.brush, s.panel_brush, s.view_brush])
                {
                    if object != 0 {
                        DeleteObject(object);
                    }
                }
                *s = State::default();
            });
            mcp::shutdown();
            if icon != 0 {
                DestroyIcon(icon);
            }
            code
        }
    }
}
