//! Original 24-unit desktop pictograms, drawn through the system GDI+ renderer.

use std::{ffi::c_void, ptr::null_mut};

#[repr(C)]
struct StartupInput {
    version: u32,
    callback: usize,
    background_thread: i32,
    external_codecs: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Point {
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RectF {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

type Gp = *mut c_void;

#[link(name = "gdiplus")]
extern "system" {
    fn GdiplusStartup(token: *mut usize, input: *const StartupInput, output: Gp) -> i32;
    fn GdiplusShutdown(token: usize);
    fn GdipCreateFromHDC(dc: isize, graphics: *mut Gp) -> i32;
    fn GdipDeleteGraphics(graphics: Gp) -> i32;
    fn GdipCreatePath(mode: i32, path: *mut Gp) -> i32;
    fn GdipDeletePath(path: Gp) -> i32;
    fn GdipAddPathArc(path: Gp, x: f32, y: f32, w: f32, h: f32, start: f32, sweep: f32) -> i32;
    fn GdipClosePathFigure(path: Gp) -> i32;
    fn GdipCreateSolidFill(color: u32, brush: *mut Gp) -> i32;
    fn GdipFillPath(graphics: Gp, brush: Gp, path: Gp) -> i32;
    fn GdipDrawPath(graphics: Gp, pen: Gp, path: Gp) -> i32;
    fn GdipDeleteBrush(brush: Gp) -> i32;
    fn GdipSetSmoothingMode(graphics: Gp, mode: i32) -> i32;
    fn GdipCreatePen1(color: u32, width: f32, unit: i32, pen: *mut Gp) -> i32;
    fn GdipDeletePen(pen: Gp) -> i32;
    fn GdipSetPenLineCap197819(pen: Gp, start: i32, end: i32, dash: i32) -> i32;
    fn GdipSetPenLineJoin(pen: Gp, join: i32) -> i32;
    fn GdipDrawLines(graphics: Gp, pen: Gp, points: *const Point, count: i32) -> i32;
    fn GdipDrawEllipse(graphics: Gp, pen: Gp, x: f32, y: f32, w: f32, h: f32) -> i32;
    fn GdipSetPixelOffsetMode(graphics: Gp, mode: i32) -> i32;
    fn GdipCreateLineBrushFromRect(
        rect: *const RectF,
        color1: u32,
        color2: u32,
        mode: i32,
        wrap: i32,
        brush: *mut Gp,
    ) -> i32;
    fn GdipCreatePathGradientFromPath(path: Gp, brush: *mut Gp) -> i32;
    fn GdipSetPathGradientCenterColor(brush: Gp, color: u32) -> i32;
    fn GdipSetPathGradientSurroundColorsWithCount(
        brush: Gp,
        colors: *const u32,
        count: *mut i32,
    ) -> i32;
    fn GdipAddPathEllipse(path: Gp, x: f32, y: f32, w: f32, h: f32) -> i32;
    fn GdipAddPathBeziers(path: Gp, points: *const Point, count: i32) -> i32;
    fn GdipFillEllipse(graphics: Gp, brush: Gp, x: f32, y: f32, w: f32, h: f32) -> i32;
    fn GdipDrawArc(
        graphics: Gp,
        pen: Gp,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        start: f32,
        sweep: f32,
    ) -> i32;
}

pub struct Runtime(usize);

impl Runtime {
    pub fn start() -> Option<Self> {
        let input = StartupInput {
            version: 1,
            callback: 0,
            background_thread: 0,
            external_codecs: 1,
        };
        let mut token = 0;
        (unsafe { GdiplusStartup(&mut token, &input, null_mut()) } == 0).then_some(Self(token))
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            GdiplusShutdown(self.0);
        }
    }
}

#[derive(Clone, Copy)]
pub enum Icon {
    Chat,
    Library,
    Cube,
    Activity,
    Sliders,
    Plus,
    Draft,
    Plan,
    Code,
    Arrow,
    Send,
    Sun,
    Moon,
    Rotate,
    Cylinder,
    Cone,
    Spark,
    ChevronRight,
    ArrowUp,
    Check,
    Paperclip,
    Cpu,
    Gauge,
    Keyboard,
    Info,
}

type Stroke = &'static [[f32; 2]];
type Strokes = &'static [Stroke];
type Ellipses = &'static [[f32; 4]];

impl Icon {
    fn shape(self) -> (Strokes, Ellipses) {
        match self {
            Self::Chat => (
                &[
                    &[
                        [4., 5.],
                        [6., 3.],
                        [18., 3.],
                        [20., 5.],
                        [20., 15.],
                        [18., 17.],
                        [10., 17.],
                        [5., 21.],
                        [5., 17.],
                        [4., 16.],
                        [4., 5.],
                    ],
                    &[[8., 8.], [16., 8.]],
                    &[[8., 12.], [13., 12.]],
                ],
                &[],
            ),
            Self::Library => (
                &[
                    &[[7., 4.], [20., 4.], [20., 17.]],
                    &[[4., 7.], [16., 7.], [16., 20.], [4., 20.], [4., 7.]],
                    &[[8., 11.], [12., 11.]],
                    &[[8., 15.], [12., 15.]],
                ],
                &[],
            ),
            Self::Cube => (
                &[
                    &[
                        [12., 2.8],
                        [21., 7.7],
                        [21., 16.4],
                        [12., 21.4],
                        [3., 16.4],
                        [3., 7.7],
                        [12., 2.8],
                    ],
                    &[[3., 7.7], [12., 12.7], [21., 7.7]],
                    &[[12., 12.7], [12., 21.4]],
                ],
                &[],
            ),
            Self::Activity => (
                &[
                    &[
                        [3., 5.],
                        [5., 3.],
                        [19., 3.],
                        [21., 5.],
                        [21., 19.],
                        [19., 21.],
                        [5., 21.],
                        [3., 19.],
                        [3., 5.],
                    ],
                    &[
                        [6., 13.],
                        [9., 13.],
                        [11., 8.],
                        [14., 16.],
                        [16., 12.],
                        [18., 12.],
                    ],
                ],
                &[],
            ),
            Self::Sliders => (
                &[
                    &[[4., 6.], [9., 6.]],
                    &[[13., 6.], [20., 6.]],
                    &[[4., 12.], [14., 12.]],
                    &[[18., 12.], [20., 12.]],
                    &[[4., 18.], [6., 18.]],
                    &[[10., 18.], [20., 18.]],
                ],
                &[[9., 4., 4., 4.], [14., 10., 4., 4.], [6., 16., 4., 4.]],
            ),
            Self::Plus => (&[&[[5., 12.], [19., 12.]], &[[12., 5.], [12., 19.]]], &[]),
            Self::Draft => (
                &[
                    &[
                        [6., 3.],
                        [14., 3.],
                        [19., 8.],
                        [19., 20.],
                        [5., 20.],
                        [5., 4.],
                        [6., 3.],
                    ],
                    &[[14., 3.], [14., 8.], [19., 8.]],
                    &[[8., 12.], [15., 12.]],
                    &[[8., 16.], [13., 16.]],
                ],
                &[],
            ),
            Self::Plan => (
                &[
                    &[[8., 5.], [6., 8.], [3.5, 6.]],
                    &[[11., 7.], [20., 7.]],
                    &[[8., 11.], [6., 14.], [3.5, 12.]],
                    &[[11., 13.], [20., 13.]],
                    &[[8., 17.], [6., 20.], [3.5, 18.]],
                    &[[11., 19.], [20., 19.]],
                ],
                &[],
            ),
            Self::Code => (
                &[
                    &[[8., 6.], [3., 12.], [8., 18.]],
                    &[[16., 6.], [21., 12.], [16., 18.]],
                    &[[14., 4.], [10., 20.]],
                ],
                &[],
            ),
            Self::Arrow => (
                &[
                    &[[5., 12.], [19., 12.]],
                    &[[13., 6.], [19., 12.], [13., 18.]],
                ],
                &[],
            ),
            Self::Send => (
                &[
                    &[[12., 19.], [12., 5.]],
                    &[[6., 11.], [12., 5.], [18., 11.]],
                ],
                &[],
            ),
            Self::Sun => (
                &[
                    &[[12., 2.], [12., 4.]],
                    &[[12., 20.], [12., 22.]],
                    &[[2., 12.], [4., 12.]],
                    &[[20., 12.], [22., 12.]],
                    &[[5., 5.], [6.5, 6.5]],
                    &[[17.5, 17.5], [19., 19.]],
                    &[[5., 19.], [6.5, 17.5]],
                    &[[17.5, 6.5], [19., 5.]],
                ],
                &[[7.5, 7.5, 9., 9.]],
            ),
            Self::Moon => (
                &[&[
                    [16., 19.8],
                    [11.1, 21.],
                    [6.5, 19.],
                    [3.8, 15.],
                    [4., 10.1],
                    [6.7, 6.],
                    [11., 3.5],
                    [10., 8.7],
                    [12., 13.2],
                    [16.2, 15.3],
                    [21., 14.4],
                    [19.3, 17.8],
                    [16., 19.8],
                ]],
                &[],
            ),
            Self::Rotate => (
                &[
                    &[
                        [4., 10.],
                        [5., 6.5],
                        [8., 4.],
                        [12., 3.],
                        [16.5, 4.5],
                        [19.5, 8.],
                        [20.5, 12.],
                        [19.5, 16.],
                        [16.5, 19.5],
                        [12., 21.],
                        [8., 20.],
                        [5., 17.],
                    ],
                    &[[3., 5.], [3., 11.], [9., 11.]],
                ],
                &[],
            ),
            Self::Cylinder => (
                &[&[
                    [4., 7.],
                    [4., 17.],
                    [6., 19.5],
                    [12., 21.],
                    [18., 19.5],
                    [20., 17.],
                    [20., 7.],
                ]],
                &[[4., 3., 16., 7.]],
            ),
            Self::Cone => (
                &[&[[4., 17.], [12., 3.], [20., 17.]]],
                &[[4., 14., 16., 7.]],
            ),
            Self::Spark => (
                &[&[
                    [12., 3.],
                    [13.1, 6.4],
                    [14.9, 9.1],
                    [17.6, 10.9],
                    [21., 12.],
                    [17.6, 13.1],
                    [14.9, 14.9],
                    [13.1, 17.6],
                    [12., 21.],
                    [10.9, 17.6],
                    [9.1, 14.9],
                    [6.4, 13.1],
                    [3., 12.],
                    [6.4, 10.9],
                    [9.1, 9.1],
                    [10.9, 6.4],
                    [12., 3.],
                ]],
                &[],
            ),
            Self::ChevronRight => (&[&[[9., 6.], [15., 12.], [9., 18.]]], &[]),
            Self::ArrowUp => (
                &[
                    &[[12., 18.5], [12., 5.5]],
                    &[[6.5, 11.], [12., 5.5], [17.5, 11.]],
                ],
                &[],
            ),
            Self::Check => (&[&[[5., 12.5], [10., 17.5], [19., 7.]]], &[]),
            Self::Paperclip => (
                &[&[
                    [14., 8.5],
                    [14., 15.],
                    [13.49, 16.24],
                    [12.25, 16.75],
                    [11.01, 16.24],
                    [10.5, 15.],
                    [10.5, 6.25],
                    [10.94, 4.63],
                    [12.13, 3.44],
                    [13.75, 3.],
                    [15.38, 3.44],
                    [16.56, 4.63],
                    [17., 6.25],
                    [17., 16.],
                    [16.33, 18.5],
                    [14.5, 20.33],
                    [12., 21.],
                    [9.5, 20.33],
                    [7.67, 18.5],
                    [7., 16.],
                    [7., 7.5],
                ]],
                &[],
            ),
            Self::Cpu => (
                &[
                    &[
                        [6., 8.],
                        [8., 6.],
                        [16., 6.],
                        [18., 8.],
                        [18., 16.],
                        [16., 18.],
                        [8., 18.],
                        [6., 16.],
                        [6., 8.],
                    ],
                    &[
                        [9.5, 9.5],
                        [14.5, 9.5],
                        [14.5, 14.5],
                        [9.5, 14.5],
                        [9.5, 9.5],
                    ],
                    &[[10., 3.], [10., 6.]],
                    &[[14., 3.], [14., 6.]],
                    &[[10., 18.], [10., 21.]],
                    &[[14., 18.], [14., 21.]],
                    &[[3., 10.], [6., 10.]],
                    &[[3., 14.], [6., 14.]],
                    &[[18., 10.], [21., 10.]],
                    &[[18., 14.], [21., 14.]],
                ],
                &[],
            ),
            Self::Gauge => (
                &[
                    &[
                        [3.69, 17.94],
                        [3.01, 14.11],
                        [4.02, 10.34],
                        [6.52, 7.36],
                        [10.05, 5.71],
                        [13.95, 5.71],
                        [17.48, 7.36],
                        [19.98, 10.34],
                        [20.99, 14.11],
                        [20.31, 17.94],
                    ],
                    &[[13., 13.4], [16., 9.5]],
                ],
                &[[10.5, 13., 3., 3.]],
            ),
            Self::Keyboard => (
                &[
                    &[
                        [2., 8.],
                        [4., 6.],
                        [20., 6.],
                        [22., 8.],
                        [22., 16.],
                        [20., 18.],
                        [4., 18.],
                        [2., 16.],
                        [2., 8.],
                    ],
                    &[[5.9, 9.5], [6.1, 9.5]],
                    &[[8.9, 9.5], [9.1, 9.5]],
                    &[[11.9, 9.5], [12.1, 9.5]],
                    &[[14.9, 9.5], [15.1, 9.5]],
                    &[[17.9, 9.5], [18.1, 9.5]],
                    &[[7.4, 12.25], [7.6, 12.25]],
                    &[[10.4, 12.25], [10.6, 12.25]],
                    &[[13.4, 12.25], [13.6, 12.25]],
                    &[[16.4, 12.25], [16.6, 12.25]],
                    &[[8., 15.], [16., 15.]],
                ],
                &[],
            ),
            Self::Info => (
                &[&[[12., 11.], [12., 16.5]], &[[12., 7.6], [12., 7.8]]],
                &[[3., 3., 18., 18.]],
            ),
        }
    }

    pub unsafe fn draw(self, dc: isize, center: (f32, f32), size: f32, rgb: u32) {
        let mut graphics = null_mut();
        if GdipCreateFromHDC(dc, &mut graphics) != 0 {
            return;
        }
        GdipSetSmoothingMode(graphics, 4);
        let mut pen = null_mut();
        if GdipCreatePen1(0xFF000000 | rgb, 1.65 * size / 24.0, 2, &mut pen) == 0 {
            GdipSetPenLineCap197819(pen, 2, 2, 0);
            GdipSetPenLineJoin(pen, 2);
            let scale = size / 24.0;
            let x = center.0 - size / 2.0;
            let y = center.1 - size / 2.0;
            let (strokes, ellipses) = self.shape();
            for stroke in strokes {
                let mut points = [Point { x: 0.0, y: 0.0 }; 24];
                for (point, &[sx, sy]) in points.iter_mut().zip(stroke.iter()) {
                    *point = Point {
                        x: x + sx * scale,
                        y: y + sy * scale,
                    };
                }
                GdipDrawLines(graphics, pen, points.as_ptr(), stroke.len() as i32);
            }
            for &[ex, ey, w, h] in ellipses {
                GdipDrawEllipse(
                    graphics,
                    pen,
                    x + ex * scale,
                    y + ey * scale,
                    w * scale,
                    h * scale,
                );
            }
            GdipDeletePen(pen);
        }
        GdipDeleteGraphics(graphics);
    }
}


const OPAQUE: u32 = 0xFF00_0000;

fn argb(rgb: u32, alpha: u8) -> u32 {
    ((alpha as u32) << 24) | (rgb & 0x00FF_FFFF)
}

/// Creates an antialiased GDI+ graphics object for `dc` with high-quality pixel offsetting,
/// which suits filled/stroked geometry without text.
unsafe fn graphics_for(dc: isize) -> Option<Gp> {
    let mut graphics = null_mut();
    if GdipCreateFromHDC(dc, &mut graphics) != 0 || graphics.is_null() {
        return None;
    }
    GdipSetSmoothingMode(graphics, 4);
    GdipSetPixelOffsetMode(graphics, 2);
    Some(graphics)
}

/// Builds a closed rounded-rectangle path, or `None` for empty bounds / GDI+ failure.
unsafe fn rounded_path([x, y, w, h]: [f32; 4], radius: f32) -> Option<Gp> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let mut path = null_mut();
    if GdipCreatePath(0, &mut path) != 0 || path.is_null() {
        return None;
    }
    let d = (radius * 2.0).clamp(0.1, w.min(h));
    for (arc_x, arc_y, start) in [
        (x + w - d, y, 270.0),
        (x + w - d, y + h - d, 0.0),
        (x, y + h - d, 90.0),
        (x, y, 180.0),
    ] {
        GdipAddPathArc(path, arc_x, arc_y, d, d, start, 90.0);
    }
    GdipClosePathFigure(path);
    Some(path)
}

unsafe fn fill_with(graphics: Gp, path: Gp, color: u32) {
    let mut brush = null_mut();
    if GdipCreateSolidFill(color, &mut brush) == 0 {
        GdipFillPath(graphics, brush, path);
        GdipDeleteBrush(brush);
    }
}

unsafe fn linear_brush([x, y, w, h]: [f32; 4], from: u32, to: u32) -> Option<Gp> {
    let rect = RectF {
        x: x - 1.0,
        y: y - 1.0,
        w: w + 2.0,
        h: h + 2.0,
    };
    let mut brush = null_mut();
    (GdipCreateLineBrushFromRect(&rect, OPAQUE | from, OPAQUE | to, 2, 3, &mut brush) == 0
        && !brush.is_null())
    .then_some(brush)
}

pub unsafe fn rounded(dc: isize, bounds: [f32; 4], radius: f32, rgb: u32, outline: Option<f32>) {
    let Some(path) = rounded_path(bounds, radius) else {
        return;
    };
    if let Some(graphics) = graphics_for(dc) {
        if let Some(width) = outline {
            let mut pen = null_mut();
            if GdipCreatePen1(OPAQUE | rgb, width, 2, &mut pen) == 0 {
                GdipDrawPath(graphics, pen, path);
                GdipDeletePen(pen);
            }
        } else {
            fill_with(graphics, path, OPAQUE | rgb);
        }
        GdipDeleteGraphics(graphics);
    }
    GdipDeletePath(path);
}

/// Filled rounded rectangle with the given opacity.
pub unsafe fn rounded_alpha(dc: isize, bounds: [f32; 4], radius: f32, rgb: u32, alpha: u8) {
    if alpha == 0 {
        return;
    }
    let Some(path) = rounded_path(bounds, radius) else {
        return;
    };
    if let Some(graphics) = graphics_for(dc) {
        fill_with(graphics, path, argb(rgb, alpha));
        GdipDeleteGraphics(graphics);
    }
    GdipDeletePath(path);
}

/// Rounded rectangle filled with a top-left → bottom-right linear gradient.
pub unsafe fn rounded_gradient(dc: isize, bounds: [f32; 4], radius: f32, from: u32, to: u32) {
    let Some(path) = rounded_path(bounds, radius) else {
        return;
    };
    if let Some(graphics) = graphics_for(dc) {
        if let Some(brush) = linear_brush(bounds, from, to) {
            GdipFillPath(graphics, brush, path);
            GdipDeleteBrush(brush);
        }
        GdipDeleteGraphics(graphics);
    }
    GdipDeletePath(path);
}

/// Soft radial glow: `rgb` at `strength` opacity in the center fading to transparent at `radius`.
pub unsafe fn glow(dc: isize, center: (f32, f32), radius: f32, rgb: u32, strength: f32) {
    let alpha = (strength.clamp(0.0, 1.0) * 255.0).round() as u8;
    if radius <= 0.0 || alpha == 0 {
        return;
    }
    let mut path = null_mut();
    if GdipCreatePath(0, &mut path) != 0 || path.is_null() {
        return;
    }
    GdipAddPathEllipse(
        path,
        center.0 - radius,
        center.1 - radius,
        radius * 2.0,
        radius * 2.0,
    );
    if let Some(graphics) = graphics_for(dc) {
        let mut brush = null_mut();
        if GdipCreatePathGradientFromPath(path, &mut brush) == 0 && !brush.is_null() {
            GdipSetPathGradientCenterColor(brush, argb(rgb, alpha));
            let surround = argb(rgb, 0);
            let mut count = 1;
            GdipSetPathGradientSurroundColorsWithCount(brush, &surround, &mut count);
            GdipFillPath(graphics, brush, path);
            GdipDeleteBrush(brush);
        }
        GdipDeleteGraphics(graphics);
    }
    GdipDeletePath(path);
}

/// Adds one closed 4-point sparkle (concave cubic sides, sharp tips) to `path`.
unsafe fn add_sparkle(path: Gp, (cx, cy): (f32, f32), radius: f32, rotation: f32) {
    // Control points sit near the center (slightly toward the neighbouring tip), which pinches
    // the waist to ~0.22 * radius while keeping the tips needle sharp.
    const NEAR: f32 = 0.02;
    const FAR: f32 = 0.06;
    let tip = |i: usize| {
        let angle = rotation + i as f32 * std::f32::consts::FRAC_PI_2;
        (angle.cos() * radius, angle.sin() * radius)
    };
    let at = |(x, y): (f32, f32)| Point { x: cx + x, y: cy + y };
    let mut points = [Point { x: 0.0, y: 0.0 }; 13];
    points[0] = at(tip(0));
    for i in 0..4 {
        let (a, b) = (tip(i), tip(i + 1));
        points[i * 3 + 1] = at((a.0 * NEAR + b.0 * FAR, a.1 * NEAR + b.1 * FAR));
        points[i * 3 + 2] = at((a.0 * FAR + b.0 * NEAR, a.1 * FAR + b.1 * NEAR));
        points[i * 3 + 3] = at(b);
    }
    GdipAddPathBeziers(path, points.as_ptr(), points.len() as i32);
    GdipClosePathFigure(path);
}

/// The Nova mark: a gradient 4-point sparkle with a small accent sparkle to the upper right.
pub unsafe fn star(dc: isize, center: (f32, f32), radius: f32, from: u32, to: u32, rotation: f32) {
    if radius <= 0.0 {
        return;
    }
    let mut path = null_mut();
    if GdipCreatePath(0, &mut path) != 0 || path.is_null() {
        return;
    }
    add_sparkle(path, center, radius, rotation);
    let accent = (center.0 + radius * 0.78, center.1 - radius * 0.72);
    add_sparkle(path, accent, radius * 0.32, rotation);
    if let Some(graphics) = graphics_for(dc) {
        let top = (center.1 - radius).min(accent.1 - radius * 0.32);
        let right = (center.0 + radius).max(accent.0 + radius * 0.32);
        let bounds = [
            center.0 - radius,
            top,
            right - (center.0 - radius),
            center.1 + radius - top,
        ];
        if let Some(brush) = linear_brush(bounds, from, to) {
            GdipFillPath(graphics, brush, path);
            GdipDeleteBrush(brush);
        }
        GdipDeleteGraphics(graphics);
    }
    GdipDeletePath(path);
}

unsafe fn round_pen(color: u32, width: f32) -> Option<Gp> {
    let mut pen = null_mut();
    if GdipCreatePen1(color, width, 2, &mut pen) != 0 || pen.is_null() {
        return None;
    }
    GdipSetPenLineCap197819(pen, 2, 2, 0);
    Some(pen)
}

/// Stroked circular arc with round caps; angles in degrees, clockwise from 3 o'clock.
pub unsafe fn arc(
    dc: isize,
    center: (f32, f32),
    radius: f32,
    start_deg: f32,
    sweep_deg: f32,
    rgb: u32,
    width: f32,
) {
    if radius <= 0.0 || width <= 0.0 || sweep_deg == 0.0 {
        return;
    }
    let Some(graphics) = graphics_for(dc) else {
        return;
    };
    if let Some(pen) = round_pen(OPAQUE | rgb, width) {
        GdipDrawArc(
            graphics,
            pen,
            center.0 - radius,
            center.1 - radius,
            radius * 2.0,
            radius * 2.0,
            start_deg,
            sweep_deg,
        );
        GdipDeletePen(pen);
    }
    GdipDeleteGraphics(graphics);
}

/// Stroked full circle with the given opacity.
pub unsafe fn ring(dc: isize, center: (f32, f32), radius: f32, rgb: u32, alpha: u8, width: f32) {
    if radius <= 0.0 || width <= 0.0 || alpha == 0 {
        return;
    }
    let Some(graphics) = graphics_for(dc) else {
        return;
    };
    if let Some(pen) = round_pen(argb(rgb, alpha), width) {
        GdipDrawEllipse(
            graphics,
            pen,
            center.0 - radius,
            center.1 - radius,
            radius * 2.0,
            radius * 2.0,
        );
        GdipDeletePen(pen);
    }
    GdipDeleteGraphics(graphics);
}

/// Filled circle with the given opacity.
pub unsafe fn circle(dc: isize, center: (f32, f32), radius: f32, rgb: u32, alpha: u8) {
    if radius <= 0.0 || alpha == 0 {
        return;
    }
    let Some(graphics) = graphics_for(dc) else {
        return;
    };
    let mut brush = null_mut();
    if GdipCreateSolidFill(argb(rgb, alpha), &mut brush) == 0 {
        GdipFillEllipse(
            graphics,
            brush,
            center.0 - radius,
            center.1 - radius,
            radius * 2.0,
            radius * 2.0,
        );
        GdipDeleteBrush(brush);
    }
    GdipDeleteGraphics(graphics);
}
