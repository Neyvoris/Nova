//! One worker owns the Forma scene. UI input can only construct the commands below.

use crate::studio_chat::{Body, Model, Operation, Solid};
use forma_core::{
    boolean::BoolOp, math::Vec3, primitives, LintOptions, MeshInvariants, PolyMesh, Scene,
    SceneError, Unit,
};
use std::{
    env, fs,
    io::{self, Write},
    os::windows::fs::MetadataExt,
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Component, Path, PathBuf, Prefix},
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

const PART: &str = "nova_part";
const MAX_FACES: usize = 64;
const MAX_VERTICES: usize = 128;
const MAX_MODEL_FACES: usize = 2048;
const MAX_MODEL_VERTICES: usize = 4096;
const MAX_EXPORT_BYTES: usize = 1024 * 1024;
const MAX_EXPORTS_PER_SESSION: u32 = 64;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Box,
    Cylinder,
    Cone,
}

impl Shape {
    pub fn name(self) -> &'static str {
        match self {
            Self::Box => "Блок",
            Self::Cylinder => "Цилиндр",
            Self::Cone => "Конус",
        }
    }

    pub fn fields(self) -> [Option<&'static str>; 3] {
        match self {
            Self::Box => [Some("X · ширина"), Some("Y · глубина"), Some("Z · высота")],
            Self::Cylinder => [Some("Диаметр"), None, Some("Высота")],
            Self::Cone => [Some("Ø основания"), Some("Ø вершины"), Some("Высота")],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Part {
    shape: Shape,
    dimensions: [f64; 3],
}

impl Part {
    pub fn from_fields(shape: Shape, fields: [Option<f64>; 3]) -> Option<Self> {
        let [x, y, z] = fields;
        let x = x.filter(|n| (1.0..=999.0).contains(n))?;
        let z = z.filter(|n| (1.0..=999.0).contains(n))?;
        let y = match shape {
            Shape::Box => y.filter(|n| (1.0..=999.0).contains(n))?,
            Shape::Cylinder => 0.0,
            Shape::Cone => y.filter(|n| (0.0..=999.0).contains(n))?,
        };
        Some(Self {
            shape,
            dimensions: [x, y, z],
        })
    }

    pub fn title(self) -> String {
        let [x, y, z] = self.dimensions;
        match self.shape {
            Shape::Box => format!("Блок · {x} × {y} × {z} мм"),
            Shape::Cylinder => format!("Цилиндр · Ø{x} × {z} мм"),
            Shape::Cone => format!("Конус · Ø{x} / Ø{y} × {z} мм"),
        }
    }

    fn build(
        self,
        scene: &mut Scene,
    ) -> Result<forma_core::MeshInvariants, forma_core::SceneError> {
        let [x, y, z] = self.dimensions;
        let position = Vec3::new(0.0, 0.0, z / 2.0);
        match self.shape {
            Shape::Box => scene.add_box(PART, x, y, z, position),
            Shape::Cylinder => scene.add_cyl(PART, x / 2.0, z, 32, position, 'z'),
            Shape::Cone => scene.add_cone(PART, x / 2.0, y / 2.0, z, 32, position, 'z'),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Format {
    Stl,
    ThreeMf,
    Glb,
}

impl Format {
    fn extension(self) -> &'static str {
        match self {
            Self::Stl => "stl",
            Self::ThreeMf => "3mf",
            Self::Glb => "glb",
        }
    }

    fn accepts(self, bytes: &[u8]) -> bool {
        match self {
            Self::Stl => bytes.get(80..84).is_some_and(|count| {
                let triangles = u32::from_le_bytes(count.try_into().expect("4-byte STL count"));
                triangles > 0 && 84 + 50 * u64::from(triangles) == bytes.len() as u64
            }),
            Self::ThreeMf => bytes.starts_with(b"PK\x03\x04"),
            Self::Glb => bytes.starts_with(b"glTF"),
        }
    }
}

#[derive(Clone)]
pub enum Command {
    Build(Part),
    BuildModel(Model),
    Inspect,
    Export(Format),
}

impl Command {
    pub fn title(&self) -> String {
        match self {
            Self::Build(part) => format!("Построить · {}", part.title()),
            Self::BuildModel(model) => {
                format!("Модель из чата · операций: {}", model.edits.len() + 1)
            }
            Self::Inspect => "Inspect  ·  геометрия и проверки".into(),
            Self::Export(format) => format!("Экспорт  ·  {}", format.extension().to_uppercase()),
        }
    }
}

pub struct Face {
    pub vertices: Vec<usize>,
    pub normal: [f32; 3],
}

pub struct ViewMesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<Face>,
    pub part: Option<Part>,
}

impl ViewMesh {
    pub fn title(&self) -> String {
        self.part
            .map_or_else(|| "Модель из чата".into(), Part::title)
    }

    fn from_part(mesh: &PolyMesh, part: Option<Part>) -> Result<Self, String> {
        let (max_vertices, max_faces, max_face_vertices) = if part.is_some() {
            (MAX_VERTICES, MAX_FACES, 32)
        } else {
            (MAX_MODEL_VERTICES, MAX_MODEL_FACES, 256)
        };
        if mesh.verts.is_empty()
            || mesh.verts.len() > max_vertices
            || mesh.faces.is_empty()
            || mesh.faces.len() > max_faces
        {
            return Err("Сетка Forma вышла за пределы предпросмотра.".into());
        }
        let vertices = mesh
            .verts
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect::<Vec<_>>();
        let mut faces = Vec::with_capacity(mesh.faces.len());
        for (index, face) in mesh.faces.iter().enumerate() {
            if !(3..=max_face_vertices).contains(&face.verts.len())
                || face.verts.iter().any(|&i| i >= vertices.len())
            {
                return Err("Некорректная грань в сетке Forma.".into());
            }
            let n = mesh.face_normal(index);
            faces.push(Face {
                vertices: face.verts.to_vec(),
                normal: [n.x as f32, n.y as f32, n.z as f32],
            });
        }
        Ok(Self {
            vertices,
            faces,
            part,
        })
    }
}

pub struct Report {
    pub text: String,
    pub mesh: Option<ViewMesh>,
}

pub enum Event {
    Ready,
    Completed(Command, Result<Report, String>),
}

pub struct Worker {
    commands: SyncSender<Command>,
    events: Receiver<Event>,
}

impl Worker {
    pub fn start(notify: impl Fn() + Send + 'static) -> io::Result<Self> {
        let (commands, requests) = mpsc::sync_channel(1);
        let (results, events) = mpsc::sync_channel(2);
        thread::Builder::new()
            .name("Nova CAD".into())
            .spawn(move || {
                let mut cad = Cad {
                    scene: new_scene(MAX_FACES),
                    exports: 0,
                };
                if results.send(Event::Ready).is_err() {
                    return;
                }
                notify();
                while let Ok(command) = requests.recv() {
                    let result = catch_unwind(AssertUnwindSafe(|| cad.run(&command)))
                        .unwrap_or_else(|_| Err("Внутренняя ошибка Forma.".into()));
                    if results.send(Event::Completed(command, result)).is_err() {
                        break;
                    }
                    notify();
                }
            })?;
        Ok(Self { commands, events })
    }

    pub fn submit(&self, command: Command) -> bool {
        self.commands.try_send(command).is_ok()
    }

    pub fn event(&self) -> Result<Event, TryRecvError> {
        self.events.try_recv()
    }
}

fn new_scene(max_faces: usize) -> Scene {
    let mut scene = Scene::new();
    scene.set_unit(Unit::Millimeter);
    scene.strict_manifold = true;
    scene.allow_fs_import = false;
    scene.max_faces_per_part = max_faces;
    scene
}

struct Cad {
    scene: Scene,
    exports: u32,
}

impl Cad {
    fn run(&mut self, command: &Command) -> Result<Report, String> {
        let text = match command {
            Command::Build(part) => return self.build(Some(*part), |scene| part.build(scene)),
            Command::BuildModel(model) => {
                return self.build(None, |scene| build_model(scene, model))
            }
            Command::Inspect => {
                let part = self
                    .scene
                    .observe_part(PART)
                    .map_err(|error| error.to_string())?;
                let lint = self.scene.lint(LintOptions::default()).full_text();
                format!("{part}\n{lint}")
            }
            Command::Export(format) => {
                if self.exports >= MAX_EXPORTS_PER_SESSION {
                    return Err("Достигнут предел экспорта за сеанс (64 файла).".into());
                }
                let part = self
                    .scene
                    .get_part(PART)
                    .map_err(|error| error.to_string())?;
                let bytes = self.scene.export_mesh_bytes(part, format.extension())?;
                if bytes.len() > MAX_EXPORT_BYTES || !format.accepts(&bytes) {
                    return Err("Forma вернула недопустимый формат или объём файла.".into());
                }
                let path =
                    write_export(*format, &bytes).map_err(|error| format!("Экспорт: {error}"))?;
                self.exports += 1;
                self.scene.mark_exported();
                format!("Сохранено {} байт\n{}", bytes.len(), path.display())
            }
        };
        Ok(Report { text, mesh: None })
    }

    fn build(
        &mut self,
        part: Option<Part>,
        construct: impl FnOnce(&mut Scene) -> Result<MeshInvariants, SceneError>,
    ) -> Result<Report, String> {
        // Commit only after Forma returns valid geometry and a usable preview.
        let mut candidate = new_scene(if part.is_some() {
            MAX_FACES
        } else {
            MAX_MODEL_FACES
        });
        let inv = construct(&mut candidate).map_err(|error| error.to_string())?;
        if !inv.watertight
            || !inv.consistent_winding
            || inv.non_manifold_edges != 0
            || inv.non_manifold_verts != 0
            || inv.nan_verts != 0
            || inv.degenerate_faces != 0
            || inv.components == 0
            || (part.is_some() && inv.components != 1)
        {
            return Err("Forma вернула сетку, не прошедшую проверку целостности.".into());
        }
        let mesh = candidate
            .get_part(PART)
            .map_err(|error| error.to_string())?;
        let mesh = ViewMesh::from_part(mesh, part)?;
        let text = candidate
            .observe_part(PART)
            .map_err(|error| error.to_string())?;
        self.scene = candidate;
        Ok(Report {
            text,
            mesh: Some(mesh),
        })
    }
}

fn build_model(scene: &mut Scene, model: &Model) -> Result<MeshInvariants, SceneError> {
    const TOOL: &str = "nova_tool";
    let mut inv = add_body(scene, PART, model.base)?;
    for (operation, body) in &model.edits {
        add_body(scene, TOOL, *body)?;
        let op = match operation {
            Operation::Add => BoolOp::Union,
            Operation::Cut => BoolOp::Difference,
        };
        inv = scene.boolean_parts(PART, TOOL, op, false)?;
    }
    Ok(inv)
}

fn add_body(scene: &mut Scene, name: &str, body: Body) -> Result<MeshInvariants, SceneError> {
    let [x, y, z] = body.center;
    let at = Vec3::new(x, y, z);
    match body.solid {
        Solid::Box([w, d, h]) => scene.add_box(name, w, d, h, at),
        Solid::Cylinder(d, h, axis) => scene.add_cyl(name, d / 2.0, h, 32, at, axis),
        Solid::Cone(base, top, h, axis) => {
            scene.add_cone(name, base / 2.0, top / 2.0, h, 32, at, axis)
        }
        Solid::Sphere(d) => scene.add_sphere(name, d / 2.0, 24, 12, at),
        Solid::Ellipsoid([w, d, h]) => {
            let mut mesh = primitives::make_sphere(1.0, 20, 10, scene.next_op());
            mesh.scale(Vec3::new(w / 2.0, d / 2.0, h / 2.0));
            mesh.translate(at);
            scene.set_part(name, mesh)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn organic_model_has_one_shell_and_a_flat_printing_base() {
        let body = |solid, center| Body { solid, center };
        let model = Model {
            base: body(Solid::Ellipsoid([64.0, 42.0, 36.0]), [0.0, 0.0, 16.0]),
            edits: vec![
                (Operation::Add, body(Solid::Sphere(26.0), [20.0, 0.0, 38.0])),
                (
                    Operation::Add,
                    body(Solid::Ellipsoid([22.0, 17.0, 8.0]), [33.0, 0.0, 37.0]),
                ),
                (
                    Operation::Add,
                    body(Solid::Ellipsoid([20.0, 18.0, 14.0]), [-26.0, 0.0, 22.0]),
                ),
                (
                    Operation::Cut,
                    body(Solid::Box([100.0, 60.0, 8.0]), [0.0, 0.0, -4.0]),
                ),
            ],
        };
        let mut scene = new_scene(MAX_MODEL_FACES);
        let inv = build_model(&mut scene, &model).unwrap();
        assert!(inv.watertight);
        assert_eq!(inv.components, 1);
        let mesh = scene.get_part(PART).unwrap();
        assert!(mesh.verts.iter().all(|v| v.z >= -1e-6));
        assert!(mesh.verts.iter().filter(|v| v.z.abs() < 1e-6).count() >= 3);
        assert!(ViewMesh::from_part(mesh, None).is_ok());
        assert!(Format::Stl.accepts(&scene.export_mesh_bytes(mesh, "stl").unwrap()));
    }

    #[test]
    fn builds_a_through_hole_and_keeps_the_previous_model_on_failure() {
        let mut cad = Cad {
            scene: new_scene(MAX_FACES),
            exports: 0,
        };
        let mut model = Model {
            base: Body {
                solid: Solid::Box([60.0, 40.0, 8.0]),
                center: [0.0, 0.0, 4.0],
            },
            edits: vec![(
                Operation::Cut,
                Body {
                    solid: Solid::Cylinder(12.0, 12.0, 'z'),
                    center: [0.0, 0.0, 4.0],
                },
            )],
        };
        let report = cad.run(&Command::BuildModel(model.clone())).unwrap();
        assert!(report.mesh.unwrap().faces.len() > 6);
        let volume = cad.scene.get_part(PART).unwrap().signed_volume().abs();
        assert!((18_280.0..18_320.0).contains(&volume));

        model.edits.push((
            Operation::Cut,
            Body {
                solid: Solid::Box([200.0, 200.0, 200.0]),
                center: [0.0, 0.0, 4.0],
            },
        ));
        assert!(cad.run(&Command::BuildModel(model)).is_err());
        assert_eq!(
            cad.scene.get_part(PART).unwrap().signed_volume().abs(),
            volume
        );
    }
}

fn is_local_path(path: &Path) -> bool {
    matches!(path.components().next(), Some(Component::Prefix(prefix))
        if matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)))
        && path.is_absolute()
}

fn export_folder() -> io::Result<PathBuf> {
    let base = env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|p| is_local_path(p))
        .ok_or_else(|| io::Error::other("Windows не указала локальную папку приложения"))?;
    let mut current = fs::canonicalize(base)?;
    if !is_local_path(&current) {
        return Err(io::Error::other(
            "папка приложения должна находиться на локальном диске",
        ));
    }
    for segment in ["Nova", "Forma", "Exports"] {
        current.push(segment);
        match fs::create_dir(&current) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
        let metadata = fs::symlink_metadata(&current)?;
        if !metadata.is_dir() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(io::Error::other("папка экспорта перенаправлена"));
        }
    }
    Ok(current)
}

fn write_export(format: Format, bytes: &[u8]) -> io::Result<PathBuf> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    let name = format!("nova-{}-{stamp}.{}", std::process::id(), format.extension());
    let path = export_folder()?.join(name);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&path);
        return Err(error);
    }
    drop(file);
    // Canonical Windows paths may have the extended-length prefix. Keep the actual output
    // path for I/O and give the user the usual Explorer form.
    Ok(Path::new(path.to_string_lossy().trim_start_matches(r"\\?\")).to_path_buf())
}
