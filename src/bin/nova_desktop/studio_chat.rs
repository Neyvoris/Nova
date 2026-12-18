const START: &str = "NOVA_MODEL";
const END: &str = "END_MODEL";
const MAX_STEPS: usize = 8;

pub const SYSTEM_PROMPT: &str = "Ты Nova, локальный ассистент. Отвечай кратко на языке пользователя. \
Для обычного диалога отвечай текстом. Если пользователь просит построить 3D-модель, \
передай полную модель в Forma: начни ответ строкой NOVA_MODEL, затем дай одну строку base \
и до семи строк add (объединить) или cut (вычесть). Закончи строкой END_MODEL. \
Выводи только эти строки, без Markdown и пояснений. Форматы строк (после base/add/cut):\n\
box ширина глубина высота x y z\n\
cylinder диаметр высота x y z ось\n\
cone диаметр_основания диаметр_вершины высота x y z ось\n\
sphere диаметр x y z\n\
ellipsoid ширина глубина высота x y z\n\
В каждой строке ровно три координаты центра. Ось указывай буквой x, y или z; без оси используется z. \
Все числа в мм, дроби через точку. Диаметр вершины 0 даёт острый конус. \
Для сквозного отверстия сделай вычитающее тело длиннее детали. \
Для фигурок используй эллипсоиды и соединяй тела с заметным перекрытием. \
Для печати фигурки сделай плоское основание вычитанием блока ниже Z=0. \
Пример блока со сквозным отверстием:\nNOVA_MODEL\nbase box 30 24 6 0 0 3\ncut cylinder 8 10 0 0 3 z\nEND_MODEL\n\
Пример стилизованной утки для печати:\nNOVA_MODEL\n\
base ellipsoid 64 42 36 0 0 16\nadd sphere 26 20 0 38\n\
add ellipsoid 22 17 8 33 0 37\nadd ellipsoid 20 18 14 -26 0 22\n\
cut box 100 60 8 0 0 -4\nEND_MODEL\n\
Если объект не указан, спроси, что построить. Если запрос нельзя выполнить этими операциями, объясни ограничение. \
Для экспорта готовой модели пользователь нажимает кнопку в 3D-студии.";

#[derive(Clone)]
pub struct Model {
    pub base: Body,
    pub edits: Vec<(Operation, Body)>,
}

#[derive(Clone, Copy)]
pub enum Operation {
    Add,
    Cut,
}

#[derive(Clone, Copy)]
pub struct Body {
    pub solid: Solid,
    pub center: [f64; 3],
}

#[derive(Clone, Copy)]
pub enum Solid {
    Box([f64; 3]),
    Cylinder(f64, f64, char),
    Cone(f64, f64, f64, char),
    Sphere(f64),
    Ellipsoid([f64; 3]),
}

fn number(value: &str, low: f64, high: f64) -> Option<f64> {
    value.parse().ok().filter(|n| (low..=high).contains(n))
}

fn size(value: &str) -> Option<f64> {
    number(value, 1.0, 999.0)
}

fn axis(values: &[&str]) -> Option<char> {
    match values {
        ["x"] => Some('x'),
        ["y"] => Some('y'),
        [] | ["z"] => Some('z'),
        _ => None,
    }
}

fn parse_body(fields: &[&str]) -> Option<Body> {
    let (solid, [x, y, z]) = match fields {
        ["box", w, d, h, x, y, z] => (Solid::Box([size(w)?, size(d)?, size(h)?]), [x, y, z]),
        ["cylinder", d, h, x, y, z, a @ ..] => {
            (Solid::Cylinder(size(d)?, size(h)?, axis(a)?), [x, y, z])
        }
        ["cone", base, top, h, x, y, z, a @ ..] => (
            Solid::Cone(size(base)?, number(top, 0.0, 999.0)?, size(h)?, axis(a)?),
            [x, y, z],
        ),
        ["sphere", d, x, y, z] => (Solid::Sphere(size(d)?), [x, y, z]),
        ["ellipsoid", w, d, h, x, y, z] => {
            (Solid::Ellipsoid([size(w)?, size(d)?, size(h)?]), [x, y, z])
        }
        _ => return None,
    };
    let coordinate = |value| number(value, -2000.0, 2000.0);
    Some(Body {
        solid,
        center: [coordinate(x)?, coordinate(y)?, coordinate(z)?],
    })
}

fn parse_model(text: &str) -> Result<Model, &'static str> {
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    if lines.next() != Some(START) || lines.next_back() != Some(END) {
        return Err(
            "Модель должна начинаться строкой NOVA_MODEL и заканчиваться строкой END_MODEL.",
        );
    }
    let first = lines.next().ok_or("Пропущено основное тело base.")?;
    let mut fields = first.split_whitespace();
    if fields.next() != Some("base") {
        return Err("Первая операция должна быть base.");
    }
    let base = parse_body(&fields.collect::<Vec<_>>())
        .ok_or("У основного тела неверные размеры или координаты.")?;
    let mut edits = Vec::new();
    for line in lines {
        if edits.len() == MAX_STEPS - 1 {
            return Err("В модели может быть не больше восьми операций.");
        }
        let mut fields = line.split_whitespace();
        let op = match fields.next() {
            Some("add") => Operation::Add,
            Some("cut") => Operation::Cut,
            _ => return Err("После base допустимы только операции add и cut."),
        };
        edits.push((
            op,
            parse_body(&fields.collect::<Vec<_>>())
                .ok_or("У тела add или cut неверные размеры или координаты. После размеров нужны ровно x y z.")?,
        ));
    }
    Ok(Model { base, edits })
}

#[derive(Default)]
pub struct Reply {
    prefix: String,
    streaming_text: bool,
}

pub enum ReplyEnd {
    Text(String),
    Model(Model),
    InvalidModel(&'static str),
}

impl Reply {
    pub fn push(&mut self, text: &str) -> Option<String> {
        if self.streaming_text {
            return Some(text.to_owned());
        }
        self.prefix.push_str(text);
        let start = self.prefix.trim_start();
        if START.starts_with(start) || start.starts_with(START) {
            return None;
        }
        self.streaming_text = true;
        Some(std::mem::take(&mut self.prefix))
    }

    pub fn finish(self) -> ReplyEnd {
        let text = self.prefix.trim_start();
        if text.starts_with(START) {
            return match parse_model(text) {
                Ok(model) => ReplyEnd::Model(model),
                Err(error) => ReplyEnd::InvalidModel(error),
            };
        }
        ReplyEnd::Text(self.prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_model_across_stream_chunks() {
        let mut reply = Reply::default();
        assert!(reply.push("\nNOVA_").is_none());
        assert!(reply.push("MODEL\nbase box 60 40 8 0 0 4\n").is_none());
        assert!(reply.push("cut cylinder 12 12 0 0 4\nEND_MODEL").is_none());
        let ReplyEnd::Model(model) = reply.finish() else {
            panic!("expected a model");
        };
        assert!(matches!(
            model.edits.as_slice(),
            [(
                Operation::Cut,
                Body {
                    solid: Solid::Cylinder(12.0, 12.0, 'z'),
                    ..
                }
            )]
        ));
    }

    #[test]
    fn streams_text_and_rejects_invalid_geometry() {
        let mut reply = Reply::default();
        assert_eq!(reply.push("Привет!").as_deref(), Some("Привет!"));
        for invalid in [
            "base sphere NaN 0 0 0",
            "base box 1000 2 2 0 0 0",
            "base cylinder 12 12 0 0 4 unknown",
            "cut sphere 10 0 0 0",
            "base sphere 10 0 0 0\nexport model.stl",
            "base sphere 34 0 0 17\nadd sphere 15 0 26 26 17 36",
        ] {
            assert!(parse_model(&format!("{START}\n{invalid}\n{END}")).is_err());
        }
    }
}
