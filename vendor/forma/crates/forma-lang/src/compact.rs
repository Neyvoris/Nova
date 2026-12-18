//! Forma-DSL: Compact EBNF-specified positional line-oriented modeling dialect.

use forma_core::boolean::BoolOp;
use forma_core::math::Vec3;
use forma_core::selector::{EdgeSelector, FaceSelector};
use forma_core::{PolyMesh, Scene};

fn parse_f(s: &str, line: usize) -> Result<f64, String> {
    // Support simple literal ratios and products like `2.0/3` or `0.5*2`.
    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }
    if let Some((a, b)) = s.split_once('/') {
        if let (Ok(x), Ok(y)) = (a.parse::<f64>(), b.parse::<f64>()) {
            return Ok(x / y);
        }
    }
    if let Some((a, b)) = s.split_once('*') {
        if let (Ok(x), Ok(y)) = (a.parse::<f64>(), b.parse::<f64>()) {
            return Ok(x * y);
        }
    }
    Err(format!("line {line}: expected number, got '{s}'"))
}

fn parse_pair(s: &str, line: usize) -> Result<(f64, f64), String> {
    let (a, b) = s
        .split_once(',')
        .ok_or_else(|| format!("line {line}: expected 'r,z' pair, got '{s}'"))?;
    Ok((parse_f(a, line)?, parse_f(b, line)?))
}

fn parse_triple(s: &str, line: usize) -> Result<Vec3, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("line {line}: expected 'x,y,z' triple, got '{s}'"));
    }
    Ok(Vec3::new(
        parse_f(parts[0], line)?,
        parse_f(parts[1], line)?,
        parse_f(parts[2], line)?,
    ))
}

fn is_opt_kw(tok: &str) -> bool {
    matches!(tok, "@" | "z0" | "ax" | "rot")
}

fn is_axis_tok(tok: &str) -> bool {
    matches!(tok, "x" | "y" | "z" | "X" | "Y" | "Z")
}

/// Parse a primitive expression starting at `tokens[idx]`, returning `(mesh, next_idx, multi_at)`.
fn parse_prim(
    scene: &mut Scene,
    tokens: &[&str],
    mut idx: usize,
    line: usize,
) -> Result<(PolyMesh, usize, Vec<Vec3>), String> {
    if idx >= tokens.len() {
        return Err(format!("line {line}: expected primitive"));
    }
    let kind = tokens[idx];
    idx += 1;
    let op_id = scene.next_op();
    let mut axis = 'z';
    let mut mesh = match kind {
        "box" => {
            if idx + 3 > tokens.len() {
                return Err(format!("line {line}: box requires sx sy sz"));
            }
            let sx = parse_f(tokens[idx], line)?;
            let sy = parse_f(tokens[idx + 1], line)?;
            let sz = parse_f(tokens[idx + 2], line)?;
            idx += 3;
            if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
                return Err(format!("line {line}: box requires positive dimensions (sx={sx}, sy={sy}, sz={sz})"));
            }
            forma_core::primitives::make_box(sx, sy, sz, op_id)
        }
        "cyl" => {
            if idx + 2 > tokens.len() {
                return Err(format!("line {line}: cyl requires r h [segs] [ax]"));
            }
            let r = parse_f(tokens[idx], line)?;
            let h = parse_f(tokens[idx + 1], line)?;
            idx += 2;
            if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
                return Err(format!("line {line}: cyl requires positive radius and height (r={r}, h={h})"));
            }
            let mut segs = 32usize;
            if idx < tokens.len() && !is_opt_kw(tokens[idx]) && !is_axis_tok(tokens[idx]) {
                segs = parse_f(tokens[idx], line)? as usize;
                idx += 1;
            }
            if idx < tokens.len() && is_axis_tok(tokens[idx]) {
                axis = tokens[idx]
                    .chars()
                    .next()
                    .expect("axis token is non-empty");
                idx += 1;
            }
            forma_core::primitives::make_cylinder(r, h, segs, op_id)
        }
        "cone" => {
            if idx + 3 > tokens.len() {
                return Err(format!("line {line}: cone requires r0 r1 h [segs] [ax]"));
            }
            let r0 = parse_f(tokens[idx], line)?;
            let r1 = parse_f(tokens[idx + 1], line)?;
            let h = parse_f(tokens[idx + 2], line)?;
            idx += 3;
            if !h.is_finite() || h <= 1e-9 || !r0.is_finite() || !r1.is_finite() || r0 < 0.0 || r1 < 0.0 || r0.max(r1) <= 1e-9 {
                return Err(format!("line {line}: cone requires positive height and at least one positive radius"));
            }
            let mut segs = 32usize;
            if idx < tokens.len() && !is_opt_kw(tokens[idx]) && !is_axis_tok(tokens[idx]) {
                segs = parse_f(tokens[idx], line)? as usize;
                idx += 1;
            }
            if idx < tokens.len() && is_axis_tok(tokens[idx]) {
                axis = tokens[idx]
                    .chars()
                    .next()
                    .expect("axis token is non-empty");
                idx += 1;
            }
            forma_core::primitives::make_cone(r0, r1, h, segs, op_id)
        }
        "sph" | "sphere" => {
            if idx >= tokens.len() {
                return Err(format!("line {line}: sph requires r"));
            }
            let r = parse_f(tokens[idx], line)?;
            idx += 1;
            if !r.is_finite() || r <= 1e-9 {
                return Err(format!("line {line}: sphere requires positive radius (r={r})"));
            }
            let mut segs = 32usize;
            if idx < tokens.len() && !is_opt_kw(tokens[idx]) {
                segs = parse_f(tokens[idx], line)? as usize;
                idx += 1;
            }
            forma_core::primitives::make_sphere(r, segs, (segs / 2).max(12), op_id)
        }
        "tor" | "torus" => {
            if idx + 2 > tokens.len() {
                return Err(format!("line {line}: tor requires R r"));
            }
            let maj = parse_f(tokens[idx], line)?;
            let min = parse_f(tokens[idx + 1], line)?;
            idx += 2;
            if !maj.is_finite() || !min.is_finite() || maj <= 1e-9 || min <= 1e-9 {
                return Err(format!("line {line}: torus requires positive major and minor radii"));
            }
            forma_core::primitives::make_torus(maj, min, 32, 16, op_id)
        }
        "rev" => {
            if idx + 3 > tokens.len() {
                return Err(format!("line {line}: rev requires segs r0,z0 r1,z1 ..."));
            }
            let segs = parse_f(tokens[idx], line)? as usize;
            idx += 1;
            let mut prof = Vec::new();
            while idx < tokens.len() && !is_opt_kw(tokens[idx]) {
                prof.push(parse_pair(tokens[idx], line)?);
                idx += 1;
            }
            forma_core::primitives::make_revolve(&prof, segs, op_id)
                .map_err(|e| format!("line {line}: {e}"))?
        }
        "arc" => {
            if idx + 8 > tokens.len() {
                return Err(format!("line {line}: arc requires cx cy cz rx rz a0 a1 r [segs]"));
            }
            let c = Vec3::new(
                parse_f(tokens[idx], line)?,
                parse_f(tokens[idx + 1], line)?,
                parse_f(tokens[idx + 2], line)?,
            );
            let rx = parse_f(tokens[idx + 3], line)?;
            let rz = parse_f(tokens[idx + 4], line)?;
            let a0 = parse_f(tokens[idx + 5], line)?;
            let a1 = parse_f(tokens[idx + 6], line)?;
            let r = parse_f(tokens[idx + 7], line)?;
            idx += 8;
            let mut segs = 16usize;
            if idx < tokens.len() && !is_opt_kw(tokens[idx]) {
                segs = parse_f(tokens[idx], line)? as usize;
                idx += 1;
            }
            forma_core::primitives::make_arc_tube(c, rx, rz, a0, a1, r, segs, 12, op_id)
                .map_err(|e| format!("line {line}: {e}"))?
        }
        "tube" => {
            if idx + 3 > tokens.len() {
                return Err(format!("line {line}: tube requires r x0,y0,z0 x1,y1,z1 ..."));
            }
            let r = parse_f(tokens[idx], line)?;
            idx += 1;
            let mut pts = Vec::new();
            while idx < tokens.len() && !is_opt_kw(tokens[idx]) {
                pts.push(parse_triple(tokens[idx], line)?);
                idx += 1;
            }
            forma_core::primitives::make_tube(&pts, r, 12, false, op_id)
                .map_err(|e| format!("line {line}: {e}"))?
        }
        "ext2" => {
            if idx + 5 > tokens.len() {
                return Err(format!("line {line}: ext2 requires z0 z1 x0,y0 x1,y1 x2,y2 ..."));
            }
            let z0 = parse_f(tokens[idx], line)?;
            let z1 = parse_f(tokens[idx + 1], line)?;
            idx += 2;
            let mut pts = Vec::new();
            while idx < tokens.len() && !is_opt_kw(tokens[idx]) {
                pts.push(parse_pair(tokens[idx], line)?);
                idx += 1;
            }
            forma_core::primitives::make_extrude_2d(&pts, z0, z1, op_id)
                .map_err(|e| format!("line {line}: {e}"))?
        }
        _ => return Err(format!("line {line}: unknown primitive '{kind}'")),
    };

    // Parse trailing opts: ax, rot, z0, @ x y z [, x y z ...]
    let mut placements: Vec<Vec3> = Vec::new();
    let mut z0_opt: Option<f64> = None;
    let mut rot_opt: Option<Vec3> = None;

    while idx < tokens.len() {
        match tokens[idx] {
            "ax" => {
                idx += 1;
                if idx < tokens.len() {
                    axis = tokens[idx].chars().next().unwrap_or('z');
                    idx += 1;
                }
            }
            "rot" => {
                if idx + 4 > tokens.len() {
                    return Err(format!("line {line}: rot requires rx ry rz"));
                }
                rot_opt = Some(Vec3::new(
                    parse_f(tokens[idx + 1], line)?,
                    parse_f(tokens[idx + 2], line)?,
                    parse_f(tokens[idx + 3], line)?,
                ));
                idx += 4;
            }
            "z0" => {
                if idx + 2 > tokens.len() {
                    return Err(format!("line {line}: z0 requires value"));
                }
                z0_opt = Some(parse_f(tokens[idx + 1], line)?);
                idx += 2;
            }
            "@" => {
                idx += 1;
                // Collect comma-separated triples: either `x y z , x2 y2 z2` or `x,y,z`
                let rest = tokens[idx..].join(" ");
                idx = tokens.len();
                for group in rest.split(',') {
                    let g: Vec<&str> = group.split_whitespace().collect();
                    if g.is_empty() {
                        continue;
                    }
                    if g.len() != 3 {
                        return Err(format!("line {line}: '@' placement expects 'x y z', got '{group}'"));
                    }
                    placements.push(Vec3::new(
                        parse_f(g[0], line)?,
                        parse_f(g[1], line)?,
                        parse_f(g[2], line)?,
                    ));
                }
            }
            other => return Err(format!("line {line}: unexpected trailing token '{other}'")),
        }
    }

    match axis.to_ascii_lowercase() {
        'x' => mesh.rotate_deg(0.0, 90.0, 0.0),
        'y' => mesh.rotate_deg(90.0, 0.0, 0.0),
        _ => {}
    }
    if let Some(r) = rot_opt {
        mesh.rotate_deg(r.x, r.y, r.z);
    }
    if let Some(z0) = z0_opt {
        let bb = mesh.aabb();
        if bb.is_valid() {
            mesh.translate(Vec3::new(0.0, 0.0, z0 - bb.min.z));
        }
    }
    if placements.is_empty() {
        placements.push(Vec3::ZERO);
    }
    Ok((mesh, idx, placements))
}

fn is_prim_kw(tok: &str) -> bool {
    matches!(tok, "box" | "cyl" | "cone" | "sph" | "sphere" | "tor" | "torus" | "rev" | "arc" | "tube" | "ext2")
}

pub fn eval_compact(scene: &mut Scene, src: &str) -> Result<(), String> {
    let mut stmts = 0usize;
    for (li, raw_line) in src.lines().enumerate() {
        let line = li + 1;
        let stripped = raw_line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        stmts += 1;
        if scene.max_statements > 0 && stmts > scene.max_statements {
            return Err(format!("script exceeds maximum statement limit ({})", scene.max_statements));
        }
        // Normalize commas around '@' while keeping `r,z` pairs intact
        let normalized = stripped.replace(" ,", ",").replace(", ", " , ");
        let tokens: Vec<&str> = normalized.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        let cmd = tokens[0];
        // Enforce exact arity on fixed-argument commands so stray trailing tokens error explicitly.
        let fixed_arity: Option<(usize, &str)> = match cmd {
            "bev" => Some((5, "bev ID edge_sel w [segs]")),
            "shl" => Some((4, "shl ID t [open|closed]")),
            "ext" => Some((4, "ext ID face_sel d")),
            "ins" => Some((5, "ins ID face_sel a [d]")),
            "subdiv" => Some((3, "subdiv ID n")),
            "mov" => Some((5, "mov ID dx dy dz")),
            "rot" => Some((5, "rot ID rx ry rz")),
            "scl" => Some((5, "scl ID sx sy sz")),
            "z0" => Some((3, "z0 ID z")),
            "mir" => Some((3, "mir ID x|y|z")),
            "del" => Some((2, "del ID")),
            "ckpt" => Some((2, "ckpt ID")),
            "rb" => Some((2, "rb ID")),
            "undo" => Some((1, "undo")),
            "units" => Some((2, "units m|cm|mm|um|in|ft")),
            _ => None,
        };
        if let Some((max_tokens, usage)) = fixed_arity {
            if tokens.len() > max_tokens {
                return Err(format!(
                    "line {line}: {cmd}: unexpected trailing token '{}' (usage: {usage})",
                    tokens[max_tokens]
                ));
            }
        }
        if cmd == "shl" && tokens.len() > 3 && tokens[3] != "open" && tokens[3] != "closed" {
            return Err(format!("line {line}: shl: expected open or closed, got '{}' (usage: shl ID t [open|closed])", tokens[3]));
        }
        if cmd == "mir" && tokens.len() > 2 && !matches!(tokens[2], "x" | "y" | "z") {
            return Err(format!("line {line}: mir: invalid axis '{}' (usage: mir ID x|y|z)", tokens[2]));
        }
        if matches!(cmd, "bev" | "subdiv") {
            let (idx, what) = if cmd == "subdiv" { (2, "n") } else { (4, "segs") };
            if let Some(tok) = tokens.get(idx) {
                let v = parse_f(tok, line)?;
                if !((0.0..=1024.0).contains(&v) && v.fract() == 0.0) {
                    return Err(format!("line {line}: {cmd}: {what} must be a whole number >= 0 (got {tok})"));
                }
            }
        }
        match cmd {
            "new" => {
                if tokens.len() < 3 {
                    return Err(format!("line {line}: new requires ID prim..."));
                }
                let id = tokens[1];
                let (mut mesh, _, placements) = parse_prim(scene, &tokens, 2, line)?;
                if placements[0].len_sq() > 1e-12 {
                    mesh.translate(placements[0]);
                }
                scene.set_part(id, mesh).map_err(|e| format!("line {line}: {e}"))?;
            }
            "add" | "sub" | "int" => {
                if tokens.len() < 3 {
                    return Err(format!("line {line}: {cmd} requires TARGET (PART | prim...)"));
                }
                let target = tokens[1];
                let op_kind = match cmd {
                    "add" => BoolOp::Union,
                    "sub" => BoolOp::Difference,
                    _ => BoolOp::Intersect,
                };
                if is_prim_kw(tokens[2]) {
                    let (prim_mesh, _, placements) = parse_prim(scene, &tokens, 2, line)?;
                    let mut cur = (**scene.get_part(target).map_err(|e| format!("line {line}: {e}"))?).clone();
                    for p in placements {
                        let mut inst = prim_mesh.clone();
                        if p.len_sq() > 1e-12 {
                            inst.translate(p);
                        }
                        let op_id = scene.next_op();
                        cur = forma_core::boolean::boolean_op(&cur, &inst, op_kind, None, op_id)
                            .map_err(|e| format!("line {line}: {e}"))?;
                    }
                    scene.set_part(target, cur).map_err(|e| format!("line {line}: {e}"))?;
                } else {
                    let other = tokens[2];
                    scene
                        .boolean_parts(target, other, op_kind, false)
                        .map_err(|e| format!("line {line}: {e}"))?;
                }
            }
            "bev" => {
                if tokens.len() < 4 {
                    return Err(format!("line {line}: bev requires ID edge_sel width [segs]"));
                }
                let sel = EdgeSelector::parse_simple(tokens[2]).map_err(|e| format!("line {line}: {e}"))?;
                let w = parse_f(tokens[3], line)?;
                let segs = if tokens.len() > 4 { parse_f(tokens[4], line)? as usize } else { 1 };
                scene.bevel(tokens[1], &sel, w, segs).map_err(|e| format!("line {line}: {e}"))?;
            }
            "shl" => {
                if tokens.len() < 3 {
                    return Err(format!("line {line}: shl requires ID thickness [open|closed]"));
                }
                let t = parse_f(tokens[2], line)?;
                let open_top = tokens.get(3).is_none_or(|&s| s != "closed");
                scene.shell(tokens[1], t, open_top).map_err(|e| format!("line {line}: {e}"))?;
            }
            "ext" => {
                if tokens.len() < 4 {
                    return Err(format!("line {line}: ext requires ID face_sel dist"));
                }
                let sel = FaceSelector::parse_simple(tokens[2]).map_err(|e| format!("line {line}: {e}"))?;
                let dist = parse_f(tokens[3], line)?;
                scene.extrude(tokens[1], &sel, dist, None).map_err(|e| format!("line {line}: {e}"))?;
            }
            "ins" => {
                if tokens.len() < 4 {
                    return Err(format!("line {line}: ins requires ID face_sel amt [depth]"));
                }
                let sel = FaceSelector::parse_simple(tokens[2]).map_err(|e| format!("line {line}: {e}"))?;
                let amt = parse_f(tokens[3], line)?;
                let depth = if tokens.len() > 4 { parse_f(tokens[4], line)? } else { 0.0 };
                scene.inset(tokens[1], &sel, amt, depth).map_err(|e| format!("line {line}: {e}"))?;
            }
            "subdiv" => {
                if tokens.len() < 3 {
                    return Err(format!("line {line}: subdiv requires ID levels"));
                }
                let lv = parse_f(tokens[2], line)? as usize;
                scene.subsurf(tokens[1], lv).map_err(|e| format!("line {line}: {e}"))?;
            }
            "mov" => {
                if tokens.len() < 5 {
                    return Err(format!("line {line}: mov requires ID dx dy dz"));
                }
                let v = Vec3::new(parse_f(tokens[2], line)?, parse_f(tokens[3], line)?, parse_f(tokens[4], line)?);
                scene.transform(tokens[1], v, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).map_err(|e| format!("line {line}: {e}"))?;
            }
            "rot" => {
                if tokens.len() < 5 {
                    return Err(format!("line {line}: rot requires ID rx ry rz"));
                }
                let r = Vec3::new(parse_f(tokens[2], line)?, parse_f(tokens[3], line)?, parse_f(tokens[4], line)?);
                scene.transform(tokens[1], Vec3::ZERO, r, Vec3::new(1.0, 1.0, 1.0)).map_err(|e| format!("line {line}: {e}"))?;
            }
            "scl" => {
                if tokens.len() < 5 {
                    return Err(format!("line {line}: scl requires ID sx sy sz"));
                }
                let s = Vec3::new(parse_f(tokens[2], line)?, parse_f(tokens[3], line)?, parse_f(tokens[4], line)?);
                scene.transform(tokens[1], Vec3::ZERO, Vec3::ZERO, s).map_err(|e| format!("line {line}: {e}"))?;
            }
            "z0" => {
                if tokens.len() < 3 {
                    return Err(format!("line {line}: z0 requires ID z"));
                }
                scene.align_bottom_z(tokens[1], parse_f(tokens[2], line)?).map_err(|e| format!("line {line}: {e}"))?;
            }
            "mir" => {
                if tokens.len() < 3 {
                    return Err(format!("line {line}: mir requires ID x|y|z"));
                }
                let ax = tokens[2].chars().next().unwrap_or('x');
                scene.mirror(tokens[1], ax, true).map_err(|e| format!("line {line}: {e}"))?;
            }
            "del" => {
                if tokens.len() < 2 {
                    return Err(format!("line {line}: del requires ID"));
                }
                scene.remove_part(tokens[1]).map_err(|e| format!("line {line}: {e}"))?;
            }
            "ckpt" => {
                if tokens.len() < 2 {
                    return Err(format!("line {line}: ckpt requires TAG"));
                }
                scene.checkpoint(tokens[1]);
            }
            "rb" => {
                if tokens.len() < 2 {
                    return Err(format!("line {line}: rb requires TAG"));
                }
                scene.rollback(tokens[1]).map_err(|e| format!("line {line}: {e}"))?;
            }
            "undo" => {
                scene.undo().map_err(|e| format!("line {line}: {e}"))?;
            }
            "units" => {
                if tokens.len() < 2 {
                    return Err(format!("line {line}: units requires NAME (m, cm, mm, um, in, ft)"));
                }
                scene.unit = forma_core::Unit::parse(tokens[1]).map_err(|e| format!("line {line}: {e}"))?;
            }
            // Allow omitting 'new' shorthand: `box ID sx sy sz`
            other if is_prim_kw(other) => {
                if tokens.len() < 2 {
                    return Err(format!("line {line}: {other} requires ID ..."));
                }
                let id = tokens[1];
                let mut reordered = vec![other];
                reordered.extend_from_slice(&tokens[2..]);
                let (mut mesh, _, placements) = parse_prim(scene, &reordered, 0, line)?;
                if placements[0].len_sq() > 1e-12 {
                    mesh.translate(placements[0]);
                }
                scene.set_part(id, mesh).map_err(|e| format!("line {line}: {e}"))?;
            }
            other => {
                return Err(format!(
                    "line {line}: unknown command '{other}' (accepted: new, add, sub, int, bev, shl, ext, ins, subdiv, mov, rot, scl, z0, mir, del, ckpt, rb, undo, units)"
                ))
            }
        }
    }
    Ok(())
}
