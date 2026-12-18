//! Synthetic mesh generator + 12-arm UV oracle for training Forma's tiny `int8` UV policy model.
//!
//! Generates diverse parametric 3D meshes across 18 geometric families (strictly disjoint from the
//! official 12-mesh `UV_SUITE`), extracts the 16-dim feature vector, evaluates all 12 `UvPolicy`
//! arms, and writes JSONL records for offline QAT training.

#![expect(
    clippy::unwrap_used,
    reason = "offline training data generator panics immediately on I/O or eval failure"
)]

use forma_core::uv::{collect_split_oracle_groups, unwrap_lscm_with_policy};
use forma_core::uv_policy::{extract_uv_features, UV_NUM_ARMS, UV_POLICY_ARMS};
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Mutex;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
    fn usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        if hi_excl <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }
}

struct SampleSpec {
    id: String,
    split: &'static str,
    family: &'static str,
    script: String,
    angle_deg: f64,
    margin: f32,
}

fn gen_family_script(family_idx: usize, rng: &mut Rng) -> (&'static str, String) {
    match family_idx % 18 {
        0 => {
            // Randomized rectangular prisms / slabs / beams
            let sx = rng.f64(0.4, 5.0);
            let sy = rng.f64(0.4, 5.0);
            let sz = rng.f64(0.2, 4.0);
            ("box_prism", format!("m = box({sx:.3}, {sy:.3}, {sz:.3})"))
        }
        1 => {
            // Beveled blocks (vertical or all edges)
            let sx = rng.f64(1.0, 4.0);
            let sy = rng.f64(1.0, 4.0);
            let sz = rng.f64(0.6, 3.0);
            let w = rng.f64(0.05, 0.22) * sx.min(sy).min(sz);
            let segs = rng.usize(1, 5);
            let sel = if rng.usize(0, 2) == 0 { "vertical" } else { "all" };
            (
                "beveled_box",
                format!("m = box({sx:.3}, {sy:.3}, {sz:.3}) | bevel({sel}, {w:.3}, segs={segs})"),
            )
        }
        2 => {
            // Perforated mounting plate / flange with 1..6 holes
            let sx = rng.f64(2.5, 6.0);
            let sy = rng.f64(1.8, 4.5);
            let sz = rng.f64(0.2, 0.8);
            let cr = rng.f64(0.15, 0.28) * sy;
            let hr = rng.f64(0.06, 0.13) * sy;
            let dx = sx * rng.f64(0.28, 0.38);
            let dy = sy * rng.f64(0.25, 0.36);
            let segs = [16, 20, 24, 32][rng.usize(0, 4)];
            let h = sz * 2.4;
            let code = if rng.usize(0, 2) == 0 {
                format!(
                    "m = box({sx:.3}, {sy:.3}, {sz:.3}) | cut(cyl({cr:.3}, {h:.3}, segs={segs})) | cut(cyl({hr:.3}, {h:.3}, segs=16), at=[(-{dx:.3},-{dy:.3},0),(-{dx:.3},{dy:.3},0),({dx:.3},-{dy:.3},0),({dx:.3},{dy:.3},0)])"
                )
            } else {
                let n = rng.usize(3, 7);
                let br = sy.min(sx) * 0.34;
                format!(
                    "m = cyl({:.3}, {sz:.3}, segs={segs}) | cut(cyl({cr:.3}, {h:.3}, segs=20)) | cut(cyl({hr:.3}, {h:.3}, segs=16), at=[({br:.3}*cos(2*pi*i/{n}), {br:.3}*sin(2*pi*i/{n}), 0) for i in range({n})])",
                    sy.min(sx) * 0.5
                )
            };
            ("flange_plate", code)
        }
        3 => {
            // Hollow beveled enclosure / open box shell
            let sx = rng.f64(1.2, 4.5);
            let sy = rng.f64(1.0, 3.5);
            let sz = rng.f64(0.6, 2.5);
            let bw = rng.f64(0.06, 0.16) * sx.min(sy);
            let segs = rng.usize(1, 5);
            let th = rng.f64(0.06, 0.16) * sx.min(sy).min(sz);
            (
                "enclosure_shell",
                format!(
                    "m = box({sx:.3}, {sy:.3}, {sz:.3}, z0=0) | bevel(vertical, {bw:.3}, segs={segs}) | shell({th:.3})"
                ),
            )
        }
        4 => {
            // Cylinders, cones, and beveled cylinders
            let r = rng.f64(0.4, 2.0);
            let h = rng.f64(0.5, 4.5);
            let segs = [16, 24, 32, 40][rng.usize(0, 4)];
            let variant = rng.usize(0, 3);
            let code = match variant {
                0 => format!("m = cyl({r:.3}, {h:.3}, segs={segs})"),
                1 => {
                    let bw = rng.f64(0.06, 0.20) * r.min(h);
                    let bsegs = rng.usize(1, 5);
                    format!("m = cyl({r:.3}, {h:.3}, segs={segs}) | bevel(top_rim, {bw:.3}, segs={bsegs})")
                }
                _ => {
                    let r1 = r * rng.f64(0.25, 0.85);
                    format!("m = cone({r:.3}, {r1:.3}, {h:.3}, segs={segs})")
                }
            };
            ("cyl_cone", code)
        }
        5 => {
            // Spheres, stretched ellipsoids, subsurf rounded shapes
            let r = rng.f64(0.5, 2.2);
            let variant = rng.usize(0, 3);
            let code = match variant {
                0 => {
                    let sx = rng.f64(0.6, 1.8);
                    let sy = rng.f64(0.6, 1.8);
                    let sz = rng.f64(0.5, 1.8);
                    format!("m = sphere({r:.3}) | scale({sx:.3}, {sy:.3}, {sz:.3})")
                }
                1 => {
                    let sx = rng.f64(0.8, 2.5);
                    let sy = rng.f64(0.8, 2.5);
                    let sz = rng.f64(0.8, 2.5);
                    format!("m = box({sx:.3}, {sy:.3}, {sz:.3}) | subsurf(2)")
                }
                _ => {
                    let major = rng.f64(0.8, 2.0);
                    let minor = major * rng.f64(0.18, 0.42);
                    format!("m = torus({major:.3}, {minor:.3})")
                }
            };
            ("curved_organic", code)
        }
        6 => {
            // Concave L / U / C / T brackets with holes
            let l1 = rng.f64(1.4, 3.6);
            let l2 = rng.f64(1.2, 3.2);
            let w = rng.f64(0.6, 2.0);
            let t = rng.f64(0.22, 0.55);
            let hr = rng.f64(0.12, 0.26) * w;
            let cx = l1 * 0.22;
            let code = if rng.usize(0, 2) == 0 {
                format!(
                    "_a = box({l1:.3}, {w:.3}, {t:.3}, center=(0,0,{:.3}))\n_b = box({t:.3}, {w:.3}, {l2:.3}, center=({:.3},0,0))\nm = _a | add(_b) | cut(cyl({hr:.3}, {:.3}, segs=20, center=({cx:.3},0,{:.3})))",
                    -(l2 - t) * 0.5,
                    -(l1 - t) * 0.5,
                    t * 2.5,
                    -(l2 - t) * 0.5
                )
            } else {
                // U-channel bracket
                let hx = (l1 - t) * 0.5;
                let cz = (l2 - t) * 0.5;
                format!(
                    "_base = box({l1:.3}, {w:.3}, {t:.3})\n_l = box({t:.3}, {w:.3}, {l2:.3}, center=(-{hx:.3},0,{cz:.3}))\n_r = box({t:.3}, {w:.3}, {l2:.3}, center=({hx:.3},0,{cz:.3}))\nm = _base | add(_l) | add(_r)"
                )
            };
            ("bracket_concave", code)
        }
        7 => {
            // Pipe junctions / hollow tees / crosses
            let ro = rng.f64(0.35, 0.9);
            let ri = ro * rng.f64(0.55, 0.78);
            let len = rng.f64(2.2, 5.0);
            let b_ro = ro * rng.f64(0.65, 0.92);
            let b_len = rng.f64(1.2, 2.8);
            let segs = [18, 24, 30][rng.usize(0, 3)];
            let code = if rng.usize(0, 2) == 0 {
                format!(
                    "_a = cyl({ro:.3}, {len:.3}, segs={segs}, axis=x)\n_b = cyl({b_ro:.3}, {b_len:.3}, segs={segs}, center=(0,0,{:.3}))\nm = _a | add(_b) | cut(cyl({ri:.3}, {:.3}, segs={segs}, axis=x))",
                    b_len * 0.45,
                    len + 0.4
                )
            } else {
                format!("m = pipe({ro:.3}, {ri:.3}, {len:.3}, segs={segs})")
            };
            ("pipe_junction", code)
        }
        8 => {
            // Extruded 2D floorplans / plates with 1..3 rectangular holes
            let sx = rng.f64(3.0, 8.0);
            let sy = rng.f64(2.5, 6.0);
            let h = rng.f64(0.3, 1.5);
            let n_holes = rng.usize(1, 4);
            let mut holes = Vec::new();
            let slot_w = sx / (n_holes as f64 + 1.0);
            for k in 0..n_holes {
                let x0 = (k as f64 + 0.35) * slot_w + sx * 0.08;
                let x1 = x0 + slot_w * rng.f64(0.45, 0.68);
                let y0 = sy * rng.f64(0.18, 0.28);
                let y1 = sy * rng.f64(0.70, 0.84);
                holes.push(format!("[({x0:.3},{y0:.3}),({x1:.3},{y0:.3}),({x1:.3},{y1:.3}),({x0:.3},{y1:.3})]"));
            }
            (
                "extrude_holes",
                format!(
                    "m = extrude2d([(0,0),({sx:.3},0),({sx:.3},{sy:.3}),(0,{sy:.3})], 0.0, {h:.3}, holes=[{}])",
                    holes.join(",")
                ),
            )
        }
        9 => {
            // Twisted / bent / tapered bars and columns
            let w = rng.f64(0.35, 1.1);
            let d = rng.f64(0.35, 1.1);
            let l = rng.f64(1.8, 5.0);
            let variant = rng.usize(0, 3);
            let code = match variant {
                0 => {
                    let ang = rng.f64(35.0, 180.0);
                    format!("m = box({w:.3}, {d:.3}, {l:.3}) | deform(\"twist\", axis=z, angle={ang:.1})")
                }
                1 => {
                    let ang = rng.f64(30.0, 120.0);
                    format!("m = box({l:.3}, {w:.3}, {d:.3}) | deform(\"bend\", axis=x, angle={ang:.1})")
                }
                _ => {
                    let fac = rng.f64(-0.6, 0.6);
                    format!("m = box({w:.3}, {d:.3}, {l:.3}) | deform(\"taper\", axis=z, factor={fac:.2})")
                }
            };
            ("deformed_bar", code)
        }
        10 => {
            // NURBS & Bezier swept 3D rails / ducts
            let pw = rng.f64(0.12, 0.35);
            let ph = rng.f64(0.10, 0.32);
            let z1 = rng.f64(0.8, 1.8);
            let x2 = rng.f64(0.6, 1.8);
            let y2 = rng.f64(-0.9, 0.9);
            let z2 = z1 + rng.f64(0.6, 1.4);
            let x3 = x2 + rng.f64(0.8, 1.8);
            let z3 = z2 + rng.f64(0.3, 1.0);
            let sc = rng.f64(0.4, 1.3);
            let tw = rng.f64(-120.0, 120.0);
            let segs = [16, 20, 24, 28][rng.usize(0, 4)];
            (
                "swept_rail",
                format!(
                    "_r = nurbs([(0,0,0),(0,0,{z1:.3}),({x2:.3},{y2:.3},{z2:.3}),({x3:.3},0,{z3:.3})], degree=3, segs={segs})\nm = sweep([(-{pw:.3},-{ph:.3}),({pw:.3},-{ph:.3}),({pw:.3},{ph:.3}),(-{pw:.3},{ph:.3})], _r, scale_end={sc:.2}, twist={tw:.1})"
                ),
            )
        }
        11 => {
            // Solidified concave L/T/stepped shells
            let a = rng.f64(2.0, 4.5);
            let b = rng.f64(2.0, 4.5);
            let arm = rng.f64(0.7, 1.4);
            let h = rng.f64(0.6, 2.2);
            let th = rng.f64(0.08, 0.22);
            let open_top = if rng.usize(0, 2) == 0 { "true" } else { "false" };
            (
                "solidify_concave",
                format!(
                    "m = extrude2d([(0,0),({a:.3},0),({a:.3},{arm:.3}),({arm:.3},{arm:.3}),({arm:.3},{b:.3}),(0,{b:.3})], 0.0, {h:.3}) | solidify({th:.3}, offset=-1.0, open_top={open_top})"
                ),
            )
        }
        12 => {
            // Vessel / mug / cup with arc_tube handle
            let r = rng.f64(0.35, 0.85);
            let h = rng.f64(0.7, 1.6);
            let th = rng.f64(0.05, 0.11) * r;
            let rx = r * rng.f64(0.35, 0.65);
            let rz = h * rng.f64(0.22, 0.34);
            let hr = r * rng.f64(0.09, 0.15);
            let segs = [20, 24, 32][rng.usize(0, 3)];
            (
                "vessel_handle",
                format!(
                    "_b = cyl({r:.3}, {h:.3}, segs={segs}, z0=0) | shell({th:.3})\n_h = arc_tube(center=({:.3},0,{:.3}), rx={rx:.3}, rz={rz:.3}, r={hr:.3})\nm = _b | add(_h)",
                    r * 0.96,
                    h * 0.5
                ),
            )
        }
        13 => {
            // Revolved profiles (bowls, vases, stepped shafts, pawns)
            let r0 = rng.f64(0.3, 0.8);
            let r1 = rng.f64(0.2, 0.9);
            let r2 = rng.f64(0.4, 1.3);
            let r3 = rng.f64(0.25, 1.1);
            let h1 = rng.f64(0.2, 0.6);
            let h2 = h1 + rng.f64(0.3, 0.9);
            let h3 = h2 + rng.f64(0.3, 0.9);
            let segs = [20, 24, 32][rng.usize(0, 3)];
            (
                "revolve_profile",
                format!(
                    "m = revolve([(0,0),({r0:.3},0),({r1:.3},{h1:.3}),({r2:.3},{h2:.3}),({r3:.3},{h3:.3}),(0,{h3:.3})], segs={segs})"
                ),
            )
        }
        14 => {
            // Lofted ducts / transitions (square-to-octagon or tapered)
            let w0 = rng.f64(0.6, 1.8);
            let d0 = rng.f64(0.5, 1.6);
            let w1 = rng.f64(0.3, 1.5);
            let d1 = rng.f64(0.3, 1.5);
            let h = rng.f64(0.8, 3.0);
            let hm = h * 0.5;
            let wm = 0.5 * (w0 + w1) * rng.f64(0.8, 1.25);
            let dm = 0.5 * (d0 + d1) * rng.f64(0.8, 1.25);
            (
                "loft_duct",
                format!(
                    "m = loft([(0.0,[(-{w0:.3},-{d0:.3}),({w0:.3},-{d0:.3}),({w0:.3},{d0:.3}),(-{w0:.3},{d0:.3})]),({hm:.3},[(-{wm:.3},-{dm:.3}),({wm:.3},-{dm:.3}),({wm:.3},{dm:.3}),(-{wm:.3},{dm:.3})]),({h:.3},[(-{w1:.3},-{d1:.3}),({w1:.3},-{d1:.3}),({w1:.3},{d1:.3}),(-{w1:.3},{d1:.3})])])"
                ),
            )
        }
        15 => {
            // Spur gears with bore
            let z = rng.usize(10, 26);
            let m = rng.f64(0.08, 0.25);
            let h = rng.f64(0.15, 0.65);
            let bore = (z as f64) * m * rng.f64(0.12, 0.28);
            (
                "spur_gear",
                format!("m = gear({z}, module={m:.3}, h={h:.3}, bore={bore:.3})"),
            )
        }
        16 => {
            // Slotted / pocketed mechanical housing blocks
            let sx = rng.f64(1.8, 4.2);
            let sy = rng.f64(1.4, 3.4);
            let sz = rng.f64(0.7, 2.0);
            let sw = sx * rng.f64(0.35, 0.65);
            let sd = sy * rng.f64(0.25, 0.55);
            let sh = sz * rng.f64(0.45, 0.75);
            let br = rng.f64(0.10, 0.22) * sy;
            (
                "slotted_block",
                format!(
                    "m = box({sx:.3}, {sy:.3}, {sz:.3}, z0=0) | cut(box({sw:.3}, {sd:.3}, {sh:.3}, z0={:.3})) | cut(cyl({br:.3}, {:.3}, segs=20, axis=x, center=(0,0,{:.3})))",
                    sz - sh + 0.05,
                    sx + 0.4,
                    sz * 0.35
                ),
            )
        }
        _ => {
            // Multi-feature boolean combo (pedestal / flanged boss / manifold-lite)
            let bx = rng.f64(2.0, 4.0);
            let by = rng.f64(1.6, 3.2);
            let bz = rng.f64(0.3, 0.7);
            let br = bx.min(by) * rng.f64(0.24, 0.38);
            let bh = rng.f64(0.6, 1.8);
            let ir = br * rng.f64(0.45, 0.68);
            let bw = rng.f64(0.08, 0.20) * bz.min(by);
            (
                "flanged_boss",
                format!(
                    "_p = box({bx:.3}, {by:.3}, {bz:.3}, z0=0) | bevel(vertical, {bw:.3}, segs=2)\n_c = cyl({br:.3}, {bh:.3}, segs=24, z0={:.3})\nm = _p | add(_c) | cut(cyl({ir:.3}, {:.3}, segs=24, z0=-0.2))",
                    bz - 0.05,
                    bz + bh + 0.5
                ),
            )
        }
    }
}

fn official_uv_suite() -> Vec<SampleSpec> {
    let cases = [
        ("box", "m = box(2, 1.5, 1)"),
        ("flange", "m = box(4, 2, 0.4) | cut(cyl(0.5, 1)) | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0),(-1.4,0.5,0),(1.4,-0.5,0),(1.4,0.5,0)])"),
        ("enclosure", "m = box(2.4, 1.6, 1.0, z0=0) | bevel(vertical, 0.2, segs=3) | shell(0.15)"),
        ("bevel_cyl", "m = cyl(1.0, 2.0, segs=32) | bevel(top_rim, 0.15, segs=3)"),
        ("sphere", "m = sphere(1.0)"),
        ("mug", "b = cyl(0.5, 1.0, segs=24, z0=0) | shell(0.08)\nh = arc_tube(center=(0.48,0,0.5), rx=0.25, rz=0.28, r=0.06)\nm = b | add(h)"),
        ("l_bracket", "h = box(2.0, 1.0, 0.4, center=(0,0,-0.8))\nv = box(0.4, 1.0, 2.0, center=(-0.8,0,0))\nm = h | add(v) | cut(cyl(0.25, 1.0, segs=24, center=(0.4,0,-0.8)))"),
        ("pipe_tee", "a = cyl(0.6, 4.0, segs=24, axis=x)\nb = cyl(0.5, 2.0, segs=24, center=(0,0,1))\nm = a | add(b) | cut(cyl(0.4, 4.4, segs=24, axis=x))"),
        ("floorplan", "m = extrude2d([(0,0),(6,0),(6,4),(0,4)], 0.0, 0.6, holes=[[(1,1),(2.5,1),(2.5,3),(1,3)],[(3.5,1),(5,1),(5,3),(3.5,3)]])"),
        ("twist_bar", "m = box(0.6, 0.6, 3.0) | deform(\"twist\", axis=z, angle=90)"),
        ("nurbs_swp", "r = nurbs([(0,0,0),(0,0,1.2),(1.0,0.6,2.2),(2.2,0,2.8)], degree=3, segs=24)\nm = sweep([(-0.2,-0.15),(0.2,-0.15),(0.2,0.15),(-0.2,0.15)], r, scale_end=0.5, twist=90)"),
        ("l_shell", "m = extrude2d([(0,0),(3,0),(3,1),(1,1),(1,3),(0,3)], 0.0, 1.2) | solidify(0.16, offset=-1.0, open_top=true)"),
    ];
    cases
        .into_iter()
        .map(|(name, script)| SampleSpec {
            id: format!("suite_{name}"),
            split: "test_suite",
            family: name,
            script: script.to_string(),
            angle_deg: 45.0,
            margin: 0.01,
        })
        .collect()
}

fn eval_sample(spec: &SampleSpec) -> Option<String> {
    let mut scene = Scene::new();
    if eval_script(&mut scene, Dialect::Pipe, &spec.script).is_err() {
        return None;
    }
    let base_mesh = scene.get_part("m").ok()?.as_ref().clone();
    if base_mesh.faces.is_empty() || base_mesh.verts.is_empty() {
        return None;
    }

    let feats = extract_uv_features(&base_mesh, spec.angle_deg, spec.margin);

    let mut rewards = [0.0f64; UV_NUM_ARMS];
    let mut utils = [0.0f64; UV_NUM_ARMS];
    let mut stretches = [0.0f64; UV_NUM_ARMS];
    let mut charts = [0usize; UV_NUM_ARMS];
    let mut invs = [0usize; UV_NUM_ARMS];
    let mut times_ms = [0.0f64; UV_NUM_ARMS];

    for arm in 0..UV_NUM_ARMS {
        let mut m = base_mesh.clone();
        let t0 = Instant::now();
        let res = unwrap_lscm_with_policy(&mut m, spec.angle_deg, spec.margin, UV_POLICY_ARMS[arm]);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        match res {
            Ok(st) => {
                let u = st.utilization * 100.0;
                utils[arm] = u;
                stretches[arm] = st.mean_stretch;
                charts[arm] = st.charts;
                invs[arm] = st.inverted_tris;
                times_ms[arm] = ms;
                if st.inverted_tris > 0 || st.mean_stretch > 1.06 || st.charts > 90 {
                    rewards[arm] = -50.0;
                } else {
                    rewards[arm] = u
                        - 25.0 * (st.mean_stretch - 1.0)
                        - 0.04 * ms
                        - 0.03 * ((st.charts as f64) - 24.0).max(0.0);
                }
            }
            Err(_) => {
                rewards[arm] = -100.0;
                invs[arm] = 999;
            }
        }
    }

    // Require at least one valid arm
    if rewards.iter().all(|&r| r < -40.0) {
        return None;
    }

    fn fmt_f32_arr(a: &[f32]) -> String {
        let parts: Vec<String> = a.iter().map(|v| format!("{v:.6}")).collect();
        format!("[{}]", parts.join(","))
    }
    fn fmt_f64_arr(a: &[f64]) -> String {
        let parts: Vec<String> = a.iter().map(|v| format!("{v:.4}")).collect();
        format!("[{}]", parts.join(","))
    }
    fn fmt_usize_arr(a: &[usize]) -> String {
        let parts: Vec<String> = a.iter().map(|v| v.to_string()).collect();
        format!("[{}]", parts.join(","))
    }

    let line = format!(
        "{{\"id\":\"{}\",\"split\":\"{}\",\"family\":\"{}\",\"faces\":{},\"verts\":{},\"features\":{},\"rewards\":{},\"utils\":{},\"stretches\":{},\"charts\":{},\"invs\":{},\"times_ms\":{}}}",
        spec.id,
        spec.split,
        spec.family,
        base_mesh.faces.len(),
        base_mesh.verts.len(),
        fmt_f32_arr(&feats),
        fmt_f64_arr(&rewards),
        fmt_f64_arr(&utils),
        fmt_f64_arr(&stretches),
        fmt_usize_arr(&charts),
        fmt_usize_arr(&invs),
        fmt_f64_arr(&times_ms),
    );
    Some(line)
}

fn eval_split_oracle(spec: &SampleSpec) -> Vec<String> {
    let mut scene = Scene::new();
    if eval_script(&mut scene, Dialect::Pipe, &spec.script).is_err() {
        return Vec::new();
    }
    let Ok(part) = scene.get_part("m") else {
        return Vec::new();
    };
    let base_mesh = part.as_ref();
    if base_mesh.faces.is_empty() || base_mesh.verts.is_empty() {
        return Vec::new();
    }
    // Collect concave split groups under two diverse policies (concave-aggressive & curved)
    let mut out = Vec::new();
    for &arm in &[2usize, 4usize] {
        let groups = collect_split_oracle_groups(base_mesh, spec.angle_deg, spec.margin, UV_POLICY_ARMS[arm]);
        for (gi, g) in groups.into_iter().enumerate() {
            let mut items = Vec::with_capacity(g.candidates.len());
            for c in &g.candidates {
                let fs: Vec<String> = c.feats.iter().map(|v| format!("{v:.5}")).collect();
                items.push(format!("{{\"f\":[{}],\"g\":{:.5}}}", fs.join(","), c.exact_gain));
            }
            out.push(format!(
                "{{\"id\":\"{}_a{}_g{}\",\"split\":\"{}\",\"family\":\"{}\",\"cands\":[{}]}}",
                spec.id,
                arm,
                gi,
                spec.split,
                spec.family,
                items.join(",")
            ));
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let split_mode = args.get(1).map(|s| s == "--split-oracle").unwrap_or(false);
    let arg_off = if split_mode { 1 } else { 0 };
    let out_path = args
        .get(1 + arg_off)
        .cloned()
        .unwrap_or_else(|| "uv_oracle_dataset.jsonl".to_string());
    let n_train: usize = args
        .get(2 + arg_off)
        .and_then(|s| s.parse().ok())
        .unwrap_or(720);
    let n_val: usize = args
        .get(3 + arg_off)
        .and_then(|s| s.parse().ok())
        .unwrap_or(180);

    let mut specs = Vec::with_capacity(n_train + n_val + 16);

    let mut rng_train = Rng::new(2026_1204_0001);
    for i in 0..n_train {
        let (fam, script) = gen_family_script(i, &mut rng_train);
        specs.push(SampleSpec {
            id: format!("train_{i:04}"),
            split: "train",
            family: fam,
            script,
            angle_deg: 45.0,
            margin: 0.01,
        });
    }

    let mut rng_val = Rng::new(2026_1204_9999);
    for i in 0..n_val {
        let (fam, script) = gen_family_script(i, &mut rng_val);
        specs.push(SampleSpec {
            id: format!("val_{i:04}"),
            split: "val",
            family: fam,
            script,
            angle_deg: 45.0,
            margin: 0.01,
        });
    }

    specs.extend(official_uv_suite());

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);
    let t_start = Instant::now();
    let total = specs.len();
    let next_idx = Mutex::new(0usize);
    let results: Mutex<Vec<(usize, Vec<String>)>> = Mutex::new(Vec::with_capacity(total));

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| loop {
                let idx = {
                    let mut guard = next_idx.lock().unwrap();
                    if *guard >= total {
                        break;
                    }
                    let cur = *guard;
                    *guard += 1;
                    cur
                };
                if split_mode {
                    let lines = eval_split_oracle(&specs[idx]);
                    if !lines.is_empty() {
                        results.lock().unwrap().push((idx, lines));
                    }
                } else if let Some(line) = eval_sample(&specs[idx]) {
                    results.lock().unwrap().push((idx, vec![line]));
                }
            });
        }
    });

    let mut rows = results.into_inner().unwrap();
    rows.sort_by_key(|(idx, _)| *idx);

    let file = File::create(&out_path).expect("create output jsonl");
    let mut w = BufWriter::new(file);
    let mut count = 0usize;
    for (_, lines) in &rows {
        for line in lines {
            writeln!(w, "{line}").unwrap();
            count += 1;
        }
    }
    w.flush().unwrap();

    eprintln!(
        "Generated {} {} records from {} meshes in {:.2}s -> {}",
        count,
        if split_mode { "split-oracle group" } else { "policy-oracle" },
        total,
        t_start.elapsed().as_secs_f64(),
        out_path
    );
}
