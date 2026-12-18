# Architectural Inspection Report: `Shpigford/nurb` & `Shpigford/nurb-benchmarks`

**Inspection Target:** `https://github.com/Shpigford/nurb` (`https://nurb.app`) and `https://github.com/Shpigford/nurb-benchmarks` (`https://nurb.dev/benchmarks`)  
**Purpose:** Primary-source architectural analysis of a leading modern agentic-CAD + printability desktop application (`M1a` / `R1.6`) to extract concrete design lessons, benchmark baselines, and explicit non-goals for `crates/forma-print`.

---

## 1. Executive Summary & Identity

| Field | Verified Fact (Primary Source) |
|---|---|
| **Repositories** | `https://github.com/Shpigford/nurb` (`https://nurb.app`); `https://github.com/Shpigford/nurb-benchmarks` (`https://nurb.dev/benchmarks`) |
| **Author / Maintainer** | Josh Pigford (`@Shpigford`, Copyright 2026 Ordinary Systems LLC); observed repo metadata: 659 stars, 66 forks, created `2026-07-25T19:12:10Z` |
| **Observed Versions** | Engine `1.17.0` (`engine/pyproject.toml`), Desktop `1.17.0` (`desktop/src-tauri/tauri.conf.json`) |
| **License** | **`FSL-1.1-MIT`** (Functional Source License, Version 1.1, MIT Future License) — source-available for any non-competing use, converting to plain **`MIT`** 2 years after each GitHub release date |
| **Core Runtime Dependencies** | Python `>=3.13` (`uv_build`), `build123d>=0.11.1` (Apache-2.0) + `OCP` (Apache-2.0) dynamically linking **OCCT** (LGPL-2.1-with-exception), `mcp>=2.2.0` (`27` packages including `starlette`, `uvicorn`, `httpx2`, `pydantic`, `jsonschema`; `~27 MB` in a bare venv per `README.md`), `trimesh>=4.12.2` (MIT), `pillow>=11.0`, `websockets>=16.1.1` |
| **Frontend / Shell Dependencies** | Tauri v2 (`dev.nurb.desktop`), `@nurb/ui` (React), `@nurb/workbench` (React + bundled `three.js` [MIT] Z-up viewer), redistributed SIL OFL 1.1 fonts (`JetBrains Mono`, `Instrument Sans`, `Liberation Sans Bold`, `Archivo Black`, `Stardos Stencil Bold`) |
| **Binary / Installer Footprint Note** | Upstream `README.md` explicitly notes `mcp 2.2.0` adds `~27 MB` across 27 packages, while neither `README.md` nor `tauri.conf.json` publishes a total macOS `.dmg` installer byte size (left explicitly unstated rather than estimated). |

`nurb` is a local-first agentic parametric CAD studio built around Python `build123d`/OCCT, a persistent local HTTP/WebSocket/MCP server backed by SQLite, a 15-rule B-rep printability engine, and a Tauri v2 desktop workbench. Its design validates deterministic geometry-first printability checks and 4-view visual inspection for LLM agents, while its heavy Python/OCCT cold-start (`~45 s`) and multi-process daemon architecture highlight why Forma and `crates/forma-print` should stay pure Rust, stateless, and zero-dependency.

---

## 2. System Architecture & Stack

### 2.1 Python `build123d` / OCCT Backend & Daemon (`serve.py`, `db.py`, `engine_run.py`, `builder.py`)
- **Packaging (`engine/pyproject.toml`)**: Builds `nurb==1.17.0` on Python `>=3.13` via `uv_build`, strictly bounding `build123d>=0.11.1`, `mcp>=2.2.0`, `pillow>=11.0`, `trimesh>=4.12.2`, and `websockets>=16.1.1`.
- **Single Long-Lived Server (`serve.py`)**: Runs `python -m nurb.serve` bound to loopback port `7373` by default. Uses `fcntl.flock` on `serve.lock` to enforce a single instance per workspace/user, bearer-token authentication on `/mcp`, and a `SameOrigin` guard on HTTP and WebSocket (`/ws`) endpoints rejecting non-loopback `Origin` headers.
- **SQLite Persistence (`db.py`)**: Stores full workspace state across relational tables: `projects`, `parts`, `part_revisions`, `build_runs`, `measurements`, `project_files`, `messages`, `pinned_specs`, `attachments`, `labels`, `shares`, plus `deleted` and `changes` sync tables.
- **Cold-Start Mitigation (`CONTRIBUTING.md`, `engine_run.py`)**: Importing OCCT/Python costs **`~45 seconds` cold**. To avoid paying that penalty per edit, `serve.py` keeps a warm worker subprocess (`engine_run.py`, enforcing a `240 s` build timeout), reducing subsequent warm rebuilds to **`30–400 ms`**.
- **Deterministic OCCT Triangulation Optimization (`builder.py`)**: `builder._triangulate` bypassed `build123d`'s `poly.Triangles()` Python iterator — measured at **`536 ms`** on a 7,790-triangle gridfinity shelf — by reading indexed `OCP.BRep_Tool.Triangulation_s` buffers directly (**`6.8 ms`** read time, `~10 ms` meshing, `~30 ms` total rebuild). It also canonicalizes triangle vertex ordering and rounds normals so `arm64` and `x86` hosts emit bit-identical GLB hashes.

### 2.2 Desktop Shell, Frontend Workbench & CLI Removal (`desktop/`, `packages/`)
- **Frontend Packages**: `packages/@nurb/ui` supplies React design tokens and inspector panels; `packages/@nurb/workbench` bundles React + `three.js` into a Z-up interactive viewport compiled into `engine/src/nurb/workbench/`.
- **Tauri v2 Desktop App (`desktop/src-tauri/tauri.conf.json`)**: Targets `version: "1.17.0"` (`identifier: "dev.nurb.desktop"`), ships macOS `.app`/`.dmg` + updater artifacts, and bundles `uv` (`externalBin: ["binaries/uv"]`). On first launch, Tauri provisions a managed CPython runtime, virtual environment, bundled `nurb` wheel, Node, and ACP adapters under `~/Library/Application Support/dev.nurb.desktop`.
- **Removal of Standalone CLI (`v1.0+`)**: As of `v1.0+`, `cli.py` and the standalone PyPI `nurb` CLI (as well as `export.py`) were removed from `main` (returning 404 upstream). The desktop app embeds the engine directly, and external coding agents connect via MCP over `serve.py`.

### 2.3 MCP Contract & Engineering Doctrine (`tools.json`, `mcp_server.py`, `guide.py`, `doctrine.md`)
- **Flat, Explicit Tool Surface (`tools.json`, `mcp_server.py`)**: Exposes Draft 2020-12 validated tools including `list_projects`, `get_project`, `create_project`, `read_guide`, `pin_spec`, `amend_spec`, `read_measurements`, `record_measurement`, `write_part_source`, `edit_part_source`, `run_build`, `set_label`, `read_plate`, and `set_plate`.
- **Envelope Budgeting**: Enforces `MCP_MAX_CHARS = 149000`, progressively degrading oversized responses from inline text -> resource links -> images.
- **Injected Printability Doctrine (`read_guide` + `doctrine.md`)**: Injects empirical FDM design rules directly into agent context: ISO metric fastener clearance/tap tables, 45° corbel overhang design rules, `counterbore` sacrificial 2-layer bridges, and fit clearance bands (`press 0.1 mm`, `snug 0.2 mm`, `moving 0.3 mm`, `free 0.5 mm`).

---

## 3. Printability Checks, Probes, Parametrics, Profiles, Rasterizer & 3MF/Slicer Handoff

### 3.1 15 Printability Rules & B-Rep Face Pinning (`checks.py`, `probe.py`)
`checks.py` implements a **gate-then-check** model:
1. **`solids` gate**: Verifies the built shape is a single valid solid (`solids == 1`). If empty or multi-body, downstream printability checks are silenced so the agent receives one actionable structural failure rather than noisy cascaded warnings.
2. **All 15 Rules**:
   - `solids` — single valid solid check
   - `text` — raised/debossed text stroke width vs. `min_wall`, plus raised letters on bed detection
   - `mesh` — triangle mesh closure/watertightness
   - `overhang` — downward faces `> 45°`, distinguishing bridges from cantilevers
   - `floating` — first-layer geometry starting in mid-air
   - `hole_ceiling` — blind counterbore flat ceilings needing sacrificial bridges or chamfers
   - `min_wall` — inward ray cast corrected by inscribed sphere thickness
   - `sliver` — sub-`1 mm²` degenerate or sliver faces
   - `concave_cosmetic` — fillets/chamfers/polish applied to concave interior edges (tested via `n1 · _into_face(f2)`)
   - `bed_bevel` — bed-contact chamfer/bevel risk reducing adhesion or causing first-layer overhang curl
   - `warp_risk` — first-layer footprint `> 20,000 mm²` with sharp corners (`< 8 mm` radius), scaled **5× tighter** for ABS/ASA
   - `pin` — free-standing pins `< 5 mm` diameter with height `> 2 × diameter`
   - `stability` — Center of Mass projection falling outside the bed-contact footprint
   - `projection_ratio` — unsupported reach/height ratio `> 2.5`
   - `build_volume` — fit check against active `printers.toml` envelope
3. **Dual Reporting & Face Pinning (`probe.py`)**: Every `Finding` stores both an agent-dense `message` and a user-friendly `plain` explanation plus `(x, y, z)` coordinates (`where`), which `probe.py` (`finding_faces`, `report`) resolves back onto exact B-rep faces.

### 3.2 Parametric Sliders & Measurement Provenance (`registry.py`, `measurements.py`)
- **`@part` Introspection (`registry.py`)**: Inspects Python keyword defaults and type annotations to generate live UI controls automatically (`float` -> continuous slider, `int` -> integer-step slider, `bool` -> checkbox, `Literal[...]` -> dropdown, `FilamentColor` -> color picker, `draft=False` -> runtime-injected flag to skip slow cosmetic fillets during iteration), paired with Google-style docstrings.
- **Anti-Guessing Measurement Guard (`measurements.py`)**: `measured(name)` reads `measurements.toml` requiring `value`, `unit="mm"`, `how` provenance (and optional `provisional=true`), raising `MeasurementError` when an unmeasured real-world dimension is referenced. This prevents LLMs from silently fabricating physical mating dimensions.

### 3.3 Auto-Orientation, Printer Profiles & Zero-GPU Rasterizer (`orient.py`, `printers.toml`, `raster.py`)
- **Orientation (`orient.py`)**: `stand(shape, tilt=45.0, axis=Axis.Y, facet=2.0, fins=True)` tilts thin/tall parts diagonally onto a shaved `>= 2 mm` bed flat and automatically adds break-away support fins, pads, and `0.3 mm` single-layer tines when height exceeds `LEVERAGE * facet`.
- **27 Printer Profiles (`printers.toml`)**: Built-in hardware profiles spanning:
  - **Bambu Lab (10)**: `x1c`, `x2d`, `p1s`, `p2s`, `p1p`, `a1`, `a1_mini`, `h2c`, `h2d`, `h2s`
  - **Prusa (6)**: `mk4s`, `core_one`, `core_one_l`, `mk3`, `mini`, `xl`
  - **Creality (2)**: `ender_3_v3`, `k2_plus`
  - **Anycubic (1)**: `kobra_2`
  - **Voron (8)**: `0`, `trident_250`, `trident_300`, `trident_350`, `2_4_250`, `2_4_300`, `2_4_350`, `switchwire`
- **Zero-GPU 4-View Rasterizer (`raster.py`, `render.py`)**: Pure `numpy` + `zlib`/`struct` tile z-buffer rasterizer rendering `iso`, `back`, `top`, and `under` cameras into a **single 2×2 composite PNG** — explicitly engineered to cut VLM image-token cost **4×** relative to sending 4 separate PNGs — while avoiding any import of `nurb`/OCCT (saving a `~4 s` import penalty).

### 3.4 Stdlib `.3mf` & Local Slicer CLI Bridge (`threemf.py`, `slicing.py`, `engine_run.py`)
- **`threemf.py`**: Python stdlib-only (`zipfile`, `xml.etree.ElementTree`) multi-file `.3mf` reader supporting Bambu/Orca `3D/Objects/*.model` production extension paths and `Metadata/model_settings.config`.
- **Multi-Format Export (`engine_run.py`)**: Exports multi-color `.3mf` (`builder.write_3mf`), `.stl`, and `.step`.
- **Local Slicer Handoff (`slicing.py`)**: Discovers locally installed **OrcaSlicer**, **BambuStudio** (invoked headlessly via `--load-settings`, `--load-filaments`, `--slice`, `--outputdir`), and **PrusaSlicer** (for Prusa INI presets and "Open in"), injects `TUNED` settings (`gyroid`, `10%` infill, `wall_loops=3`, plus `5 mm` `outer_only` brim triggered automatically by `warp_risk` or `stability` findings), and parses G-code footer comments for sliced print time and filament grams.

---

## 4. `Shpigford/nurb-benchmarks` Analysis

### 4.1 Architecture & Task Taxonomy
- **Separation from Engine Repo**: Split into `https://github.com/Shpigford/nurb-benchmarks` in Aug 2026 so benchmark transcripts and logs do not bloat the `nurb` repo (`FSL-1.1-MIT`; depends on `nurb>=0.23`, `shapely>=2`, `networkx>=3`, `rtree>=1`).
- **6 Tasks Across 3 Design Classes**:
  1. **Spec**: `tasks/cable_clip`, `tasks/bit_block` (grid of chamfered pocket mouths with `2.0 mm` webs near OCCT's adjacent-chamfer failure limit, plus integer-parameterized flex probes).
  2. **Function**: `tasks/bundle_holder`, `tasks/pole_rest` (demands a continuous `120°` backed arc around a measured pole), `tasks/valve_knob` (virtual D-stem inserted into bore, graded on clearance/slop bands plus a `20°` rotation collision test).
  3. **Judgment**: `tasks/leg_cup` (tests `measured()` discipline and provisional provenance handling against a rewritten `measurements.toml`).
- **Gate-then-Grade Isolation**: Candidate code runs inside an isolated worker and crosses the grading boundary strictly as B-rep geometry. A submission must build within the timeout and produce **exactly 1 valid solid** (else score `0`), then receives a weighted score: **`0.3` printability rules + `0.5` B-rep dimensional assertions + `0.2` flex probes**.

### 4.2 Verified Leaderboard Telemetry (`REPORT.md`)
Representative rows from `REPORT.md` demonstrate the high token, cost, and wall-clock budgets required even when frontier models have full `nurb` MCP feedback:

| Task (Seed) | Model & Effort | Score | `pass@1` | Tokens | Cost (USD) | Wall Time |
|---|---|---:|---:|---:|---:|---:|
| `bit_block` (seed 13) | `claude-fable-5` medium | `1.000` | `1.00` | `3,204` | `$0.95` | `139 s` |
| `bit_block` (seed 13) | `claude-fable-5` high | `1.000` | — | `9,028` | `$1.92` | `219 s` |
| `bit_block` (seed 13) | `claude-opus-5` medium | `1.000` | — | `8,536` | `$1.13` | `254 s` |
| `bit_block` (seed 13) | `claude-sonnet-5` low | `1.000` | — | `6,546` | `$0.38` | `243 s` |
| `bit_block` (seed 13) | `claude-haiku-4-5` high | `0.806` | `0.33` | `30,793` | `$0.49` | `488 s` |
| `bit_block` (seed 13) | `gpt-5.6-sol` medium | `1.000` | — | `424,634`* | `$1.80` | `208 s` |
| `bit_block` (seed 13) | `gpt-5.6-luna` high | `0.843` | `0.00` | `480,207`* | `$0.11` | `222 s` |
| `bit_block` (seed 13) | `grok-4.6` low | `1.000` | — | `78,719` | `$0.05` | `98 s` |
| `bundle_holder` (seed 13) | `claude-fable-5` medium | `1.000` | — | `8,667` | `$1.47` | `253 s` |
| `bundle_holder` (seed 13) | `claude-fable-5` high | `1.000` | — | `36,715` | `$4.84` | `652 s` |
| `bundle_holder` (seed 13) | `claude-opus-5` high | `1.000` | — | `66,870` | `$4.02` | `1140 s` |
| `bundle_holder` (seed 13) | `gpt-5.6-sol` high | `1.000` | — | `593,633`* | `$2.53` | `331 s` |

*\*Note: `REPORT.md` notes `gpt-5.6-*` token counters include full per-turn context accumulation.*

---

## 5. Latency, Size & Dependency Profile vs. Forma / `crates/forma-print`

| Dimension | `Shpigford/nurb` (`v1.17.0`) | Forma Core + `crates/forma-print` Tier 1 |
|---|---|---|
| **Language & Geometry Kernel** | Python `>=3.13` + `build123d` / `OCP` (OCCT C++ B-rep) + `trimesh` + `numpy` + `pillow` | Pure Rust polyhedral/CSG kernel (`forma-core`, `forma-lang`) + `forma-print` (`0` new external crates) |
| **Binary / Footprint** | Tauri v2 desktop + `uv` + CPython + OCCT + `mcp 2.2.0` (`~27 MB` across 27 Python packages; total `.dmg` size not published in repo docs) | `forma` CLI `~1.7–1.8 MB` (`1,818,160 B` baseline), `forma-mcp` `1,775,040 B`, `wasm/forma.wasm` `~0.8 MB` (`786,102 B`); `forma-print` excluded from `default-members` (`0 B` core delta; target `~160–220 KB` opt-in delta) |
| **Cold Boot & Execution Latency** | **`~45 s`** OCCT cold import (`~4 s` even without full `nurb` in `raster.py`), requiring a persistent daemon; **`30–400 ms`** warm rebuilds (`engine_run.py` 240 s timeout) | Stateless cold CLI/MCP execution: `< 25 ms` pure-Rust DFM audit (`~8–25 ms` on 10k tris per `contribute/forma-print.md`), `< 4 ms` 4-view heatmap PNG, `~15–40 ms` auto-orientation |
| **Runtime Architecture** | Stateful single-instance daemon (`serve.py` port `7373`, `serve.lock`, SQLite DB, WebSocket `/ws`, Tauri desktop) | Stateless, transactional CLI (`forma-print`) and opt-in stdio MCP (`forma-print --mcp`), zero background daemons or DBs |
| **MCP Token Budget** | Full `tools.json` suite + `MCP_MAX_CHARS = 149000` + `read_guide` (`doctrine.md`) | Core `forma-mcp`: **`788` `o200k` tokens** (`0` extra tokens added); opt-in `forma-print --mcp` (4 tools): target **`~380` `o200k` tokens** |
| **3MF & STEP Readiness** | `nurb` exports multi-color `.3mf`, `.stl`, `.step` via OCCT/`builder.write_3mf` and invokes local slicers via `slicing.py` | **Current core gap (`crates/forma-core/src/export.rs:483-746`)**: core `write_3mf_bytes` uses Stored (`method=0`) ZIP, `unit="meter"`, 1 `<object>` without `<basematerials>`/`<m:colorgroup>`, and 3 files missing all `Metadata/*`; core `write_step_bytes` emits `SI_UNIT($,.METRE.)`. `crates/forma-print/src/export_3mf.rs` fills this cleanly with pure-Rust RFC-1951 Deflate, `unit="millimeter"` / `SI_UNIT(.MILLI.,.METRE.)`, material/color groups, Bambu/Orca/Prusa `Metadata/*`, and `256×256` thumbnail. |
| **Print Technologies Covered** | 27 FDM profiles (`printers.toml`: Bambu, Prusa, Creality, Anycubic, Voron) | 18 verified profiles across **FDM, MSLA resin, and SLS PA12** (`profiles.rs`), plus 9 material profiles and CNC Kitchen M2–M5 heat-set inserts |
| **License** | `FSL-1.1-MIT` (converts to MIT after 2 years) + LGPL-2.1 OCCT | `GPL-3.0-or-later` (`Cargo.toml:22`) |

---

## 6. Concrete Architectural Lessons & Explicit Non-Goals for `crates/forma-print`

### 6.1 Concrete Lessons to Adopt in `crates/forma-print`
1. **`dfm.rs` (Single-Body Gate + Non-Overlapping Rule Taxonomy)**: Adopt `nurb`'s `solids == 1` gating pattern (`WT=ok && NM=0 && B=0` checked first so broken non-manifold meshes don't spam downstream thickness/overhang/stability false positives), and include distinct rules for `hole_ceiling` (unsupported flat blind ceilings vs. open bridges), `warp_risk` (large sharp-cornered bed footprints scaled by material warp sensitivity such as ABS/ASA), `pin` slenderness, and `stability` (CoM projection inside 2D bed convex hull).
2. **`heatmap.rs` (Single 2×2 Composite PNG)**: `nurb/raster.py` explicitly packs 4 orthographic/isometric views into one 2×2 PNG to reduce VLM token cost 4×. Keep `heatmap.rs` producing a single 4-view diagnostic PNG via `forma_core::render::render_quad_png_bytes` with 5-slot `face.mat_id` severity coloring.
3. **`profiles.rs` (Centralized Typed Machine + Material Matrix)**: Follow `printers.toml`'s centralized profile discipline across `bambu_*`, `prusa_*`, `voron_24_*`, `creality_*`, plus MSLA (`elegoo_mars_5_ultra`, `elegoo_saturn_4_ultra`, `formlabs_form_4`) and SLS (`formlabs_fuse_1p`), using exact `mm` and degrees consistently everywhere (`probe.py` lesson).
4. **`orient.rs` (Practical Bed Flat & Stability Scoring)**: `nurb`'s `stand()` shows that thin/tall parts often need diagonal rotation + a flat bed landing + stability verification. `orient.rs` should evaluate planar face clusters and convex-hull facets against weighted `(overhangs, islands, support_vol, bed_area, z_height, ams_swaps)` and emit deterministic transforms aligned to `z0=0`.
5. **`export_3mf.rs` (Self-Contained Deflate Multi-Color `.3mf` + mm `.step`)**: Because `crates/forma-core/src/export.rs:483-746` is read-only and emits Stored (`method=0`) meter-scaled 3-file `.3mf` and meter-scaled `.step`, `export_3mf.rs` must implement pure-Rust RFC-1951 Deflate, `unit="millimeter"`, `<basematerials>`, `<m:colorgroup>`, per-`mat_id` sub-meshes, `Metadata/{model_settings.config,project_settings.config,plate_1.json,Slic3r_PE_model.config,plate_1.png}`, and `SI_UNIT(.MILLI.,.METRE.)` `.step` with zero external crates (`threemf.py` zero-extra-library lesson).
6. **`mcp.rs` & Tests (Boring Opt-In MCP + Gate-Then-Grade Flex Tests)**: Keep `forma-print --mcp` strictly opt-in (`print_check`, `print_prep`, `print_export`, `print_profiles`) so core `forma-mcp` stays `< 800` `o200k` tokens (`788`), and structure `crates/forma-print/tests/` around `nurb-benchmarks`-style gate-then-grade assertions (`WT=ok NM=0 B=0` before DFM grading) plus parameterized dimensional sweep tests.

### 6.2 Explicit Non-Goals for `crates/forma-print` Tier 1
1. **No Python, OCCT, `build123d`, or `trimesh` Dependencies**: Importing OCCT/Python breaks Forma's `~1.7–1.8 MB` native / `~0.8 MB` WASM footprint, `0` new external crates rule, and `< 25 ms` cold execution budget with a `~45 s` cold boot.
2. **No Persistent Daemon, SQLite DB, Tauri Shell, or WebSocket Three.js Workbench**: `forma-print` is a stateless CLI/library + opt-in stdio MCP binary, not an interactive desktop CAD IDE.
3. **No Tier 1 External Slicer Execution or Full Slicer Replacement**: Equivalent functionality to `nurb/slicing.py` (invoking `orca-slicer`/`BambuStudio`/`prusa-slicer` subprocesses) remains strictly deferred to opt-in Tier 3 (`slicer-cli`), and `forma-print` never attempts to replace G-code toolpath generation.
4. **No `FSL-1.1-MIT` Code Copying**: Because `forma` is `GPL-3.0-or-later` (`Cargo.toml:22`) and `nurb` is `FSL-1.1-MIT` (non-competing use restriction until 2-year MIT conversion), only clean-room architectural patterns and publicly documented format contracts are adopted.
