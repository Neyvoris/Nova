# Forma Roadmap

A quick look at what works today, what's up next, and where to jump in. See [`CONTRIBUTING.md`](CONTRIBUTING.md) to get started.

## Works Today (`v0.4.5`)

- **Watertight pure-Rust mesh kernel:** booleans (with multi-hole batching), bevels, shell, crease-aware Catmull-Clark `subsurf`, voxel `remesh`, QEM `decimate`, `pipe`, `loft`, `sweep`, `thread`, `text3d`, and linear/radial patterns.
- **`Forma-Pipe` & strict safety:** semantic selectors, relational placement (`on`, `align`), `clearance()` / `section()` queries, transactional rollback, strict-by-default manifold checks, and GBNF grammar.
- **Zero-GPU visuals & I/O:** ~4 ms 4-view studio PNG renderer, vector SVG blueprints, `.glb`/`.obj`/`.stl` import, and `.glb`/`.step`/`.3mf`/`.stl`/`.obj`/`.svg`/`.blend` export.
- **3D Printing Addon (`forma-print` Tier 1):** Opt-in workspace crate (`crates/forma-print`, excluded from `default-members` — `0 bytes` core impact) with 18 printer profiles, 9 materials, 6 heat-set insert specs, 9 pure-Rust DFM checks, 4-view DFM heatmap PNGs, auto-orientation, Deflate AMS/MMU `.3mf` + mm `.step` export, opt-in `--mcp` server, offline research RAG KB (`research/`), and a 222-test E2E suite (`tests/e2e/`).
- **Distribution:** ~1.7–1.8 MB native CLI/MCP, ~0.8 MB WASM npm package (`forma-3d`), and opt-in `forma-server`.

## Up Next

| Track | Focus | Notes / Blueprint | Milestone |
|---|---|---|---|
| **Core & Craftsmanship** | Curved-tool fuzzing, bevel clamping, `--critique` lint, `assert` spatial contracts, `def` macros, cutaway/wire previews | [`contribute/craftsmanship.md`](contribute/craftsmanship.md) | [Milestone #1](https://github.com/wrong-nebula/forma/milestone/1) |
| **3D Printing (`forma-print` Tier 2/3)** | Tier 1 shipped (`crates/forma-print`); next: SLA suction-cup/hollowing, 2D plate nesting, auto-split dovetails, PIP hinges/joints, `@forma-3d/print` WASM, optional slicer CLI & LAN dispatch | [`contribute/forma-print.md`](contribute/forma-print.md) | [Milestone #2](https://github.com/wrong-nebula/forma/milestone/2) |
| **Unreal Engine (`forma-ue`)** | Opt-in crate: `UCX_`/`UBX_` collision hulls, lightmap UV2, auto-LODs, pure-Rust `.usda` (OpenUSD) | [`contribute/forma-ue.md`](contribute/forma-ue.md) | [Milestone #3](https://github.com/wrong-nebula/forma/milestone/3) |

*Later / Deferred:* Curvature-aligned quad retopology (`forma-retopo`) — feasibility note in [`contribute/retopo.md`](contribute/retopo.md).

## Separate Companion Apps (Out of Core Scope)

To keep Forma's modeling kernel fast and tiny, these are planned as separate companion apps/addons that consume Forma's `.glb` output rather than living in core:

- **Headless PBR / EEVEE-style renderer** (a dedicated headless rendering app inspired by Blender's renderer and EEVEE).
- **Character rigging, skinning, shape keys, animation retargeting, and map baking.**
