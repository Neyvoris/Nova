# Goal planner

Use one stdio MCP tool, `achieve`, to plan work across Forma, Hullyeah, BoneDry and Jolteon. Ask for the outputs you need and supply the native operations that can produce them. The planner works backward from those goals, finds a viable dependency order, runs each shared prerequisite once and skips unrelated work. A goal can produce a file, several named files or a native text result such as an inspection.

## Start the gateway

Use Python 3.10 or newer. Build native release binaries for the engines your job uses, in sibling checkouts or on PATH. Set `STACK_REPOS` to use a different parent directory. Configure your MCP client to launch this command using the absolute script path:

```sh
python3 examples/goal-planner/gateway.py --output /tmp/goal-planner
```

Each connection owns one revision history. Outputs persist in the session directory. To inspect a backend's native tool names and argument schemas, send `{"catalog":"hullyeah"}` to `achieve`, substituting the engine you need.

## Example: render a model with two engines

The producer list below starts with the final image. The reference to `${shape}` tells the planner to run Forma first. Only Forma and Jolteon start.

```json
{
  "goals": ["poster"],
  "products": {
    "poster": {
      "engine": "jolteon",
      "code": "import(\"${shape}\")\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv(\"studio_3point\")\nrender(engine=\"fast\",res=(128,128),tone=\"agx\")",
      "output": "poster.png",
      "png_size": [128,128]
    },
    "shape": {
      "engine": "forma",
      "code": "part = box(1,2,0.5)",
      "output": "shape.glb"
    }
  }
}
```

Add `"plan_only":true` to inspect the selected producers and dependencies before running anything. A dry run leaves the revision and stored definitions unchanged. On execution, `ran` lists the operations performed and `products.poster` contains the absolute output path and SHA-256 digest. To deliver both the model and image, request `["shape","poster"]`.

## Define other goals

- **Start anywhere.** Supply existing files in `inputs`, for example `{"scan":"/data/scan.glb"}`. A Hullyeah producer can load `${scan}` directly. BoneDry can start with a procedural rig, and Jolteon can render a native scene without any model import. Consumers must accept the format or text their producers return.
- **Use native operations.** `code` evaluates an engine script and exports the declared `output`. For detailed control, supply `calls`, an ordered list of `{"tool":"…","args":{…}}` objects in one isolated engine session. Use native calls for imports, inspections, transactions, format-specific options or multiple exports. Omitting `output` returns the last call's text.
- **Branch, join or choose a route.** References can appear in scripts and nested call arguments. Multiple goals can share a producer, and a consumer can reference several producers. A product can declare named outputs such as `{"mesh":"part.glb","print":"part.stl"}`; reference one with `${part:mesh}`. Supply an ordered array of producers for the same goal to try alternative dependency routes. The planner selects the first route whose inputs and producers are available. Native execution errors are reported to the caller.
- **Revise incrementally.** In the same connection, send changed definitions and the desired goals. The planner reuses matching results and rebuilds affected dependants. File receipts check presence, nonzero size and content digest. PNG receipts report the dimensions read from the file; add `png_size:[width,height]` to reject a mismatched render. Native text receipts preserve the engine response. Use native assertions or inspections for domain-specific quality checks.
- **Declare changing inputs.** Reference files through `inputs` to include their content in cache decisions. Set `refresh:true` when native code reads other changing state, such as sidecar files. Keep writes relative to the product's private working directory. A failed request discards staged outputs, definitions and cache updates. Pass the last `revision` to reject stale edits.

The calling agent translates a brief into named goals and native producers. New product names and engine combinations can be supplied with a request. The native engines determine which operations, file formats and transformations are possible.

## Preserve artifact types across handoffs

Declare a producer's `kind` (for example `cad`, `conditioned`, or `skinned`). A consumer can declare `requires: {"source":"cad"}` for its reference to `${source}`. The planner checks declarations when selecting producers. Use `{"path":"/data/fixture.glb","kind":"cad"}` for typed external inputs. The native operations still verify geometry.

Forma's `load_scene("assembly.glb")` imports named static visual meshes in world coordinates and skips `UCX_*` collision nodes and lower-detail LODs. Export with `scene: true` to keep the separate parts. Use `solid = load_solid("tree.glb")` when the goal requires an explicit static Boolean conversion of an overlapping mesh. Both operations retain the source asset on disk. Use the original for skinned animation or baked shading, then rebake or rebind after CAD edits when the goal needs those attributes.

For updates, send `"receipt":"changed"` once the caller has the earlier receipts. The response includes requested products rebuilt in that call and any requested external inputs. An omitted cached product keeps its existing receipt. Default requests return receipts for all requested products.

## Optional rigid assembly recipe

For a textured mechanism, the planner also includes `cad`, `visual`, `animated` and `preview` goals. This recipe binds sampled rigid motion to the conditioned mesh and checks maps, hulls, poses and strict renders. A custom producer can consume the recipe's animated GLB with `${animated}`. [Hinge example and receipt fields](../rigid-stack/README.md)

## RootCause environments

RootCause can participate as an optional fifth engine when its local `rootcause mcp` binary is available. Use native `calls` for its asset-specific exports, or use the assembly recipe's `world` and `scene_preview` goals. [Environment inputs and placement](../rigid-stack/README.md#rootcause-environments)

## Run the native integration checks

From the Forma checkout with the four native binaries available, run `python3 -m unittest discover -s examples/goal-planner -v` for general products and `python3 -m unittest discover -s examples/rigid-stack -v` for the assembly recipe.
