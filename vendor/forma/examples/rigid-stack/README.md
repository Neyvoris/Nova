# Rigid assembly recipe

This recipe is part of the [cross-engine goal planner](../goal-planner/README.md). Use the planner for independent native operations, arbitrary named products and other engine combinations.

Run the local MCP server with Python 3.10 or later. Build the four native release MCP servers in sibling checkouts, or put their binaries on PATH. BoneDry serves MCP with the command `bonedry mcp`. Set `STACK_REPOS` to override the parent directory used to locate the checkouts.

```sh
python3 examples/rigid-stack/stack.py --output /tmp/rigid-scenes
```

Configure a stdio MCP client with that Python command and the absolute script path. Each connection creates its own output directory and owns one scene. Artifacts persist on disk after the connection closes.

### Build and revise with `achieve`

The default gateway advertises one MCP tool, `achieve`. For the bundled hinge, send the contents of [hinge.forma](hinge.forma) as `geometry` and [hinge.bd](hinge.bd) as `motion`, with `goals=["preview"]`, `frames=[0,24]` and `azimuth=32`. The planner builds the dependencies in order. Forma supplies the parts, Hullyeah bakes maps and per-part collision hulls, BoneDry produces the motion and Jolteon renders the requested frames.

The response includes the session directory, output paths, revision, operations performed and any conditioning repair. For an animated asset, `verified` reports the embedded maps preserved from Hullyeah, attached hull counts by link, and the number of translation and rotation samples per link matched to BoneDry. Each returned preview has passed Jolteon's strict render check and its PNG header has been checked. For a partial goal such as `cad`, animation evidence becomes available when you request the animated asset.

To change only the camera, send the previous revision and the new azimuth.

```json
{"goals":["preview"],"revision":1,"azimuth":-40}
```

This reuses the same animated GLB and frame selection. Start with the default conditioning. If an optional `preferred_condition` pipe fails or produces an animated asset with missing maps or hulls, the planner retries with the default recipe and reports the repair. Failed requests leave the last successful revision available.

### RootCause environments

For a mixed scene, also build the sibling `rootcause` release binary or put it on PATH. Supply `world_source` assigning an asset named `world`, request `scene_preview`, and use `world_offset` for placement in Jolteon's Z-up metres. A `world` goal can also generate the environment on its own.

### Rigid clip and asset requirements

The adapter consumes one baked rigid clip and flat, uniquely named, unquantized Hullyeah mesh nodes in the identity bind frame. Part names must be identifiers. It copies only animation accessors into the visual GLB, attaches hull and LOD nodes to their visual owner, and retains the original binary geometry and textures. It sets baked ambient occlusion strength to zero because the rest assembly contains occlusion from moving neighbours. Packed metallic and roughness channels remain active. Jolteon reuses the loaded model, restores its rest pose, then applies BoneDry's sampled transforms to the named objects. Skeletal deformation requires a separate skinning path.

## Render hinge stills through the four MCPs directly

After binding the clip, import `animated.glb` into Jolteon and set up the camera and lights on the unposed assembly. Save that state once with `tx({"action":"checkpoint","tag":"rest"})`. For each of the four PNGs, use Jolteon's `eval` with `from_checkpoint="rest"` and `strict=true`. Put these statements in its `code`, in order:

1. Frame the camera with `camera(fov=36) | frame(fill=0.62,az=AZ,el=25)`, substituting the view's azimuth.
2. Append the lines from `pose_code(tracks, children, frame)` for that endpoint.
3. Append `render(engine="fast",res=(480,480),tone="agx")`. After a successful eval, export the PNG.

Use this sequence for both frames at 32° and again at −40°. On older Jolteon builds, send `tx({"action":"rollback","tag":"rest"})` immediately before each ordinary eval. Zero rotation and translation leave the current pose in place.

## Reproduce the checks and MCP comparison

```sh
python3 -m pip install numpy pillow tiktoken
python3 examples/rigid-stack/check_hinge.py /tmp/hinge-trials --rounds 4
```

Both interfaces execute the same native MCP tools and get the same deterministic pose and cache helpers. Each trial builds the hinge, renders its endpoints, changes the camera and renders both endpoints again. The grader checks dimensions, static base, pivot, tip displacement, animation tracks, hull ownership, textures, plate normals and image changes. Alternating the interface order reduces startup bias. Token counts use o200k_base on the serialized tool schemas (once), arguments and results. Elapsed time includes opening and closing the interfaces. These scripted measurements exclude model reasoning, prompt caching and model latency.

## Scripting and existing clients

The same server has two explicit modes. Each connection advertises only the selected interface.

```sh
python3 examples/rigid-stack/stack.py sdk --output /tmp/rigid-scenes
python3 examples/rigid-stack/stack.py receipt --output /tmp/rigid-scenes
```

Choose `sdk` for a program over persistent native operations. Call `execute` with the same sources and a program that invokes `cad()`, `visual()`, `animated()` and `preview(azimuth,frame)` in dependency order. Use bounded loops over literal lists for multiple frames. Programs can call `world()` and `scene_preview(azimuth,frame)` for mixed scenes.

For an existing MCP client that calls `run` and `inspect`, add `receipt` after the server script in its launch arguments. Its `condition` override is strict. Invalid edits return an error and preserve the previous revision. The existing `coordination.py planner|sdk|receipt` launch commands also work.
