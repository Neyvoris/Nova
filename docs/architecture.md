# Nova architecture notes

## Development lane

This stage is source-only. The model, test binaries, desktop preview, and
Forma stay stopped. Run offline compile checks; no auto-download at app start.
No llama.cpp dependency or fallback. Do not copy model weights into the project.

## Inference references and decisions

- [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B): the text trunk
  has repeating groups of three Gated DeltaNet blocks and one sparse attention
  block, each with a MoE. Prototype layer-by-layer against a reference before
  optimizing. Keep PLE embeddings and recurrent state explicit; vision and
  speculative decoding are later milestones.
- [Strata architecture](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md):
  positional SSD reads, tiered expert placement, routing profiles and lookahead
  apply directly. For Nova, use a verified offset table and bounded reads;
  keep exact expert decisions, reserve VRAM for state and measure miss cost.
- [KTransformers AMX guide](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/AMX.md):
  low-memory CPU expert computation can complement GPU work. Use a scalar
  correctness baseline, then feature-detected AVX2/FMA, not assumed AMX.
- [FlexLLMGen](https://github.com/FMInference/FlexLLMGen): overlap staging and
  compute across memory tiers. Batch throughput is not Nova's latency metric.
- [Strata app structure](https://github.com/Niko1221/Strata/blob/main/AGENTS.md):
  host/runtime boundaries are more useful than cloning implementation. Nova
  keeps an original desktop UI separate from the Rust engine and CAD adapter.

First milestone: compare primitive outputs, per-layer activations and final
logits on fixed token IDs. Then timed single-stream generation, with prompt and
decode reported separately, parity checks at each optimization, physical SSD
bytes per accepted token, peak RAM/VRAM, plus cold and warm runs.
20 generated tok/s means about 50 ms/token, not an established result.

## CAD

[Forma](https://github.com/wrong-nebula/forma) is a separate GPL-3.0-or-later
tool, not a component of the engine. Use its documented JSON-RPC stdio MCP
protocol ([tool schema](https://github.com/wrong-nebula/forma/blob/main/bin/forma-mcp.mjs)).
The initial bridge formats inert MCP requests and admits only typed inputs.
No transport or executable is enabled yet. For a live connection: pin an
explicit executable, start with sandboxed working directory and minimal
environment, bound response and time, validate input schemas discovered via
tools/list, enforce no symlinks/reparse escapes, and require per-export approval.
No arbitrary DSL, shell, import paths or Blender bridge. Never emit unconfirmed
geometry or capability claims. Safe CAD authoring needs audited typed DSL generation.

## Prompt provenance

Nova's original prompt summarizes ideas in
[OpenCode's public meta prompt](https://github.com/anomalyco/opencode/blob/dev/packages/core/src/plugin/system-prompt/meta.txt),
[OpenCode permissions](https://opencode.ai/docs/permissions/), and
[Hermes Agent prompt assembly](https://hermes-agent.nousresearch.com/docs/developer-guide/prompt-assembly).
No private prompt and no literal upstream prompt are embedded.
