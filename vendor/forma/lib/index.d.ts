export type WasmSource =
  | WebAssembly.Module
  | WebAssembly.Instance
  | FormaEngine
  | ArrayBuffer
  | ArrayBufferView
  | Response
  | URL
  | string
  | Promise<
      | WebAssembly.Module
      | WebAssembly.Instance
      | FormaEngine
      | ArrayBuffer
      | ArrayBufferView
      | Response
      | URL
      | string
    >;

export type FormaDialect = "pipe" | "forma-pipe" | "a" | "default" | "compact" | "dsl" | "forma-dsl" | "b";
export type FormaUnit = "m" | "cm" | "mm" | "um" | "in" | "ft";
export type FormaExportFormat = "glb" | "step" | "stp" | "3mf" | "stl" | "obj" | "svg" | "png";
export type FormaView = "quad" | "front" | "back" | "right" | "left" | "top" | "iso";
export type FormaRenderView = FormaView;

export interface FormaSyncStatus {
  rev: number;
  stale_render: boolean;
  stale_export: boolean;
  parts: number;
  last_part: string | null;
  text: string;
}

export interface FormaLintFinding {
  severity: "warn" | "info";
  code: string;
  part: string;
  message: string;
}

export interface FormaPartContact {
  a: string;
  b: string;
  kind: "Intersecting" | "FlushContact" | "NearGap" | "Disjoint";
  min_distance: number;
}

export interface FormaLintReport {
  clean: boolean;
  findings: FormaLintFinding[];
  contacts: FormaPartContact[];
  text: string;
  critique: string | null;
}

export interface FormaInvariants {
  verts: number;
  edges: number;
  faces: number;
  tris: number;
  watertight: boolean;
  non_manifold_edges: number;
  boundary_edges: number;
  euler: number;
  genus: number;
  consistent_winding: boolean;
  degenerate_faces: number;
  nan_verts: number;
  components: number;
  signed_volume: number;
  volume: number;
  surface_area: number;
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  size: [number, number, number];
  tags: Record<string, number>;
}

export interface FormaPlanarRegion {
  orientation: string;
  normal: [number, number, number];
  offset: number;
  area: number;
  centroid: [number, number, number];
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  span: [number, number, number];
  face_count: number;
}

export interface FormaCylindricalFeature {
  kind: "bore" | "boss" | string;
  axis_label: string;
  axis: [number, number, number];
  center: [number, number, number];
  radius: number;
  diameter: number;
  height: number;
  arc_deg: number;
  face_count: number;
}

export interface FormaWallThickness {
  min: number;
  median: number;
  samples: number;
}

export interface FormaMeshFeatures {
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  size: [number, number, number];
  center: [number, number, number];
  surface_area: number;
  symmetry: [boolean, boolean, boolean];
  wall_thickness: FormaWallThickness | null;
  planes: FormaPlanarRegion[];
  cylinders: FormaCylindricalFeature[];
}

export interface FormaFeaturesResult {
  part: string;
  unit: FormaUnit | string;
  text: string;
  features: FormaMeshFeatures;
}

export interface FormaObservation {
  ok: boolean;
  elapsed_ms: number;
  parts: Record<string, FormaInvariants>;
  diff: string;
  warnings: string[];
  text: string;
}

export interface LoadFormaOptions {
  /** Create a fresh WebAssembly.Instance instead of reusing the cached engine. */
  fresh?: boolean;
}

export interface SessionEvalOptions {
  /** Modeling notation: `"pipe"` (default) or `"compact"`. */
  dialect?: FormaDialect;
  /** Roll back automatically if strict manifold/invariant checks fail (default `true`). */
  strict?: boolean;
  /** Model unit (`m|cm|mm|um|in|ft`; defaults to current scene unit / `"m"`). */
  unit?: FormaUnit | string;
}

export interface EvalOptions extends SessionEvalOptions {
  /** Optional WASM module/bytes/Response/URL for edge & browser runtimes. */
  wasm?: WasmSource;
}

export interface ExportOptions extends EvalOptions {
  /** Named part to export (defaults to the last assigned part). */
  part?: string;
  /** Combine/export all named scene parts instead of only the last part (`.glb`, `.png`, `.svg`). */
  scene?: boolean;
  /** Render resolution in pixels for PNG exports (default `512`). */
  size?: number;
  /** Camera view for PNG renders (`quad|front|back|right|left|top|iso`, default `"quad"`). */
  view?: FormaRenderView | string;
}

export interface EngineSpecOptions {
  dialect?: FormaDialect;
  gbnf?: boolean;
}

export interface SpecOptions extends EngineSpecOptions {
  /** Optional WASM module/bytes/Response/URL for edge & browser runtimes. */
  wasm?: WasmSource;
}

export interface TopicOptions {
  /** Optional WASM module/bytes/Response/URL for edge & browser runtimes. */
  wasm?: WasmSource;
}

/** Stateful transactional modeling session backed by the WASM engine. */
export class FormaSession {
  /** Set the session model unit (`m`, `cm`, `mm`, `um`, `in`, `ft`). */
  setUnit(unit: FormaUnit | string): string;
  /** Attach an in-memory binary asset (`.glb`, `.obj`, `.stl`) for `load("name")` calls in WASM. */
  insertAsset(name: string, bytes: Uint8Array): string;
  /** Evaluate a modeling script transactionally and return invariants + diff. */
  eval(code: string, opts?: SessionEvalOptions): FormaObservation;
  /** Inspect current scene invariants without mutating state. */
  inspect(): FormaObservation;
  /** Inspect a single named part's invariants, tags, and sync status. */
  inspectPart(part: string): string;
  /** Return revision & render/export staleness status. */
  syncStatus(): FormaSyncStatus;
  /** Run deterministic Layer A geometric craftsmanship lint & assembly contact graph. */
  lint(opts?: { includeRawBox?: boolean }): FormaLintReport;
  /** Copy-on-write snapshot control: `checkpoint`, `rollback`, `undo`, or `reset`. */
  tx(action: "checkpoint" | "rollback" | "undo" | "reset", tag?: string): string;
  /** Export a part to `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, or `.png` bytes. */
  exportBytes(format: FormaExportFormat, opts?: { part?: string; size?: number; view?: FormaRenderView | string }): Uint8Array;
  /** Export all named scene parts as bytes (`.glb` default; also `.obj`, `.3mf`, `.stl`, `.step`, `.svg`, `.png`). */
  exportSceneBytes(format?: FormaExportFormat): Uint8Array;
  /** Render a studio PNG preview (`quad|front|back|right|left|top|iso`) of all named scene parts combined. */
  exportScenePngBytes(size?: number, view?: FormaView | string): Uint8Array;
  /** Render a named view (`quad|front|back|right|left|top|iso`) PNG for a part or the full scene. */
  exportViewPngBytes(opts?: { part?: string; size?: number; view?: FormaView | string; scene?: boolean }): Uint8Array;
  /** Render a 1200x900 dimensioned SVG blueprint of all named scene parts combined. */
  exportSceneSvg(): string;
  /** Compute topological & spatial invariants for the current or named part. */
  invariants(part?: string): FormaInvariants;
  /** Compile (lazily cached) geometric features (planes, bores/bosses, symmetry, wall thickness). */
  features(part?: string): FormaFeaturesResult;
  /** Release this session's memory from the WASM heap. */
  free(): void;
}

/** Loaded Forma WebAssembly engine instance. */
export class FormaEngine {
  constructor(instance: WebAssembly.Instance);
  /** Return the compact language reference or formal GBNF grammar. */
  spec(opts?: EngineSpecOptions): string;
  /** Return an on-demand domain spec (`deform|curves|uv|remesh|scene`). */
  specTopic(topic: string): string;
  /** Create a new stateful modeling session. */
  createSession(): FormaSession;
}

/** Load and instantiate the Forma WASM engine (cached by default). */
export function loadForma(wasmSource?: WasmSource, opts?: LoadFormaOptions): Promise<FormaEngine>;
/** One-shot helper: evaluate a script and return the parsed Observation. */
export function evalPipe(code: string, opts?: EvalOptions): Promise<FormaObservation>;
/** One-shot helper: evaluate a script and export binary bytes. */
export function exportMesh(
  code: string,
  format?: FormaExportFormat,
  opts?: ExportOptions
): Promise<Uint8Array>;
/** One-shot helper: evaluate a script and render a 4-view studio PNG. */
export function renderPng(code: string, size?: number, opts?: ExportOptions): Promise<Uint8Array>;
/** One-shot helper: evaluate a script and render a 1200x900 dimensioned SVG blueprint string. */
export function drawSvg(code: string, opts?: ExportOptions): Promise<string>;
/** Return the compact language reference or formal GBNF grammar. */
export function getSpec(opts?: SpecOptions): Promise<string>;
/** Return an on-demand domain spec (`deform|curves|uv|remesh|scene`). */
export function getSpecTopic(topic: string, opts?: TopicOptions): Promise<string>;
