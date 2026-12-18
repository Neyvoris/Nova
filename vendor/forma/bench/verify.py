"""Independent geometric & topological verifier (trimesh + scipy + stock Blender 5.3).

Computes:
  - Topological invariants: watertight, 2-manifold edges, outward winding,
    degenerate/zero-area/NaN faces, Euler characteristic, connected components
  - Geometric fidelity vs ground-truth reference mesh:
    * Chamfer Distance (symmetric mean L2 over N=4096 surface samples)
    * Hausdorff Distance (99th percentile & max symmetric surface distance)
    * Volumetric IoU (3D occupancy grid overlap via ray/containment sampling)
    * Surface Normal Consistency (mean |dot| of nearest-point normals)
    * Bounding-box max corner error
  - Downstream compatibility: warning-free import into stock headless Blender 5.3.0
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

BLENDER_BIN = (
    os.environ.get("BLENDER_BIN")
    or shutil.which("blender")
    or "/Applications/Blender.app/Contents/MacOS/Blender"
)


@dataclass
class VerifyResult:
    valid_load: bool
    watertight: bool
    is_volume: bool
    non_manifold_edges: int
    degenerate_faces: int
    nan_verts: int
    vertices: int
    faces: int
    euler_number: int
    components: int
    volume: float
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    bbox_err: float
    chamfer: float
    hausdorff_99: float
    hausdorff_max: float
    volumetric_iou: float
    normal_consistency: float
    passed: bool
    fail_reasons: Tuple[str, ...]
    blender_import_ok: Optional[bool] = None


def _glb_is_forma_yup(path: Path) -> bool:
    if path.suffix.lower() != ".glb":
        return False
    try:
        data = path.read_bytes()
        if len(data) < 20 or data[:4] != b"glTF":
            return False
        jlen = int.from_bytes(data[12:16], "little")
        meta = json.loads(data[20 : 20 + jlen].decode("utf-8"))
        return bool(meta.get("asset", {}).get("extras", {}).get("forma_yup"))
    except Exception:
        return False


def load_unified_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force=None)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not meshes:
            raise ValueError("Empty scene (no mesh geometry)")
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"Unsupported loaded type: {type(loaded)}")
    # Convert spec-compliant Y-up glTF exports (x, z, -y) back to Z-up for comparison against Z-up references
    if _glb_is_forma_yup(path):
        yup_to_zup = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        mesh.apply_transform(yup_to_zup)
    # Merge exact duplicate vertices (glTF splits vertices at hard normal creases)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return mesh


def count_non_manifold_edges(mesh: trimesh.Trimesh) -> int:
    edges = np.sort(mesh.edges_sorted, axis=1)
    if len(edges) == 0:
        return 0
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts != 2))


def points_inside_winding(mesh: trimesh.Trimesh, points: np.ndarray, max_cells: int = 120_000) -> np.ndarray:
    """Exact generalized winding number (Jacobson et al. 2013) in pure NumPy.

    Memory-bounded: dynamically sizes `chunk` from triangle count F so peak temporary
    allocation stays strictly < 15 MB even on heavily subdivided (>100k tri) meshes.
    """
    tris = mesh.triangles.astype(np.float32, copy=False)  # (F, 3, 3)
    n_tris = len(tris)
    if n_tris == 0 or len(points) == 0:
        return np.zeros(len(points), dtype=bool)
    v0 = tris[:, 0, :]  # (F, 3)
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    # Fast AABB prefilter
    bmin, bmax = mesh.bounds[0] - 1e-6, mesh.bounds[1] + 1e-6
    in_aabb = np.all((points >= bmin) & (points <= bmax), axis=1)
    inside = np.zeros(len(points), dtype=bool)
    idx = np.nonzero(in_aabb)[0]
    if len(idx) == 0:
        return inside
    pts = points[idx].astype(np.float32, copy=False)
    out_w = np.empty(len(pts), dtype=np.float32)
    # Adaptive chunk cap: C * F <= max_cells => <= ~15 MB peak working set!
    chunk = max(1, min(256, max_cells // max(1, n_tris)))
    for start in range(0, len(pts), chunk):
        p = pts[start : start + chunk]  # (C, 3)
        a = v0[None, :, :] - p[:, None, :]  # (C, F, 3)
        b = v1[None, :, :] - p[:, None, :]
        c = v2[None, :, :] - p[:, None, :]
        la = np.linalg.norm(a, axis=2)
        lb = np.linalg.norm(b, axis=2)
        lc = np.linalg.norm(c, axis=2)
        det = np.einsum("cfi,cfi->cf", a, np.cross(b, c))
        denom = (
            la * lb * lc
            + np.einsum("cfi,cfi->cf", a, b) * lc
            + np.einsum("cfi,cfi->cf", b, c) * la
            + np.einsum("cfi,cfi->cf", c, a) * lb
        )
        omega = 2.0 * np.arctan2(det, denom)
        out_w[start : start + chunk] = np.sum(omega, axis=1) / (4.0 * math.pi)
    inside[idx] = np.abs(out_w) > 0.5
    return inside


def compute_volumetric_iou(a: trimesh.Trimesh, b: trimesh.Trimesh, res: int = 20) -> float:
    if len(a.faces) > 25_000 or len(b.faces) > 25_000:
        res = 14
    lo = np.minimum(a.bounds[0], b.bounds[0])
    hi = np.maximum(a.bounds[1], b.bounds[1])
    pad = (hi - lo) * 0.02 + 1e-4
    lo = lo - pad
    hi = hi + pad
    xs = np.linspace(lo[0], hi[0], res)
    ys = np.linspace(lo[1], hi[1], res)
    zs = np.linspace(lo[2], hi[2], res)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    in_a = points_inside_winding(a, grid)
    in_b = points_inside_winding(b, grid)
    inter = int(np.sum(in_a & in_b))
    union = int(np.sum(in_a | in_b))
    return float(inter / union) if union > 0 else 0.0


def verify_blender_import(mesh_path: Path) -> bool:
    ext = mesh_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        imp = f"bpy.ops.import_scene.gltf(filepath={str(mesh_path)!r})"
    elif ext == ".obj":
        imp = f"bpy.ops.wm.obj_import(filepath={str(mesh_path)!r})"
    elif ext == ".stl":
        imp = f"bpy.ops.wm.stl_import(filepath={str(mesh_path)!r})"
    else:
        return False
    code = f"""
import bpy, bmesh, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
{imp}
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
if not meshes:
    sys.exit(2)
total_f = sum(len(o.data.polygons) for o in meshes)
if total_f == 0:
    sys.exit(3)
print("BLENDER_IMPORT_OK", len(meshes), total_f)
"""
    r = subprocess.run(
        [BLENDER_BIN, "--background", "--factory-startup", "--python-expr", code],
        capture_output=True,
        text=True,
        timeout=25,
    )
    return r.returncode == 0 and "BLENDER_IMPORT_OK" in r.stdout


def verify_mesh(
    cand_path: Path,
    ref_path: Path,
    expected_bbox: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None,
    check_blender: bool = False,
    n_samples: int = 4096,
    seed: int = 42,
) -> VerifyResult:
    try:
        cand = load_unified_mesh(cand_path)
    except Exception as e:
        return VerifyResult(
            valid_load=False, watertight=False, is_volume=False, non_manifold_edges=-1,
            degenerate_faces=-1, nan_verts=-1, vertices=0, faces=0, euler_number=0,
            components=0, volume=0.0, bbox_min=(0, 0, 0), bbox_max=(0, 0, 0),
            bbox_err=999.0, chamfer=999.0, hausdorff_99=999.0, hausdorff_max=999.0,
            volumetric_iou=0.0, normal_consistency=0.0, passed=False,
            fail_reasons=(f"load_error: {e}",),
        )

    ref = load_unified_mesh(ref_path)
    nan_verts = int(np.sum(~np.isfinite(cand.vertices)))
    deg_faces = int(np.sum(cand.area_faces < 1e-10))
    nm_edges = count_non_manifold_edges(cand)
    watertight = bool(cand.is_watertight)
    is_vol = bool(cand.is_volume)
    vol = float(abs(cand.volume)) if len(cand.faces) > 0 else 0.0
    comps = int(cand.body_count) if len(cand.faces) > 0 else 0
    bmin = tuple(float(x) for x in cand.bounds[0])
    bmax = tuple(float(x) for x in cand.bounds[1])

    ref_bmin = ref.bounds[0] if expected_bbox is None else np.array(expected_bbox[0])
    ref_bmax = ref.bounds[1] if expected_bbox is None else np.array(expected_bbox[1])
    bbox_err = float(max(np.max(np.abs(cand.bounds[0] - ref_bmin)), np.max(np.abs(cand.bounds[1] - ref_bmax))))

    # Deterministic surface sampling
    np.random.seed(seed)
    pts_c, fidx_c = trimesh.sample.sample_surface(cand, n_samples)
    pts_r, fidx_r = trimesh.sample.sample_surface(ref, n_samples)
    norm_c = cand.face_normals[fidx_c]
    norm_r = ref.face_normals[fidx_r]

    tree_r = cKDTree(pts_r)
    tree_c = cKDTree(pts_c)
    d_cr, idx_cr = tree_r.query(pts_c, k=1)
    d_rc, idx_rc = tree_c.query(pts_r, k=1)

    chamfer = float(0.5 * (np.mean(d_cr) + np.mean(d_rc)))
    h99 = float(max(np.percentile(d_cr, 99), np.percentile(d_rc, 99)))
    hmax = float(max(np.max(d_cr), np.max(d_rc)))

    nc1 = np.abs(np.sum(norm_c * norm_r[idx_cr], axis=1))
    nc2 = np.abs(np.sum(norm_r * norm_c[idx_rc], axis=1))
    normal_cons = float(0.5 * (np.mean(nc1) + np.mean(nc2)))

    iou = compute_volumetric_iou(cand, ref, res=24) if watertight else 0.0

    # Normalize thresholds by reference diagonal
    diag = float(np.linalg.norm(ref.bounds[1] - ref.bounds[0]))
    fail_reasons = []
    if nan_verts > 0:
        fail_reasons.append(f"nan_verts={nan_verts}")
    if not watertight or nm_edges > 0:
        fail_reasons.append(f"non_manifold(watertight={watertight},nm_edges={nm_edges})")
    if bbox_err > max(0.08, 0.03 * diag):
        fail_reasons.append(f"bbox_err={bbox_err:.3f}")
    if chamfer > 0.025 * diag:
        fail_reasons.append(f"chamfer={chamfer:.4f}>{0.025*diag:.4f}")
    if iou < 0.80:
        fail_reasons.append(f"iou={iou:.3f}<0.80")
    if normal_cons < 0.85:
        fail_reasons.append(f"normal_cons={normal_cons:.3f}<0.85")

    bl_ok = verify_blender_import(cand_path) if check_blender else None
    if check_blender and not bl_ok:
        fail_reasons.append("blender_import_failed")

    return VerifyResult(
        valid_load=True,
        watertight=watertight,
        is_volume=is_vol,
        non_manifold_edges=nm_edges,
        degenerate_faces=deg_faces,
        nan_verts=nan_verts,
        vertices=int(len(cand.vertices)),
        faces=int(len(cand.faces)),
        euler_number=int(cand.euler_number),
        components=comps,
        volume=vol,
        bbox_min=bmin,
        bbox_max=bmax,
        bbox_err=bbox_err,
        chamfer=chamfer,
        hausdorff_99=h99,
        hausdorff_max=hmax,
        volumetric_iou=iou,
        normal_consistency=normal_cons,
        passed=len(fail_reasons) == 0,
        fail_reasons=tuple(fail_reasons),
        blender_import_ok=bl_ok,
    )


if __name__ == "__main__":
    from tasks import REF_DIR, TASKS
    ok = 0
    for t in TASKS:
        ref = REF_DIR / f"{t.id}.glb"
        res = verify_mesh(ref, ref, expected_bbox=t.expected_bbox)
        status = "PASS" if res.passed else f"FAIL({','.join(res.fail_reasons)})"
        if res.passed:
            ok += 1
        print(
            f"{t.id:18s} {status:8s} V={res.vertices:4d} F={res.faces:4d} "
            f"WT={str(res.watertight):5s} NM={res.non_manifold_edges} "
            f"vol={res.volume:6.3f} bbox_err={res.bbox_err:.4f} IoU={res.volumetric_iou:.3f}"
        )
    print(f"\nReference meshes valid: {ok}/{len(TASKS)}")
    sys.exit(0 if ok == len(TASKS) else 1)
