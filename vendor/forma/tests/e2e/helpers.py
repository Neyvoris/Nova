"""Opaque-box E2E test helpers for forma-print (Python 3 stdlib + optional tiktoken)."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
import re
import select
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
import zlib
from typing import Any, Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
E2E_DIR = REPO_ROOT / "tests" / "e2e"
FIXTURES_DIR = E2E_DIR / "fixtures"
RESEARCH_DIR = REPO_ROOT / "research"
CRATES_DIR = REPO_ROOT / "crates"

BASELINE_SIZES = {
    "forma": 1818160,
    "forma-mcp": 1775040,
    "wasm": 786102,
}

EXPECTED_PRINTER_VOLUMES_MM: dict[str, tuple[float, float, float]] = {
    "bambu_a1_mini": (180.0, 180.0, 180.0),
    "bambu_a1": (256.0, 256.0, 256.0),
    "bambu_p1s": (256.0, 256.0, 256.0),
    "bambu_x1c": (256.0, 256.0, 256.0),
    "bambu_h2d_single": (325.0, 320.0, 325.0),
    "bambu_h2d_dual": (300.0, 320.0, 320.0),
    "prusa_mk4s": (250.0, 210.0, 220.0),
    "prusa_core_one": (250.0, 220.0, 270.0),
    "prusa_xl": (360.0, 360.0, 360.0),
    "voron_24_250": (250.0, 250.0, 250.0),
    "voron_24_300": (300.0, 300.0, 300.0),
    "voron_24_350": (350.0, 350.0, 350.0),
    "creality_k1c": (220.0, 220.0, 250.0),
    "creality_k2_plus": (350.0, 350.0, 350.0),
    "elegoo_mars_5_ultra": (153.36, 77.76, 165.0),
    "elegoo_saturn_4_ultra": (218.88, 122.88, 220.0),
    "formlabs_form_4": (200.0, 125.0, 210.0),
    "formlabs_fuse_1p": (165.0, 165.0, 300.0),
}

EXPECTED_PRINTER_TECH: dict[str, str] = {
    "bambu_a1_mini": "fdm",
    "bambu_a1": "fdm",
    "bambu_p1s": "fdm",
    "bambu_x1c": "fdm",
    "bambu_h2d_single": "fdm",
    "bambu_h2d_dual": "fdm",
    "prusa_mk4s": "fdm",
    "prusa_core_one": "fdm",
    "prusa_xl": "fdm",
    "voron_24_250": "fdm",
    "voron_24_300": "fdm",
    "voron_24_350": "fdm",
    "creality_k1c": "fdm",
    "creality_k2_plus": "fdm",
    "elegoo_mars_5_ultra": "sla",
    "elegoo_saturn_4_ultra": "sla",
    "formlabs_form_4": "sla",
    "formlabs_fuse_1p": "sls",
}

EXPECTED_MATERIALS: tuple[str, ...] = (
    "PLA",
    "PETG",
    "ABS",
    "ASA",
    "TPU",
    "PA_CF",
    "RESIN_STD",
    "RESIN_TOUGH",
    "SLS_PA12",
)

EXPECTED_HEAT_INSERTS: tuple[str, ...] = (
    "M2",
    "M2.5",
    "M3_voron",
    "M3_std",
    "M4",
    "M5",
)

_FORMA_PRINT_BUILT: pathlib.Path | None = None


class SkipNotBuilt(Exception):
    """Raised when an optional artifact (forma-print or research/) is not built yet."""


@dataclasses.dataclass(frozen=True)
class TestCase:
    id: str
    tier: int
    feature_id: str
    title: str
    requires: tuple[str, ...]
    fn: Callable[[], None]


def test_case(
    *,
    id: str,
    tier: int,
    feature_id: str,
    title: str,
    requires: tuple[str, ...],
) -> Callable[[Callable[[], None]], Callable[[], None]]:
    """Decorator attaching structured requirement metadata to a test function."""

    def decorator(fn: Callable[[], None]) -> Callable[[], None]:
        fn._e2e_meta = TestCase(  # type: ignore[attr-defined]
            id=id,
            tier=tier,
            feature_id=feature_id,
            title=title,
            requires=requires,
            fn=fn,
        )
        return fn

    return decorator


def collect_tests_from_module(mod: Any) -> list[TestCase]:
    cases: list[TestCase] = []
    for attr in dir(mod):
        obj = getattr(mod, attr)
        meta = getattr(obj, "_e2e_meta", None)
        if isinstance(meta, TestCase):
            cases.append(meta)
    cases.sort(key=lambda c: (c.tier, c.id))
    return cases


def cargo_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if os.uname().sysname == "Darwin" and "DEVELOPER_DIR" not in env:
        clt = "/Library/Developer/CommandLineTools"
        if pathlib.Path(clt).exists():
            env["DEVELOPER_DIR"] = clt
    if extra:
        env.update(extra)
    return env


def run_cmd(
    args: list[str],
    *,
    cwd: pathlib.Path = REPO_ROOT,
    stdin_text: str | None = None,
    timeout: float = 60.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(a) for a in args],
        cwd=str(cwd),
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=cargo_env(env),
    )


def find_forma_bin() -> pathlib.Path:
    for candidate in (
        os.environ.get("FORMA_BIN"),
        str(REPO_ROOT / "target" / "release" / "forma"),
        str(REPO_ROOT / "target" / "debug" / "forma"),
    ):
        if candidate and pathlib.Path(candidate).is_file():
            return pathlib.Path(candidate)
    raise FileNotFoundError("Core binary target/release/forma not found")


def find_forma_mcp_bin() -> pathlib.Path:
    for candidate in (
        os.environ.get("FORMA_MCP_BIN"),
        str(REPO_ROOT / "target" / "release" / "forma-mcp"),
        str(REPO_ROOT / "target" / "debug" / "forma-mcp"),
    ):
        if candidate and pathlib.Path(candidate).is_file():
            return pathlib.Path(candidate)
    raise FileNotFoundError("Core binary target/release/forma-mcp not found")


def find_forma_print_bin() -> pathlib.Path:
    global _FORMA_PRINT_BUILT
    override = os.environ.get("FORMA_PRINT_BIN")
    if override:
        p = pathlib.Path(override)
        if p.is_file():
            return p
        raise SkipNotBuilt(f"FORMA_PRINT_BIN points to missing file: {p}")

    if _FORMA_PRINT_BUILT is not None and _FORMA_PRINT_BUILT.is_file():
        return _FORMA_PRINT_BUILT

    release_bin = REPO_ROOT / "target" / "release" / "forma-print"
    if release_bin.is_file():
        _FORMA_PRINT_BUILT = release_bin
        return release_bin

    crate_toml = CRATES_DIR / "forma-print" / "Cargo.toml"
    if crate_toml.is_file():
        proc = run_cmd(
            [
                "cargo",
                "build",
                "--manifest-path",
                str(REPO_ROOT / "Cargo.toml"),
                "--release",
                "-p",
                "forma-print",
            ],
            timeout=300.0,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Failed to build crates/forma-print:\n{proc.stdout}\n{proc.stderr}"
            )
        if release_bin.is_file():
            _FORMA_PRINT_BUILT = release_bin
            return release_bin

    debug_bin = REPO_ROOT / "target" / "debug" / "forma-print"
    if debug_bin.is_file():
        _FORMA_PRINT_BUILT = debug_bin
        return debug_bin

    raise SkipNotBuilt("forma-print crate/binary not yet created or built")


def require_forma_print() -> pathlib.Path:
    return find_forma_print_bin()


def require_research_file(rel_path: str) -> pathlib.Path:
    p = RESEARCH_DIR / rel_path
    if not p.exists():
        raise SkipNotBuilt(f"research artifact not yet created: research/{rel_path}")
    return p


def check_requirements_available(requires: tuple[str, ...]) -> tuple[bool, str]:
    for req in requires:
        if req == "core_baseline":
            continue
        if req == "forma_print":
            try:
                find_forma_print_bin()
            except SkipNotBuilt as exc:
                return False, str(exc)
        elif req == "research":
            if not RESEARCH_DIR.is_dir():
                return False, "research/ directory does not exist yet"
            marker_files = (
                "corpus/software.jsonl",
                "corpus/manufacturers.jsonl",
                "corpus/papers.jsonl",
            )
            missing = [m for m in marker_files if not (RESEARCH_DIR / m).is_file()]
            if len(missing) == len(marker_files):
                return False, "research/ corpus artifacts not yet created"
        else:
            return False, f"unknown requirement: {req}"
    return True, ""


def run_forma(
    args: list[str],
    *,
    stdin_text: str | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    return run_cmd([str(find_forma_bin()), *args], stdin_text=stdin_text, timeout=timeout)


def run_forma_print(
    args: list[str],
    *,
    stdin_text: str | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    bin_path = require_forma_print()
    return run_cmd([str(bin_path), *args], stdin_text=stdin_text, timeout=timeout)


def run_forma_print_json(
    args: list[str],
    *,
    stdin_text: str | None = None,
    timeout: float = 60.0,
    allow_nonzero: bool = False,
) -> tuple[subprocess.CompletedProcess[str], Any]:
    full_args = list(args)
    if "--json" not in full_args:
        full_args.append("--json")
    proc = run_forma_print(full_args, stdin_text=stdin_text, timeout=timeout)
    if not allow_nonzero and proc.returncode != 0:
        raise AssertionError(
            f"forma-print {' '.join(full_args)} exited {proc.returncode}:\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    raw = proc.stdout.strip()
    if not raw:
        raise AssertionError(
            f"Expected JSON stdout from forma-print {' '.join(full_args)}, got empty.\n"
            f"rc={proc.returncode} stderr={proc.stderr}"
        )
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"Invalid JSON from forma-print {' '.join(full_args)}: {exc}\nRAW:\n{raw}"
        ) from exc
    return proc, parsed


def verify_forma_fixture(path: pathlib.Path, *, expect_ok: bool = True) -> dict[str, Any]:
    proc = run_forma(["eval", "--strict", "--json"], stdin_text=path.read_text(encoding="utf-8"))
    if expect_ok:
        if proc.returncode != 0:
            raise AssertionError(
                f"Valid fixture {path.name} failed forma eval --strict (rc={proc.returncode}): "
                f"{proc.stdout} {proc.stderr}"
            )
        data = json.loads(proc.stdout)
        if not data.get("ok"):
            raise AssertionError(f"Fixture {path.name} returned ok=false: {data}")
        parts = data.get("parts", {})
        if not isinstance(parts, dict) or not parts:
            raise AssertionError(f"Fixture {path.name} produced no parts: {data}")
        for pname, pinfo in parts.items():
            if not pinfo.get("watertight"):
                raise AssertionError(f"Fixture {path.name} part {pname} not watertight: {pinfo}")
            if pinfo.get("non_manifold_edges", -1) != 0:
                raise AssertionError(
                    f"Fixture {path.name} part {pname} has non-manifold edges: {pinfo}"
                )
        return data
    else:
        if proc.returncode == 0:
            raise AssertionError(f"Invalid fixture {path.name} unexpectedly passed forma eval!")
        return {"ok": False, "returncode": proc.returncode, "output": proc.stdout or proc.stderr}


def count_o200k_tokens(obj_or_text: Any) -> int:
    try:
        import tiktoken  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "tiktoken is required for exact o200k_base token assertions"
        ) from exc
    enc = tiktoken.get_encoding("o200k_base")
    text = (
        obj_or_text
        if isinstance(obj_or_text, str)
        else json.dumps(obj_or_text, separators=(",", ":"))
    )
    return len(enc.encode(text))


class McpClient:
    """Line-delimited JSON-RPC 2.0 stdio client for forma-mcp and forma-print --mcp."""

    def __init__(self, cmd: list[str], *, cwd: pathlib.Path = REPO_ROOT, timeout: float = 15.0):
        self.cmd = [str(c) for c in cmd]
        self.cwd = cwd
        self.timeout = timeout
        self.proc: subprocess.Popen[str] | None = None
        self._next_id = 1

    def __enter__(self) -> "McpClient":
        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=cargo_env(),
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)

    def _read_line(self, timeout: float | None = None) -> str | None:
        assert self.proc and self.proc.stdout
        wait = self.timeout if timeout is None else timeout
        fd = self.proc.stdout.fileno()
        ready, _, _ = select.select([fd], [], [], wait)
        if not ready:
            return None
        line = self.proc.stdout.readline()
        if line == "":
            return None
        return line.rstrip("\r\n")

    def send_raw(self, raw_line: str, *, expect_response: bool = True, wait: float | None = None) -> Any:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(raw_line + "\n")
        self.proc.stdin.flush()
        if not expect_response:
            line = self._read_line(timeout=wait if wait is not None else 0.25)
            return line
        line = self._read_line(timeout=wait)
        if line is None:
            stderr_rem = ""
            if self.proc.poll() is not None and self.proc.stderr:
                stderr_rem = self.proc.stderr.read()
            raise TimeoutError(
                f"Timed out waiting for JSON-RPC response from {self.cmd}. stderr={stderr_rem}"
            )
        return json.loads(line)

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        resp = self.send_raw(json.dumps(payload, separators=(",", ":")), expect_response=True)
        if resp.get("id") != req_id:
            raise AssertionError(f"Mismatched JSON-RPC id: expected {req_id}, got {resp}")
        return resp

    def notify(self, method: str, params: dict[str, Any] | None = None) -> str | None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        return self.send_raw(
            json.dumps(payload, separators=(",", ":")), expect_response=False, wait=0.25
        )

    def initialize(self) -> dict[str, Any]:
        resp = self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "forma-print-e2e", "version": "1.0.0"},
            },
        )
        if "error" in resp:
            raise AssertionError(f"MCP initialize failed: {resp}")
        self.notify("notifications/initialized")
        return resp["result"]

    def ping(self) -> dict[str, Any]:
        resp = self.request("ping")
        if "error" in resp:
            raise AssertionError(f"MCP ping failed: {resp}")
        return resp["result"]

    def tools_list(self) -> list[dict[str, Any]]:
        resp = self.request("tools/list")
        if "error" in resp:
            raise AssertionError(f"MCP tools/list failed: {resp}")
        tools = resp.get("result", {}).get("tools")
        if not isinstance(tools, list):
            raise AssertionError(f"tools/list missing tools array: {resp}")
        return tools

    def tools_call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        if "error" in resp:
            raise AssertionError(f"MCP tools/call {name} returned protocol error: {resp}")
        return resp["result"]


def build_mcp_tool_args(
    tools: list[dict[str, Any]],
    tool_name: str,
    *,
    input_path: str | None = None,
    out_path: str | None = None,
    printer: str | None = None,
    material: str | None = None,
    orient: bool | None = None,
    tech: str | None = None,
    unit: str | None = None,
) -> dict[str, Any]:
    """Build tools/call arguments matching the tool's declared inputSchema.properties."""
    tool_def = next((t for t in tools if isinstance(t, dict) and t.get("name") == tool_name), None)
    props: dict[str, Any] = {}
    if isinstance(tool_def, dict):
        schema = tool_def.get("inputSchema") or {}
        if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
            props = schema["properties"]

    args: dict[str, Any] = {}

    def _pick(candidates: tuple[str, ...], value: Any, default_key: str, *, required_if_missing: bool = False) -> None:
        if value is None:
            return
        if props:
            for cand in candidates:
                if cand in props:
                    args[cand] = value
                    return
            if required_if_missing:
                args[default_key] = value
        else:
            args[default_key] = value

    _pick(
        ("input", "path", "file", "file_path", "input_path", "model", "source", "script"),
        input_path,
        "input",
        required_if_missing=True,
    )
    _pick(
        ("out", "output", "output_path", "out_path", "dest", "destination", "target"),
        out_path,
        "out",
        required_if_missing=True,
    )
    _pick(("printer", "printer_id", "profile"), printer, "printer")
    _pick(("material", "material_id", "filament"), material, "material")
    _pick(("orient", "auto_orient"), orient, "orient")
    _pick(("tech", "technology"), tech, "tech")
    _pick(("unit", "units"), unit, "unit")
    return args


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def inspect_png_bytes(data: bytes) -> dict[str, Any]:
    sig = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(sig):
        raise AssertionError(f"Invalid PNG signature: {data[:16]!r}")
    pos = 8
    chunks: list[tuple[str, bytes]] = []
    ihdr: dict[str, int] | None = None
    idat_parts: list[bytes] = []
    saw_iend = False

    while pos < len(data):
        if pos + 8 > len(data):
            raise AssertionError("Truncated PNG chunk header")
        length, ctype_b = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise AssertionError(f"Truncated PNG chunk {ctype_b!r}")
        payload = data[pos : pos + length]
        crc_actual = struct.unpack(">I", data[pos + length : pos + length + 4])[0]
        crc_expected = zlib.crc32(ctype_b + payload) & 0xFFFFFFFF
        if crc_actual != crc_expected:
            raise AssertionError(
                f"PNG CRC mismatch in chunk {ctype_b!r}: {crc_actual:#x} != {crc_expected:#x}"
            )
        pos += length + 4
        ctype = ctype_b.decode("ascii", errors="replace")
        chunks.append((ctype, payload))
        if ctype == "IHDR":
            if length != 13:
                raise AssertionError(f"Invalid IHDR length: {length}")
            w, h, bd, ct, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
            ihdr = {
                "width": w,
                "height": h,
                "bit_depth": bd,
                "color_type": ct,
                "compression": comp,
                "filter": filt,
                "interlace": interlace,
            }
        elif ctype == "IDAT":
            idat_parts.append(payload)
        elif ctype == "IEND":
            saw_iend = True
            break

    if ihdr is None:
        raise AssertionError("PNG missing IHDR")
    if not idat_parts:
        raise AssertionError("PNG missing IDAT")
    if not saw_iend:
        raise AssertionError("PNG missing IEND")

    raw = zlib.decompress(b"".join(idat_parts))
    distinct_colors: set[tuple[int, ...]] = set()
    w = ihdr["width"]
    h = ihdr["height"]
    bd = ihdr["bit_depth"]
    ct = ihdr["color_type"]
    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if w <= 0 or h <= 0:
        raise AssertionError(f"Invalid PNG dimensions: {w}x{h}")
    if ihdr["compression"] != 0 or ihdr["filter"] != 0:
        raise AssertionError(
            f"Unsupported PNG compression/filter header: {ihdr['compression']}/{ihdr['filter']}"
        )
    if bd != 8 or ct not in bpp_map or ihdr["interlace"] != 0:
        raise AssertionError(
            f"PNG pixel decoding requires 8-bit non-interlaced image, got "
            f"bit_depth={bd}, color_type={ct}, interlace={ihdr['interlace']}"
        )

    bpp = bpp_map[ct]
    stride = w * bpp
    expected_len = h * (1 + stride)
    if len(raw) != expected_len:
        raise AssertionError(
            f"PNG decompressed pixel length {len(raw)} != expected {expected_len} "
            f"for {w}x{h} ct={ct}"
        )

    prev = bytearray(stride)
    idx = 0
    step_y = max(1, h // 64)
    step_x = max(1, w // 64)
    for y in range(h):
        ftype = raw[idx]
        if ftype not in (0, 1, 2, 3, 4):
            raise AssertionError(f"Invalid PNG scanline filter type {ftype} at row {y}")
        idx += 1
        scan = bytearray(raw[idx : idx + stride])
        idx += stride
        if ftype == 1:
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                scan[i] = (scan[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + _paeth_predictor(left, up, ul)) & 0xFF
        if y % step_y == 0 and len(distinct_colors) < 256:
            for x in range(0, w, step_x):
                px = tuple(scan[x * bpp : x * bpp + min(3, bpp)])
                distinct_colors.add(px)
                if len(distinct_colors) >= 256:
                    break
        prev = scan

    return {
        "width": w,
        "height": h,
        "bit_depth": bd,
        "color_type": ct,
        "chunk_types": [c[0] for c in chunks],
        "idat_bytes": sum(len(p) for p in idat_parts),
        "distinct_colors_sampled": len(distinct_colors),
    }


def inspect_png(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        raise AssertionError(f"Missing PNG file: {path}")
    return inspect_png_bytes(path.read_bytes())


_IDENTITY_3MF_MAT: tuple[float, ...] = (
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0,
    0.0, 0.0, 0.0,
)


def _parse_3mf_transform(attr: str | None) -> tuple[float, ...]:
    if not attr or not attr.strip():
        return _IDENTITY_3MF_MAT
    parts = attr.strip().split()
    if len(parts) != 12:
        raise AssertionError(f"Invalid 3MF transform matrix (expected 12 floats): {attr!r}")
    return tuple(float(x) for x in parts)


def _compose_3mf_mat(local_m: tuple[float, ...], parent_m: tuple[float, ...]) -> tuple[float, ...]:
    """Compose two 4x3 row-vector 3MF affine matrices: p' = (p * local_m) * parent_m."""
    a = (
        (local_m[0], local_m[1], local_m[2], 0.0),
        (local_m[3], local_m[4], local_m[5], 0.0),
        (local_m[6], local_m[7], local_m[8], 0.0),
        (local_m[9], local_m[10], local_m[11], 1.0),
    )
    b = (
        (parent_m[0], parent_m[1], parent_m[2], 0.0),
        (parent_m[3], parent_m[4], parent_m[5], 0.0),
        (parent_m[6], parent_m[7], parent_m[8], 0.0),
        (parent_m[9], parent_m[10], parent_m[11], 1.0),
    )
    out: list[float] = []
    for r in range(4):
        for c in range(3):
            out.append(sum(a[r][k] * b[k][c] for k in range(4)))
    return tuple(out)


def _apply_3mf_mat(m: tuple[float, ...], pt: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = pt
    return (
        x * m[0] + y * m[3] + z * m[6] + m[9],
        x * m[1] + y * m[4] + z * m[7] + m[10],
        x * m[2] + y * m[5] + z * m[8] + m[11],
    )


def inspect_3mf(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty .3mf archive: {path}")

    with zipfile.ZipFile(path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise AssertionError(f"Corrupt ZIP entry in {path}: {bad}")
        infos = {info.filename: info for info in zf.infolist()}
        required = [
            "[Content_Types].xml",
            "_rels/.rels",
            "3D/3dmodel.model",
            "Metadata/model_settings.config",
            "Metadata/project_settings.config",
            "Metadata/plate_1.json",
            "Metadata/Slic3r_PE_model.config",
            "Metadata/plate_1.png",
        ]
        missing = [r for r in required if r not in infos]
        if missing:
            raise AssertionError(f".3mf {path} missing required entries: {missing}")

        non_deflate = [
            name
            for name, info in infos.items()
            if not info.is_dir() and info.compress_type != zipfile.ZIP_DEFLATED
        ]
        if non_deflate:
            raise AssertionError(
                f".3mf entries not RFC-1951 Deflate compressed (type=8): {non_deflate}"
            )

        content_types_xml = zf.read("[Content_Types].xml").decode("utf-8")
        ET.fromstring(content_types_xml)

        rels_xml = zf.read("_rels/.rels").decode("utf-8")
        rels_root = ET.fromstring(rels_xml)
        rel_targets = [
            el.attrib.get("Target", "")
            for el in rels_root.iter()
            if el.tag.endswith("Relationship")
        ]
        if not any("3dmodel.model" in t for t in rel_targets):
            raise AssertionError(f"_rels/.rels missing 3dmodel.model target: {rel_targets}")
        if not any("plate_1.png" in t for t in rel_targets):
            raise AssertionError(f"_rels/.rels missing plate_1.png target: {rel_targets}")

        model_xml_text = zf.read("3D/3dmodel.model").decode("utf-8")
        model_root = ET.fromstring(model_xml_text)
        unit = model_root.attrib.get("unit")
        if unit != "millimeter":
            raise AssertionError(f"Expected 3D/3dmodel.model unit='millimeter', got {unit!r}")

        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        objects_count = 0
        triangles_count = 0
        basematerials_count = 0
        colorgroups_count = 0
        build_items_count = 0
        objects_by_id: dict[str, dict[str, Any]] = {}
        build_items: list[tuple[str | None, tuple[float, ...]]] = []

        for el in model_root.iter():
            tag_local = el.tag.split("}")[-1]
            if tag_local == "vertex":
                xs.append(float(el.attrib["x"]))
                ys.append(float(el.attrib["y"]))
                zs.append(float(el.attrib["z"]))
            elif tag_local == "triangle":
                triangles_count += 1
            elif tag_local == "object":
                objects_count += 1
                oid = el.attrib.get("id")
                obj_verts: list[tuple[float, float, float]] = []
                obj_comps: list[tuple[str, tuple[float, ...]]] = []
                for sub in el.iter():
                    sub_tag = sub.tag.split("}")[-1]
                    if sub_tag == "vertex":
                        obj_verts.append((float(sub.attrib["x"]), float(sub.attrib["y"]), float(sub.attrib["z"])))
                    elif sub_tag == "component":
                        c_oid = sub.attrib.get("objectid")
                        if c_oid:
                            obj_comps.append((c_oid, _parse_3mf_transform(sub.attrib.get("transform"))))
                if oid:
                    objects_by_id[oid] = {"vertices": obj_verts, "components": obj_comps}
            elif tag_local == "basematerials":
                basematerials_count += 1
            elif tag_local == "colorgroup":
                colorgroups_count += 1
            elif tag_local == "item":
                build_items_count += 1
                build_items.append((el.attrib.get("objectid"), _parse_3mf_transform(el.attrib.get("transform"))))

        if not xs or triangles_count == 0 or objects_count == 0 or build_items_count == 0:
            raise AssertionError(
                f"3D/3dmodel.model incomplete geometry: verts={len(xs)}, tris={triangles_count}, "
                f"objs={objects_count}, items={build_items_count}"
            )

        def _collect_transformed_pts(
            oid: str,
            mat: tuple[float, ...],
            seen: set[str],
            out_pts: list[tuple[float, float, float]],
        ) -> None:
            if oid in seen or oid not in objects_by_id:
                return
            seen.add(oid)
            obj_data = objects_by_id[oid]
            for pt in obj_data["vertices"]:
                out_pts.append(_apply_3mf_mat(mat, pt))
            for child_oid, comp_mat in obj_data["components"]:
                _collect_transformed_pts(
                    child_oid,
                    _compose_3mf_mat(comp_mat, mat),
                    seen,
                    out_pts,
                )
            seen.remove(oid)

        world_pts: list[tuple[float, float, float]] = []
        for item_oid, item_mat in build_items:
            if item_oid and item_oid in objects_by_id:
                _collect_transformed_pts(item_oid, item_mat, set(), world_pts)

        if world_pts:
            wxs = [p[0] for p in world_pts]
            wys = [p[1] for p in world_pts]
            wzs = [p[2] for p in world_pts]
        else:
            wxs, wys, wzs = xs, ys, zs

        bbox_min = [min(wxs), min(wys), min(wzs)]
        bbox_max = [max(wxs), max(wys), max(wzs)]
        size = [bbox_max[i] - bbox_min[i] for i in range(3)]

        model_settings_raw = zf.read("Metadata/model_settings.config").decode("utf-8")
        ET.fromstring(model_settings_raw)

        project_settings = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        plate_1 = json.loads(zf.read("Metadata/plate_1.json").decode("utf-8"))

        slic3r_pe_raw = zf.read("Metadata/Slic3r_PE_model.config").decode("utf-8")
        ET.fromstring(slic3r_pe_raw)

        thumb = inspect_png_bytes(zf.read("Metadata/plate_1.png"))
        if thumb["width"] != 256 or thumb["height"] != 256:
            raise AssertionError(
                f"Expected Metadata/plate_1.png 256x256, got {thumb['width']}x{thumb['height']}"
            )
        if thumb["distinct_colors_sampled"] <= 1:
            raise AssertionError(
                f"Expected non-blank Metadata/plate_1.png (>1 distinct color), got {thumb['distinct_colors_sampled']}"
            )

        total_compressed = sum(i.compress_size for i in infos.values())
        total_uncompressed = sum(i.file_size for i in infos.values())

    return {
        "entries": sorted(infos.keys()),
        "unit": unit,
        "vertices": len(xs),
        "triangles": triangles_count,
        "objects": objects_count,
        "basematerials": basematerials_count,
        "colorgroups": colorgroups_count,
        "build_items": build_items_count,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "size": size,
        "model_settings_xml": model_settings_raw,
        "project_settings": project_settings,
        "plate_1": plate_1,
        "slic3r_pe_xml": slic3r_pe_raw,
        "thumbnail": thumb,
        "total_compressed": total_compressed,
        "total_uncompressed": total_uncompressed,
    }


def inspect_step(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty .step file: {path}")
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text.startswith("ISO-10303-21;"):
        raise AssertionError("STEP file missing ISO-10303-21; header")
    if not text.endswith("END-ISO-10303-21;"):
        raise AssertionError("STEP file missing END-ISO-10303-21; footer")
    if "SI_UNIT(.MILLI.,.METRE.)" not in text:
        raise AssertionError("STEP file missing SI_UNIT(.MILLI.,.METRE.) millimeter declaration")
    if "SI_UNIT($,.METRE.)" in text:
        raise AssertionError("STEP file contains meter SI_UNIT($,.METRE.) instead of millimeter")
    if "CLOSED_SHELL" not in text or "MANIFOLD_SOLID_BREP" not in text:
        raise AssertionError("STEP file missing CLOSED_SHELL or MANIFOLD_SOLID_BREP")

    pts = re.findall(
        r"CARTESIAN_POINT\s*\([^,]*,\s*\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)\s*\)",
        text,
    )
    if not pts:
        raise AssertionError("STEP file contains no parseable CARTESIAN_POINT entries")
    coords = [(float(x), float(y), float(z)) for x, y, z in pts]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    bbox_min = [min(xs), min(ys), min(zs)]
    bbox_max = [max(xs), max(ys), max(zs)]
    size = [bbox_max[i] - bbox_min[i] for i in range(3)]
    return {
        "cartesian_points": len(coords),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "size": size,
        "has_automotive_design": "AUTOMOTIVE_DESIGN" in text,
    }


def write_binary_box_stl(
    path: pathlib.Path,
    size_xyz: tuple[float, float, float],
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
    z0: float = 0.0,
) -> pathlib.Path:
    sx, sy, sz = size_xyz
    cx, cy = center_xy
    xmin, xmax = cx - sx / 2.0, cx + sx / 2.0
    ymin, ymax = cy - sy / 2.0, cy + sy / 2.0
    zmin, zmax = z0, z0 + sz
    p000 = (xmin, ymin, zmin)
    p100 = (xmax, ymin, zmin)
    p110 = (xmax, ymax, zmin)
    p010 = (xmin, ymax, zmin)
    p001 = (xmin, ymin, zmax)
    p101 = (xmax, ymin, zmax)
    p111 = (xmax, ymax, zmax)
    p011 = (xmin, ymax, zmax)
    tris = [
        (p000, p010, p110),
        (p000, p110, p100),
        (p001, p101, p111),
        (p001, p111, p011),
        (p000, p100, p101),
        (p000, p101, p001),
        (p010, p011, p111),
        (p010, p111, p110),
        (p000, p001, p011),
        (p000, p011, p010),
        (p100, p110, p111),
        (p100, p111, p101),
    ]
    buf = bytearray(b"forma-print e2e generated binary STL".ljust(80, b"\x00"))
    buf.extend(struct.pack("<I", len(tris)))
    for a, b, c in tris:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        buf.extend(struct.pack("<12fH", nx / ln, ny / ln, nz / ln, *a, *b, *c, 0))
    path.write_bytes(bytes(buf))
    return path


def inspect_stl(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        raise AssertionError(f"Missing STL file: {path}")
    raw = path.read_bytes()
    if len(raw) == 0:
        raise ValueError("Empty STL file (0 bytes)")

    # Check ASCII STL first if starts with 'solid' and parses cleanly
    if raw[:5].lower() == b"solid":
        try:
            text = raw.decode("utf-8")
            verts: list[tuple[float, float, float]] = []
            for m in re.finditer(
                r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", text
            ):
                coords = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
                if not all(math.isfinite(v) for v in coords):
                    raise ValueError("Non-finite vertex in ASCII STL")
                verts.append(coords)
            if verts and len(verts) % 3 == 0 and "endsolid" in text.lower():
                xs = [v[0] for v in verts]
                ys = [v[1] for v in verts]
                zs = [v[2] for v in verts]
                return {
                    "format": "ascii",
                    "triangles": len(verts) // 3,
                    "bbox_min": [min(xs), min(ys), min(zs)],
                    "bbox_max": [max(xs), max(ys), max(zs)],
                    "size": [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)],
                }
        except UnicodeDecodeError:
            pass

    if len(raw) < 84:
        raise ValueError(f"Truncated binary STL (<84 bytes): {len(raw)}")
    tri_count = struct.unpack("<I", raw[80:84])[0]
    expected_len = 84 + 50 * tri_count
    if len(raw) != expected_len or tri_count == 0:
        raise ValueError(
            f"Invalid/truncated binary STL: len={len(raw)}, expected={expected_len}, tris={tri_count}"
        )
    xs, ys, zs = [], [], []
    for i in range(tri_count):
        off = 84 + i * 50
        vals = struct.unpack("<12fH", raw[off : off + 50])
        if not all(math.isfinite(v) for v in vals[:12]):
            raise ValueError("Non-finite float in binary STL")
        for j in (3, 6, 9):
            xs.append(vals[j])
            ys.append(vals[j + 1])
            zs.append(vals[j + 2])
    return {
        "format": "binary",
        "triangles": tri_count,
        "bbox_min": [min(xs), min(ys), min(zs)],
        "bbox_max": [max(xs), max(ys), max(zs)],
        "size": [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)],
    }


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"Invalid JSONL at {path}:{lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise AssertionError(f"Expected JSON object at {path}:{lineno}, got {type(obj)}")
        records.append(obj)
    return records


def is_valid_http_url(url: str) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urllib.parse.urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc) and "." in parsed.netloc


def validate_json_schema_subset(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Pure-Python JSON Schema validator supporting common Draft-07/2020-12 keywords."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        type_ok = False
        for t in types:
            if t == "object" and isinstance(value, dict):
                type_ok = True
            elif t == "array" and isinstance(value, list):
                type_ok = True
            elif t == "string" and isinstance(value, str):
                type_ok = True
            elif t == "boolean" and isinstance(value, bool):
                type_ok = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                type_ok = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                type_ok = True
            elif t == "null" and value is None:
                type_ok = True
        if not type_ok:
            errors.append(f"{path}: expected type {expected_type}, got {type(value).__name__}")
            return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: string {value!r} does not match pattern {schema['pattern']!r}")
        if schema.get("format") == "uri" and not is_valid_http_url(value):
            errors.append(f"{path}: invalid URI {value!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: array len {len(value)} < minItems {schema['minItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, item in enumerate(value):
                errors.extend(validate_json_schema_subset(item, schema["items"], f"{path}[{idx}]"))

    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        for k, subschema in props.items():
            if k in value and isinstance(subschema, dict):
                errors.extend(validate_json_schema_subset(value[k], subschema, f"{path}.{k}"))
        if schema.get("additionalProperties") is False:
            extra = set(value.keys()) - set(props.keys())
            if extra:
                errors.append(f"{path}: unexpected additionalProperties {sorted(extra)}")

    return errors


def extract_urls_from_record(rec: Any) -> list[str]:
    urls: list[str] = []
    if isinstance(rec, str):
        if rec.startswith(("http://", "https://")):
            urls.append(rec)
    elif isinstance(rec, list):
        for item in rec:
            urls.extend(extract_urls_from_record(item))
    elif isinstance(rec, dict):
        for v in rec.values():
            urls.extend(extract_urls_from_record(v))
    return urls


def extract_printers(profiles_json: Any) -> list[dict[str, Any]]:
    if isinstance(profiles_json, list):
        return [p for p in profiles_json if isinstance(p, dict)]
    if isinstance(profiles_json, dict):
        for key in ("printers", "printer_profiles"):
            val = profiles_json.get(key)
            if isinstance(val, list):
                return [p for p in val if isinstance(p, dict)]
            if isinstance(val, dict):
                out = []
                for k, v in val.items():
                    if isinstance(v, dict):
                        item = dict(v)
                        item.setdefault("id", k)
                        out.append(item)
                return out
    raise AssertionError(f"Could not find printers list in profiles JSON: {profiles_json}")


def extract_materials(profiles_json: Any) -> list[Any]:
    if isinstance(profiles_json, dict):
        for key in ("materials", "filaments", "material_profiles"):
            val = profiles_json.get(key)
            if isinstance(val, list):
                return val
            if isinstance(val, dict):
                return [{"id": k, **v} if isinstance(v, dict) else {"id": k} for k, v in val.items()]
    raise AssertionError(f"Could not find materials list in profiles JSON: {profiles_json}")


def printer_id_of(p: dict[str, Any]) -> str:
    for key in ("id", "profile_id", "name"):
        if key in p and isinstance(p[key], str):
            return p[key]
    raise AssertionError(f"Printer object missing id: {p}")


def printer_tech_of(p: dict[str, Any]) -> str:
    for key in ("tech", "technology", "process"):
        if key in p and isinstance(p[key], str):
            return p[key].lower()
    raise AssertionError(f"Printer object missing tech: {p}")


def printer_volume_of(p: dict[str, Any]) -> tuple[float, float, float]:
    for key in ("build_volume_mm", "build_volume", "volume_mm", "bed_mm"):
        val = p.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 3:
            return (float(val[0]), float(val[1]), float(val[2]))
        if isinstance(val, dict):
            for xk, yk, zk in (("x", "y", "z"), ("x_mm", "y_mm", "z_mm"), ("width", "depth", "height")):
                if xk in val and yk in val and zk in val:
                    return (float(val[xk]), float(val[yk]), float(val[zk]))
    if all(k in p for k in ("x_mm", "y_mm", "z_mm")):
        return (float(p["x_mm"]), float(p["y_mm"]), float(p["z_mm"]))
    raise AssertionError(f"Printer object missing build volume: {p}")


def find_all_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(find_all_strings(item))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            out.extend(find_all_strings(v))
    return out


_FAILING_STATUSES = {"fail", "failed", "warn", "warning", "error"}
_PASSING_STATUSES = {"pass", "passed", "ok", "clean"}
_FAILING_SEVERITIES = {"warn", "warning", "error", "fail", "critical", "fatal"}
_DEFECT_BOOL_RE = re.compile(
    r"(exceed|violation|overlap|collid|collision|suction|cavity|trap|unstable|tip|exclusion|cutter|non_manifold|failed|out_of_bounds)"
)
_POSITIVE_BOOL_KEYS = {
    "watertight",
    "manifold",
    "is_watertight",
    "is_manifold",
    "fits_volume",
    "fits_build_volume",
    "in_bounds",
    "bed_stable",
    "stable",
    "clearance_ok",
    "wall_thickness_ok",
    "overhang_ok",
    "islands_ok",
}
_DEFECT_COUNT_RE = re.compile(
    r"(floating_island|island_count|^islands$|collision|overlap|intersection|suction|cavity|trapped|thin_wall|thin_face|overhang_face|overhang_count|bridge_fail|non_manifold|violation|issue_count|error_count|warning_count|failure_count)"
)


def _is_dict_failing(d: dict[str, Any]) -> bool:
    if (
        d.get("passed") is False
        or d.get("ok") is False
        or d.get("pass") is False
        or d.get("clean") is False
        or d.get("failed") is True
        or d.get("flagged") is True
    ):
        return True
    if str(d.get("status", "")).lower() in _FAILING_STATUSES:
        return True
    if str(d.get("severity", "")).lower() in _FAILING_SEVERITIES:
        return True
    return False


def _is_dict_explicitly_passing(d: dict[str, Any]) -> bool:
    if d.get("passed") is True or d.get("ok") is True or d.get("pass") is True:
        return True
    return str(d.get("status", "")).lower() in _PASSING_STATUSES


def extract_issue_texts(report: Any) -> list[str]:
    """Extract diagnostic/warning/error issue descriptions from opaque check JSON."""
    texts: list[str] = []
    if not isinstance(report, dict):
        return texts

    for key in ("issues", "warnings", "errors", "failures", "violations"):
        val = report.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict) and _is_dict_explicitly_passing(item) and not _is_dict_failing(item):
                    continue
                texts.append(json.dumps(item).lower())

    for key in ("findings", "diagnostics"):
        val = report.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    if _is_dict_failing(item) or (
                        not _is_dict_explicitly_passing(item)
                        and str(item.get("severity", "")).lower() != "info"
                    ):
                        texts.append(json.dumps(item).lower())
                elif isinstance(item, str) and item.strip():
                    texts.append(item.lower())

    parent_passing = _is_dict_explicitly_passing(report) and not _is_dict_failing(report)

    for key, val in report.items():
        k_low = str(key).lower()
        if isinstance(val, dict):
            if _is_dict_failing(val):
                texts.append((k_low + " " + json.dumps(val)).lower())
            texts.extend(extract_issue_texts(val))
        elif isinstance(val, list) and key not in (
            "parts",
            "vertices",
            "triangles",
            "faces",
            "issues",
            "warnings",
            "errors",
            "failures",
            "violations",
            "findings",
            "diagnostics",
        ):
            for item in val:
                if isinstance(item, dict):
                    if _is_dict_failing(item):
                        texts.append(json.dumps(item).lower())
                    texts.extend(extract_issue_texts(item))
        elif not parent_passing:
            if (
                val is True
                and _DEFECT_BOOL_RE.search(k_low)
                and not k_low.startswith(("no_", "not_", "allow_", "ignore_", "supports_"))
            ):
                texts.append(f"{k_low}: true")
            elif val is False and k_low in _POSITIVE_BOOL_KEYS:
                texts.append(f"{k_low}: false")
            elif (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and val > 0
                and _DEFECT_COUNT_RE.search(k_low)
            ):
                texts.append(f"{k_low}: {val}")
    return texts


def report_has_failure_or_warning(report: Any) -> bool:
    if not isinstance(report, dict) or len(report) == 0:
        return False
    if report.get("passed") is False or report.get("ok") is False or report.get("printable") is False:
        return True
    if str(report.get("status", "")).lower() in _FAILING_STATUSES:
        return True
    return len(extract_issue_texts(report)) > 0


def assert_check_flags(report: Any, keywords: tuple[str, ...], context: str) -> None:
    if not report_has_failure_or_warning(report):
        flat = json.dumps(report).lower()
        raise AssertionError(
            f"Expected DFM check to flag issue ({context}, keywords={keywords}), "
            f"but report showed no warning/failure:\n{flat[:1200]}"
        )
    issue_texts = extract_issue_texts(report)
    issue_blob = "\n".join(issue_texts)
    if not issue_blob or not any(kw.lower() in issue_blob for kw in keywords):
        raise AssertionError(
            f"DFM check flagged an issue for {context}, but none of {keywords} matched "
            f"extracted issue texts:\n{issue_blob[:1200]}\n(full={json.dumps(report)[:600]})"
        )


def assert_check_clean(report: Any, context: str) -> None:
    if not isinstance(report, dict) or len(report) == 0:
        raise AssertionError(f"Expected non-empty dict report for {context}, got: {report!r}")
    if report.get("passed") is False or report.get("ok") is False or report.get("printable") is False:
        raise AssertionError(f"Expected clean pass for {context}, got: {report}")
    if str(report.get("status", "")).lower() in _FAILING_STATUSES:
        raise AssertionError(f"Expected clean status for {context}, got status={report.get('status')!r}: {report}")
    for key in ("errors", "failures", "violations"):
        val = report.get(key)
        if isinstance(val, list) and len(val) > 0:
            raise AssertionError(f"Expected no {key} for {context}, got: {val}")
    issue_texts = extract_issue_texts(report)
    if issue_texts:
        raise AssertionError(f"Expected no failed sub-checks/warnings/errors for {context}, got: {issue_texts[:10]}")


_TIMING_KEY_RE = re.compile(r"(time|latency|elapsed|duration|_ms$|_s$|_sec$|timestamp|date)")


def parse_structured_bench_output(stdout: str) -> dict[str, Any]:
    """Parse JSON or structured key-value/tabular metrics from bench_efficiency.py."""
    raw = stdout.strip()
    if not raw:
        raise AssertionError("bench_efficiency.py produced empty stdout")

    all_items: dict[str, Any] = {}
    fmt = "text"

    parsed_json: Any = None
    if raw.startswith("{") or raw.startswith("["):
        try:
            parsed_json = json.loads(raw)
        except json.JSONDecodeError:
            parsed_json = None

    if isinstance(parsed_json, (dict, list)):
        fmt = "json"

        def _flatten(obj: Any, prefix: str) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    nxt = f"{prefix}.{k}" if prefix else str(k)
                    _flatten(v, nxt)
            elif isinstance(obj, list):
                for idx, v in enumerate(obj):
                    _flatten(v, f"{prefix}[{idx}]")
            else:
                all_items[prefix] = obj

        _flatten(parsed_json, "")
    else:
        for line in raw.splitlines():
            s = line.strip()
            if not s or set(s) <= set("-|=+: "):
                continue
            if s.startswith("|") and "|" in s[1:]:
                cells = [c.strip() for c in s.strip("|").split("|")]
                if len(cells) >= 2 and cells[0] and not set(cells[0]) <= set("-: "):
                    key = re.sub(r"\s+", "_", cells[0].lower())
                    all_items[key] = " | ".join(cells[1:])
                continue
            m = re.match(r"^([A-Za-z0-9_ ./()-]{2,60}?)\s*[:=]\s*(.+)$", s)
            if m:
                key = re.sub(r"\s+", "_", m.group(1).strip().lower())
                all_items[key] = m.group(2).strip()

    if len(all_items) < 2:
        raise AssertionError(
            f"Expected structured JSON or >=2 metric lines from bench_efficiency.py, got:\n{raw[:800]}"
        )

    deterministic: dict[str, Any] = {
        k: v for k, v in all_items.items() if not _TIMING_KEY_RE.search(k.lower())
    }
    return {
        "format": fmt,
        "keys": sorted(all_items.keys()),
        "deterministic": deterministic,
        "all_items": all_items,
    }


def extract_numeric_field(obj: Any, candidate_keys: tuple[str, ...]) -> float | None:
    if isinstance(obj, dict):
        for k in candidate_keys:
            v = obj.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        for v in obj.values():
            if isinstance(v, dict):
                found = extract_numeric_field(v, candidate_keys)
                if found is not None:
                    return found
    return None


def extract_bbox_size_mm(obj: Any) -> tuple[float, float, float] | None:
    if isinstance(obj, dict):
        for key in ("size_mm", "size", "extents_mm", "dimensions_mm"):
            v = obj.get(key)
            if isinstance(v, (list, tuple)) and len(v) == 3:
                return (float(v[0]), float(v[1]), float(v[2]))
            if isinstance(v, dict) and all(k in v for k in ("x", "y", "z")):
                return (float(v["x"]), float(v["y"]), float(v["z"]))
        bmin = obj.get("bbox_min") or obj.get("min_mm")
        bmax = obj.get("bbox_max") or obj.get("max_mm")
        if isinstance(bmin, (list, tuple)) and isinstance(bmax, (list, tuple)) and len(bmin) == 3 and len(bmax) == 3:
            return (float(bmax[0]) - float(bmin[0]), float(bmax[1]) - float(bmin[1]), float(bmax[2]) - float(bmin[2]))
        for v in obj.values():
            if isinstance(v, dict):
                found = extract_bbox_size_mm(v)
                if found is not None:
                    return found
    return None


def temp_dir(prefix: str = "forma_print_e2e_") -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix=prefix)
