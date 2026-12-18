#!/usr/bin/env python3
"""Reproducible offline efficiency & justification benchmark for Forma + RAG KB + forma-print.

Measures dynamically against compiled release binaries, the read-only SQLite RAG DB,
and checked-in test fixtures (using tempfile.TemporaryDirectory for zero side effects):
  1. Artifact & binary footprints (forma, forma-mcp, forma-print, forma.wasm, RAG DB, corpus)
  2. MCP stdio JSON-RPC 2.0 schema & tool-call o200k_base token probes
  3. Deterministic CLI geometry/DFM/orient/export benchmarks (p50/p95/min/max ms + outputs)
  4. RAG KB latency, token compression, and primary-source citation benchmarks (18 queries)
  5. Published repo reference baselines (clearly tagged source_type="published_repo_baseline")

Dependencies: Python 3 stdlib + tiktoken.
Usage:
  python3 research/scripts/bench_efficiency.py
  python3 research/scripts/bench_efficiency.py --json
  python3 research/scripts/bench_efficiency.py --runs 15 --rag-runs 3 --json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import tiktoken

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.rag import build_rag, query_rag  # noqa: E402

TARGET_RELEASE = REPO_ROOT / "target" / "release"
FORMA_BIN = TARGET_RELEASE / "forma"
FORMA_MCP_BIN = TARGET_RELEASE / "forma-mcp"
FORMA_PRINT_BIN = TARGET_RELEASE / "forma-print"
WASM_BIN = REPO_ROOT / "wasm" / "forma.wasm"
RAG_DB_PATH = REPO_ROOT / "research" / "rag" / "forma_print_kb.sqlite"
CORPUS_DIR = REPO_ROOT / "research" / "corpus"
NURB_REPORT_PATH = REPO_ROOT / "research" / "reports" / "nurb_inspection.md"
FIXTURES_DIR = REPO_ROOT / "tests" / "e2e" / "fixtures"

# Representative 18-query suite spanning software (3), report (1), manufacturers (8), papers (6).
RAG_QUERY_SUITE: list[dict[str, Any]] = [
    {
        "id": "sw_orcaslicer_3mf",
        "kwargs": {"query": "OrcaSlicer 3MF model_settings.config Metadata", "domain": "software"},
        "expect_rank1": "orcaslicer",
        "expect_any": {"orcaslicer"},
    },
    {
        "id": "sw_moonraker_api",
        "kwargs": {"query": "Moonraker HTTP REST JSON-RPC WebSocket API Klipper", "domain": "software"},
        "expect_rank1": "moonraker",
        "expect_any": {"moonraker"},
    },
    {
        "id": "sw_manifold_boolean",
        "kwargs": {"query": "Manifold watertight boolean mesh repair", "domain": "software"},
        "expect_rank1": "manifold",
        "expect_any": {"manifold"},
    },
    {
        "id": "rp_nurb_checks",
        "kwargs": {"query": "Shpigford nurb build123d checks.py probe.py", "domain": "report"},
        "expect_rank1": "nurb_inspection",
        "expect_any": {"nurb_inspection"},
    },
    {
        "id": "mf_bambu_mqtt_ftps",
        "kwargs": {"query": "Bambu Lab MQTTS 8883 FTPS 990 LAN access code", "domain": "manufacturer"},
        "expect_rank1": "bambu_lab",
        "expect_any": {"bambu_lab"},
    },
    {
        "id": "mf_bambu_hms_fault",
        "kwargs": {"query": "HMS_0700-0100-0002-0002", "domain": "manufacturer"},
        "expect_rank1": "bambu_lab",
        "expect_any": {"bambu_lab"},
    },
    {
        "id": "mf_prusa_link_fault",
        "kwargs": {"query": "PrusaLink HTTP REST API #31208", "domain": "manufacturer"},
        "expect_rank1": "prusa_research",
        "expect_any": {"prusa_research"},
    },
    {
        "id": "mf_voron_klipper_moonraker",
        "kwargs": {"query": "Voron Moonraker 7125 Klipper ADXL345", "domain": "manufacturer"},
        "expect_rank1": "voron_design",
        "expect_any": {"voron_design"},
    },
    {
        "id": "mf_creality_moonraker_fault",
        "kwargs": {"query": "Creality K1 K2 Plus Moonraker 7125 4408 key 2564", "domain": "manufacturer"},
        "expect_rank1": "creality",
        "expect_any": {"creality"},
    },
    {
        "id": "mf_elegoo_sdcp_msla",
        "kwargs": {"query": "WebSocket file upload SDCP", "tech": "msla", "protocol": "sdcp"},
        "expect_rank1": "elegoo",
        "expect_any": {"elegoo"},
    },
    {
        "id": "mf_formlabs_preform",
        "kwargs": {"query": "Formlabs PreFormServer 44388 Form 4 error 1.3.1", "domain": "manufacturer"},
        "expect_rank1": "formlabs",
        "expect_any": {"formlabs"},
    },
    {
        "id": "mf_stratasys_closed",
        "kwargs": {"query": "Stratasys F123 MTConnect GrabCAD SDK closed", "domain": "manufacturer"},
        "expect_rank1": "stratasys",
        "expect_any": {"stratasys"},
    },
    {
        "id": "pp_printability_stand",
        "kwargs": {"query": "Make It Stand center of mass stability", "domain": "paper"},
        "expect_rank1": "prevost-2013-make-it-stand",
        "expect_any": {"prevost-2013-make-it-stand"},
    },
    {
        "id": "pp_overhang_support",
        "kwargs": {"query": "bridging steady scaffoldings overhang support minimization", "domain": "paper"},
        "expect_rank1": "dumas-2014-bridging-the-gap",
        "expect_any": {"dumas-2014-bridging-the-gap"},
    },
    {
        "id": "pp_wall_thickness",
        "kwargs": {"query": "voxel printability wall thickness thin features", "domain": "paper"},
        "expect_rank1": "telea-2011-voxel-printability",
        "expect_any": {"telea-2011-voxel-printability"},
    },
    {
        "id": "pp_hollowing_drainage",
        "kwargs": {"query": "enclosed voids hollowing drainage resin", "domain": "paper"},
        "expect_rank1": "liu-2015-virtual-temperature",
        "expect_any": {"liu-2015-virtual-temperature"},
    },
    {
        "id": "pp_decomposition_chopper",
        "kwargs": {"query": "Chopper partitioning interlocking parts", "domain": "paper"},
        "expect_rank1": "luo-2012-chopper",
        "expect_any": {"luo-2012-chopper"},
    },
    {
        "id": "pp_clearance_orientation",
        "kwargs": {"query": "build orientation surface roughness support volume", "domain": "paper"},
        "expect_rank1": "delfs-2016-build-orientation",
        "expect_any": {"delfs-2016-build-orientation"},
    },
]


def nearest_rank_percentile(sorted_vals: list[float], q: float) -> float:
    """Nearest-rank percentile matching research/scripts/validate_kb.py."""
    if not sorted_vals:
        return 0.0
    idx = max(0, math.ceil(q * len(sorted_vals)) - 1)
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


def summarize_latencies(samples_ms: list[float]) -> dict[str, Any]:
    s = sorted(samples_ms)
    return {
        "runs": len(s),
        "min_ms": round(s[0], 3) if s else 0.0,
        "p50_ms": round(nearest_rank_percentile(s, 0.50), 3),
        "p95_ms": round(nearest_rank_percentile(s, 0.95), 3),
        "max_ms": round(s[-1], 3) if s else 0.0,
        "mean_ms": round(sum(s) / len(s), 3) if s else 0.0,
    }


def is_valid_http_url(url: str) -> bool:
    if not isinstance(url, str) or not url or any(ch.isspace() for ch in url):
        return False
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def check_required_files() -> list[str]:
    required = [
        FORMA_BIN,
        FORMA_MCP_BIN,
        FORMA_PRINT_BIN,
        WASM_BIN,
        RAG_DB_PATH,
        CORPUS_DIR / "software.jsonl",
        CORPUS_DIR / "manufacturers.jsonl",
        CORPUS_DIR / "papers.jsonl",
        NURB_REPORT_PATH,
        FIXTURES_DIR / "box_meters.forma",
        FIXTURES_DIR / "upside_down_t.forma",
        FIXTURES_DIR / "functional_bracket.forma",
        FIXTURES_DIR / "multi_color_ams.forma",
        FIXTURES_DIR / "multi_color_enclosure.forma",
        FIXTURES_DIR / "high_poly.forma",
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required if not p.exists()]
    return missing


def measure_artifacts(enc: tiktoken.Encoding) -> dict[str, Any]:
    files = {
        "forma": FORMA_BIN,
        "forma_mcp": FORMA_MCP_BIN,
        "forma_print": FORMA_PRINT_BIN,
        "forma_wasm": WASM_BIN,
        "rag_sqlite": RAG_DB_PATH,
        "software_jsonl": CORPUS_DIR / "software.jsonl",
        "manufacturers_jsonl": CORPUS_DIR / "manufacturers.jsonl",
        "papers_jsonl": CORPUS_DIR / "papers.jsonl",
        "nurb_inspection_md": NURB_REPORT_PATH,
    }
    sizes_bytes = {k: p.stat().st_size for k, p in files.items()}
    corpus_jsonl_bytes = (
        sizes_bytes["software_jsonl"]
        + sizes_bytes["manufacturers_jsonl"]
        + sizes_bytes["papers_jsonl"]
    )
    corpus_plus_report_bytes = corpus_jsonl_bytes + sizes_bytes["nurb_inspection_md"]

    # Check Cargo.toml default-members and package.json files isolation statically.
    cargo_toml = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    pkg_json = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    default_members_section = cargo_toml.split("default-members", 1)[-1].split("]", 1)[0]
    forma_print_excluded_from_default = "forma-print" not in default_members_section
    pkg_files = pkg_json.get("files", [])
    research_excluded_from_npm = not any("research" in str(entry) for entry in pkg_files)
    crate_excluded_from_npm = not any("forma-print" in str(entry) for entry in pkg_files)

    assert forma_print_excluded_from_default, "crates/forma-print must stay excluded from default-members"
    assert research_excluded_from_npm and crate_excluded_from_npm, "package.json files must exclude research/ and forma-print"

    return {
        "bytes": sizes_bytes,
        "derived": {
            "corpus_jsonl_bytes": corpus_jsonl_bytes,
            "corpus_plus_report_bytes": corpus_plus_report_bytes,
            "rag_sqlite_mib": round(sizes_bytes["rag_sqlite"] / (1024 * 1024), 4),
            "forma_mb": round(sizes_bytes["forma"] / (1024 * 1024), 3),
            "forma_mcp_mb": round(sizes_bytes["forma_mcp"] / (1024 * 1024), 3),
            "forma_print_mb": round(sizes_bytes["forma_print"] / (1024 * 1024), 3),
            "forma_wasm_kb": round(sizes_bytes["forma_wasm"] / 1024, 2),
        },
        "workspace_isolation": {
            "forma_print_excluded_from_default_members": forma_print_excluded_from_default,
            "research_excluded_from_npm_files": research_excluded_from_npm,
            "forma_print_excluded_from_npm_files": crate_excluded_from_npm,
        },
    }


def _mcp_exchange(proc: subprocess.Popen[str], payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not line:
        stderr = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"MCP EOF on method={payload.get('method')}; stderr={stderr}")
    return json.loads(line), dt_ms


def _mcp_notify(proc: subprocess.Popen[str], method: str) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}, separators=(",", ":")) + "\n")
    proc.stdin.flush()


def probe_mcp_server(
    cmd: list[str],
    enc: tiktoken.Encoding,
    expected_tools: list[str],
) -> dict[str, Any]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        t_start = time.perf_counter()
        init_resp, init_ms = _mcp_exchange(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "bench_efficiency", "version": "1.0"},
                },
            },
        )
        _mcp_notify(proc, "notifications/initialized")
        list_resp, list_ms = _mcp_exchange(
            proc,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=10)

    assert proc.returncode == 0, f"MCP server {cmd} exited {proc.returncode}"
    result = list_resp["result"]
    tools = result["tools"]
    tool_names = [t["name"] for t in tools]
    assert len(tools) == 4, f"Expected 4 tools for {cmd}, got {len(tools)}: {tool_names}"
    assert tool_names == expected_tools, f"Unexpected tools {tool_names} != {expected_tools}"

    compact_tools_json = json.dumps(tools, separators=(",", ":"))
    pretty_tools_json = json.dumps(tools, indent=2)
    compact_result_json = json.dumps(result, separators=(",", ":"))

    return {
        "command": cmd,
        "server_info": init_resp["result"]["serverInfo"],
        "tool_count": len(tools),
        "tools": tool_names,
        "initialize_ms": round(init_ms, 3),
        "tools_list_ms": round(list_ms, 3),
        "handshake_total_ms": round(total_ms, 3),
        "tools_compact_bytes": len(compact_tools_json.encode("utf-8")),
        "tools_compact_o200k_tokens": len(enc.encode(compact_tools_json)),
        "tools_pretty_o200k_tokens": len(enc.encode(pretty_tools_json)),
        "result_compact_o200k_tokens": len(enc.encode(compact_result_json)),
    }


def probe_mcp_tool_session(enc: tiktoken.Encoding, tmpdir: Path) -> dict[str, Any]:
    fixture = str(FIXTURES_DIR / "upside_down_t.forma")
    out_3mf = str(tmpdir / "mcp_upside_down_t.3mf")
    out_hm = str(tmpdir / "mcp_upside_down_t_hm.png")

    proc = subprocess.Popen(
        [str(FORMA_PRINT_BIN), "--mcp"],
        cwd=str(REPO_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    calls: dict[str, Any] = {}
    try:
        _mcp_exchange(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "bench_efficiency", "version": "1.0"},
                },
            },
        )
        _mcp_notify(proc, "notifications/initialized")

        tool_requests = [
            (
                "print_check",
                2,
                {
                    "name": "print_check",
                    "arguments": {"input": fixture, "printer": "bambu_x1c", "heatmap_out": out_hm},
                },
            ),
            (
                "print_prep",
                3,
                {
                    "name": "print_prep",
                    "arguments": {"input": fixture, "printer": "bambu_x1c"},
                },
            ),
            (
                "print_export",
                4,
                {
                    "name": "print_export",
                    "arguments": {
                        "input": fixture,
                        "printer": "bambu_x1c",
                        "orient": True,
                        "out": out_3mf,
                    },
                },
            ),
            (
                "print_profiles",
                5,
                {
                    "name": "print_profiles",
                    "arguments": {},
                },
            ),
        ]

        for label, req_id, params in tool_requests:
            resp, dt_ms = _mcp_exchange(
                proc,
                {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": params},
            )
            res = resp["result"]
            assert res.get("isError") is False, f"MCP {label} returned error: {res}"
            text = res["content"][0]["text"]
            parsed = json.loads(text)
            calls[label] = {
                "latency_ms": round(dt_ms, 3),
                "is_error": res.get("isError", False),
                "response_bytes": len(text.encode("utf-8")),
                "response_o200k_tokens": len(enc.encode(text)),
                "summary": (
                    {
                        "printable": parsed.get("printable"),
                        "checks_failed": [
                            k for k, v in parsed.get("checks", {}).items() if v == "fail"
                        ],
                    }
                    if label == "print_check"
                    else (
                        {
                            "rotated_from_input": parsed.get("rotated_from_input"),
                            "candidates_evaluated": parsed.get("candidates_evaluated"),
                            "post_orient_printable": parsed.get("report", {}).get("printable"),
                        }
                        if label == "print_prep"
                        else (
                            {
                                "ok": parsed.get("ok"),
                                "bytes": parsed.get("bytes"),
                                "oriented": parsed.get("oriented"),
                            }
                            if label == "print_export"
                            else {
                                "printers": len(parsed.get("printers", [])),
                                "materials": len(parsed.get("materials", [])),
                                "heat_inserts": len(parsed.get("heat_inserts", [])),
                            }
                        )
                    )
                ),
            }
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=10)

    assert proc.returncode == 0
    assert Path(out_3mf).is_file() and Path(out_3mf).stat().st_size > 0
    assert Path(out_hm).is_file() and Path(out_hm).stat().st_size > 0
    assert calls["print_check"]["summary"]["printable"] is False
    assert calls["print_prep"]["summary"]["rotated_from_input"] is True
    assert calls["print_prep"]["summary"]["post_orient_printable"] is True
    assert calls["print_export"]["summary"]["ok"] is True
    assert calls["print_profiles"]["summary"]["printers"] == 18
    assert calls["print_profiles"]["summary"]["materials"] == 9
    assert calls["print_profiles"]["summary"]["heat_inserts"] == 6
    return calls


def inspect_3mf_archive(path: Path) -> dict[str, Any]:
    compressed_file_bytes = path.stat().st_size
    with zipfile.ZipFile(path, "r") as zf:
        infos = zf.infolist()
        uncompressed_payload_bytes = sum(i.file_size for i in infos)
        compressed_payload_bytes = sum(i.compress_size for i in infos)
        names = [i.filename for i in infos]
        model_xml = zf.read("3D/3dmodel.model").decode("utf-8")
        assert 'unit="millimeter"' in model_xml, f"3MF {path} missing unit='millimeter'"
        expected_entries = {
            "[Content_Types].xml",
            "_rels/.rels",
            "3D/3dmodel.model",
            "Metadata/model_settings.config",
            "Metadata/project_settings.config",
            "Metadata/plate_1.json",
            "Metadata/Slic3r_PE_model.config",
            "Metadata/plate_1.png",
        }
        assert expected_entries.issubset(set(names)), f"Missing 3MF entries in {names}"
        compress_types = sorted({i.compress_type for i in infos})
        assert zipfile.ZIP_DEFLATED in compress_types, f"Expected Deflate entries, got {compress_types}"

    deflate_ratio_vs_file = (
        round(uncompressed_payload_bytes / compressed_file_bytes, 3)
        if compressed_file_bytes > 0
        else 0.0
    )
    deflate_ratio_vs_payload = (
        round(uncompressed_payload_bytes / compressed_payload_bytes, 3)
        if compressed_payload_bytes > 0
        else 0.0
    )
    return {
        "entry_count": len(names),
        "entries": names,
        "file_bytes": compressed_file_bytes,
        "compressed_payload_bytes": compressed_payload_bytes,
        "uncompressed_payload_bytes": uncompressed_payload_bytes,
        "deflate_ratio_vs_file": deflate_ratio_vs_file,
        "deflate_ratio_vs_payload": deflate_ratio_vs_payload,
    }


def run_timed_cli(
    args: list[str],
    expected_rc: int,
    runs: int,
    warmup: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cmd = [str(FORMA_PRINT_BIN), *args]
    for _ in range(warmup):
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        if res.returncode != expected_rc:
            raise AssertionError(
                f"Warmup CLI {cmd} exited {res.returncode} (expected {expected_rc}); stderr={res.stderr}"
            )

    latencies: list[float] = []
    last_stdout = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if res.returncode != expected_rc:
            raise AssertionError(
                f"Timed CLI {cmd} exited {res.returncode} (expected {expected_rc}); stderr={res.stderr}"
            )
        latencies.append(dt_ms)
        last_stdout = res.stdout

    parsed = json.loads(last_stdout)
    return summarize_latencies(latencies), parsed


def summarize_checks(checks: dict[str, str]) -> dict[str, Any]:
    passed = [k for k, v in checks.items() if v == "pass"]
    warned = [k for k, v in checks.items() if v == "warn"]
    failed = [k for k, v in checks.items() if v == "fail"]
    skipped = [k for k, v in checks.items() if v == "skip"]
    return {
        "total": len(checks),
        "pass": len(passed),
        "warn": len(warned),
        "fail": len(failed),
        "skip": len(skipped),
        "failed_checks": failed,
        "warned_checks": warned,
    }


def benchmark_cli(runs: int, tmpdir: Path) -> dict[str, Any]:
    high_poly_orient_runs = max(1, min(runs, 5))
    benchmarks: list[dict[str, Any]] = []

    # 1. box_meters.forma check --heatmap
    box_hm = tmpdir / "box_meters_hm.png"
    timing, parsed = run_timed_cli(
        [
            "check",
            str(FIXTURES_DIR / "box_meters.forma"),
            "--printer",
            "bambu_x1c",
            "--heatmap",
            str(box_hm),
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["printable"] is True
    chk = summarize_checks(parsed["checks"])
    assert chk["pass"] == 9 and chk["fail"] == 0
    assert box_hm.is_file() and box_hm.stat().st_size > 0
    benchmarks.append(
        {
            "id": "box_meters_check_heatmap",
            "fixture": "tests/e2e/fixtures/box_meters.forma",
            "operation": "check --heatmap",
            "printer": "bambu_x1c",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "printable": parsed["printable"],
                "checks": chk,
                "volume_cm3": round(parsed["stats"]["volume_cm3"], 4),
                "faces": len(parsed.get("face_severities", [])),
                "heatmap_png_bytes": box_hm.stat().st_size,
            },
        }
    )

    # 2. upside_down_t.forma check (with & without heatmap), orient, export --orient (.3mf, .step)
    t_hm = tmpdir / "upside_down_t_hm.png"
    timing, parsed = run_timed_cli(
        [
            "check",
            str(FIXTURES_DIR / "upside_down_t.forma"),
            "--printer",
            "bambu_x1c",
            "--heatmap",
            str(t_hm),
            "--json",
        ],
        expected_rc=3,
        runs=runs,
    )
    assert parsed["printable"] is False
    chk = summarize_checks(parsed["checks"])
    assert chk["fail"] >= 1
    benchmarks.append(
        {
            "id": "upside_down_t_check_heatmap",
            "fixture": "tests/e2e/fixtures/upside_down_t.forma",
            "operation": "check --heatmap",
            "printer": "bambu_x1c",
            "expected_rc": 3,
            "timing": timing,
            "deterministic": {
                "printable": parsed["printable"],
                "checks": chk,
                "volume_cm3": round(parsed["stats"]["volume_cm3"], 4),
                "faces": len(parsed.get("face_severities", [])),
                "heatmap_png_bytes": t_hm.stat().st_size,
            },
        }
    )

    t_orient_out = tmpdir / "upside_down_t_oriented.stl"
    timing, parsed = run_timed_cli(
        [
            "orient",
            str(FIXTURES_DIR / "upside_down_t.forma"),
            "--printer",
            "bambu_x1c",
            "--out",
            str(t_orient_out),
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["rotated_from_input"] is True
    assert parsed["report"]["printable"] is True
    benchmarks.append(
        {
            "id": "upside_down_t_orient",
            "fixture": "tests/e2e/fixtures/upside_down_t.forma",
            "operation": "orient",
            "printer": "bambu_x1c",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "rotated_from_input": parsed["rotated_from_input"],
                "candidates_evaluated": parsed["candidates_evaluated"],
                "post_orient_printable": parsed["report"]["printable"],
                "post_orient_checks": summarize_checks(parsed["report"]["checks"]),
            },
        }
    )

    t_3mf = tmpdir / "upside_down_t.3mf"
    timing, parsed = run_timed_cli(
        [
            "export",
            str(FIXTURES_DIR / "upside_down_t.forma"),
            "--printer",
            "bambu_x1c",
            "--orient",
            "--out",
            str(t_3mf),
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["ok"] is True and parsed["oriented"] is True
    arch = inspect_3mf_archive(t_3mf)
    benchmarks.append(
        {
            "id": "upside_down_t_export_orient_3mf",
            "fixture": "tests/e2e/fixtures/upside_down_t.forma",
            "operation": "export --orient .3mf",
            "printer": "bambu_x1c",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "parts": parsed["parts"],
                "size_mm": [round(x, 3) for x in parsed["size_mm"]],
                "archive_3mf": arch,
            },
        }
    )

    t_step = tmpdir / "upside_down_t.step"
    timing, parsed = run_timed_cli(
        [
            "export",
            str(FIXTURES_DIR / "upside_down_t.forma"),
            "--printer",
            "bambu_x1c",
            "--orient",
            "--out",
            str(t_step),
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["ok"] is True
    assert "SI_UNIT(.MILLI.,.METRE.)" in t_step.read_text(encoding="utf-8")
    benchmarks.append(
        {
            "id": "upside_down_t_export_orient_step",
            "fixture": "tests/e2e/fixtures/upside_down_t.forma",
            "operation": "export --orient .step",
            "printer": "bambu_x1c",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "parts": parsed["parts"],
                "step_bytes": t_step.stat().st_size,
            },
        }
    )

    # 3. functional_bracket.forma check --heatmap
    fb_hm = tmpdir / "functional_bracket_hm.png"
    timing, parsed = run_timed_cli(
        [
            "check",
            str(FIXTURES_DIR / "functional_bracket.forma"),
            "--printer",
            "bambu_x1c",
            "--heatmap",
            str(fb_hm),
            "--json",
        ],
        expected_rc=3,
        runs=runs,
    )
    assert parsed["printable"] is False
    assert parsed["checks"]["overhangs"] == "fail"
    assert parsed["checks"]["wall_thickness"] == "fail"
    benchmarks.append(
        {
            "id": "functional_bracket_check_heatmap",
            "fixture": "tests/e2e/fixtures/functional_bracket.forma",
            "operation": "check --heatmap",
            "printer": "bambu_x1c",
            "expected_rc": 3,
            "timing": timing,
            "deterministic": {
                "printable": parsed["printable"],
                "checks": summarize_checks(parsed["checks"]),
                "volume_cm3": round(parsed["stats"]["volume_cm3"], 4),
                "faces": len(parsed.get("face_severities", [])),
                "heatmap_png_bytes": fb_hm.stat().st_size,
            },
        }
    )

    # 4. multi_color_ams.forma check --heatmap
    mc_hm = tmpdir / "multi_color_ams_hm.png"
    timing, parsed = run_timed_cli(
        [
            "check",
            str(FIXTURES_DIR / "multi_color_ams.forma"),
            "--printer",
            "bambu_x1c",
            "--heatmap",
            str(mc_hm),
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["printable"] is True
    assert parsed["ams_swaps"] == 2
    assert parsed["purge_grams"] > 0
    benchmarks.append(
        {
            "id": "multi_color_ams_check_heatmap",
            "fixture": "tests/e2e/fixtures/multi_color_ams.forma",
            "operation": "check --heatmap",
            "printer": "bambu_x1c",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "printable": parsed["printable"],
                "checks": summarize_checks(parsed["checks"]),
                "ams_swaps": parsed["ams_swaps"],
                "purge_grams": round(parsed["purge_grams"], 3),
                "volume_cm3": round(parsed["stats"]["volume_cm3"], 4),
                "faces": len(parsed.get("face_severities", [])),
                "heatmap_png_bytes": mc_hm.stat().st_size,
            },
        }
    )

    # 5. multi_color_enclosure.forma check, orient, export --orient .3mf & .step
    enc_hm = tmpdir / "multi_color_enclosure_hm.png"
    timing, parsed = run_timed_cli(
        [
            "check",
            str(FIXTURES_DIR / "multi_color_enclosure.forma"),
            "--printer",
            "bambu_p1s",
            "--heatmap",
            str(enc_hm),
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["printable"] is True
    benchmarks.append(
        {
            "id": "multi_color_enclosure_check_heatmap",
            "fixture": "tests/e2e/fixtures/multi_color_enclosure.forma",
            "operation": "check --heatmap",
            "printer": "bambu_p1s",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "printable": parsed["printable"],
                "checks": summarize_checks(parsed["checks"]),
                "ams_swaps": parsed["ams_swaps"],
                "purge_grams": round(parsed["purge_grams"], 3),
                "volume_cm3": round(parsed["stats"]["volume_cm3"], 4),
                "faces": len(parsed.get("face_severities", [])),
                "heatmap_png_bytes": enc_hm.stat().st_size,
            },
        }
    )

    timing, parsed = run_timed_cli(
        [
            "orient",
            str(FIXTURES_DIR / "multi_color_enclosure.forma"),
            "--printer",
            "bambu_p1s",
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["report"]["printable"] is True
    benchmarks.append(
        {
            "id": "multi_color_enclosure_orient",
            "fixture": "tests/e2e/fixtures/multi_color_enclosure.forma",
            "operation": "orient",
            "printer": "bambu_p1s",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "rotated_from_input": parsed["rotated_from_input"],
                "candidates_evaluated": parsed["candidates_evaluated"],
                "post_orient_printable": parsed["report"]["printable"],
            },
        }
    )

    enc_3mf = tmpdir / "multi_color_enclosure.3mf"
    timing, parsed = run_timed_cli(
        [
            "export",
            str(FIXTURES_DIR / "multi_color_enclosure.forma"),
            "--printer",
            "bambu_p1s",
            "--orient",
            "--out",
            str(enc_3mf),
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["ok"] is True and parsed["parts"] == 2
    arch = inspect_3mf_archive(enc_3mf)
    benchmarks.append(
        {
            "id": "multi_color_enclosure_export_orient_3mf",
            "fixture": "tests/e2e/fixtures/multi_color_enclosure.forma",
            "operation": "export --orient .3mf",
            "printer": "bambu_p1s",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "parts": parsed["parts"],
                "size_mm": [round(x, 3) for x in parsed["size_mm"]],
                "archive_3mf": arch,
            },
        }
    )

    enc_step = tmpdir / "multi_color_enclosure.step"
    timing, parsed = run_timed_cli(
        [
            "export",
            str(FIXTURES_DIR / "multi_color_enclosure.forma"),
            "--printer",
            "bambu_p1s",
            "--orient",
            "--out",
            str(enc_step),
            "--json",
        ],
        expected_rc=0,
        runs=runs,
    )
    assert parsed["ok"] is True and parsed["parts"] == 2
    benchmarks.append(
        {
            "id": "multi_color_enclosure_export_orient_step",
            "fixture": "tests/e2e/fixtures/multi_color_enclosure.forma",
            "operation": "export --orient .step",
            "printer": "bambu_p1s",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "parts": parsed["parts"],
                "step_bytes": enc_step.stat().st_size,
            },
        }
    )

    # 6. high_poly.forma check, orient, export .3mf & .step
    hp_hm = tmpdir / "high_poly_hm.png"
    timing, parsed = run_timed_cli(
        [
            "check",
            str(FIXTURES_DIR / "high_poly.forma"),
            "--printer",
            "bambu_x1c",
            "--heatmap",
            str(hp_hm),
            "--json",
        ],
        expected_rc=3,
        runs=high_poly_orient_runs,
    )
    assert parsed["printable"] is False
    benchmarks.append(
        {
            "id": "high_poly_check_heatmap",
            "fixture": "tests/e2e/fixtures/high_poly.forma",
            "operation": "check --heatmap",
            "printer": "bambu_x1c",
            "expected_rc": 3,
            "timing": timing,
            "deterministic": {
                "printable": parsed["printable"],
                "checks": summarize_checks(parsed["checks"]),
                "volume_cm3": round(parsed["stats"]["volume_cm3"], 4),
                "faces": len(parsed.get("face_severities", [])),
                "heatmap_png_bytes": hp_hm.stat().st_size,
            },
        }
    )

    hp_3mf = tmpdir / "high_poly.3mf"
    timing, parsed = run_timed_cli(
        [
            "orient",
            str(FIXTURES_DIR / "high_poly.forma"),
            "--printer",
            "bambu_x1c",
            "--json",
        ],
        expected_rc=0,
        runs=high_poly_orient_runs,
    )
    benchmarks.append(
        {
            "id": "high_poly_orient",
            "fixture": "tests/e2e/fixtures/high_poly.forma",
            "operation": "orient",
            "printer": "bambu_x1c",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "rotated_from_input": parsed["rotated_from_input"],
                "candidates_evaluated": parsed["candidates_evaluated"],
                "post_orient_printable": parsed["report"]["printable"],
            },
        }
    )

    timing, parsed = run_timed_cli(
        [
            "export",
            str(FIXTURES_DIR / "high_poly.forma"),
            "--printer",
            "bambu_x1c",
            "--out",
            str(hp_3mf),
            "--json",
        ],
        expected_rc=0,
        runs=high_poly_orient_runs,
    )
    assert parsed["ok"] is True
    arch = inspect_3mf_archive(hp_3mf)
    benchmarks.append(
        {
            "id": "high_poly_export_3mf",
            "fixture": "tests/e2e/fixtures/high_poly.forma",
            "operation": "export .3mf",
            "printer": "bambu_x1c",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "parts": parsed["parts"],
                "size_mm": [round(x, 3) for x in parsed["size_mm"]],
                "archive_3mf": arch,
            },
        }
    )

    hp_step = tmpdir / "high_poly.step"
    timing, parsed = run_timed_cli(
        [
            "export",
            str(FIXTURES_DIR / "high_poly.forma"),
            "--printer",
            "bambu_x1c",
            "--out",
            str(hp_step),
            "--json",
        ],
        expected_rc=0,
        runs=high_poly_orient_runs,
    )
    assert parsed["ok"] is True
    benchmarks.append(
        {
            "id": "high_poly_export_step",
            "fixture": "tests/e2e/fixtures/high_poly.forma",
            "operation": "export .step",
            "printer": "bambu_x1c",
            "expected_rc": 0,
            "timing": timing,
            "deterministic": {
                "parts": parsed["parts"],
                "step_bytes": hp_step.stat().st_size,
            },
        }
    )

    return {
        "fast_runs": runs,
        "high_poly_runs": high_poly_orient_runs,
        "warmup_runs": 1,
        "benchmarks": benchmarks,
    }


def extract_corpus_primary_urls() -> dict[str, Any]:
    software_urls: set[str] = set()
    mfr_urls: set[str] = set()
    paper_urls: set[str] = set()
    source_verified_true = 0
    total_records = 0

    for line in (CORPUS_DIR / "software.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        total_records += 1
        if rec.get("source_verified") is True:
            source_verified_true += 1
        for u in [rec.get("repo_or_primary_url"), *rec.get("source_urls", [])]:
            if is_valid_http_url(u):
                software_urls.add(u)

    for line in (CORPUS_DIR / "manufacturers.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        total_records += 1
        if rec.get("source_verified") is True:
            source_verified_true += 1
        tf = rec.get("troubleshooting_and_faults", {})
        candidates = [
            *rec.get("source_urls", []),
            *tf.get("official_kb_urls", []),
            *(fc.get("kb_url") for fc in tf.get("example_fault_codes", [])),
        ]
        for u in candidates:
            if is_valid_http_url(u):
                mfr_urls.add(u)

    for line in (CORPUS_DIR / "papers.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        total_records += 1
        if rec.get("source_verified") is True:
            source_verified_true += 1
        u = rec.get("url")
        if is_valid_http_url(u):
            paper_urls.add(u)

    union_urls = software_urls | mfr_urls | paper_urls
    assert source_verified_true == total_records, "All corpus records must have source_verified == true"
    return {
        "total_records": total_records,
        "source_verified_records": source_verified_true,
        "unique_urls_by_corpus": {
            "software": len(software_urls),
            "manufacturers": len(mfr_urls),
            "papers": len(paper_urls),
        },
        "unique_primary_source_urls_union": len(union_urls),
    }


def benchmark_rag(enc: tiktoken.Encoding, rag_runs: int) -> dict[str, Any]:
    raw_files = {
        "software_jsonl": CORPUS_DIR / "software.jsonl",
        "manufacturers_jsonl": CORPUS_DIR / "manufacturers.jsonl",
        "papers_jsonl": CORPUS_DIR / "papers.jsonl",
        "nurb_inspection_md": NURB_REPORT_PATH,
    }
    raw_stats: dict[str, Any] = {}
    total_raw_bytes = 0
    total_raw_o200k = 0
    for key, path in raw_files.items():
        text = path.read_text(encoding="utf-8")
        b = len(text.encode("utf-8"))
        tok = len(enc.encode(text))
        total_raw_bytes += b
        total_raw_o200k += tok
        raw_stats[key] = {"bytes": b, "o200k_tokens": tok}

    citations = extract_corpus_primary_urls()

    conn = sqlite3.connect(f"file:{RAG_DB_PATH}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT chunk_id, domain, entity_id, title, section, text, token_count, source_url "
            "FROM chunks ORDER BY rowid"
        ).fetchall()

        chunk_lookup: dict[str, dict[str, Any]] = {}
        domain_totals: dict[str, dict[str, int]] = {}
        db_text_o200k_total = 0
        db_emb_o200k_total = 0
        db_words_total = 0
        db_text_bytes_total = 0

        for chunk_id, domain, entity_id, title, section, text, word_count, source_url in rows:
            emb_text = build_rag.format_embedding_ready_text(domain, entity_id, section, title, text)
            text_tok = len(enc.encode(text))
            emb_tok = len(enc.encode(emb_text))
            text_bytes = len(text.encode("utf-8"))

            chunk_lookup[chunk_id] = {
                "text_o200k": text_tok,
                "emb_o200k": emb_tok,
                "words": int(word_count),
                "source_url": source_url,
            }
            db_text_o200k_total += text_tok
            db_emb_o200k_total += emb_tok
            db_words_total += int(word_count)
            db_text_bytes_total += text_bytes

            d = domain_totals.setdefault(
                domain,
                {"chunks": 0, "text_bytes": 0, "lexical_words": 0, "text_o200k": 0, "emb_o200k": 0},
            )
            d["chunks"] += 1
            d["text_bytes"] += text_bytes
            d["lexical_words"] += int(word_count)
            d["text_o200k"] += text_tok
            d["emb_o200k"] += emb_tok

        # Warmup pass across the 18 queries so page cache is warm before timed passes.
        for q in RAG_QUERY_SUITE:
            query_rag.query_kb(db_path=RAG_DB_PATH, conn=conn, top_k=5, **q["kwargs"])

        by_top_k: dict[str, Any] = {}
        trace_k5: list[dict[str, Any]] = []

        for k in (3, 5, 10):
            latencies_ms: list[float] = []
            relevant_any_hits = 0
            rank1_hits = 0
            text_tokens_per_query: list[int] = []
            emb_tokens_per_query: list[int] = []
            resp_tokens_per_query: list[int] = []
            unique_urls: set[str] = set()

            for run_idx in range(rag_runs):
                for q in RAG_QUERY_SUITE:
                    res = query_rag.query_kb(db_path=RAG_DB_PATH, conn=conn, top_k=k, **q["kwargs"])
                    latencies_ms.append(float(res["latency_ms"]))
                    if run_idx == 0:
                        hits = res["results"]
                        entities = [h["entity_id"] for h in hits]
                        assert hits, f"Query {q['id']} (k={k}) returned 0 hits"
                        for h in hits:
                            assert is_valid_http_url(h.get("source_url", "")), (
                                f"Invalid source_url in {q['id']}: {h.get('source_url')!r}"
                            )
                            unique_urls.add(h["source_url"])

                        if set(entities) & q["expect_any"]:
                            relevant_any_hits += 1
                        if entities[0] == q["expect_rank1"]:
                            rank1_hits += 1

                        q_text_tok = sum(chunk_lookup[h["chunk_id"]]["text_o200k"] for h in hits)
                        q_emb_tok = sum(chunk_lookup[h["chunk_id"]]["emb_o200k"] for h in hits)
                        resp_json = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
                        q_resp_tok = len(enc.encode(resp_json))

                        text_tokens_per_query.append(q_text_tok)
                        emb_tokens_per_query.append(q_emb_tok)
                        resp_tokens_per_query.append(q_resp_tok)

                        if k == 5:
                            trace_k5.append(
                                {
                                    "id": q["id"],
                                    "domain": q["kwargs"].get("domain") or "filtered",
                                    "rank1_entity": entities[0],
                                    "expected_rank1": q["expect_rank1"],
                                    "hit_count": len(hits),
                                    "latency_ms": round(float(res["latency_ms"]), 3),
                                    "retrieved_text_o200k": q_text_tok,
                                    "retrieved_emb_o200k": q_emb_tok,
                                    "response_json_o200k": q_resp_tok,
                                }
                            )

            assert relevant_any_hits == len(RAG_QUERY_SUITE), (
                f"k={k}: relevant_any_hits={relevant_any_hits}/{len(RAG_QUERY_SUITE)}"
            )
            assert rank1_hits == len(RAG_QUERY_SUITE), (
                f"k={k}: rank1_hits={rank1_hits}/{len(RAG_QUERY_SUITE)}"
            )

            timing = summarize_latencies(latencies_ms)
            assert timing["p95_ms"] < 100.0, f"k={k}: p95_ms={timing['p95_ms']} >= 100.0"

            mean_text = round(sum(text_tokens_per_query) / len(text_tokens_per_query), 2)
            mean_emb = round(sum(emb_tokens_per_query) / len(emb_tokens_per_query), 2)
            mean_resp = round(sum(resp_tokens_per_query) / len(resp_tokens_per_query), 2)

            by_top_k[str(k)] = {
                "queries_total": len(RAG_QUERY_SUITE),
                "timed_query_execs": len(latencies_ms),
                "relevant_any_hits": relevant_any_hits,
                "rank1_hits": rank1_hits,
                "timing": timing,
                "mean_retrieved_text_o200k_tokens": mean_text,
                "mean_retrieved_embedding_ready_o200k_tokens": mean_emb,
                "mean_query_kb_json_o200k_tokens": mean_resp,
                "compression_ratio_vs_raw_corpus": round(total_raw_o200k / mean_text, 2),
                "compression_ratio_vs_db_text": round(db_text_o200k_total / mean_text, 2),
                "compression_ratio_vs_db_embedding_ready": round(db_emb_o200k_total / mean_emb, 2),
                "unique_primary_source_urls": len(unique_urls),
            }
    finally:
        conn.close()

    # Cold-open SQLite connection probe (conn=None) on 4 representative domains.
    cold_samples_ms: list[float] = []
    for idx in (0, 3, 5, 13):
        q = RAG_QUERY_SUITE[idx]
        res = query_rag.query_kb(db_path=RAG_DB_PATH, conn=None, top_k=5, **q["kwargs"])
        cold_samples_ms.append(round(float(res["latency_ms"]), 3))

    return {
        "corpus_totals": {
            "raw_files": raw_stats,
            "total_raw_bytes": total_raw_bytes,
            "total_raw_o200k_tokens": total_raw_o200k,
            "db_size_bytes": RAG_DB_PATH.stat().st_size,
            "total_chunks": len(rows),
            "db_text_bytes": db_text_bytes_total,
            "db_lexical_words": db_words_total,
            "db_text_o200k_tokens": db_text_o200k_total,
            "db_embedding_ready_o200k_tokens": db_emb_o200k_total,
            "by_domain": domain_totals,
            "citations": citations,
        },
        "rag_runs_per_k": rag_runs,
        "by_top_k": by_top_k,
        "cold_open_samples_ms": cold_samples_ms,
        "trace_top_k_5": trace_k5,
    }


def get_published_baselines() -> dict[str, Any]:
    """Published empirical baselines from repository docs/ and research/reports/ (never live Fable runs)."""
    return {
        "source_type": "published_repo_baseline",
        "note": "Reference telemetry cited verbatim from repository documents; no live external LLM API runs executed here.",
        "nurb_and_nurb_benchmarks": {
            "source": "research/reports/nurb_inspection.md:16-31,102-115,126-130",
            "occt_cold_import_s": 45.0,
            "warm_rebuild_ms_range": [30.0, 400.0],
            "mcp_2_2_0_python_deps": 27,
            "mcp_2_2_0_venv_mb": 27.0,
            "mcp_max_chars_cap": 149000,
            "claude_fable_5_telemetry": [
                {"task": "bit_block", "effort": "medium", "score": 1.000, "pass_at_1": 1.00, "tokens": 3204, "cost_usd": 0.95, "wall_time_s": 139},
                {"task": "bit_block", "effort": "high", "score": 1.000, "tokens": 9028, "cost_usd": 1.92, "wall_time_s": 219},
                {"task": "bundle_holder", "effort": "medium", "score": 1.000, "tokens": 8667, "cost_usd": 1.47, "wall_time_s": 253},
                {"task": "bundle_holder", "effort": "high", "score": 1.000, "tokens": 36715, "cost_usd": 4.84, "wall_time_s": 652},
            ],
            "other_frontier_models_bundle_holder_high": [
                {"model": "claude-opus-5", "tokens": 66870, "cost_usd": 4.02, "wall_time_s": 1140},
                {"model": "gpt-5.6-sol", "tokens": 593633, "cost_usd": 2.53, "wall_time_s": 331},
            ],
        },
        "forma_vs_blender_cad_benchmarks": {
            "phase1_baseline_report": {
                "source": "docs/PHASE1_BASELINE_REPORT.md:17-45",
                "bpy_silent_non_manifold_exit_0_count": 5,
                "repair_loop_token_range": [2932, 11678],
                "hy4_flash_bpy_pass_at_3": "5/12",
            },
            "phase2_language_ablation": {
                "source": "docs/PHASE2_LANGUAGE_ABLATION.md:24-28,53-57",
                "trials_per_condition": 48,
                "bpy_pass_at_1_pct": 68.8,
                "forma_pipe_pass_at_1_pct": 81.2,
                "bpy_pass_at_3_pct": 85.4,
                "forma_pipe_pass_at_3_pct": 97.9,
                "api_token_reduction_x": 2.48,
                "completion_token_reduction_x": 4.85,
                "median_code_token_reduction_x": 5.60,
                "bpy_median_latency_ms": 1306.8,
                "forma_pipe_median_latency_ms": 25.9,
                "latency_speedup_x": 50.4,
            },
            "extended_benchmark_report": {
                "source": "docs/EXTENDED_BENCHMARK_REPORT.md:26,44-47,72-74",
                "total_paired_matrix_trials": 254,
                "models_count": 12,
                "labs_count": 10,
                "forma_pipe_low_medium_pass_at_3": "48/48 (100%)",
                "forma_pipe_low_medium_usd": [0.132, 0.202],
                "bpy_low_medium_high_pass_at_3": "20/24 (83.3%)",
                "bpy_high_usd": 1.285,
            },
            "verification_report": {
                "source": "docs/VERIFICATION_REPORT.md:26-42",
                "canonical_gate": "12/12 PASS",
                "forma_median_cold_eval_export_ms": 18.83,
                "blender_cold_eval_export_ms": 947.5,
                "forma_peak_rss_mb": 2.16,
                "blender_peak_rss_mb": 223.0,
            },
            "autoresearch_hillclimb": {
                "source": "docs/AUTORESEARCH_HILLCLIMB.md:29,98,120",
                "render_4view_png_ms": 3.92,
                "png_deflate_compression_vs_stored_x": 37.5,
                "full_8_pipeline_suite_ms": 27.20,
                "fuzzer_11000_ops_s": 2.46,
            },
        },
    }


def run_benchmark(runs: int, rag_runs: int) -> dict[str, Any]:
    missing = check_required_files()
    if missing:
        raise FileNotFoundError(f"Missing required benchmark artifacts: {missing}")

    enc = tiktoken.get_encoding("o200k_base")
    t0 = time.perf_counter()

    artifacts = measure_artifacts(enc)
    core_mcp = probe_mcp_server(
        [str(FORMA_MCP_BIN)],
        enc,
        ["eval", "inspect", "tx", "export"],
    )
    print_mcp = probe_mcp_server(
        [str(FORMA_PRINT_BIN), "--mcp"],
        enc,
        ["print_check", "print_prep", "print_export", "print_profiles"],
    )

    with tempfile.TemporaryDirectory(prefix="forma_print_bench_") as tmp_str:
        tmpdir = Path(tmp_str)
        mcp_session = probe_mcp_tool_session(enc, tmpdir)
        cli_bench = benchmark_cli(runs=runs, tmpdir=tmpdir)

    rag_bench = benchmark_rag(enc=enc, rag_runs=rag_runs)
    total_duration_s = round(time.perf_counter() - t0, 3)

    return {
        "schema_version": "1.0.0",
        "repo_root": str(REPO_ROOT),
        "tokenizer": "o200k_base",
        "total_benchmark_duration_s": total_duration_s,
        "artifacts": artifacts,
        "mcp": {
            "core_forma_mcp": core_mcp,
            "opt_in_forma_print_mcp": print_mcp,
            "combined_tools_compact_o200k_tokens": (
                core_mcp["tools_compact_o200k_tokens"] + print_mcp["tools_compact_o200k_tokens"]
            ),
            "live_session_upside_down_t": mcp_session,
        },
        "cli_benchmarks": cli_bench,
        "rag_benchmarks": rag_bench,
        "published_baselines": get_published_baselines(),
    }


def print_human_summary(report: dict[str, Any]) -> None:
    b = report["artifacts"]["bytes"]
    d = report["artifacts"]["derived"]
    mcp = report["mcp"]
    core_m = mcp["core_forma_mcp"]
    print_m = mcp["opt_in_forma_print_mcp"]
    rag_t = report["rag_benchmarks"]["corpus_totals"]

    print("=== Forma + forma-print + RAG Efficiency Benchmark ===")
    print(f"Duration: {report['total_benchmark_duration_s']} s | Tokenizer: {report['tokenizer']}")
    print("\n[1] Binary & KB Footprints")
    print(f"  forma:       {b['forma']:,} B ({d['forma_mb']} MB)")
    print(f"  forma-mcp:   {b['forma_mcp']:,} B ({d['forma_mcp_mb']} MB)")
    print(f"  forma-print: {b['forma_print']:,} B ({d['forma_print_mb']} MB, excluded from default-members)")
    print(f"  forma.wasm:  {b['forma_wasm']:,} B ({d['forma_wasm_kb']} KB)")
    print(
        f"  RAG SQLite:  {b['rag_sqlite']:,} B ({d['rag_sqlite_mib']} MiB, "
        f"{rag_t['total_chunks']} chunks, {rag_t['citations']['unique_primary_source_urls_union']} unique URLs)"
    )

    print("\n[2] MCP Schema & Tool-Call Tokens (o200k_base)")
    print(
        f"  core forma-mcp:        {core_m['tool_count']} tools | "
        f"{core_m['tools_compact_o200k_tokens']} tok (<800) | handshake {core_m['handshake_total_ms']} ms"
    )
    print(
        f"  opt-in forma-print:    {print_m['tool_count']} tools | "
        f"{print_m['tools_compact_o200k_tokens']} tok | handshake {print_m['handshake_total_ms']} ms"
    )
    print(f"  combined schema total: {mcp['combined_tools_compact_o200k_tokens']} o200k tokens")
    sess = mcp["live_session_upside_down_t"]
    for name in ("print_check", "print_prep", "print_export", "print_profiles"):
        c = sess[name]
        print(f"  MCP {name:14s}: {c['latency_ms']:6.2f} ms | {c['response_o200k_tokens']:5d} tok | {c['response_bytes']:,} B")

    print("\n[3] Deterministic CLI Benchmarks (p50 / p95 ms)")
    for item in report["cli_benchmarks"]["benchmarks"]:
        t = item["timing"]
        det = item["deterministic"]
        extra = ""
        if "archive_3mf" in det:
            a = det["archive_3mf"]
            extra = (
                f" | 3MF={a['file_bytes']:,}B (raw={a['uncompressed_payload_bytes']:,}B, "
                f"{a['deflate_ratio_vs_file']}x Deflate, {a['entry_count']} entries)"
            )
        elif "step_bytes" in det:
            extra = f" | STEP={det['step_bytes']:,}B"
        elif "heatmap_png_bytes" in det:
            extra = f" | HM={det['heatmap_png_bytes']:,}B | rc={item['expected_rc']}"
        elif "candidates_evaluated" in det:
            extra = f" | cands={det['candidates_evaluated']} | rotated={det['rotated_from_input']}"
        print(
            f"  {item['id']:40s} p50={t['p50_ms']:7.2f} ms  p95={t['p95_ms']:7.2f} ms{extra}"
        )

    print("\n[4] RAG KB Benchmarks (18 queries, o200k_base)")
    print(
        f"  Raw corpus+report: {rag_t['total_raw_o200k_tokens']:,} o200k tok | "
        f"DB chunks.text: {rag_t['db_text_o200k_tokens']:,} tok | "
        f"DB embedding_ready: {rag_t['db_embedding_ready_o200k_tokens']:,} tok"
    )
    for k_str, stats in report["rag_benchmarks"]["by_top_k"].items():
        t = stats["timing"]
        print(
            f"  top_k={k_str:2s}: rank1={stats['rank1_hits']}/{stats['queries_total']} "
            f"| p50={t['p50_ms']:5.2f} ms p95={t['p95_ms']:5.2f} ms "
            f"| mean_text={stats['mean_retrieved_text_o200k_tokens']:7.1f} tok "
            f"({stats['compression_ratio_vs_raw_corpus']}x vs raw) "
            f"| urls={stats['unique_primary_source_urls']}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible efficiency benchmark for Forma + RAG KB + forma-print."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON only to stdout.")
    parser.add_argument("--runs", type=int, default=15, help="Timed CLI runs per fast fixture (default: 15).")
    parser.add_argument("--rag-runs", type=int, default=3, help="Timed passes across 18 RAG queries (default: 3).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.runs < 1 or args.rag_runs < 1:
        print("ERR: --runs and --rag-runs must be >= 1", file=sys.stderr)
        return 2
    try:
        report = run_benchmark(runs=args.runs, rag_runs=args.rag_runs)
    except Exception as exc:  # noqa: BLE001
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"BENCHMARK FAILED: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print_human_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
