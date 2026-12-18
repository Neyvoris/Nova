"""Tier 4 E2E Tests: Stress, Scale, Determinism, Real-World & Zero-Bloat Scenarios (12 tests)."""

from __future__ import annotations

import json
import math
import pathlib
import re
import shutil
import sqlite3
import sys
import time
from typing import Any

import helpers as h

_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_ARXIV_RE = re.compile(r"^(?:arXiv:)?\d{4}\.\d{4,5}(?:v\d+)?$", re.IGNORECASE)


def _find_empty_trimmed_strings(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        if obj.strip() == "":
            hits.append(path)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_empty_trimmed_strings(item, f"{path}[{idx}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(_find_empty_trimmed_strings(v, f"{path}.{k}"))
    return hits


def _assert_unique_items(items: Any, context: str) -> None:
    assert isinstance(items, list), f"{context}: expected list, got {type(items).__name__}"
    canonical = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in items]
    assert len(canonical) == len(set(canonical)), f"{context}: duplicate items violate uniqueItems: {items!r}"


def _canonical_bench_json(doc: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(doc))
    out.pop("total_benchmark_duration_s", None)
    mcp = out.get("mcp", {})
    for srv_key in ("core_forma_mcp", "opt_in_forma_print_mcp"):
        srv = mcp.get(srv_key, {})
        for k in ("initialize_ms", "tools_list_ms", "handshake_total_ms"):
            srv.pop(k, None)
    sess = mcp.get("live_session_upside_down_t", {})
    for tool_name, entry in sess.items():
        if isinstance(entry, dict):
            entry.pop("latency_ms", None)
            if tool_name in ("print_check", "print_export"):
                entry.pop("response_o200k_tokens", None)
    for item in out.get("cli_benchmarks", {}).get("benchmarks", []):
        if isinstance(item, dict):
            item.pop("timing", None)
    rag = out.get("rag_benchmarks", {})
    rag.pop("cold_open_samples_ms", None)
    for k_stats in rag.get("by_top_k", {}).values():
        if isinstance(k_stats, dict):
            k_stats.pop("timing", None)
    for tr in rag.get("trace_top_k_5", []):
        if isinstance(tr, dict):
            tr.pop("latency_ms", None)
    return out


@h.test_case(id="T4-01", tier=4, feature_id="#2", title="Full software.jsonl & nurb inspection validation under time bound", requires=("research",))
def t4_01() -> None:
    t0 = time.monotonic()
    schema = json.loads(h.require_research_file("schemas/software.schema.json").read_text(encoding="utf-8"))
    recs = h.load_jsonl(h.require_research_file("corpus/software.jsonl"))
    nurb_report_path = h.require_research_file("reports/nurb_inspection.md")
    assert len(recs) >= 59, f"Expected >= 59 software records, got {len(recs)}"

    seen_ids: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(recs):
        errs = h.validate_json_schema_subset(rec, schema)
        assert not errs, f"software.jsonl #{idx} schema error: {errs}"
        rid = rec["id"]
        assert rid not in seen_ids, f"Duplicate software id {rid!r}"
        seen_ids.add(rid)
        by_id[rid] = rec
        assert rec.get("source_verified") is True, f"software.jsonl #{idx} ({rid}) source_verified is not True"
        empty_strs = _find_empty_trimmed_strings(rec)
        assert not empty_strs, f"software.jsonl #{idx} ({rid}) empty trimmed strings at {empty_strs}"
        _assert_unique_items(rec["source_urls"], f"software[{idx}].source_urls")
        primary_url = rec["repo_or_primary_url"]
        assert not any(ch.isspace() for ch in primary_url) and h.is_valid_http_url(primary_url), (
            f"software.jsonl #{idx} ({rid}) invalid repo_or_primary_url: {primary_url!r}"
        )
        assert all(
            not any(ch.isspace() for ch in u) and h.is_valid_http_url(u)
            for u in rec["source_urls"]
        ), (
            f"software.jsonl #{idx} ({rid}) invalid source_urls: {rec['source_urls']!r}"
        )

    assert "nurb" in by_id, "Missing 'nurb' entry in software.jsonl"
    assert by_id["nurb"]["category"] == "modern_agentic_cad"
    assert by_id["nurb"]["repo_or_primary_url"] == "https://github.com/Shpigford/nurb"

    nurb_text = nurb_report_path.read_text(encoding="utf-8")
    assert len(nurb_text.strip()) >= 5000, f"nurb_inspection.md unexpectedly short: {len(nurb_text)} chars"
    for marker in ("https://github.com/Shpigford/nurb", "checks.py", "printers.toml", "build123d"):
        assert marker in nurb_text, f"nurb_inspection.md missing required marker {marker!r}"

    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"Software corpus validation took too long: {elapsed:.2f}s"


@h.test_case(id="T4-02", tier=4, feature_id="#8", title="100% schema, uniqueItems, DOI/arXiv & URL integrity check across manufacturers & papers", requires=("research",))
def t4_02() -> None:
    m_schema = json.loads(h.require_research_file("schemas/manufacturers.schema.json").read_text(encoding="utf-8"))
    p_schema = json.loads(h.require_research_file("schemas/papers.schema.json").read_text(encoding="utf-8"))
    mans = h.load_jsonl(h.require_research_file("corpus/manufacturers.jsonl"))
    papers = h.load_jsonl(h.require_research_file("corpus/papers.jsonl"))
    assert len(mans) >= 22, f"Expected >= 22 manufacturers, got {len(mans)}"
    assert len(papers) >= 49, f"Expected >= 49 papers, got {len(papers)}"

    seen_ids: set[str] = set()
    for idx, rec in enumerate(mans):
        errs = h.validate_json_schema_subset(rec, m_schema)
        assert not errs, f"Manufacturer #{idx} failed schema: {errs}"
        rid = rec["id"]
        assert rid not in seen_ids, f"Duplicate manufacturer id {rid!r}"
        seen_ids.add(rid)
        assert rec.get("source_verified") is True, f"Manufacturer #{idx} ({rid}) source_verified is not True"
        empty_strs = _find_empty_trimmed_strings(rec)
        assert not empty_strs, f"Manufacturer #{idx} ({rid}) empty trimmed strings at {empty_strs}"
        _assert_unique_items(rec["technologies"], f"manufacturer[{idx}].technologies")
        _assert_unique_items(rec["representative_models"], f"manufacturer[{idx}].representative_models")
        _assert_unique_items(rec["source_urls"], f"manufacturer[{idx}].source_urls")
        _assert_unique_items(
            rec["troubleshooting_and_faults"]["official_kb_urls"],
            f"manufacturer[{idx}].troubleshooting_and_faults.official_kb_urls",
        )
        urls = h.extract_urls_from_record(rec)
        assert urls and all(h.is_valid_http_url(u) for u in urls), (
            f"Manufacturer #{idx} ({rid}) invalid URLs: {urls!r}"
        )
        mfr_urls = (
            list(rec["source_urls"])
            + list(rec["troubleshooting_and_faults"]["official_kb_urls"])
            + [fc["kb_url"] for fc in rec["troubleshooting_and_faults"]["example_fault_codes"]]
        )
        assert mfr_urls and all(
            not any(ch.isspace() for ch in u) and h.is_valid_http_url(u) for u in mfr_urls
        ), f"Manufacturer #{idx} ({rid}) invalid URL fields: {mfr_urls!r}"

    for idx, rec in enumerate(papers):
        errs = h.validate_json_schema_subset(rec, p_schema)
        assert not errs, f"Paper #{idx} failed schema: {errs}"
        rid = rec["id"]
        assert rid not in seen_ids, f"Duplicate/colliding paper id {rid!r}"
        seen_ids.add(rid)
        assert rec.get("source_verified") is True, f"Paper #{idx} ({rid}) source_verified is not True"
        empty_strs = _find_empty_trimmed_strings(rec)
        assert not empty_strs, f"Paper #{idx} ({rid}) empty trimmed strings at {empty_strs}"
        paper_url = str(rec.get("url", ""))
        assert not any(ch.isspace() for ch in paper_url) and h.is_valid_http_url(paper_url), (
            f"Paper #{idx} ({rid}) invalid url: {paper_url!r}"
        )
        cite = str(rec.get("doi_or_arxiv_id", ""))
        assert _DOI_RE.match(cite) or _ARXIV_RE.match(cite), f"Paper #{idx} ({rid}) invalid DOI/arXiv id: {cite!r}"
        clean_cite = cite.replace("arXiv:", "").replace("arxiv:", "").lower()
        assert clean_cite in paper_url.lower(), f"Paper #{idx} ({rid}) url {paper_url!r} missing citation {cite!r}"


@h.test_case(id="T4-03", tier=4, feature_id="#10", title="RAG CLI --json validation, 20-query p95 < 100 ms & SQLite DB bloat/isolation check", requires=("research",))
def t4_03() -> None:
    db = h.require_research_file("rag/forma_print_kb.sqlite")
    assert db.stat().st_size < 2 * 1024 * 1024, f"RAG DB exceeds 2 MiB cap: {db.stat().st_size} bytes"
    script = h.require_research_file("rag/query_rag.py")

    cli_cases = (
        ("OrcaSlicer 3MF model_settings.config", "software", "orcaslicer"),
        ("Bambu Lab MQTTS FTPS LAN mode", "manufacturer", "bambu_lab"),
        ("bridging steady scaffoldings overhang", "paper", "dumas-2014-bridging-the-gap"),
        ("Shpigford nurb build123d checks.py probe.py", "report", "nurb_inspection"),
    )
    for q_text, exp_domain, exp_eid in cli_cases:
        proc = h.run_cmd(
            ["python3", str(script), "--query", q_text, "--domain", exp_domain, "--top-k", "5", "--json"]
        )
        assert proc.returncode == 0, f"query_rag.py CLI failed on {q_text!r}: {proc.stderr}"
        payload = json.loads(proc.stdout)
        results = payload.get("results")
        assert isinstance(results, list) and 1 <= len(results) <= 5, f"Unexpected CLI results for {q_text!r}: {payload}"
        for hit in results:
            assert isinstance(hit.get("chunk_id"), str) and hit["chunk_id"].strip()
            assert hit.get("domain") == exp_domain
            assert float(hit.get("score", 0.0)) > 0.0
            assert h.is_valid_http_url(str(hit.get("source_url", "")))
            assert isinstance(hit.get("snippet"), str) and hit["snippet"].strip()
        assert exp_eid in {r["entity_id"] for r in results}, (
            f"CLI query {q_text!r} missed {exp_eid!r}: {[r['entity_id'] for r in results]}"
        )

    if str(h.REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(h.REPO_ROOT))
    from research.rag import query_rag

    queries_20 = (
        ("OrcaSlicer 3MF model_settings.config", "software", "orcaslicer"),
        ("PrusaSlicer Slic3r_PE_model.config", "software", "prusaslicer"),
        ("Manifold watertight boolean mesh", "software", "manifold"),
        ("UVtools floating islands suction cups", "software", "uvtools"),
        ("Moonraker upload klippy_uds 7125", "software", "moonraker"),
        ("Bambu Lab MQTTS FTPS LAN mode", "manufacturer", "bambu_lab"),
        ("PrusaLink HTTP REST API #31208", "manufacturer", "prusa_research"),
        ("Voron Tap ADXL345 Moonraker", "manufacturer", "voron_design"),
        ("Creality K2 Plus Moonraker CFS", "manufacturer", "creality"),
        ("Elegoo SDCP v3.0 Saturn 4 Ultra", "manufacturer", "elegoo"),
        ("Formlabs Form 4 Fuse 1+ SLS", "manufacturer", "formlabs"),
        ("Sovol eddy current probe LDC1612", "manufacturer", "sovol"),
        ("Make It Stand static equilibrium CoM", "paper", "prevost-2013-make-it-stand"),
        ("bridging steady scaffoldings overhang", "paper", "dumas-2014-bridging-the-gap"),
        ("Clever Support tree support overhang", "paper", "vanek-2014-clever-support"),
        ("Chopper partitioning interlocking parts", "paper", "luo-2012-chopper"),
        ("support-free hollowing contour offsetting", "paper", "wang-2017-support-free-hollowing"),
        ("powder removal passageway SLS voids", "paper", "liu-2022-powder-removal-passageway"),
        ("Shpigford nurb build123d checks.py probe.py", "report", "nurb_inspection"),
        ("nurb printers.toml OCCT cold start", "report", "nurb_inspection"),
    )

    latencies_ms: list[float] = []
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        chunks_cnt = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        fts_cnt = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        assert chunks_cnt == fts_cnt >= 400, f"Unexpected chunk counts: chunks={chunks_cnt}, fts={fts_cnt}"
        query_rag.query_kb("warmup query", db_path=db, conn=conn, top_k=1)

        for q_text, exp_domain, exp_eid in queries_20:
            res = query_rag.query_kb(q_text, db_path=db, conn=conn, domain=exp_domain, top_k=5)
            hits = res.get("results", [])
            assert isinstance(hits, list) and 1 <= len(hits) <= 5, f"Unexpected hits for {q_text!r}: {res}"
            for hit in hits:
                assert hit.get("domain") == exp_domain
                assert float(hit.get("score", 0.0)) > 0.0
                assert h.is_valid_http_url(str(hit.get("source_url", "")))
            hit_eids = [hit["entity_id"] for hit in hits]
            assert exp_eid in hit_eids and hit_eids[0] == exp_eid, (
                f"Expected rank-1 {exp_eid!r} for {q_text!r}, got {hit_eids}"
            )
            latencies_ms.append(float(res["latency_ms"]))
    finally:
        conn.close()

    sorted_lats = sorted(latencies_ms)
    p95_ms = sorted_lats[max(0, math.ceil(0.95 * len(sorted_lats)) - 1)]
    assert p95_ms < 100.0, f"In-process 20-query p95 latency {p95_ms:.2f} ms >= 100.0 ms (samples={sorted_lats})"

    with h.temp_dir() as td:
        zero_db = pathlib.Path(td) / "zero_rows.sqlite"
        shutil.copy2(db, zero_db)
        zconn = sqlite3.connect(str(zero_db))
        try:
            zconn.execute("DELETE FROM chunks")
            zconn.execute("DELETE FROM chunks_fts")
            zconn.commit()
        finally:
            zconn.close()
        zero_res = query_rag.query_kb("OrcaSlicer 3MF", db_path=zero_db, domain="software", top_k=5)
        assert zero_res["total_candidates"] == 0 and zero_res["results"] == [], (
            f"Expected empty results on zero-row DB, got {zero_res}"
        )


@h.test_case(id="T4-04", tier=4, feature_id="#12", title="Efficiency benchmark JSON reproducibility & invariant verification", requires=("research", "forma_print"))
def t4_04() -> None:
    bench = h.require_research_file("scripts/bench_efficiency.py")
    t0 = time.monotonic()
    p1 = h.run_cmd(["python3", str(bench), "--runs", "3", "--rag-runs", "3", "--json"], timeout=120.0)
    p2 = h.run_cmd(["python3", str(bench), "--runs", "3", "--rag-runs", "3", "--json"], timeout=120.0)
    assert p1.returncode == 0, f"bench_efficiency.py run 1 failed: {p1.stderr}"
    assert p2.returncode == 0, f"bench_efficiency.py run 2 failed: {p2.stderr}"
    assert (time.monotonic() - t0) < 120.0, "Dual bench_efficiency.py runs exceeded 120s"

    d1 = json.loads(p1.stdout)
    d2 = json.loads(p2.stdout)
    c1 = _canonical_bench_json(d1)
    c2 = _canonical_bench_json(d2)
    assert c1 == c2, "Canonicalized bench_efficiency.py JSON drifted across repeated runs"

    assert d1["artifacts"]["workspace_isolation"] == {
        "forma_print_excluded_from_default_members": True,
        "research_excluded_from_npm_files": True,
        "forma_print_excluded_from_npm_files": True,
    }
    core_mcp = d1["mcp"]["core_forma_mcp"]
    print_mcp = d1["mcp"]["opt_in_forma_print_mcp"]
    assert core_mcp["tools"] == ["eval", "inspect", "tx", "export"]
    assert 0 < core_mcp["tools_compact_o200k_tokens"] < 800
    assert print_mcp["tools"] == ["print_check", "print_prep", "print_export", "print_profiles"]
    assert 0 < print_mcp["tools_compact_o200k_tokens"] < 450
    assert len(d1["cli_benchmarks"]["benchmarks"]) >= 15

    for k in ("3", "5", "10"):
        by_k_1 = d1["rag_benchmarks"]["by_top_k"][k]
        by_k_2 = d2["rag_benchmarks"]["by_top_k"][k]
        assert by_k_1["queries_total"] == 18
        assert by_k_1["rank1_hits"] == 18
        assert by_k_1["relevant_any_hits"] == 18
        assert by_k_1["compression_ratio_vs_raw_corpus"] > 1.0
        assert by_k_1["timing"]["p95_ms"] < 100.0
        assert by_k_2["timing"]["p95_ms"] < 100.0


@h.test_case(id="T4-05", tier=4, feature_id="#13", title="Dual MCP token-budget, tool list, release/WASM baseline parity & workspace isolation", requires=("core_baseline", "forma_print"))
def t4_05() -> None:
    with h.McpClient([str(h.find_forma_mcp_bin())]) as core_mcp:
        core_mcp.initialize()
        core_tools = core_mcp.tools_list()
    assert [t["name"] for t in core_tools] == ["eval", "inspect", "tx", "export"]
    core_tokens = h.count_o200k_tokens(core_tools)
    assert 0 < core_tokens < 800, f"Core forma-mcp tokens {core_tokens} out of (0, 800)"

    with h.McpClient([str(h.require_forma_print()), "--mcp"]) as print_mcp:
        print_mcp.initialize()
        print_tools = print_mcp.tools_list()
    assert [t["name"] for t in print_tools] == ["print_check", "print_prep", "print_export", "print_profiles"]
    print_tokens = h.count_o200k_tokens(print_tools)
    assert 0 < print_tokens < 450, f"forma-print --mcp tokens {print_tokens} out of (0, 450)"

    forma_sz = h.find_forma_bin().stat().st_size
    mcp_sz = h.find_forma_mcp_bin().stat().st_size
    wasm_sz = (h.REPO_ROOT / "wasm" / "forma.wasm").stat().st_size
    assert forma_sz == h.BASELINE_SIZES["forma"], f"forma size {forma_sz} != {h.BASELINE_SIZES['forma']}"
    assert mcp_sz == h.BASELINE_SIZES["forma-mcp"], f"forma-mcp size {mcp_sz} != {h.BASELINE_SIZES['forma-mcp']}"
    assert wasm_sz == h.BASELINE_SIZES["wasm"], f"wasm/forma.wasm size {wasm_sz} != {h.BASELINE_SIZES['wasm']}"

    cargo_toml = (h.REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m_def = re.search(r"default-members\s*=\s*\[([^\]]*)\]", cargo_toml, re.DOTALL)
    assert m_def is not None, "Cargo.toml missing default-members"
    assert "forma-print" not in m_def.group(1) and "research" not in m_def.group(1), (
        f"Cargo.toml default-members must exclude forma-print and research: {m_def.group(1)}"
    )

    pkg = json.loads((h.REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    assert not any("research" in str(x) or "forma-print" in str(x) for x in pkg.get("files", [])), (
        f"package.json files must exclude research and forma-print: {pkg.get('files')}"
    )


@h.test_case(id="T4-06", tier=4, feature_id="#14", title="Exhaustive matrix sweep across all 18 printers & 9 materials with matching tech", requires=("forma_print",))
def t4_06() -> None:
    _, prof = h.run_forma_print_json(["profiles"])
    printers = h.extract_printers(prof)
    materials = h.extract_materials(prof)
    assert len(printers) == 18 and {p["id"] for p in printers} == set(h.EXPECTED_PRINTER_TECH.keys())
    assert len(materials) == 9 and {m["id"] for m in materials} == set(h.EXPECTED_MATERIALS)
    assert len(prof.get("heat_inserts", [])) == 6
    assert {ins["id"] for ins in prof["heat_inserts"]} == set(h.EXPECTED_HEAT_INSERTS)

    geom_checks = (
        "watertight",
        "build_volume",
        "overhangs",
        "floating_islands",
        "bridges",
        "wall_thickness",
        "bed_adhesion",
        "clearance",
    )
    masses_by_mat: dict[str, float] = {}
    for p in printers:
        pid, ptech = p["id"], p["tech"]
        expected_tech = "msla" if h.EXPECTED_PRINTER_TECH[pid] == "sla" else h.EXPECTED_PRINTER_TECH[pid]
        assert ptech == expected_tech, f"{pid}: tech={ptech!r}, expected={expected_tech!r}"
        for m in materials:
            if m["tech"] != ptech:
                continue
            mid = m["id"]
            _, rep = h.run_forma_print_json(
                ["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--printer", pid, "--material", mid],
                allow_nonzero=True,
            )
            assert rep["printer_id"] == pid and rep["material_id"] == mid
            assert rep["printable"] is True, f"{pid}+{mid} unexpectedly unprintable: {rep['issues']}"
            for k in geom_checks:
                assert rep["checks"][k] == "pass", f"{pid}+{mid} check {k}={rep['checks'][k]}"
            expect_warn = (m["requires_enclosure"] and not p["enclosed"]) or (
                m["requires_hardened_nozzle"] and not p["hardened_nozzle"]
            )
            expected_mat_status = "warn" if expect_warn else "pass"
            assert rep["checks"]["material_and_swaps"] == expected_mat_status, (
                f"{pid}+{mid} material_and_swaps={rep['checks']['material_and_swaps']}, expected={expected_mat_status}"
            )
            mass = rep["stats"]["part_mass_g"]
            assert mass > 0.0
            masses_by_mat[mid] = round(mass, 4)
    assert len(masses_by_mat) == 9 and len(set(masses_by_mat.values())) == 9, (
        f"Expected 9 distinct masses: {masses_by_mat}"
    )


@h.test_case(id="T4-07", tier=4, feature_id="#15", title="Unit-roundtrip invariance: 0.04x0.03x0.02 m .forma vs 40x30x20 mm .stl", requires=("forma_print",))
def t4_07() -> None:
    with h.temp_dir() as td:
        stl_path = h.write_binary_box_stl(pathlib.Path(td) / "box_40_30_20.stl", (40.0, 30.0, 20.0))
        _, r_forma = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "m", "--printer", "bambu_x1c"]
        )
        _, r_stl = h.run_forma_print_json(
            ["check", str(stl_path), "--unit", "mm", "--printer", "bambu_x1c"]
        )
        h.assert_check_clean(r_forma, "box_meters.forma --unit m")
        h.assert_check_clean(r_stl, "box_40_30_20.stl --unit mm")
        assert abs(r_forma["unit"]["scale_to_mm"] - 1000.0) < 1e-6
        assert abs(r_stl["unit"]["scale_to_mm"] - 1.0) < 1e-6
        assert r_forma["checks"] == r_stl["checks"]
        for rep in (r_forma, r_stl):
            sz = rep["stats"]["size_mm"]
            assert all(abs(a - b) < 0.1 for a, b in zip(sz, (40.0, 30.0, 20.0))), f"Unexpected size_mm: {sz}"
            assert abs(rep["stats"]["volume_cm3"] - 24.0) < 0.1
            assert abs(rep["stats"]["bed_contact_area_mm2"] - 1200.0) < 0.5
        assert abs(r_forma["stats"]["part_mass_g"] - r_stl["stats"]["part_mass_g"]) < 1e-3


@h.test_case(id="T4-08", tier=4, feature_id="#16", title="High-poly mesh (16k+ tris) DFM audit speed, heatmap & determinism", requires=("forma_print",))
def t4_08() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        hm1, hm2 = td_p / "hp1.png", td_p / "hp2.png"
        t0 = time.monotonic()
        _, r1 = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "high_poly.forma"), "--printer", "bambu_x1c", "--heatmap", str(hm1)],
            allow_nonzero=True,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        _, r2 = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "high_poly.forma"), "--printer", "bambu_x1c", "--heatmap", str(hm2)],
            allow_nonzero=True,
        )
        assert elapsed_ms < 5000.0, f"High-poly audit too slow: {elapsed_ms:.1f} ms"
        assert len(r1["face_severities"]) >= 8000, f"Expected >=8000 faces (16k+ tris), got {len(r1['face_severities'])}"
        assert r1["printable"] is False and r1["checks"]["overhangs"] == "fail"
        assert r1 == r2, "High-poly check report was not deterministic across repeated runs"
        png_info = h.inspect_png(hm1)
        assert png_info["width"] == png_info["height"] >= 256
        assert png_info["distinct_colors_sampled"] >= 3
        assert hm1.read_bytes() == hm2.read_bytes(), "High-poly heatmap PNG bytes differed across runs"


@h.test_case(id="T4-09", tier=4, feature_id="#18", title="Auto-orientation determinism & z0=0 on functional_bracket.forma & upside_down_t.forma", requires=("forma_print",))
def t4_09() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        for fname, expect_rotated, expect_printable in (
            ("functional_bracket.forma", False, False),
            ("upside_down_t.forma", True, True),
        ):
            s1, s2 = td_p / f"{fname}_1.stl", td_p / f"{fname}_2.stl"
            _, j1 = h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / fname), "--out", str(s1)])
            _, j2 = h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / fname), "--out", str(s2)])
            assert j1["rotated_from_input"] is expect_rotated
            assert j1["candidates_evaluated"] >= 10
            assert j1["report"]["printable"] is expect_printable
            assert abs(j1["report"]["stats"]["bbox_min_mm"][2]) < 1e-4
            j1_cmp = {k: v for k, v in j1.items() if k != "out_path"}
            j2_cmp = {k: v for k, v in j2.items() if k != "out_path"}
            assert j1_cmp == j2_cmp, f"orient JSON differed for {fname}"
            i1 = h.inspect_stl(s1)
            i2 = h.inspect_stl(s2)
            assert abs(i1["bbox_min"][2]) < 1e-3
            assert all(abs(a - b) < 0.1 for a, b in zip(i1["size"], j1["report"]["stats"]["size_mm"])), (
                f"orient STL size {i1['size']} != report size_mm {j1['report']['stats']['size_mm']} for {fname}"
            )
            _, recheck = h.run_forma_print_json(
                ["check", str(s1), "--unit", "mm", "--printer", j1["printer_id"], "--material", j1["material_id"]],
                allow_nonzero=True,
            )
            assert recheck["printable"] is expect_printable, (
                f"recheck printable={recheck['printable']} != {expect_printable} for {fname}"
            )
            assert recheck["checks"] == j1["report"]["checks"], (
                f"recheck checks {recheck['checks']} != orient report checks {j1['report']['checks']} for {fname}"
            )
            assert i1["triangles"] == i2["triangles"]
            assert all(abs(a - b) < 1e-3 for a, b in zip(i1["size"], i2["size"]))
            assert s1.read_bytes() == s2.read_bytes(), f"orient STL bytes differed for {fname}"


@h.test_case(id="T4-10", tier=4, feature_id="#19", title="Multi-part/multi-color enclosure exports valid Deflate .3mf & AP214 .step", requires=("forma_print",))
def t4_10() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        out_3mf = td_p / "enclosure.3mf"
        out_step = td_p / "enclosure.step"
        _, e3 = h.run_forma_print_json(
            ["export", str(h.FIXTURES_DIR / "multi_color_enclosure.forma"), "--printer", "bambu_p1s", "--material", "PETG", "--out", str(out_3mf)]
        )
        _, est = h.run_forma_print_json(
            ["export", str(h.FIXTURES_DIR / "multi_color_enclosure.forma"), "--out", str(out_step)]
        )
        assert e3["ok"] is True and e3["parts"] == 2 and e3["printer_id"] == "bambu_p1s" and e3["material_id"] == "PETG"
        assert est["ok"] is True and est["parts"] == 2
        m3 = h.inspect_3mf(out_3mf)
        st = h.inspect_step(out_step)
        assert m3["unit"] == "millimeter"
        assert m3["build_items"] == 2 and m3["basematerials"] >= 1 and m3["colorgroups"] >= 1
        assert m3["project_settings"].get("filament_type") == ["PETG", "PETG"]
        assert len(m3["project_settings"].get("filament_colour", [])) >= 2
        assert "extruder" in m3["model_settings_xml"] and "extruder" in m3["slic3r_pe_xml"]
        assert st["cartesian_points"] > 0 and st["has_automotive_design"] is True
        assert abs(m3["bbox_min"][2]) < 0.1 and abs(st["bbox_min"][2]) < 0.1
        for dim, exp in zip(m3["size"], (170.0, 50.0, 24.0)):
            assert abs(dim - exp) < 0.2
        for a, b in zip(m3["size"], st["size"]):
            assert abs(a - b) < 0.2, f".3mf size {m3['size']} != .step size {st['size']}"


@h.test_case(id="T4-11", tier=4, feature_id="#20", title="Sequential multi-request MCP session stability (20 back-to-back calls)", requires=("forma_print",))
def t4_11() -> None:
    bin_path = h.require_forma_print()
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        with h.McpClient([str(bin_path), "--mcp"], timeout=30.0) as mcp:
            mcp.initialize()
            tools = mcp.tools_list()
            assert {t["name"] for t in tools} == {"print_check", "print_prep", "print_export", "print_profiles"}
            chk_args = h.build_mcp_tool_args(tools, "print_check", input_path=str(h.FIXTURES_DIR / "box_meters.forma"))
            prep_args = h.build_mcp_tool_args(tools, "print_prep", input_path=str(h.FIXTURES_DIR / "box_meters.forma"))
            first_check = None
            for i in range(20):
                slot = i % 5
                if slot == 0:
                    res = mcp.tools_call("print_profiles", {})
                    assert not res.get("isError"), f"MCP call #{i} failed: {res}"
                    payload = json.loads(res["content"][0]["text"])
                    assert len(payload["printers"]) == 18 and len(payload["materials"]) == 9 and len(payload["heat_inserts"]) == 6
                elif slot == 1:
                    res = mcp.tools_call("print_check", chk_args)
                    assert not res.get("isError"), f"MCP call #{i} failed: {res}"
                    payload = json.loads(res["content"][0]["text"])
                    assert payload["printable"] is True and payload["part_count"] == 1
                    assert abs(payload["unit_scale"]["scale_to_mm"] - 1000.0) < 1e-6
                    assert set(payload["checks"].keys()) == {
                        "watertight",
                        "build_volume",
                        "overhangs",
                        "floating_islands",
                        "bridges",
                        "wall_thickness",
                        "bed_adhesion",
                        "clearance",
                        "material_and_swaps",
                    }
                    if first_check is None:
                        first_check = payload
                    else:
                        assert payload == first_check
                elif slot == 2:
                    res = mcp.tools_call("print_prep", prep_args)
                    assert not res.get("isError"), f"MCP call #{i} failed: {res}"
                    payload = json.loads(res["content"][0]["text"])
                    assert payload["rotated_from_input"] is False and payload["candidates_evaluated"] >= 1
                    assert payload["report"]["printable"] is True
                elif slot == 3:
                    out_3mf = td_p / f"mcp_export_{i}.3mf"
                    exp_args = h.build_mcp_tool_args(
                        tools,
                        "print_export",
                        input_path=str(h.FIXTURES_DIR / "box_meters.forma"),
                        out_path=str(out_3mf),
                    )
                    res = mcp.tools_call("print_export", exp_args)
                    assert not res.get("isError"), f"MCP call #{i} failed: {res}"
                    payload = json.loads(res["content"][0]["text"])
                    assert payload["ok"] is True and payload["format"] == "3mf" and payload["parts"] == 1
                    assert h.inspect_3mf(out_3mf)["unit"] == "millimeter"
                else:
                    res = mcp.ping()
                    assert res == {}
                assert mcp.proc is not None and mcp.proc.poll() is None, f"MCP server exited prematurely at call #{i}"


@h.test_case(id="T4-12", tier=4, feature_id="#20", title="Tier 1 multi-tech DFM comparison (MSLA vs FDM vs SLS) & SLS 3-part batch export", requires=("forma_print",))
def t4_12() -> None:
    # 1. Hollow shell: MSLA flags 34 mm unsupported bridge (>2.5 mm); drain holes reduce volume & bed contact; SLS self-supports
    _, closed_rep = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "hollow_closed.forma"), "--printer", "elegoo_saturn_4_ultra", "--material", "RESIN_STD"],
        allow_nonzero=True,
    )
    _, drained_rep = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "hollow_drained.forma"), "--printer", "elegoo_saturn_4_ultra", "--material", "RESIN_STD"],
        allow_nonzero=True,
    )
    assert closed_rep["printable"] is False and closed_rep["checks"]["bridges"] == "fail"
    assert drained_rep["printable"] is False and drained_rep["checks"]["bridges"] == "fail"
    assert drained_rep["stats"]["volume_cm3"] < closed_rep["stats"]["volume_cm3"]
    assert drained_rep["stats"]["bed_contact_area_mm2"] < closed_rep["stats"]["bed_contact_area_mm2"]
    _, drained_sls = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "hollow_drained.forma"), "--printer", "formlabs_fuse_1p", "--material", "SLS_PA12"],
    )
    h.assert_check_clean(drained_sls, "hollow_drained on SLS Fuse 1+")

    # 2. Overhang cone (56.2 deg): fails MSLA (30 deg), warns FDM (50 deg), passes SLS (90 deg)
    _, cone_sla = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "overhang_cone.forma"), "--printer", "elegoo_saturn_4_ultra", "--material", "RESIN_STD"],
        allow_nonzero=True,
    )
    _, cone_fdm = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "overhang_cone.forma"), "--printer", "bambu_x1c", "--material", "PLA"],
    )
    _, cone_sls = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "overhang_cone.forma"), "--printer", "formlabs_fuse_1p", "--material", "SLS_PA12"],
    )
    assert cone_sla["printable"] is False and cone_sla["checks"]["overhangs"] == "fail"
    assert cone_fdm["printable"] is True and cone_fdm["checks"]["overhangs"] == "warn"
    h.assert_check_clean(cone_sls, "overhang_cone on SLS Fuse 1+")

    # 3. Multi-part SLS batch: clearance >= 0.50 mm (5.0 mm actual), bridges pass, and 3-part .3mf export
    _, sls_rep = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "sls_batch.forma"), "--printer", "formlabs_fuse_1p", "--material", "SLS_PA12"],
    )
    h.assert_check_clean(sls_rep, "SLS batch on Fuse 1+")
    assert sls_rep["checks"]["bridges"] == "pass" and sls_rep["stats"]["bridge_face_count"] > 0
    assert (sls_rep["stats"]["min_part_clearance_mm"] or 0.0) >= 0.50
    with h.temp_dir() as td:
        sls_3mf = pathlib.Path(td) / "sls_batch.3mf"
        _, exp = h.run_forma_print_json(
            ["export", str(h.FIXTURES_DIR / "sls_batch.forma"), "--printer", "formlabs_fuse_1p", "--material", "SLS_PA12", "--out", str(sls_3mf)],
        )
        assert exp["ok"] is True and exp["parts"] == 3
        m3 = h.inspect_3mf(sls_3mf)
        assert m3["build_items"] == 3 and abs(m3["bbox_min"][2]) < 0.1
        for dim, exp_dim in zip(m3["size"], (99.0, 30.0, 25.0)):
            assert abs(dim - exp_dim) < 0.2
