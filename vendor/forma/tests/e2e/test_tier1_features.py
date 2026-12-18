"""Tier 1 E2E Tests: Core Smoke / Happy Path (95 tests = 5 per feature #2-#20)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sqlite3
import subprocess

import helpers as h


# ---------------------------------------------------------------------------
# Internal helpers for opaque-box research/ & forma-print assertions
# ---------------------------------------------------------------------------

def _load_software() -> list[dict]:
    p = h.require_research_file("corpus/software.jsonl")
    recs = h.load_jsonl(p)
    assert recs, "software.jsonl must not be empty"
    return recs


def _load_manufacturers() -> list[dict]:
    p = h.require_research_file("corpus/manufacturers.jsonl")
    recs = h.load_jsonl(p)
    assert recs, "manufacturers.jsonl must not be empty"
    return recs


def _load_papers() -> list[dict]:
    p = h.require_research_file("corpus/papers.jsonl")
    recs = h.load_jsonl(p)
    assert recs, "papers.jsonl must not be empty"
    return recs


def _find_matching_records(records: list[dict], needles: tuple[str, ...]) -> list[dict]:
    matched = []
    for rec in records:
        blob = json.dumps(rec).lower()
        if any(n.lower() in blob for n in needles):
            matched.append(rec)
    return matched


def _assert_records_present(records: list[dict], groups: list[tuple[str, ...]], domain: str) -> None:
    for needles in groups:
        hits = _find_matching_records(records, needles)
        assert hits, f"Expected {domain} record matching one of {needles}"


def _run_query_rag(query: str, *, domain: str | None = None, top_k: int = 5, db_path: pathlib.Path | None = None) -> str:
    script = h.require_research_file("rag/query_rag.py")
    help_proc = h.run_cmd(["python3", str(script), "--help"])
    help_text = (help_proc.stdout + "\n" + help_proc.stderr).lower()

    cmd = ["python3", str(script)]
    if "--query" in help_text:
        cmd.extend(["--query", query])
    elif "-q " in help_text or "-q," in help_text:
        cmd.extend(["-q", query])
    else:
        cmd.append(query)

    if domain is not None:
        if "--domain" in help_text:
            cmd.extend(["--domain", domain])
        elif "--source" in help_text:
            cmd.extend(["--source", domain])
        elif "--type" in help_text:
            cmd.extend(["--type", domain])

    if "--top-k" in help_text:
        cmd.extend(["--top-k", str(top_k)])
    elif "--limit" in help_text:
        cmd.extend(["--limit", str(top_k)])
    elif "-k " in help_text:
        cmd.extend(["-k", str(top_k)])

    if db_path is not None and "--db" in help_text:
        cmd.extend(["--db", str(db_path)])

    if "--json" in help_text:
        cmd.append("--json")

    proc = h.run_cmd(cmd)
    assert proc.returncode == 0, f"query_rag.py failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
    out = proc.stdout.strip()
    assert out, f"query_rag.py returned empty output for query={query!r}"
    return out


def _run_query_rag_json(
    query: str,
    *,
    domain: str | None = None,
    top_k: int = 5,
    db_path: pathlib.Path | None = None,
) -> dict:
    out = _run_query_rag(query, domain=domain, top_k=top_k, db_path=db_path)
    try:
        payload = json.loads(out)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"query_rag.py did not emit valid JSON for query={query!r}: {out[:200]!r}"
        ) from exc
    assert isinstance(payload, dict), (
        f"Expected JSON object from query_rag.py, got {type(payload).__name__}"
    )
    return payload


def _assert_query_rag_domain_hits(
    query: str,
    *,
    expected_domain: str,
    expected_keywords: tuple[str, ...],
    top_k: int = 5,
    db_path: pathlib.Path | None = None,
) -> list[dict]:
    payload = _run_query_rag_json(query, domain=expected_domain, top_k=top_k, db_path=db_path)
    results = payload.get("results")
    assert isinstance(results, list), (
        f"Expected 'results' list, got {type(results).__name__}: {payload!r}"
    )
    assert 1 <= len(results) <= top_k, (
        f"Expected 1..{top_k} results for {expected_domain!r}, got {len(results)}"
    )
    assert all(
        isinstance(r, dict) and r.get("domain") == expected_domain
        for r in results
    ), (
        f"Domain mismatch in results for {expected_domain!r}: "
        f"{[r.get('domain') if isinstance(r, dict) else type(r).__name__ for r in results]}"
    )
    assert all(
        isinstance(r.get("chunk_id"), str) and r["chunk_id"].strip()
        and isinstance(r.get("entity_id"), str) and r["entity_id"].strip()
        and isinstance(r.get("snippet"), str) and r["snippet"].strip()
        for r in results
    ), f"Result item missing required fields (chunk_id/entity_id/snippet): {results!r}"
    needles = tuple(k.lower() for k in expected_keywords)
    assert any(
        any(n in json.dumps(r, ensure_ascii=False).lower() for n in needles)
        for r in results
    ), f"No result item matched {expected_keywords} for domain={expected_domain!r}: {results!r}"
    return results


def _run_validate_kb_json() -> dict:
    p = h.require_research_file("scripts/validate_kb.py")
    proc = h.run_cmd(["python3", str(p), "--json"])
    assert proc.returncode == 0, f"validate_kb.py --json failed:\n{proc.stdout}\n{proc.stderr}"
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"validate_kb.py --json did not emit valid JSON: {proc.stdout[:200]!r}"
        ) from exc
    assert isinstance(report, dict), (
        f"Expected JSON object from validate_kb.py, got {type(report).__name__}"
    )
    assert report.get("status") == "pass", f"Unexpected validate_kb.py status: {report.get('status')!r}"
    return report


def _load_validate_kb_module():
    p = h.require_research_file("scripts/validate_kb.py")
    spec = importlib.util.spec_from_file_location("forma_print_validate_kb", str(p))
    assert spec is not None and spec.loader is not None, f"Could not load spec for {p}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# #2: R1.1 OSS Slicers catalog (5 tests)
# ===========================================================================

@h.test_case(id="T1-02-1", tier=1, feature_id="#2", title="OrcaSlicer record present & valid", requires=("research",))
def t1_02_1() -> None:
    _assert_records_present(_load_software(), [("orcaslicer", "orca-slicer")], "software")


@h.test_case(id="T1-02-2", tier=1, feature_id="#2", title="PrusaSlicer record present & valid", requires=("research",))
def t1_02_2() -> None:
    _assert_records_present(_load_software(), [("prusaslicer", "prusa-slicer")], "software")


@h.test_case(id="T1-02-3", tier=1, feature_id="#2", title="Bambu Studio record present & valid", requires=("research",))
def t1_02_3() -> None:
    _assert_records_present(_load_software(), [("bambu studio", "bambustudio", "bambu_studio")], "software")


@h.test_case(id="T1-02-4", tier=1, feature_id="#2", title="Cura / CuraEngine record present & valid", requires=("research",))
def t1_02_4() -> None:
    _assert_records_present(_load_software(), [("curaengine", "ultimaker cura", "cura")], "software")


@h.test_case(id="T1-02-5", tier=1, feature_id="#2", title="SuperSlicer / Slic3r records present", requires=("research",))
def t1_02_5() -> None:
    _assert_records_present(_load_software(), [("superslicer",), ("slic3r",)], "software")


# ===========================================================================
# #3: R1.2 Mesh repair & analysis libs (5 tests)
# ===========================================================================

@h.test_case(id="T1-03-1", tier=1, feature_id="#3", title="lib3mf record present", requires=("research",))
def t1_03_1() -> None:
    _assert_records_present(_load_software(), [("lib3mf",)], "software")


@h.test_case(id="T1-03-2", tier=1, feature_id="#3", title="Manifold library record present", requires=("research",))
def t1_03_2() -> None:
    _assert_records_present(_load_software(), [("manifold",)], "software")


@h.test_case(id="T1-03-3", tier=1, feature_id="#3", title="MeshLab / VCGLib record present", requires=("research",))
def t1_03_3() -> None:
    _assert_records_present(_load_software(), [("meshlab", "vcglib")], "software")


@h.test_case(id="T1-03-4", tier=1, feature_id="#3", title="trimesh & meshoptimizer records present", requires=("research",))
def t1_03_4() -> None:
    _assert_records_present(_load_software(), [("trimesh",), ("meshoptimizer",)], "software")


@h.test_case(id="T1-03-5", tier=1, feature_id="#3", title="UVtools & Open3D/CGAL/libigl records present", requires=("research",))
def t1_03_5() -> None:
    _assert_records_present(_load_software(), [("uvtools",), ("open3d", "cgal", "libigl")], "software")


# ===========================================================================
# #4: R1.3 Host, fleet & spool controllers (5 tests)
# ===========================================================================

@h.test_case(id="T1-04-1", tier=1, feature_id="#4", title="OctoPrint record present", requires=("research",))
def t1_04_1() -> None:
    _assert_records_present(_load_software(), [("octoprint",)], "software")


@h.test_case(id="T1-04-2", tier=1, feature_id="#4", title="Moonraker record present", requires=("research",))
def t1_04_2() -> None:
    _assert_records_present(_load_software(), [("moonraker",)], "software")


@h.test_case(id="T1-04-3", tier=1, feature_id="#4", title="Mainsail & Fluidd records present", requires=("research",))
def t1_04_3() -> None:
    _assert_records_present(_load_software(), [("mainsail",), ("fluidd",)], "software")


@h.test_case(id="T1-04-4", tier=1, feature_id="#4", title="Prusa-Link / Prusa Connect record present", requires=("research",))
def t1_04_4() -> None:
    _assert_records_present(_load_software(), [("prusalink", "prusa-link", "prusa link", "prusa connect")], "software")


@h.test_case(id="T1-04-5", tier=1, feature_id="#4", title="Spoolman / Obico / ChitUI records present", requires=("research",))
def t1_04_5() -> None:
    _assert_records_present(_load_software(), [("spoolman",), ("obico", "chitui")], "software")


# ===========================================================================
# #5: R1.4 Printer firmware catalog (5 tests)
# ===========================================================================

@h.test_case(id="T1-05-1", tier=1, feature_id="#5", title="Klipper firmware record present", requires=("research",))
def t1_05_1() -> None:
    _assert_records_present(_load_software(), [("klipper",)], "software")


@h.test_case(id="T1-05-2", tier=1, feature_id="#5", title="Marlin firmware record present", requires=("research",))
def t1_05_2() -> None:
    _assert_records_present(_load_software(), [("marlin",)], "software")


@h.test_case(id="T1-05-3", tier=1, feature_id="#5", title="RepRapFirmware record present", requires=("research",))
def t1_05_3() -> None:
    _assert_records_present(_load_software(), [("reprapfirmware", "reprap firmware")], "software")


@h.test_case(id="T1-05-4", tier=1, feature_id="#5", title="Prusa-Firmware-Buddy record present", requires=("research",))
def t1_05_4() -> None:
    _assert_records_present(_load_software(), [("prusa-firmware-buddy", "prusa firmware buddy", "buddy")], "software")


@h.test_case(id="T1-05-5", tier=1, feature_id="#5", title="Smoothieware / GRBL / FluidNC records present", requires=("research",))
def t1_05_5() -> None:
    _assert_records_present(_load_software(), [("smoothieware", "grbl", "fluidnc")], "software")


# ===========================================================================
# #6: R1.5 Programmatic CAD & CLI utilities (5 tests)
# ===========================================================================

@h.test_case(id="T1-06-1", tier=1, feature_id="#6", title="OpenSCAD record present", requires=("research",))
def t1_06_1() -> None:
    _assert_records_present(_load_software(), [("openscad",)], "software")


@h.test_case(id="T1-06-2", tier=1, feature_id="#6", title="CadQuery record present", requires=("research",))
def t1_06_2() -> None:
    _assert_records_present(_load_software(), [("cadquery",)], "software")


@h.test_case(id="T1-06-3", tier=1, feature_id="#6", title="build123d record present", requires=("research",))
def t1_06_3() -> None:
    _assert_records_present(_load_software(), [("build123d",)], "software")


@h.test_case(id="T1-06-4", tier=1, feature_id="#6", title="BOSL2 record present", requires=("research",))
def t1_06_4() -> None:
    _assert_records_present(_load_software(), [("bosl2",)], "software")


@h.test_case(id="T1-06-5", tier=1, feature_id="#6", title="Fornjot / zoo / kcl / pronsole records present", requires=("research",))
def t1_06_5() -> None:
    _assert_records_present(_load_software(), [("fornjot", "zoo", "kcl", "pronsole", "printrun")], "software")


# ===========================================================================
# #7: R1.6 Modern app inspection (Shpigford/nurb) (5 tests)
# ===========================================================================

@h.test_case(id="T1-07-1", tier=1, feature_id="#7", title="nurb_inspection.md exists & non-empty", requires=("research",))
def t1_07_1() -> None:
    p = h.require_research_file("reports/nurb_inspection.md")
    text = p.read_text(encoding="utf-8")
    assert len(text.strip()) >= 500, "nurb_inspection.md unexpectedly short"


@h.test_case(id="T1-07-2", tier=1, feature_id="#7", title="nurb entry present in software.jsonl", requires=("research",))
def t1_07_2() -> None:
    _assert_records_present(_load_software(), [("shpigford/nurb", "nurb")], "software")


@h.test_case(id="T1-07-3", tier=1, feature_id="#7", title="nurb inspection documents checks.py / probe.py", requires=("research",))
def t1_07_3() -> None:
    text = h.require_research_file("reports/nurb_inspection.md").read_text(encoding="utf-8").lower()
    assert "checks.py" in text or "probe.py" in text, "nurb_inspection.md missing checks.py/probe.py"


@h.test_case(id="T1-07-4", tier=1, feature_id="#7", title="nurb inspection documents printers.toml, nurb slice, & .3mf", requires=("research",))
def t1_07_4() -> None:
    text = h.require_research_file("reports/nurb_inspection.md").read_text(encoding="utf-8").lower()
    assert "printers.toml" in text or "printer.toml" in text, "nurb_inspection.md missing printers.toml"
    assert "3mf" in text, "nurb_inspection.md missing .3mf analysis"


@h.test_case(id="T1-07-5", tier=1, feature_id="#7", title="nurb inspection documents nurb-benchmarks & architectural lessons", requires=("research",))
def t1_07_5() -> None:
    text = h.require_research_file("reports/nurb_inspection.md").read_text(encoding="utf-8").lower()
    assert "lesson" in text or "forma-print" in text, "nurb_inspection.md missing architectural lessons"
    assert "benchmark" in text, "nurb_inspection.md missing benchmark discussion"


# ===========================================================================
# #8: R2.1-R2.4 Manufacturer sweep (5 tests)
# ===========================================================================

@h.test_case(id="T1-08-1", tier=1, feature_id="#8", title=">=19 distinct manufacturers in manufacturers.jsonl", requires=("research",))
def t1_08_1() -> None:
    recs = _load_manufacturers()
    assert len(recs) >= 19, f"Expected >=19 manufacturers, found {len(recs)}"


@h.test_case(id="T1-08-2", tier=1, feature_id="#8", title="Bambu Lab, Prusa, Voron, Creality, Elegoo, Formlabs present", requires=("research",))
def t1_08_2() -> None:
    _assert_records_present(
        _load_manufacturers(),
        [("bambu",), ("prusa",), ("voron",), ("creality",), ("elegoo",), ("formlabs",)],
        "manufacturers",
    )


@h.test_case(id="T1-08-3", tier=1, feature_id="#8", title="Anycubic, QIDI, Sovol, Raise3D, UltiMaker, Markforged, Stratasys present", requires=("research",))
def t1_08_3() -> None:
    _assert_records_present(
        _load_manufacturers(),
        [("anycubic",), ("qidi",), ("sovol",), ("raise3d",), ("ultimaker",), ("markforged",), ("stratasys",)],
        "manufacturers",
    )


@h.test_case(id="T1-08-4", tier=1, feature_id="#8", title="FlashForge, Snapmaker, Phrozen, AnkerMake, RatRig, LulzBot/Duet3D present", requires=("research",))
def t1_08_4() -> None:
    _assert_records_present(
        _load_manufacturers(),
        [("flashforge",), ("snapmaker",), ("phrozen",), ("ankermake", "eufymake"), ("ratrig", "rat rig"), ("lulzbot", "duet3d", "bigtreetech", "btt")],
        "manufacturers",
    )


@h.test_case(id="T1-08-5", tier=1, feature_id="#8", title="Manufacturer records conform to manufacturers.schema.json", requires=("research",))
def t1_08_5() -> None:
    schema = json.loads(h.require_research_file("schemas/manufacturers.schema.json").read_text(encoding="utf-8"))
    for idx, rec in enumerate(_load_manufacturers()):
        errs = h.validate_json_schema_subset(rec, schema)
        assert not errs, f"Manufacturer record #{idx} schema errors: {errs}"


# ===========================================================================
# #9: R3.1-R3.7 Academic papers corpus (5 tests)
# ===========================================================================

@h.test_case(id="T1-09-1", tier=1, feature_id="#9", title="Printability optimization papers present", requires=("research",))
def t1_09_1() -> None:
    _assert_records_present(_load_papers(), [("printab",)], "papers")


@h.test_case(id="T1-09-2", tier=1, feature_id="#9", title="Overhang & support minimization papers present", requires=("research",))
def t1_09_2() -> None:
    _assert_records_present(_load_papers(), [("overhang", "support")], "papers")


@h.test_case(id="T1-09-3", tier=1, feature_id="#9", title="Structural & wall thickness analysis papers present", requires=("research",))
def t1_09_3() -> None:
    _assert_records_present(_load_papers(), [("thickness", "structural", "strength", "thin")], "papers")


@h.test_case(id="T1-09-4", tier=1, feature_id="#9", title="Hollowing/drainage & decomposition/packing papers present", requires=("research",))
def t1_09_4() -> None:
    _assert_records_present(_load_papers(), [("hollow", "drain", "void"), ("decompos", "pack", "nest", "split")], "papers")


@h.test_case(id="T1-09-5", tier=1, feature_id="#9", title="Clearance/tolerance/orientation papers present", requires=("research",))
def t1_09_5() -> None:
    _assert_records_present(_load_papers(), [("clearance", "tolerance", "orient")], "papers")


# ===========================================================================
# #10: R4.1-R4.2 RAG DB & chunking layout (5 tests)
# ===========================================================================

@h.test_case(id="T1-10-1", tier=1, feature_id="#10", title="All 4 JSON schemas in research/schemas/ are valid JSON", requires=("research",))
def t1_10_1() -> None:
    for name in ("software.schema.json", "manufacturers.schema.json", "papers.schema.json", "rag_chunks.schema.json"):
        p = h.require_research_file(f"schemas/{name}")
        obj = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(obj, dict) and ("properties" in obj or "$schema" in obj), f"Invalid schema {name}"


@h.test_case(id="T1-10-2", tier=1, feature_id="#10", title="forma_print_kb.sqlite exists with FTS5 tables & non-zero rows", requires=("research",))
def t1_10_2() -> None:
    db = h.require_research_file("rag/forma_print_kb.sqlite")
    assert db.stat().st_size > 0
    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table'").fetchall()
        tables = [r[0] for r in rows]
        assert tables, "SQLite DB has no tables"
        fts_tables = [r[0] for r in rows if "fts5" in (r[1] or "").lower()]
        assert fts_tables, f"SQLite DB has no FTS5 virtual table: {tables}"
        assert "chunks_fts" in fts_tables, f"Expected 'chunks_fts' FTS5 table, got {fts_tables}"
        total_rows = 0
        for tbl in tables:
            if tbl.endswith(("_data", "_idx", "_docsize", "_config", "_content")):
                continue
            cnt = conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
            total_rows += cnt
        assert total_rows > 0, "SQLite DB has 0 rows"
    finally:
        conn.close()


@h.test_case(id="T1-10-3", tier=1, feature_id="#10", title="query_rag.py returns results for software query", requires=("research",))
def t1_10_3() -> None:
    _assert_query_rag_domain_hits(
        "OrcaSlicer 3mf metadata",
        expected_domain="software",
        expected_keywords=("orca", "3mf"),
        top_k=5,
    )


@h.test_case(id="T1-10-4", tier=1, feature_id="#10", title="query_rag.py returns results for manufacturer query", requires=("research",))
def t1_10_4() -> None:
    _assert_query_rag_domain_hits(
        "Bambu Lab LAN developer mode MQTT telemetry",
        expected_domain="manufacturer",
        expected_keywords=("bambu",),
        top_k=5,
    )


@h.test_case(id="T1-10-5", tier=1, feature_id="#10", title="query_rag.py returns results for academic paper query", requires=("research",))
def t1_10_5() -> None:
    _assert_query_rag_domain_hits(
        "overhang support minimization orientation",
        expected_domain="paper",
        expected_keywords=("overhang", "support"),
        top_k=5,
    )


# ===========================================================================
# #11: R4.3 Automated KB & RAG validation (5 tests)
# ===========================================================================

@h.test_case(id="T1-11-1", tier=1, feature_id="#11", title="validate_kb.py exists & is readable", requires=("research",))
def t1_11_1() -> None:
    p = h.require_research_file("scripts/validate_kb.py")
    assert p.stat().st_size > 100


@h.test_case(id="T1-11-2", tier=1, feature_id="#11", title="validate_kb.py exits 0 on repo KB", requires=("research",))
def t1_11_2() -> None:
    p = h.require_research_file("scripts/validate_kb.py")
    proc = h.run_cmd(["python3", str(p)])
    assert proc.returncode == 0, f"validate_kb.py failed:\n{proc.stdout}\n{proc.stderr}"


@h.test_case(id="T1-11-3", tier=1, feature_id="#11", title="validate_kb.py verifies schema conformance", requires=("research",))
def t1_11_3() -> None:
    report = _run_validate_kb_json()
    checks = {c.get("name"): c for c in report.get("checks", []) if isinstance(c, dict)}

    stage1 = checks.get("stage1_schemas")
    assert stage1 is not None and stage1.get("passed") is True, f"stage1_schemas failed: {stage1!r}"
    s1_details = stage1.get("details", {})
    loaded = set(s1_details.get("loaded", []))
    expected_schemas = {
        "software.schema.json",
        "manufacturers.schema.json",
        "papers.schema.json",
        "rag_chunks.schema.json",
    }
    assert expected_schemas.issubset(loaded), f"Missing loaded schemas: {expected_schemas - loaded}"
    assert s1_details.get("errors") == [], f"Unexpected stage1 schema errors: {s1_details.get('errors')}"

    stage2 = checks.get("stage2_corpus")
    assert stage2 is not None and stage2.get("passed") is True, f"stage2_corpus failed: {stage2!r}"
    counts = stage2.get("details", {}).get("counts", {})
    for dom in ("software", "manufacturers", "papers"):
        assert counts.get(dom, 0) > 0, f"Expected positive count for {dom!r}, got {counts}"

    stage4 = checks.get("stage4_rag_db_and_isolation")
    assert stage4 is not None and stage4.get("passed") is True, (
        f"stage4_rag_db_and_isolation failed: {stage4!r}"
    )
    assert report.get("total_chunks", 0) > 0, f"Expected total_chunks > 0, got {report.get('total_chunks')}"


@h.test_case(id="T1-11-4", tier=1, feature_id="#11", title="validate_kb.py verifies URL/citation & non-empty fields", requires=("research",))
def t1_11_4() -> None:
    report = _run_validate_kb_json()
    checks = {c.get("name"): c for c in report.get("checks", []) if isinstance(c, dict)}
    stage2 = checks.get("stage2_corpus")
    assert stage2 is not None and stage2.get("passed") is True, f"stage2_corpus failed: {stage2!r}"
    assert stage2.get("details", {}).get("errors") == [], (
        f"Unexpected stage2 corpus errors: {stage2.get('details', {}).get('errors')}"
    )

    vkb = _load_validate_kb_module()
    assert vkb.is_valid_http_url("https://example.com/docs") is True
    assert vkb.is_valid_http_url("not-a-url") is False
    assert vkb.is_valid_http_url("ftp://example.com/file") is False
    assert vkb.is_valid_http_url("https://example.com/bad space") is False

    assert vkb.find_empty_trimmed_strings({"ok": "value", "nested": ["a"]}) == []
    assert vkb.find_empty_trimmed_strings({"x": "   "}) == ["$.x"]

    assert vkb.DOI_RE.match("10.1145/2601097.2601165") is not None
    assert vkb.DOI_RE.match("not-a-doi") is None
    assert vkb.ARXIV_RE.match("2301.12345") is not None
    assert vkb.ARXIV_RE.match("not-an-arxiv-id") is None


@h.test_case(id="T1-11-5", tier=1, feature_id="#11", title="validate_kb.py exercises sample queries across all 3 domains", requires=("research",))
def t1_11_5() -> None:
    p = h.require_research_file("scripts/validate_kb.py")
    help_proc = h.run_cmd(["python3", str(p), "--help"])
    help_text = (help_proc.stdout + "\n" + help_proc.stderr).lower()
    if "--json" in help_text:
        proc = h.run_cmd(["python3", str(p), "--json"])
        assert proc.returncode == 0, f"validate_kb.py --json failed:\n{proc.stdout}\n{proc.stderr}"
        report = json.loads(proc.stdout)
        assert report.get("status") == "pass", f"Unexpected validate_kb.py status: {report.get('status')!r}"
        checks = report.get("checks", [])
        stage5 = next((c for c in checks if c.get("name") == "stage5_rag_retrieval"), None)
        assert stage5 is not None and stage5.get("passed") is True, f"stage5_rag_retrieval failed: {stage5!r}"
        rag_queries = report.get("rag_queries", [])
        for dom in ("software", "manufacturer", "paper"):
            assert any(
                q.get("name", "").startswith(dom) and q.get("hit_count", 0) >= 1
                for q in rag_queries
            ), f"validate_kb.py --json missing passing query for domain {dom!r}"
    else:
        proc = h.run_cmd(["python3", str(p)])
        assert proc.returncode == 0
        combined = (proc.stdout + proc.stderr).lower()
        assert "software" in combined and "manufacturer" in combined and "paper" in combined


# ===========================================================================
# #12: R5.1-R5.2 Efficiency & justification analysis (5 tests)
# ===========================================================================

@h.test_case(id="T1-12-1", tier=1, feature_id="#12", title="efficiency_justification.md exists & non-empty", requires=("research",))
def t1_12_1() -> None:
    p = h.require_research_file("analysis/efficiency_justification.md")
    assert len(p.read_text(encoding="utf-8").strip()) >= 800


@h.test_case(id="T1-12-2", tier=1, feature_id="#12", title="Efficiency analysis covers accuracy, latency, token/compute cost & deterministic checks", requires=("research",))
def t1_12_2() -> None:
    text = h.require_research_file("analysis/efficiency_justification.md").read_text(encoding="utf-8").lower()
    for term in ("accuracy", "latency", "token", "deterministic"):
        assert term in text, f"efficiency_justification.md missing {term!r}"


@h.test_case(id="T1-12-3", tier=1, feature_id="#12", title="Efficiency analysis compares against large LLM guesswork (Fable 5.2)", requires=("research",))
def t1_12_3() -> None:
    text = h.require_research_file("analysis/efficiency_justification.md").read_text(encoding="utf-8").lower()
    assert "fable" in text or "5.2" in text, "efficiency_justification.md missing Fable 5.2 comparison"


@h.test_case(id="T1-12-4", tier=1, feature_id="#12", title="Efficiency analysis states explicit non-replacement bounds", requires=("research",))
def t1_12_4() -> None:
    text = h.require_research_file("analysis/efficiency_justification.md").read_text(encoding="utf-8").lower()
    assert "slicer" in text and ("replace" in text or "scope" in text or "bound" in text)


@h.test_case(id="T1-12-5", tier=1, feature_id="#12", title="bench_efficiency.py exists & runs exiting 0", requires=("research",))
def t1_12_5() -> None:
    p = h.require_research_file("scripts/bench_efficiency.py")
    proc = h.run_cmd(["python3", str(p)], timeout=120.0)
    assert proc.returncode == 0, f"bench_efficiency.py failed:\n{proc.stdout}\n{proc.stderr}"
    assert proc.stdout.strip(), "bench_efficiency.py produced empty stdout"


# ===========================================================================
# #13: R6.1 Workspace & zero-bloat isolation (5 tests)
# ===========================================================================

@h.test_case(id="T1-13-1", tier=1, feature_id="#13", title="crates/forma-print listed in Cargo.toml workspace.members", requires=("forma_print",))
def t1_13_1() -> None:
    toml_text = (h.REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r"(?m)^members\s*=\s*\[(.*?)\]", toml_text, flags=re.S)
    assert m, "members missing in Cargo.toml"
    assert '"crates/forma-print"' in m.group(1), "crates/forma-print missing from workspace.members"


@h.test_case(id="T1-13-2", tier=1, feature_id="#13", title="crates/forma-print NOT in Cargo.toml default-members", requires=("core_baseline",))
def t1_13_2() -> None:
    toml_text = (h.REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r"default-members\s*=\s*\[(.*?)\]", toml_text, flags=re.S)
    assert m, "default-members missing in Cargo.toml"
    assert "forma-print" not in m.group(1), "forma-print must NEVER be in default-members"


@h.test_case(id="T1-13-3", tier=1, feature_id="#13", title="cargo build --release builds core binaries without forma-print", requires=("core_baseline",))
def t1_13_3() -> None:
    proc = h.run_cmd(["cargo", "build", "--manifest-path", str(h.REPO_ROOT / "Cargo.toml"), "--release"], timeout=180.0)
    assert proc.returncode == 0, f"Core release build failed:\n{proc.stdout}\n{proc.stderr}"
    assert h.find_forma_bin().is_file()
    assert h.find_forma_mcp_bin().is_file()


@h.test_case(id="T1-13-4", tier=1, feature_id="#13", title="Core forma-mcp tools/list stays < 800 o200k tokens", requires=("core_baseline",))
def t1_13_4() -> None:
    with h.McpClient([str(h.find_forma_mcp_bin())]) as mcp:
        mcp.initialize()
        tools = mcp.tools_list()
    toks = h.count_o200k_tokens(tools)
    assert toks < 800, f"Core forma-mcp tools/list exceeded 800 o200k tokens: {toks}"


@h.test_case(id="T1-13-5", tier=1, feature_id="#13", title="research/ and crates/forma-print excluded from package.json files", requires=("core_baseline",))
def t1_13_5() -> None:
    pkg = json.loads((h.REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    files = pkg.get("files", [])
    assert not any("research" in f or "forma-print" in f for f in files), f"Unexpected package.json files: {files}"


# ===========================================================================
# #14: R6.2 Printer & filament profiles (5 tests)
# ===========================================================================

@h.test_case(id="T1-14-1", tier=1, feature_id="#14", title="profiles --json returns all 18 printers", requires=("forma_print",))
def t1_14_1() -> None:
    _, data = h.run_forma_print_json(["profiles"])
    printers = h.extract_printers(data)
    ids = {h.printer_id_of(p) for p in printers}
    missing = set(h.EXPECTED_PRINTER_VOLUMES_MM) - ids
    assert not missing, f"Missing printer profiles: {sorted(missing)}"
    assert len(printers) >= 18


@h.test_case(id="T1-14-2", tier=1, feature_id="#14", title="profiles --json returns all 9 materials", requires=("forma_print",))
def t1_14_2() -> None:
    _, data = h.run_forma_print_json(["profiles"])
    mats = h.extract_materials(data)
    mat_ids = {m["id"] if isinstance(m, dict) else str(m) for m in mats}
    for req in h.EXPECTED_MATERIALS:
        assert any(req.lower() == mid.lower() for mid in mat_ids), f"Missing material {req!r} in {mat_ids}"


@h.test_case(id="T1-14-3", tier=1, feature_id="#14", title="profiles --tech fdm returns 14 FDM printers", requires=("forma_print",))
def t1_14_3() -> None:
    _, data = h.run_forma_print_json(["profiles", "--tech", "fdm"])
    printers = h.extract_printers(data)
    assert len(printers) == 14, f"Expected 14 FDM printers, got {len(printers)}"
    assert all(h.printer_tech_of(p) == "fdm" for p in printers)


@h.test_case(id="T1-14-4", tier=1, feature_id="#14", title="profiles --tech sla returns 3 MSLA printers", requires=("forma_print",))
def t1_14_4() -> None:
    _, data = h.run_forma_print_json(["profiles", "--tech", "sla"])
    printers = h.extract_printers(data)
    assert len(printers) == 3, f"Expected 3 SLA printers, got {len(printers)}"
    assert all(h.printer_tech_of(p) in ("sla", "msla") for p in printers)


@h.test_case(id="T1-14-5", tier=1, feature_id="#14", title="profiles --tech sls returns 1 SLS printer", requires=("forma_print",))
def t1_14_5() -> None:
    _, data = h.run_forma_print_json(["profiles", "--tech", "sls"])
    printers = h.extract_printers(data)
    assert len(printers) == 1, f"Expected 1 SLS printer, got {len(printers)}"
    assert h.printer_id_of(printers[0]) == "formlabs_fuse_1p"


# ===========================================================================
# #15: R6.3 Unit bridge (m|mm|auto + --scale) (5 tests)
# ===========================================================================

@h.test_case(id="T1-15-1", tier=1, feature_id="#15", title="--unit m scales 0.04x0.03x0.02 m box to 40x30x20 mm", requires=("forma_print",))
def t1_15_1() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "m", "--printer", "bambu_x1c"])
    sz = h.extract_bbox_size_mm(data)
    assert sz is not None, f"Could not extract bbox size from check JSON: {data}"
    assert all(abs(a - b) < 0.5 for a, b in zip(sorted(sz), [20.0, 30.0, 40.0])), f"Expected 40x30x20 mm, got {sz}"


@h.test_case(id="T1-15-2", tier=1, feature_id="#15", title="--unit mm keeps 40x30x20 box as 40x30x20 mm", requires=("forma_print",))
def t1_15_2() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "box_mm.forma"), "--unit", "mm", "--printer", "bambu_x1c"])
    sz = h.extract_bbox_size_mm(data)
    assert sz is not None
    assert all(abs(a - b) < 0.5 for a, b in zip(sorted(sz), [20.0, 30.0, 40.0])), f"Expected 40x30x20 mm, got {sz}"


@h.test_case(id="T1-15-3", tier=1, feature_id="#15", title="--unit auto on box_meters.forma resolves to 40x30x20 mm", requires=("forma_print",))
def t1_15_3() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "auto", "--printer", "bambu_x1c"])
    sz = h.extract_bbox_size_mm(data)
    assert sz is not None
    assert all(abs(a - b) < 0.5 for a, b in zip(sorted(sz), [20.0, 30.0, 40.0])), f"Expected 40x30x20 mm, got {sz}"


@h.test_case(id="T1-15-4", tier=1, feature_id="#15", title="--unit auto on cube_40mm.stl keeps 40x40x40 mm", requires=("forma_print",))
def t1_15_4() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "cube_40mm.stl"), "--unit", "auto", "--printer", "bambu_x1c"])
    sz = h.extract_bbox_size_mm(data)
    assert sz is not None
    assert all(abs(a - 40.0) < 0.5 for a in sz), f"Expected 40x40x40 mm, got {sz}"


@h.test_case(id="T1-15-5", tier=1, feature_id="#15", title="--scale 2.0 doubles output dimensions", requires=("forma_print",))
def t1_15_5() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "m", "--scale", "2.0", "--printer", "bambu_x1c"])
    sz = h.extract_bbox_size_mm(data)
    assert sz is not None
    assert all(abs(a - b) < 0.5 for a, b in zip(sorted(sz), [40.0, 60.0, 80.0])), f"Expected 80x60x40 mm, got {sz}"


# ===========================================================================
# #16: R6.4 BVH & pure-Rust DFM audit (5 tests)
# ===========================================================================

@h.test_case(id="T1-16-1", tier=1, feature_id="#16", title="Clean printable box passes on bambu_x1c + PLA", requires=("forma_print",))
def t1_16_1() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--printer", "bambu_x1c", "--material", "PLA"])
    h.assert_check_clean(data, "clean box_meters on bambu_x1c")


@h.test_case(id="T1-16-2", tier=1, feature_id="#16", title="Oversized part fails build-volume check", requires=("forma_print",))
def t1_16_2() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "oversized_part.forma"), "--printer", "bambu_x1c", "--material", "PLA"], allow_nonzero=True)
    h.assert_check_flags(data, ("volume", "bound", "fit", "size", "exceed", "dimension", "build"), "oversized_part on bambu_x1c")


@h.test_case(id="T1-16-3", tier=1, feature_id="#16", title="Overhang cone (>45° FDM) flagged", requires=("forma_print",))
def t1_16_3() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "overhang_cone.forma"), "--printer", "bambu_a1_mini", "--material", "PLA"], allow_nonzero=True)
    h.assert_check_flags(data, ("overhang", "angle", "support"), "overhang_cone on bambu_a1_mini")


@h.test_case(id="T1-16-4", tier=1, feature_id="#16", title="Floating island flagged", requires=("forma_print",))
def t1_16_4() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "floating_island.forma"), "--printer", "bambu_x1c", "--material", "PLA"], allow_nonzero=True)
    h.assert_check_flags(data, ("island", "float", "unsupported", "disconnected"), "floating_island on bambu_x1c")


@h.test_case(id="T1-16-5", tier=1, feature_id="#16", title="Thin wall (<0.4 mm) flagged", requires=("forma_print",))
def t1_16_5() -> None:
    _, data = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "thin_wall.forma"), "--printer", "bambu_x1c", "--material", "PLA"], allow_nonzero=True)
    h.assert_check_flags(data, ("thin", "wall", "thickness"), "thin_wall on bambu_x1c")


# ===========================================================================
# #17: R6.5 4-view diagnostic heatmap PNG (5 tests)
# ===========================================================================

@h.test_case(id="T1-17-1", tier=1, feature_id="#17", title="check --heatmap creates valid PNG file", requires=("forma_print",))
def t1_17_1() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "heatmap.png"
        proc = h.run_forma_print(["check", str(h.FIXTURES_DIR / "overhang_cone.forma"), "--heatmap", str(out), "--json"])
        assert proc.returncode == 0 or out.is_file()
        info = h.inspect_png(out)
        assert info["idat_bytes"] > 0
        assert info["width"] >= 128 and info["distinct_colors_sampled"] >= 2


@h.test_case(id="T1-17-2", tier=1, feature_id="#17", title="Heatmap PNG has valid signature, IHDR, IDAT, IEND", requires=("forma_print",))
def t1_17_2() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "heatmap.png"
        proc = h.run_forma_print(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--heatmap", str(out)])
        assert proc.returncode == 0, f"check --heatmap failed on clean box_meters: {proc.stdout}\n{proc.stderr}"
        info = h.inspect_png(out)
        assert info["chunk_types"][0] == "IHDR"
        assert info["chunk_types"][-1] == "IEND"
        assert "IDAT" in info["chunk_types"]
        assert info["width"] >= 128 and info["distinct_colors_sampled"] >= 2


@h.test_case(id="T1-17-3", tier=1, feature_id="#17", title="Heatmap PNG dimensions are square >= 128x128", requires=("forma_print",))
def t1_17_3() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "heatmap.png"
        proc = h.run_forma_print(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--heatmap", str(out)])
        assert proc.returncode == 0, f"check --heatmap failed on clean box_meters: {proc.stdout}\n{proc.stderr}"
        info = h.inspect_png(out)
        assert info["width"] == info["height"] and info["width"] >= 128


@h.test_case(id="T1-17-4", tier=1, feature_id="#17", title="Heatmap works on .forma, .stl, and .glb inputs", requires=("forma_print",))
def t1_17_4() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        glb_path = td_p / "box.glb"
        r = h.run_forma(["eval", "--strict", "--out", str(glb_path)], stdin_text=(h.FIXTURES_DIR / "box_meters.forma").read_text())
        assert r.returncode == 0 and glb_path.is_file()
        for label, inp in [
            ("forma", h.FIXTURES_DIR / "box_meters.forma"),
            ("stl", h.FIXTURES_DIR / "cube_40mm.stl"),
            ("glb", glb_path),
        ]:
            out = td_p / f"hm_{label}.png"
            proc = h.run_forma_print(["check", str(inp), "--heatmap", str(out)])
            assert proc.returncode == 0, f"check --heatmap failed on {label}: {proc.stdout}\n{proc.stderr}"
            info = h.inspect_png(out)
            assert info["width"] >= 128


@h.test_case(id="T1-17-5", tier=1, feature_id="#17", title="Heatmap PNG on failing part differs visually from clean part", requires=("forma_print",))
def t1_17_5() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        clean_png = td_p / "clean.png"
        fail_png = td_p / "fail.png"
        h.run_forma_print(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--heatmap", str(clean_png)])
        h.run_forma_print(["check", str(h.FIXTURES_DIR / "overhang_cone.forma"), "--heatmap", str(fail_png)])
        assert clean_png.read_bytes() != fail_png.read_bytes()


# ===========================================================================
# #18: R6.6 Auto-orientation solver (5 tests)
# ===========================================================================

@h.test_case(id="T1-18-1", tier=1, feature_id="#18", title="Upside-down T-bracket flips to minimize overhangs/islands", requires=("forma_print",))
def t1_18_1() -> None:
    with h.temp_dir() as td:
        out_mesh = pathlib.Path(td) / "oriented.stl"
        _, data = h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / "upside_down_t.forma"), "--out", str(out_mesh)])
        assert out_mesh.is_file()
        stl_info = h.inspect_stl(out_mesh)
        assert abs(stl_info["bbox_min"][2]) < 0.5, f"Expected z0=0 after orient, got {stl_info['bbox_min']}"
        assert isinstance(data, dict), f"Expected orient JSON dict, got {type(data).__name__}"
        assert data.get("rotated_from_input") is True, f"Expected upside_down_t to rotate, got {data.get('rotated_from_input')!r}"
        assert data.get("report", {}).get("printable") is True, f"Expected oriented upside_down_t printable=True, got {data.get('report')!r}"


@h.test_case(id="T1-18-2", tier=1, feature_id="#18", title="Tall unstable bar lays flat to reduce Z-height/tipping", requires=("forma_print",))
def t1_18_2() -> None:
    with h.temp_dir() as td:
        out_mesh = pathlib.Path(td) / "oriented_tall.stl"
        h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / "tall_unstable.forma"), "--out", str(out_mesh)])
        stl_info = h.inspect_stl(out_mesh)
        assert stl_info["size"][2] < 85.0, f"Expected tall part to lay flatter (Z < 85 mm), got {stl_info['size']}"


@h.test_case(id="T1-18-3", tier=1, feature_id="#18", title="Oriented part rests cleanly at z0 = 0", requires=("forma_print",))
def t1_18_3() -> None:
    with h.temp_dir() as td:
        out_mesh = pathlib.Path(td) / "oriented_z0.stl"
        _, data = h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / "overhang_cone.forma"), "--out", str(out_mesh)])
        stl_info = h.inspect_stl(out_mesh)
        assert abs(stl_info["bbox_min"][2]) < 1e-2, f"Expected z_min ~ 0, got {stl_info['bbox_min'][2]}"
        assert isinstance(data, dict), f"Expected orient JSON dict, got {type(data).__name__}"
        assert data.get("rotated_from_input") is True, f"Expected overhang_cone to rotate, got {data.get('rotated_from_input')!r}"
        assert data.get("report", {}).get("checks", {}).get("overhangs") == "pass", (
            f"Expected overhangs check to pass after orient, got {data.get('report', {}).get('checks')!r}"
        )


@h.test_case(id="T1-18-4", tier=1, feature_id="#18", title="orient --out writes valid mesh (.stl and .glb)", requires=("forma_print",))
def t1_18_4() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        out_stl = td_p / "out.stl"
        out_glb = td_p / "out.glb"
        h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / "upside_down_t.forma"), "--out", str(out_stl)])
        h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / "upside_down_t.forma"), "--out", str(out_glb)])
        assert h.inspect_stl(out_stl)["triangles"] > 0
        assert out_glb.read_bytes()[:4] == b"glTF"


@h.test_case(id="T1-18-5", tier=1, feature_id="#18", title="orient --json reports structured orientation metrics", requires=("forma_print",))
def t1_18_5() -> None:
    _, data = h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / "upside_down_t.forma")])
    blob = json.dumps(data).lower()
    assert any(k in blob for k in ("score", "overhang", "rotation", "matrix", "euler", "bed"))


# ===========================================================================
# #19: R6.7 mm-scaled Deflate .3mf & .step export (5 tests)
# ===========================================================================

@h.test_case(id="T1-19-1", tier=1, feature_id="#19", title="Exported .3mf is valid PKZIP Deflate (compress_type==8)", requires=("forma_print",))
def t1_19_1() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "part.3mf"
        h.run_forma_print_json(["export", str(h.FIXTURES_DIR / "box_meters.forma"), "--out", str(out)])
        info = h.inspect_3mf(out)
        assert info["total_compressed"] < info["total_uncompressed"]


@h.test_case(id="T1-19-2", tier=1, feature_id="#19", title=".3mf contains [Content_Types].xml, _rels/.rels, 3D/3dmodel.model", requires=("forma_print",))
def t1_19_2() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "part.3mf"
        h.run_forma_print_json(["export", str(h.FIXTURES_DIR / "box_meters.forma"), "--out", str(out)])
        info = h.inspect_3mf(out)
        for req in ("[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"):
            assert req in info["entries"]


@h.test_case(id="T1-19-3", tier=1, feature_id="#19", title="3D/3dmodel.model has unit='millimeter' and mm vertex coords", requires=("forma_print",))
def t1_19_3() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "part.3mf"
        h.run_forma_print_json(["export", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "m", "--out", str(out)])
        info = h.inspect_3mf(out)
        assert info["unit"] == "millimeter"
        assert all(abs(a - b) < 0.5 for a, b in zip(sorted(info["size"]), [20.0, 30.0, 40.0]))


@h.test_case(id="T1-19-4", tier=1, feature_id="#19", title=".3mf contains slicer Metadata configs & 256x256 plate_1.png", requires=("forma_print",))
def t1_19_4() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "part.3mf"
        h.run_forma_print_json(["export", str(h.FIXTURES_DIR / "box_meters.forma"), "--out", str(out)])
        info = h.inspect_3mf(out)
        assert info["thumbnail"]["width"] == 256 and info["thumbnail"]["height"] == 256
        assert "filament_colour" in info["project_settings"]
        assert "filament_type" in info["project_settings"]


@h.test_case(id="T1-19-5", tier=1, feature_id="#19", title="Exported .step has ISO-10303-21, SI_UNIT(.MILLI.,.METRE.), and mm coords", requires=("forma_print",))
def t1_19_5() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "part.step"
        h.run_forma_print_json(["export", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "m", "--out", str(out)])
        info = h.inspect_step(out)
        assert info["has_automotive_design"]
        assert all(abs(a - b) < 0.5 for a, b in zip(sorted(info["size"]), [20.0, 30.0, 40.0]))


# ===========================================================================
# #20: R6.8 Library, CLI & opt-in --mcp surface (5 tests)
# ===========================================================================

@h.test_case(id="T1-20-1", tier=1, feature_id="#20", title="forma-print --mcp initialize + ping succeed", requires=("forma_print",))
def t1_20_1() -> None:
    bin_path = h.require_forma_print()
    with h.McpClient([str(bin_path), "--mcp"]) as mcp:
        init = mcp.initialize()
        assert "protocolVersion" in init
        pong = mcp.ping()
        assert isinstance(pong, dict)


@h.test_case(id="T1-20-2", tier=1, feature_id="#20", title="forma-print --mcp tools/list exposes 4 expected tools", requires=("forma_print",))
def t1_20_2() -> None:
    bin_path = h.require_forma_print()
    with h.McpClient([str(bin_path), "--mcp"]) as mcp:
        mcp.initialize()
        tools = mcp.tools_list()
    names = {t["name"] for t in tools}
    assert {"print_check", "print_prep", "print_export", "print_profiles"}.issubset(names), f"Got tools: {names}"


@h.test_case(id="T1-20-3", tier=1, feature_id="#20", title="MCP print_profiles returns printers and materials", requires=("forma_print",))
def t1_20_3() -> None:
    bin_path = h.require_forma_print()
    with h.McpClient([str(bin_path), "--mcp"]) as mcp:
        mcp.initialize()
        res = mcp.tools_call("print_profiles", {})
    assert not res.get("isError"), f"print_profiles errored: {res}"
    text = "\n".join(c.get("text", "") for c in res.get("content", []))
    assert "bambu_x1c" in text and "PLA" in text


@h.test_case(id="T1-20-4", tier=1, feature_id="#20", title="MCP print_check audits geometry", requires=("forma_print",))
def t1_20_4() -> None:
    bin_path = h.require_forma_print()
    with h.McpClient([str(bin_path), "--mcp"]) as mcp:
        mcp.initialize()
        tools = mcp.tools_list()
        clean_args = h.build_mcp_tool_args(
            tools,
            "print_check",
            input_path=str(h.FIXTURES_DIR / "box_meters.forma"),
            printer="bambu_x1c",
            material="PLA",
        )
        res = mcp.tools_call("print_check", clean_args)
        assert not res.get("isError"), f"print_check errored on clean box: {res}"
        text = "\n".join(c.get("text", "") for c in res.get("content", [])).strip()
        assert text, "print_check returned empty text"

        parsed_clean = None
        try:
            parsed_clean = json.loads(text)
        except json.JSONDecodeError:
            parsed_clean = None

        if isinstance(parsed_clean, dict):
            h.assert_check_clean(parsed_clean, "MCP print_check box_meters")
            sz = h.extract_bbox_size_mm(parsed_clean)
            if sz is not None:
                assert all(abs(a - b) < 0.5 for a, b in zip(sorted(sz), [20.0, 30.0, 40.0])), (
                    f"Unexpected MCP print_check bbox size: {sz}"
                )
            else:
                blob = json.dumps(parsed_clean).lower()
                dfm_markers = (
                    "watertight",
                    "manifold",
                    "overhang",
                    "wall",
                    "island",
                    "bbox",
                    "size",
                    "volume",
                    "triangle",
                    "passed",
                    "printable",
                    "checks",
                    "issues",
                    "warnings",
                )
                assert sum(1 for m in dfm_markers if m in blob) >= 2, (
                    f"MCP print_check JSON lacks geometry/DFM semantic content: {text[:500]}"
                )
        else:
            low = text.lower()
            geom_hits = sum(
                1
                for m in ("40", "30", "20", "watertight", "overhang", "wall", "bbox", "size", "volume", "pass")
                if m in low
            )
            assert geom_hits >= 2, f"MCP print_check text lacks geometry/DFM semantic content: {text[:500]}"

        bad_args = h.build_mcp_tool_args(
            tools,
            "print_check",
            input_path=str(h.FIXTURES_DIR / "oversized_part.forma"),
            printer="bambu_x1c",
            material="PLA",
        )
        bad_res = mcp.tools_call("print_check", bad_args)
        bad_text = "\n".join(c.get("text", "") for c in bad_res.get("content", [])).strip()
        assert not bad_res.get("isError"), (
            f"MCP print_check returned unexpected tool error on oversized_part: {bad_text}"
        )
        assert bad_text, "print_check returned empty text on oversized_part"
        try:
            parsed_bad = json.loads(bad_text)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"MCP print_check did not return valid JSON on oversized_part: {bad_text[:500]}"
            ) from exc
        assert isinstance(parsed_bad, dict), (
            f"Expected JSON object from MCP print_check on oversized_part, got {type(parsed_bad).__name__}"
        )
        h.assert_check_flags(
            parsed_bad,
            ("volume", "bound", "fit", "size", "exceed", "dimension", "build", "400"),
            "MCP print_check oversized_part",
        )


@h.test_case(id="T1-20-5", tier=1, feature_id="#20", title="MCP print_prep + print_export produce valid .3mf", requires=("forma_print",))
def t1_20_5() -> None:
    bin_path = h.require_forma_print()
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "mcp_out.3mf"
        with h.McpClient([str(bin_path), "--mcp"]) as mcp:
            mcp.initialize()
            tools = mcp.tools_list()
            prep_args = h.build_mcp_tool_args(
                tools,
                "print_prep",
                input_path=str(h.FIXTURES_DIR / "upside_down_t.forma"),
                printer="bambu_x1c",
            )
            prep = mcp.tools_call("print_prep", prep_args)
            assert not prep.get("isError"), f"print_prep errored: {prep}"
            exp_args = h.build_mcp_tool_args(
                tools,
                "print_export",
                input_path=str(h.FIXTURES_DIR / "upside_down_t.forma"),
                out_path=str(out),
                printer="bambu_x1c",
                orient=True,
            )
            exp = mcp.tools_call("print_export", exp_args)
            assert not exp.get("isError"), f"print_export errored: {exp}"
        info = h.inspect_3mf(out)
        assert info["unit"] == "millimeter"
