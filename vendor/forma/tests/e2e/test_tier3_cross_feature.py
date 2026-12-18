"""Tier 3 E2E Tests: Cross-Feature End-to-End Workflows (20 tests)."""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import sqlite3
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from typing import Any

import helpers as h


def _query_rag_json(
    query: str,
    *,
    domain: str | None = None,
    top_k: int = 5,
    db_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    script = h.require_research_file("rag/query_rag.py")
    help_text = h.run_cmd(["python3", str(script), "--help"]).stdout.lower()
    assert "--json" in help_text, "query_rag.py must support --json"
    cmd = ["python3", str(script)]
    if "--query" in help_text:
        cmd.extend(["--query", query])
    elif "-q " in help_text or "-q," in help_text:
        cmd.extend(["-q", query])
    else:
        cmd.append(query)
    if domain is not None:
        assert "--domain" in help_text, "query_rag.py must support --domain"
        cmd.extend(["--domain", domain])
    if "--top-k" in help_text:
        cmd.extend(["--top-k", str(top_k)])
    if db_path is not None:
        assert "--db" in help_text, "query_rag.py must support --db"
        cmd.extend(["--db", str(db_path)])
    cmd.append("--json")
    proc = h.run_cmd(cmd)
    assert proc.returncode == 0, f"query_rag.py failed: {proc.stdout}\n{proc.stderr}"
    raw = proc.stdout.strip()
    assert raw, f"query_rag.py returned empty output for query={query!r}"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"query_rag.py did not emit valid JSON: {raw[:300]!r}") from exc
    assert isinstance(payload, dict), f"Expected JSON object from query_rag.py, got {type(payload).__name__}"
    return payload


def _assert_rag_results(
    query: str,
    *,
    domain: str | None = None,
    top_k: int = 5,
    db_path: pathlib.Path | None = None,
    all_in_domain: str | None = None,
    expected_domains: set[str] | None = None,
    required_entities: set[str] | None = None,
    any_entities: set[str] | None = None,
    all_keywords: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    payload = _query_rag_json(query, domain=domain, top_k=top_k, db_path=db_path)
    results = payload.get("results")
    assert isinstance(results, list), f"Expected 'results' list, got {type(results).__name__}: {payload!r}"
    assert 1 <= len(results) <= top_k, f"Expected 1..{top_k} results for {query!r}, got {len(results)}"

    for idx, r in enumerate(results):
        assert isinstance(r, dict), f"Result[{idx}] is not a dict: {r!r}"
        for field in ("chunk_id", "domain", "entity_id", "section", "snippet"):
            val = r.get(field)
            assert isinstance(val, str) and val.strip(), f"Result[{idx}] missing non-empty {field!r}: {r!r}"
        src_url = r.get("source_url", "")
        assert h.is_valid_http_url(src_url), f"Result[{idx}] invalid source_url {src_url!r}: {r!r}"

    domains = {r["domain"] for r in results}
    entities = {r["entity_id"] for r in results}

    if all_in_domain is not None:
        assert domains == {all_in_domain}, f"Expected all results in domain={all_in_domain!r}, got {domains}"
    if expected_domains is not None:
        assert expected_domains.issubset(domains), (
            f"Expected domains {sorted(expected_domains)} in results, got {sorted(domains)}"
        )
    if required_entities is not None:
        assert required_entities.issubset(entities), (
            f"Expected entities {sorted(required_entities)} in results, got {sorted(entities)}"
        )
    if any_entities is not None:
        assert any_entities & entities, (
            f"Expected at least one of {sorted(any_entities)} in results, got {sorted(entities)}"
        )

    if all_keywords:
        # Check ONLY payload["results"], never outer payload["query"] / payload["filters"].
        results_blob = json.dumps(results, ensure_ascii=False).lower()
        missing_kw = [kw for kw in all_keywords if kw.lower() not in results_blob]
        assert not missing_kw, f"Keywords {missing_kw} missing from RAG results for {query!r}: {results_blob[:600]}"

    return results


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


def _count_png_red_pixels(path: pathlib.Path) -> int:
    h.inspect_png(path)
    data = path.read_bytes()
    pos = 8
    w = 0
    ht = 0
    ct = 0
    idat_parts: list[bytes] = []
    while pos < len(data):
        length, ctype_b = struct.unpack(">I4s", data[pos : pos + 8])
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype_b == b"IHDR":
            w, ht, bd, ct, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
            assert bd == 8 and comp == 0 and filt == 0 and interlace == 0
        elif ctype_b == b"IDAT":
            idat_parts.append(payload)
        elif ctype_b == b"IEND":
            break
    assert ct in (2, 6), f"Expected RGB/RGBA PNG (color_type 2 or 6), got {ct}"
    bpp = 3 if ct == 2 else 4
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    assert len(raw) == ht * (1 + stride)

    prev = bytearray(stride)
    idx = 0
    red_count = 0
    for _ in range(ht):
        ftype = raw[idx]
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
        for x in range(0, stride, bpp):
            r, g, b = scan[x], scan[x + 1], scan[x + 2]
            if r > g + 40 and r > b + 40:
                red_count += 1
        prev = scan
    return red_count


_IDENTITY_MAT: tuple[float, ...] = (
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0,
    0.0, 0.0, 0.0,
)


def _parse_3mf_mat(attr: str | None) -> tuple[float, ...]:
    if not attr or not attr.strip():
        return _IDENTITY_MAT
    parts = [float(x) for x in attr.strip().split()]
    assert len(parts) == 12, f"Expected 12-float 3MF matrix, got {attr!r}"
    return tuple(parts)


def _compose_3mf_mat(local_m: tuple[float, ...], parent_m: tuple[float, ...]) -> tuple[float, ...]:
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
    return tuple(
        sum(a[r][k] * b[k][c] for k in range(4))
        for r in range(4)
        for c in range(3)
    )


def _apply_3mf_mat(m: tuple[float, ...], pt: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = pt
    return (
        x * m[0] + y * m[3] + z * m[6] + m[9],
        x * m[1] + y * m[4] + z * m[7] + m[10],
        x * m[2] + y * m[5] + z * m[8] + m[11],
    )


def _extract_3mf_world_vertices(path: pathlib.Path) -> list[tuple[float, float, float]]:
    with zipfile.ZipFile(path, "r") as zf:
        root = ET.fromstring(zf.read("3D/3dmodel.model").decode("utf-8"))
    objects_by_id: dict[str, dict[str, Any]] = {}
    build_items: list[tuple[str, tuple[float, ...]]] = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "object":
            oid = el.attrib.get("id")
            if oid:
                verts = [
                    (float(sub.attrib["x"]), float(sub.attrib["y"]), float(sub.attrib["z"]))
                    for sub in el.iter()
                    if sub.tag.split("}")[-1] == "vertex"
                ]
                comps = [
                    (sub.attrib["objectid"], _parse_3mf_mat(sub.attrib.get("transform")))
                    for sub in el.iter()
                    if sub.tag.split("}")[-1] == "component" and sub.attrib.get("objectid")
                ]
                objects_by_id[oid] = {"vertices": verts, "components": comps}
        elif tag == "item":
            oid = el.attrib.get("objectid")
            if oid:
                build_items.append((oid, _parse_3mf_mat(el.attrib.get("transform"))))

    world_pts: list[tuple[float, float, float]] = []

    def _walk(oid: str, mat: tuple[float, ...], seen: set[str]) -> None:
        if oid in seen or oid not in objects_by_id:
            return
        seen.add(oid)
        obj = objects_by_id[oid]
        for pt in obj["vertices"]:
            world_pts.append(_apply_3mf_mat(mat, pt))
        for child_oid, comp_mat in obj["components"]:
            _walk(child_oid, _compose_3mf_mat(comp_mat, mat), seen)
        seen.remove(oid)

    for oid, item_mat in build_items:
        _walk(oid, item_mat, set())
    assert world_pts, f"No world vertices extracted from {path}"
    return world_pts


def _parse_mcp_json_result(resp: dict[str, Any], label: str) -> Any:
    assert not resp.get("isError"), f"{label} returned isError=true: {resp}"
    content = resp.get("content")
    assert isinstance(content, list) and content, f"{label} missing content list: {resp}"
    item = content[0]
    assert isinstance(item, dict) and item.get("type") == "text", f"{label} content[0] not text: {item}"
    text = item.get("text")
    assert isinstance(text, str) and text.strip(), f"{label} content[0].text empty: {item}"
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"{label} content[0].text is not valid JSON: {text[:300]!r}") from exc


@h.test_case(id="T3-01", tier=3, feature_id="#2", title="RAG query for slicer 3MF metadata cross-checked against exported .3mf", requires=("research", "forma_print"))
def t3_01() -> None:
    _assert_rag_results(
        "OrcaSlicer PrusaSlicer 3mf model_settings.config Slic3r_PE_model.config",
        domain="software",
        top_k=5,
        all_in_domain="software",
        any_entities={"orcaslicer", "prusaslicer"},
        all_keywords=("model_settings.config", "slic3r_pe_model.config", "3mf"),
    )
    with h.temp_dir() as td:
        out_3mf = pathlib.Path(td) / "cross.3mf"
        _, exp_json = h.run_forma_print_json(
            ["export", str(h.FIXTURES_DIR / "multi_color_ams.forma"), "--out", str(out_3mf)]
        )
        assert exp_json.get("ok") is True
        info = h.inspect_3mf(out_3mf)
        assert info["basematerials"] >= 1 or info["colorgroups"] >= 1
        assert "Metadata/model_settings.config" in info["entries"]
        assert "Metadata/Slic3r_PE_model.config" in info["entries"]


@h.test_case(id="T3-02", tier=3, feature_id="#3", title="RAG query for mesh analysis libraries cross-checked against forma-print check", requires=("research", "forma_print"))
def t3_02() -> None:
    _assert_rag_results(
        "Manifold lib3mf trimesh watertight mesh repair",
        domain="software",
        top_k=5,
        all_in_domain="software",
        any_entities={"manifold", "lib3mf", "trimesh"},
        all_keywords=("watertight",),
    )
    _, rep = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--printer", "bambu_x1c"])
    h.assert_check_clean(rep, "box_meters check")
    assert rep.get("printer_id") == "bambu_x1c"
    sz = h.extract_bbox_size_mm(rep)
    assert sz is not None
    assert all(abs(a - b) < 0.5 for a, b in zip(sorted(sz), [20.0, 30.0, 40.0]))


@h.test_case(id="T3-03", tier=3, feature_id="#4", title="RAG query for Moonraker/OctoPrint upload API & LAN auth workflow", requires=("research",))
def t3_03() -> None:
    _assert_rag_results(
        "Moonraker OctoPrint file upload HTTP API key LAN",
        domain="software",
        top_k=5,
        all_in_domain="software",
        required_entities={"moonraker", "octoprint"},
        all_keywords=("http", "rest", "api", "x-api-key", "push"),
    )


@h.test_case(id="T3-04", tier=3, feature_id="#5", title="RAG query linking Klipper firmware to Voron profile & check", requires=("research", "forma_print"))
def t3_04() -> None:
    _assert_rag_results(
        "Klipper CoreXY kinematics Voron",
        top_k=5,
        required_entities={"klipper", "voron_design"},
    )
    _, prof = h.run_forma_print_json(["profiles", "--tech", "fdm"])
    ids = {h.printer_id_of(p) for p in h.extract_printers(prof)}
    assert "voron_24_300" in ids
    _, rep = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--printer", "voron_24_300", "--material", "ABS"]
    )
    h.assert_check_clean(rep, "voron_24_300 + ABS")
    assert rep.get("printer_id") == "voron_24_300"
    assert rep.get("material_id") == "ABS"


@h.test_case(id="T3-05", tier=3, feature_id="#6", title="RAG query comparing programmatic CAD (BOSL2/CadQuery) to Forma-Pipe + forma-print", requires=("research", "forma_print"))
def t3_05() -> None:
    _assert_rag_results(
        "CadQuery BOSL2 OpenSCAD programmatic CAD 3D printing",
        domain="software",
        top_k=5,
        all_in_domain="software",
        any_entities={"cadquery", "bosl2", "openscad"},
    )
    with h.temp_dir() as td:
        step = pathlib.Path(td) / "cad.step"
        _, exp_json = h.run_forma_print_json(
            ["export", str(h.FIXTURES_DIR / "functional_bracket.forma"), "--out", str(step)]
        )
        assert exp_json.get("ok") is True
        step_info = h.inspect_step(step)
        assert step_info["cartesian_points"] > 0
        assert step_info["has_automotive_design"] is True
        assert all(dim > 10.0 for dim in step_info["size"])


@h.test_case(id="T3-06", tier=3, feature_id="#7", title="RAG query for nurb checks.py / printers.toml retrieves software & report context", requires=("research",))
def t3_06() -> None:
    report = h.require_research_file("reports/nurb_inspection.md").read_text(encoding="utf-8").lower()
    assert "checks.py" in report and ("printers.toml" in report or "printer.toml" in report)
    _assert_rag_results(
        "nurb checks.py printers.toml",
        top_k=5,
        expected_domains={"report", "software"},
        required_entities={"nurb_inspection", "nurb"},
        all_keywords=("checks.py", "printers.toml"),
    )


@h.test_case(id="T3-07", tier=3, feature_id="#8", title="Cross-check manufacturer protocols/sensors (Bambu LAN, PrusaLink, Klipper/Moonraker) in RAG", requires=("research",))
def t3_07() -> None:
    _assert_rag_results(
        "Bambu Lab LAN developer mode MQTT FTPS",
        domain="manufacturer",
        top_k=5,
        all_in_domain="manufacturer",
        required_entities={"bambu_lab"},
        all_keywords=("mqtt", "ftps"),
    )
    _assert_rag_results(
        "PrusaLink Prusa Connect telemetry sensor",
        domain="manufacturer",
        top_k=5,
        all_in_domain="manufacturer",
        required_entities={"prusa_research"},
        all_keywords=("prusalink", "prusa connect"),
    )
    _assert_rag_results(
        "Voron Klipper Moonraker telemetry sensor",
        domain="manufacturer",
        top_k=5,
        all_in_domain="manufacturer",
        required_entities={"voron_design"},
        all_keywords=("klipper", "moonraker"),
    )


@h.test_case(id="T3-08", tier=3, feature_id="#9", title="RAG academic papers for overhang + floating island + wall thickness align with DFM audit", requires=("research", "forma_print"))
def t3_08() -> None:
    results = _assert_rag_results(
        "overhang angle support minimization thin wall thickness",
        domain="paper",
        top_k=5,
        all_in_domain="paper",
        any_entities={
            "vanek-2014-clever-support",
            "gaynor-2016-overhang-topology",
            "wu-2016-rhombic-infill",
            "wang-2013-skin-frame",
            "dumas-2014-bridging-the-gap",
            "telea-2011-voxel-printability",
        },
        all_keywords=("overhang", "wall", "support"),
    )
    assert any(
        isinstance(r.get("metadata"), dict)
        and isinstance(r["metadata"].get("doi_or_arxiv_id"), str)
        and (
            r["metadata"]["doi_or_arxiv_id"].strip().startswith("10.")
            or "arxiv" in r["metadata"]["doi_or_arxiv_id"].lower()
        )
        for r in results
    ), f"Expected valid DOI/arXiv metadata in paper RAG results: {results!r}"
    proc, rep = h.run_forma_print_json(
        ["check", str(h.FIXTURES_DIR / "thin_wall.forma"), "--printer", "bambu_x1c"],
        allow_nonzero=True,
    )
    assert proc.returncode == 3
    assert rep.get("printable") is False
    assert rep.get("checks", {}).get("wall_thickness") == "fail"
    h.assert_check_flags(rep, ("thin", "wall", "thickness"), "thin_wall")


@h.test_case(id="T3-09", tier=3, feature_id="#10", title="Full build_rag.py -> query_rag.py pipeline into isolated temp SQLite across 3 domains", requires=("research",))
def t3_09() -> None:
    build_script = h.require_research_file("rag/build_rag.py")
    help_text = h.run_cmd(["python3", str(build_script), "--help"]).stdout.lower()
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        tmp_db = td_p / "isolated.sqlite"
        if "--out" in help_text:
            proc = h.run_cmd(["python3", str(build_script), "--out", str(tmp_db)])
        elif "--db" in help_text:
            proc = h.run_cmd(["python3", str(build_script), "--db", str(tmp_db)])
        else:
            copy_r = td_p / "research"
            shutil.copytree(build_script.parents[1], copy_r)
            proc = h.run_cmd(["python3", str(copy_r / "rag" / "build_rag.py")])
            tmp_db = copy_r / "rag" / "forma_print_kb.sqlite"
        assert proc.returncode == 0
        assert tmp_db.is_file() and tmp_db.stat().st_size > 0

        conn = sqlite3.connect(str(tmp_db))
        try:
            chunks_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        finally:
            conn.close()
        assert chunks_count >= 400 and chunks_count == fts_count, (
            f"Expected chunks == chunks_fts >= 400, got chunks={chunks_count}, fts={fts_count}"
        )

        _assert_rag_results(
            "OrcaSlicer",
            domain="software",
            top_k=3,
            db_path=tmp_db,
            all_in_domain="software",
            required_entities={"orcaslicer"},
        )
        _assert_rag_results(
            "Bambu Lab",
            domain="manufacturer",
            top_k=3,
            db_path=tmp_db,
            all_in_domain="manufacturer",
            required_entities={"bambu_lab"},
        )
        _assert_rag_results(
            "overhang",
            domain="paper",
            top_k=3,
            db_path=tmp_db,
            all_in_domain="paper",
        )

        # Prove query_rag.py genuinely honors --db rather than falling back to the repo DB
        empty_db = td_p / "empty_zero_row.sqlite"
        econn = sqlite3.connect(str(empty_db))
        try:
            econn.executescript(
                """
                CREATE TABLE chunks (
                    chunk_id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    tags_text TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    category TEXT NOT NULL,
                    manufacturer TEXT,
                    tech_json TEXT NOT NULL,
                    protocol_json TEXT NOT NULL,
                    fault_prefix_json TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    tfidf_json TEXT NOT NULL,
                    tfidf_norm REAL NOT NULL,
                    content_hash TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    title, section, entity_id, tags_text, text,
                    content='chunks', content_rowid='rowid', tokenize='porter unicode61'
                );
                CREATE TABLE vocab_idf (
                    term_id INTEGER PRIMARY KEY,
                    term TEXT UNIQUE NOT NULL,
                    df INTEGER NOT NULL,
                    idf REAL NOT NULL
                );
                CREATE TABLE kb_manifest (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
        finally:
            econn.close()
        empty_payload = _query_rag_json("OrcaSlicer", top_k=5, db_path=empty_db)
        assert empty_payload["results"] == []
        assert empty_payload["total_candidates"] == 0


@h.test_case(id="T3-10", tier=3, feature_id="#11", title="validate_kb.py passes end-to-end after fresh temp DB build", requires=("research",))
def t3_10() -> None:
    val_script = h.require_research_file("scripts/validate_kb.py")
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        copy_r = td_p / "research"
        shutil.copytree(val_script.parents[1], copy_r)
        for root_file in ("Cargo.toml", "package.json", ".gitignore"):
            shutil.copy2(h.REPO_ROOT / root_file, td_p / root_file)
        db_file = copy_r / "rag" / "forma_print_kb.sqlite"
        if db_file.exists():
            db_file.unlink()
        assert not db_file.exists()

        build_proc = h.run_cmd(["python3", str(copy_r / "rag" / "build_rag.py")])
        assert build_proc.returncode == 0, f"build_rag.py failed: {build_proc.stdout}\n{build_proc.stderr}"
        assert db_file.is_file() and db_file.stat().st_size > 0

        val_proc = h.run_cmd(["python3", str(copy_r / "scripts" / "validate_kb.py"), "--json"])
        assert val_proc.returncode == 0, f"validate_kb failed after rebuild: {val_proc.stdout}\n{val_proc.stderr}"
        report = json.loads(val_proc.stdout)
        assert report["status"] == "pass"
        assert report["errors"] == []
        checks = {c["name"]: c for c in report["checks"]}
        expected_stages = (
            "stage1_schemas",
            "stage2_corpus",
            "stage3_secrets",
            "stage4_rag_db_and_isolation",
            "stage5_rag_retrieval",
        )
        for stage in expected_stages:
            assert stage in checks, f"Missing stage {stage!r} in validate_kb.py output: {list(checks)}"
            assert checks[stage]["passed"] is True, f"Stage {stage!r} failed: {checks[stage]}"


@h.test_case(id="T3-11", tier=3, feature_id="#12", title="bench_efficiency.py metrics align with efficiency_justification.md", requires=("research",))
def t3_11() -> None:
    doc = h.require_research_file("analysis/efficiency_justification.md").read_text(encoding="utf-8")
    bench = h.require_research_file("scripts/bench_efficiency.py")
    proc = h.run_cmd(["python3", str(bench), "--runs", "3", "--rag-runs", "3", "--json"], timeout=120.0)
    assert proc.returncode == 0, f"bench_efficiency.py failed: {proc.stdout}\n{proc.stderr}"
    assert "Fable" in doc and "token" in doc.lower()

    data = json.loads(proc.stdout)
    bytes_map = data["artifacts"]["bytes"]
    assert bytes_map["forma"] == 1818160 and "1,818,160" in doc
    assert bytes_map["forma_mcp"] == 1775040 and "1,775,040" in doc
    assert bytes_map["forma_wasm"] == 786102 and "786,102" in doc
    assert bytes_map["rag_sqlite"] == 1802240 and "1,802,240" in doc

    iso = data["artifacts"]["workspace_isolation"]
    assert isinstance(iso, dict) and iso and all(v is True for v in iso.values()), f"Workspace isolation failed: {iso}"

    mcp_data = data["mcp"]
    assert mcp_data["core_forma_mcp"]["tools_compact_o200k_tokens"] == 788 and "788" in doc
    assert mcp_data["opt_in_forma_print_mcp"]["tools_compact_o200k_tokens"] == 391 and "391" in doc
    assert mcp_data["combined_tools_compact_o200k_tokens"] == 1179 and "1,179" in doc

    totals = data["rag_benchmarks"]["corpus_totals"]
    assert totals["total_chunks"] == 448 and "448" in doc
    assert totals["citations"]["total_records"] == 130 and "130" in doc
    assert totals["citations"]["unique_primary_source_urls_union"] == 354 and "354" in doc

    top5 = data["rag_benchmarks"]["by_top_k"]["5"]
    assert top5["rank1_hits"] == 18 and top5["queries_total"] == 18 and "18/18" in doc

    cli_b = {item["id"]: item for item in data["cli_benchmarks"]["benchmarks"]}
    assert cli_b["upside_down_t_check_heatmap"]["deterministic"]["volume_cm3"] == 38.88 and "38.88" in doc
    assert cli_b["multi_color_ams_check_heatmap"]["deterministic"]["ams_swaps"] == 2 and "ams_swaps=2" in doc
    assert cli_b["upside_down_t_export_orient_3mf"]["deterministic"]["archive_3mf"]["file_bytes"] == 7509 and "7,509" in doc
    assert cli_b["box_meters_check_heatmap"]["deterministic"]["heatmap_png_bytes"] == 13137 and "13,137" in doc


@h.test_case(id="T3-12", tier=3, feature_id="#13", title="Full core zero-bloat workflow (cargo test + release build + token count + binary sizes)", requires=("core_baseline",))
def t3_12() -> None:
    cargo_toml = (h.REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    dm_match = re.search(r"default-members\s*=\s*\[([^\]]*)\]", cargo_toml, re.DOTALL)
    assert dm_match is not None, "Cargo.toml missing default-members"
    assert "forma-print" not in dm_match.group(1), f"forma-print must not be in default-members: {dm_match.group(1)!r}"

    t_proc = h.run_cmd(["cargo", "test", "--manifest-path", str(h.REPO_ROOT / "Cargo.toml"), "--release"], timeout=180.0)
    assert t_proc.returncode == 0
    b_proc = h.run_cmd(["cargo", "build", "--manifest-path", str(h.REPO_ROOT / "Cargo.toml"), "--release"], timeout=180.0)
    assert b_proc.returncode == 0
    assert h.find_forma_bin().stat().st_size == h.BASELINE_SIZES["forma"]
    assert h.find_forma_mcp_bin().stat().st_size == h.BASELINE_SIZES["forma-mcp"]
    assert (h.REPO_ROOT / "wasm" / "forma.wasm").stat().st_size == h.BASELINE_SIZES["wasm"]
    with h.McpClient([str(h.find_forma_mcp_bin())]) as mcp:
        mcp.initialize()
        tools = mcp.tools_list()
    assert [t.get("name") for t in tools] == ["eval", "inspect", "tx", "export"]
    assert h.count_o200k_tokens(tools) < 800


@h.test_case(id="T3-13", tier=3, feature_id="#14", title="profiles -> check -> export across FDM, SLA, and SLS technologies", requires=("forma_print",))
def t3_13() -> None:
    masses: list[float] = []
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        for tech, expect_tech, mat, expect_pid in [
            ("fdm", "fdm", "PLA", "bambu_x1c"),
            ("sla", "msla", "RESIN_STD", "elegoo_saturn_4_ultra"),
            ("sls", "sls", "SLS_PA12", "formlabs_fuse_1p"),
        ]:
            _, prof = h.run_forma_print_json(["profiles", "--tech", tech])
            printers = h.extract_printers(prof)
            assert printers and all(h.printer_tech_of(p) == expect_tech for p in printers)
            pids = {h.printer_id_of(p) for p in printers}
            assert expect_pid in pids
            mat_ids = {m["id"] if isinstance(m, dict) else m for m in h.extract_materials(prof)}
            assert mat in mat_ids

            _, chk = h.run_forma_print_json(
                ["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--printer", expect_pid, "--material", mat]
            )
            h.assert_check_clean(chk, f"{expect_pid} + {mat}")
            assert chk.get("printer_id") == expect_pid
            assert chk.get("material_id") == mat
            mass_g = chk.get("stats", {}).get("total_mass_g")
            assert isinstance(mass_g, (int, float)) and mass_g > 0
            masses.append(round(float(mass_g), 3))

            out = td_p / f"{tech}.3mf"
            h.run_forma_print_json(
                ["export", str(h.FIXTURES_DIR / "box_meters.forma"), "--printer", expect_pid, "--material", mat, "--out", str(out)]
            )
            info = h.inspect_3mf(out)
            assert info["unit"] == "millimeter"
            assert all(abs(a - b) < 0.5 for a, b in zip(sorted(info["size"]), [20.0, 30.0, 40.0]))
    assert len(set(masses)) == 3, f"Expected distinct masses across PLA/RESIN_STD/SLS_PA12, got {masses}"


@h.test_case(id="T3-14", tier=3, feature_id="#15", title="box_meters.forma -> check --unit m -> export --unit m -> verify mm coords in .3mf and .step", requires=("forma_print",))
def t3_14() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        _, chk = h.run_forma_print_json(["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "m", "--printer", "bambu_x1c"])
        h.assert_check_clean(chk, "box_meters unit m")
        assert chk.get("unit", {}).get("scale_to_mm") == 1000.0
        chk_sz = h.extract_bbox_size_mm(chk)
        assert chk_sz is not None and all(abs(a - b) < 0.5 for a, b in zip(sorted(chk_sz), [20.0, 30.0, 40.0]))
        out_3mf = td_p / "u.3mf"
        out_step = td_p / "u.step"
        h.run_forma_print_json(["export", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "m", "--out", str(out_3mf)])
        h.run_forma_print_json(["export", str(h.FIXTURES_DIR / "box_meters.forma"), "--unit", "m", "--out", str(out_step)])
        m3 = h.inspect_3mf(out_3mf)
        st = h.inspect_step(out_step)
        assert all(abs(a - b) < 0.5 for a, b in zip(sorted(m3["size"]), [20.0, 30.0, 40.0]))
        assert all(abs(a - b) < 0.5 for a, b in zip(sorted(st["size"]), [20.0, 30.0, 40.0]))


@h.test_case(id="T3-15", tier=3, feature_id="#16", title="Combined multi-defect bracket triggers multiple DFM flags cleanly", requires=("forma_print",))
def t3_15() -> None:
    with h.temp_dir() as td:
        bad_script = (
            'a = box(0.03, 0.03, 0.02, z0=0) | shell(0.0003, open_top=true)\n'
            'b = cone(0.010, 0.040, 0.020, at=(0.025, 0, 0), z0=0)\n'
        )
        p = pathlib.Path(td) / "multi_defect.forma"
        p.write_text(bad_script, encoding="utf-8")
        proc, rep = h.run_forma_print_json(["check", str(p), "--printer", "bambu_a1_mini"], allow_nonzero=True)
        assert proc.returncode == 3
        assert rep.get("printable") is False
        checks = rep.get("checks", {})
        assert checks.get("wall_thickness") == "fail"
        assert checks.get("clearance") == "fail"
        assert checks.get("overhangs") in ("warn", "fail")
        h.assert_check_flags(rep, ("wall", "thin"), "T3-15 thin wall")
        h.assert_check_flags(rep, ("overhang", "angle"), "T3-15 overhang")
        h.assert_check_flags(rep, ("clear", "collid", "intersect", "overlap"), "T3-15 clearance/collision")


@h.test_case(id="T3-16", tier=3, feature_id="#17", title="check with both --heatmap and --json on failing overhang bracket", requires=("forma_print",))
def t3_16() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        hm = td_p / "bridge_hm.png"
        proc, rep = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "unsupported_ceiling.forma"), "--printer", "bambu_a1_mini", "--heatmap", str(hm)],
            allow_nonzero=True,
        )
        assert proc.returncode == 3 and rep.get("printable") is False
        assert "Critical" in rep.get("face_severities", {})
        h.assert_check_flags(rep, ("overhang", "bridge", "ceiling", "support"), "unsupported_ceiling")
        info = h.inspect_png(hm)
        assert info["width"] == info["height"] >= 128 and info["distinct_colors_sampled"] >= 3

        bvc_proc, bvc_rep = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "bridge_vs_cantilever.forma"), "--printer", "bambu_a1_mini", "--material", "PLA"],
            allow_nonzero=True,
        )
        assert bvc_proc.returncode == 3 and bvc_rep.get("printable") is False
        assert "Bridge" in bvc_rep.get("face_severities", {})
        assert "Critical" in bvc_rep.get("face_severities", {})
        h.assert_check_flags(
            bvc_rep,
            ("overhang", "bridge", "cantilever", "ceiling", "support", "unsupported"),
            "bridge_vs_cantilever",
        )

        # Clean part renders 0 red pixels; failing part with visible Critical faces renders >0 red pixels
        clean_hm = td_p / "clean_hm.png"
        clean_proc, clean_rep = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "box_meters.forma"), "--printer", "bambu_x1c", "--heatmap", str(clean_hm)]
        )
        assert clean_proc.returncode == 0 and clean_rep.get("printable") is True
        clean_info = h.inspect_png(clean_hm)
        assert clean_info["width"] == clean_info["height"] >= 128 and clean_info["distinct_colors_sampled"] >= 3
        assert _count_png_red_pixels(clean_hm) == 0

        fail_hm = td_p / "fail_visible_hm.png"
        fail_proc, fail_rep = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "functional_bracket.forma"), "--printer", "bambu_x1c", "--heatmap", str(fail_hm)],
            allow_nonzero=True,
        )
        assert fail_proc.returncode == 3 and fail_rep.get("printable") is False
        assert "Critical" in fail_rep.get("face_severities", {})
        fail_info = h.inspect_png(fail_hm)
        assert fail_info["width"] == fail_info["height"] >= 128 and fail_info["distinct_colors_sampled"] >= 3
        assert _count_png_red_pixels(fail_hm) > 0


@h.test_case(id="T3-17", tier=3, feature_id="#18", title="orient upside_down_t -> check oriented mesh -> verify overhang/support issue cleared", requires=("forma_print",))
def t3_17() -> None:
    with h.temp_dir() as td:
        before_proc, before = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "upside_down_t.forma"), "--printer", "bambu_x1c"],
            allow_nonzero=True,
        )
        assert before_proc.returncode == 3 and before.get("printable") is False
        h.assert_check_flags(before, ("overhang", "bridge", "ceiling", "support"), "raw upside_down_t")
        oriented = pathlib.Path(td) / "t_fixed.stl"
        _, ori_json = h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / "upside_down_t.forma"), "--out", str(oriented)])
        assert ori_json.get("rotated_from_input") is True
        assert ori_json.get("report", {}).get("printable") is True
        assert abs(h.inspect_stl(oriented)["bbox_min"][2]) < 1e-2

        _, after = h.run_forma_print_json(["check", str(oriented), "--unit", "mm", "--printer", "bambu_x1c"])
        h.assert_check_clean(after, "oriented upside_down_t")
        assert abs(before["stats"]["volume_cm3"] - after["stats"]["volume_cm3"]) < 0.1


@h.test_case(id="T3-18", tier=3, feature_id="#19", title="Multi-color .forma -> export --orient --out multi.3mf -> full XML/config/thumbnail verification", requires=("forma_print",))
def t3_18() -> None:
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "multi_oriented.3mf"
        _, exp_json = h.run_forma_print_json(
            ["export", str(h.FIXTURES_DIR / "multi_color_ams.forma"), "--printer", "bambu_x1c", "--material", "PLA", "--orient", "--out", str(out)]
        )
        assert exp_json.get("ok") is True and exp_json.get("oriented") is True
        info = h.inspect_3mf(out)
        assert info["unit"] == "millimeter"
        assert abs(info["bbox_min"][2]) < 0.5
        assert info["thumbnail"]["width"] == 256
        assert len(info["project_settings"].get("filament_colour", [])) >= 3
        assert info["basematerials"] >= 1 or info["colorgroups"] >= 1
        assert "extruder" in info["model_settings_xml"].lower()
        assert "extruder" in info["slic3r_pe_xml"].lower()
        assert "printer_id" in info["plate_1"] and "filament_colors" in info["plate_1"]
        assert all(abs(a - b) < 0.5 for a, b in zip(sorted(info["size"]), [28.0, 30.0, 30.0]))


@h.test_case(id="T3-19", tier=3, feature_id="#20", title="Full MCP stateful session: initialize -> print_profiles -> print_check -> print_prep -> print_export", requires=("forma_print",))
def t3_19() -> None:
    bin_path = h.require_forma_print()
    with h.temp_dir() as td:
        out = pathlib.Path(td) / "session.3mf"
        with h.McpClient([str(bin_path), "--mcp"]) as mcp:
            mcp.initialize()
            tools = mcp.tools_list()
            assert len(tools) == 4
            r_prof = mcp.tools_call(
                "print_profiles",
                h.build_mcp_tool_args(tools, "print_profiles", tech="fdm"),
            )
            prof_json = _parse_mcp_json_result(r_prof, "print_profiles")
            printers = h.extract_printers(prof_json)
            assert printers and all(h.printer_tech_of(p) == "fdm" for p in printers)
            assert "bambu_x1c" in {h.printer_id_of(p) for p in printers}

            r_chk = mcp.tools_call(
                "print_check",
                h.build_mcp_tool_args(
                    tools,
                    "print_check",
                    input_path=str(h.FIXTURES_DIR / "upside_down_t.forma"),
                    printer="bambu_x1c",
                ),
            )
            chk_json = _parse_mcp_json_result(r_chk, "print_check")
            assert chk_json.get("printable") is False and chk_json.get("printer_id") == "bambu_x1c"
            h.assert_check_flags(chk_json, ("overhang", "bridge", "ceiling", "support"), "mcp print_check")

            r_prep = mcp.tools_call(
                "print_prep",
                h.build_mcp_tool_args(
                    tools,
                    "print_prep",
                    input_path=str(h.FIXTURES_DIR / "upside_down_t.forma"),
                    printer="bambu_x1c",
                ),
            )
            prep_json = _parse_mcp_json_result(r_prep, "print_prep")
            assert prep_json.get("rotated_from_input") is True
            assert prep_json.get("report", {}).get("printable") is True
            h.assert_check_clean(prep_json["report"], "mcp print_prep")

            r_exp = mcp.tools_call(
                "print_export",
                h.build_mcp_tool_args(
                    tools,
                    "print_export",
                    input_path=str(h.FIXTURES_DIR / "upside_down_t.forma"),
                    out_path=str(out),
                    printer="bambu_x1c",
                    orient=True,
                ),
            )
            exp_json = _parse_mcp_json_result(r_exp, "print_export")
            assert exp_json.get("ok") is True and exp_json.get("oriented") is True
            assert exp_json.get("bytes") == out.stat().st_size
            assert all(abs(a - b) < 0.5 for a, b in zip(sorted(exp_json["size_mm"]), [36.0, 60.0, 60.0]))

        assert h.inspect_3mf(out)["unit"] == "millimeter"
        world_pts = _extract_3mf_world_vertices(out)
        zmin = min(p[2] for p in world_pts)
        assert abs(zmin) < 1e-2
        z0_pts = [p for p in world_pts if abs(p[2] - zmin) < 1e-2]
        assert z0_pts
        span_x = max(p[0] for p in z0_pts) - min(p[0] for p in z0_pts)
        span_y = max(p[1] for p in z0_pts) - min(p[1] for p in z0_pts)
        assert abs(span_x - 60.0) < 0.5 and abs(span_y - 60.0) < 0.5


@h.test_case(id="T3-20", tier=3, feature_id="#20", title="Full CLI closed-loop: check -> orient -> check -> export .3mf + .step + heatmap", requires=("forma_print",))
def t3_20() -> None:
    with h.temp_dir() as td:
        td_p = pathlib.Path(td)
        hm1 = td_p / "before.png"
        hm2 = td_p / "after.png"
        oriented = td_p / "oriented.stl"
        out_3mf = td_p / "final.3mf"
        out_step = td_p / "final.step"
        before_proc, before = h.run_forma_print_json(
            ["check", str(h.FIXTURES_DIR / "upside_down_t.forma"), "--heatmap", str(hm1)],
            allow_nonzero=True,
        )
        assert before_proc.returncode == 3
        h.assert_check_flags(before, ("overhang", "bridge", "ceiling", "support"), "closed-loop raw check")

        _, ori_json = h.run_forma_print_json(["orient", str(h.FIXTURES_DIR / "upside_down_t.forma"), "--out", str(oriented)])
        assert ori_json.get("rotated_from_input") is True

        after_proc, after = h.run_forma_print_json(["check", str(oriented), "--unit", "mm", "--heatmap", str(hm2)])
        assert after_proc.returncode == 0
        h.assert_check_clean(after, "closed-loop oriented check")
        h.run_forma_print_json(["export", str(oriented), "--unit", "mm", "--out", str(out_3mf)])
        h.run_forma_print_json(["export", str(oriented), "--unit", "mm", "--out", str(out_step)])
        assert h.inspect_png(hm1)["width"] >= 128 and h.inspect_png(hm2)["width"] >= 128
        assert hm1.read_bytes() != hm2.read_bytes()
        m3 = h.inspect_3mf(out_3mf)
        st = h.inspect_step(out_step)
        assert m3["unit"] == "millimeter"
        assert abs(m3["bbox_min"][2]) < 1e-2
        assert all(abs(a - b) < 0.5 for a, b in zip(sorted(m3["size"]), [36.0, 60.0, 60.0]))
        assert st["cartesian_points"] > 0
        assert abs(st["bbox_min"][2]) < 1e-2
        assert all(abs(a - b) < 0.5 for a, b in zip(sorted(st["size"]), [36.0, 60.0, 60.0]))
