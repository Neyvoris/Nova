#!/usr/bin/env python3
"""Automated 5-stage validation suite for the forma-print research KB & RAG DB.

Stages:
  1. JSON Schema Draft 2020-12 self-check across all 4 schemas
  2. Corpus schema conformance, ID uniqueness, source_verified, trimmed strings, URLs & citations
  3. Secret / API-key regex scan across research/ (never prints matched secret text)
  4. SQLite integrity_check, kb_manifest parity, per-row rag_chunks schema validation, bloat & isolation checks
  5. Sample RAG retrieval suite across all 4 domains, metadata filters, fault codes, edge cases & p95 < 100 ms
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_DIR = REPO_ROOT / "research"
SCHEMAS_DIR = RESEARCH_DIR / "schemas"
CORPUS_DIR = RESEARCH_DIR / "corpus"
DB_PATH = RESEARCH_DIR / "rag" / "forma_print_kb.sqlite"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.rag import build_rag, query_rag  # noqa: E402

STRICT_URL_RE = re.compile(r"^https?://[^\s]+$")
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
ARXIV_RE = re.compile(r"^(?:arXiv:)?\d{4}\.\d{4,5}(?:v\d+)?$", re.IGNORECASE)

SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("exa_api_key_literal", re.compile(r"EXA_API_KEY\s*=\s*[A-Za-z0-9_-]{8,}")),
    ("openai_sk_token", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}")),
    (
        "uuidv4_secret",
        re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.IGNORECASE),
    ),
)


def is_valid_http_url(url: str) -> bool:
    if not isinstance(url, str) or not STRICT_URL_RE.match(url):
        return False
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc) and not any(c.isspace() for c in url)


class StdlibDraft202012Validator:
    """Strict pure-stdlib subset validator covering all Draft 2020-12 keywords used by forma-print."""

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema

    def iter_errors(self, instance: Any) -> list[str]:
        errors: list[str] = []
        self._validate(instance, self.schema, "$", errors)
        return errors

    @classmethod
    def _canonical_value(cls, item: Any) -> Any:
        if isinstance(item, bool):
            return ("bool", item)
        if isinstance(item, (int, float)):
            if math.isfinite(item) and float(item).is_integer():
                return ("num", int(item))
            return ("num", float(item))
        if isinstance(item, str):
            return ("str", item)
        if item is None:
            return ("null", None)
        if isinstance(item, list):
            return ("list", tuple(cls._canonical_value(x) for x in item))
        if isinstance(item, dict):
            return ("dict", tuple(sorted((k, cls._canonical_value(v)) for k, v in item.items())))
        return ("other", repr(item))

    @staticmethod
    def _matches_type(val: Any, expected: str) -> bool:
        if expected == "object":
            return isinstance(val, dict)
        if expected == "array":
            return isinstance(val, list)
        if expected == "string":
            return isinstance(val, str)
        if expected == "integer":
            return isinstance(val, int) and not isinstance(val, bool)
        if expected == "number":
            return isinstance(val, (int, float)) and not isinstance(val, bool)
        if expected == "boolean":
            return isinstance(val, bool)
        if expected == "null":
            return val is None
        return True

    def _validate(self, val: Any, schema: dict[str, Any], path: str, errors: list[str]) -> None:
        if "const" in schema and val != schema["const"]:
            errors.append(f"{path}: value does not equal const {schema['const']!r}")

        if "enum" in schema and val not in schema["enum"]:
            errors.append(f"{path}: value {val!r} not in enum {schema['enum']!r}")

        if "type" in schema:
            t = schema["type"]
            allowed = [t] if isinstance(t, str) else list(t)
            if not any(self._matches_type(val, item) for item in allowed):
                errors.append(f"{path}: expected type {t!r}, got {type(val).__name__}")
                return

        if "allOf" in schema:
            for idx, sub in enumerate(schema["allOf"]):
                self._validate(val, sub, f"{path}.allOf[{idx}]", errors)

        if "anyOf" in schema:
            matched_any = False
            for sub in schema["anyOf"]:
                sub_errs: list[str] = []
                self._validate(val, sub, path, sub_errs)
                if not sub_errs:
                    matched_any = True
                    break
            if not matched_any:
                errors.append(f"{path}: value failed anyOf constraint")

        if "oneOf" in schema:
            matches = 0
            for sub in schema["oneOf"]:
                sub_errs = []
                self._validate(val, sub, path, sub_errs)
                if not sub_errs:
                    matches += 1
            if matches != 1:
                errors.append(f"{path}: expected exactly 1 match for oneOf, got {matches}")

        if isinstance(val, str):
            if "minLength" in schema and len(val) < schema["minLength"]:
                errors.append(f"{path}: string length {len(val)} < minLength {schema['minLength']}")
            if "maxLength" in schema and len(val) > schema["maxLength"]:
                errors.append(f"{path}: string length {len(val)} > maxLength {schema['maxLength']}")
            if "pattern" in schema and not re.search(schema["pattern"], val):
                errors.append(f"{path}: string {val!r} does not match pattern {schema['pattern']!r}")
            if schema.get("format") == "uri" and not is_valid_http_url(val):
                errors.append(f"{path}: string {val!r} failed uri format check")

        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in schema and val < schema["minimum"]:
                errors.append(f"{path}: {val} < minimum {schema['minimum']}")
            if "maximum" in schema and val > schema["maximum"]:
                errors.append(f"{path}: {val} > maximum {schema['maximum']}")
            if "exclusiveMinimum" in schema and val <= schema["exclusiveMinimum"]:
                errors.append(f"{path}: {val} <= exclusiveMinimum {schema['exclusiveMinimum']}")
            if "exclusiveMaximum" in schema and val >= schema["exclusiveMaximum"]:
                errors.append(f"{path}: {val} >= exclusiveMaximum {schema['exclusiveMaximum']}")

        elif isinstance(val, list):
            if "minItems" in schema and len(val) < schema["minItems"]:
                errors.append(f"{path}: array len {len(val)} < minItems {schema['minItems']}")
            if "maxItems" in schema and len(val) > schema["maxItems"]:
                errors.append(f"{path}: array len {len(val)} > maxItems {schema['maxItems']}")
            if schema.get("uniqueItems"):
                seen: set[Any] = set()
                for idx, item in enumerate(val):
                    key = self._canonical_value(item)
                    if key in seen:
                        errors.append(f"{path}[{idx}]: duplicate item violates uniqueItems")
                        break
                    seen.add(key)
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for idx, item in enumerate(val):
                    self._validate(item, item_schema, f"{path}[{idx}]", errors)

        elif isinstance(val, dict):
            props = schema.get("properties", {})
            for req in schema.get("required", []):
                if req not in val:
                    errors.append(f"{path}: missing required property {req!r}")
            add_props = schema.get("additionalProperties", True)
            for k, v in val.items():
                if k in props:
                    self._validate(v, props[k], f"{path}.{k}", errors)
                elif add_props is False:
                    errors.append(f"{path}: unexpected additional property {k!r}")
                elif isinstance(add_props, dict):
                    self._validate(v, add_props, f"{path}.{k}", errors)


def make_validator(schema: dict[str, Any], *, stdlib_only: bool) -> tuple[Any, str]:
    if not stdlib_only:
        try:
            import jsonschema  # type: ignore

            return (
                jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()),
                "jsonschema",
            )
        except ImportError:
            pass
    return StdlibDraft202012Validator(schema), "stdlib"


def validate_record(validator: Any, engine: str, record: dict[str, Any]) -> list[str]:
    if engine == "jsonschema":
        return [f"{list(err.path)}: {err.message}" for err in validator.iter_errors(record)]
    return validator.iter_errors(record)


def find_empty_trimmed_strings(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        if obj.strip() == "":
            hits.append(path)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_empty_trimmed_strings(item, f"{path}[{idx}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(find_empty_trimmed_strings(v, f"{path}.{k}"))
    return hits


def run_validation(
    *,
    stdlib_only: bool = False,
    rebuild_rag: bool = False,
    max_db_mb: float = 2.0,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    engine_used = "stdlib"

    def record_check(name: str, passed: bool, details: Any) -> None:
        checks.append({"name": name, "passed": passed, "details": details})
        if not passed:
            errors.append(f"{name}: {details}")

    # ------------------------------------------------------------------
    # Stage 1: Schema Files Self-Check
    # ------------------------------------------------------------------
    schema_names = [
        "software.schema.json",
        "manufacturers.schema.json",
        "papers.schema.json",
        "rag_chunks.schema.json",
    ]
    schemas: dict[str, dict[str, Any]] = {}
    stage1_errs: list[str] = []
    for fname in schema_names:
        spath = SCHEMAS_DIR / fname
        if not spath.exists():
            stage1_errs.append(f"Missing schema: {spath}")
            continue
        try:
            sobj = json.loads(spath.read_text(encoding="utf-8"))
            if "2020-12" not in str(sobj.get("$schema", "")):
                stage1_errs.append(f"{fname}: $schema must reference Draft 2020-12")
            if not stdlib_only:
                try:
                    import jsonschema  # type: ignore

                    jsonschema.Draft202012Validator.check_schema(sobj)
                except ImportError:
                    pass
            schemas[fname] = sobj
        except Exception as exc:  # noqa: BLE001
            stage1_errs.append(f"{fname}: {exc}")

    record_check("stage1_schemas", len(stage1_errs) == 0, {"loaded": list(schemas.keys()), "errors": stage1_errs})

    # ------------------------------------------------------------------
    # Stage 2: Corpus Schema, Uniqueness, URLs, Citations
    # ------------------------------------------------------------------
    corpus_specs = [
        ("software", CORPUS_DIR / "software.jsonl", "software.schema.json", 59),
        ("manufacturers", CORPUS_DIR / "manufacturers.jsonl", "manufacturers.schema.json", 22),
        ("papers", CORPUS_DIR / "papers.jsonl", "papers.schema.json", 49),
    ]
    global_ids: dict[str, str] = {}
    corpus_counts: dict[str, int] = {}
    stage2_errs: list[str] = []

    for domain_key, cpath, sname, expected_min in corpus_specs:
        if not cpath.exists():
            stage2_errs.append(f"Missing corpus file: {cpath}")
            continue
        if sname not in schemas:
            stage2_errs.append(f"Missing schema {sname} for {cpath.name}")
            continue

        validator, eng = make_validator(schemas[sname], stdlib_only=stdlib_only)
        engine_used = eng
        lines = [ln for ln in cpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        corpus_counts[domain_key] = len(lines)
        if len(lines) < expected_min:
            stage2_errs.append(f"{cpath.name}: expected >= {expected_min} records, got {len(lines)}")

        local_ids: set[str] = set()
        for lineno, line in enumerate(lines, start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                stage2_errs.append(f"{cpath.name}:{lineno}: invalid JSON ({exc})")
                continue

            verrs = validate_record(validator, eng, rec)
            for verr in verrs[:5]:
                stage2_errs.append(f"{cpath.name}:{lineno} ({rec.get('id', '?')}): {verr}")

            rid = rec.get("id")
            if not isinstance(rid, str) or not rid.strip():
                stage2_errs.append(f"{cpath.name}:{lineno}: missing id")
            else:
                if rid in local_ids:
                    stage2_errs.append(f"{cpath.name}:{lineno}: duplicate local id {rid!r}")
                local_ids.add(rid)
                if rid in global_ids:
                    stage2_errs.append(f"{cpath.name}:{lineno}: cross-corpus duplicate id {rid!r} (seen in {global_ids[rid]})")
                global_ids[rid] = cpath.name

            if rec.get("source_verified") is not True:
                stage2_errs.append(f"{cpath.name}:{lineno} ({rid}): source_verified is not True")

            empty_paths = find_empty_trimmed_strings(rec)
            if empty_paths:
                stage2_errs.append(f"{cpath.name}:{lineno} ({rid}): whitespace-only strings at {empty_paths[:3]}")

            urls_to_check: list[tuple[str, Any]] = []
            if domain_key == "software":
                urls_to_check.append(("repo_or_primary_url", rec.get("repo_or_primary_url")))
                for i, u in enumerate(rec.get("source_urls", [])):
                    urls_to_check.append((f"source_urls[{i}]", u))
            elif domain_key == "manufacturers":
                for i, u in enumerate(rec.get("source_urls", [])):
                    urls_to_check.append((f"source_urls[{i}]", u))
                tf = rec.get("troubleshooting_and_faults", {})
                for i, u in enumerate(tf.get("official_kb_urls", [])):
                    urls_to_check.append((f"official_kb_urls[{i}]", u))
                for i, fc in enumerate(tf.get("example_fault_codes", [])):
                    urls_to_check.append((f"example_fault_codes[{i}].kb_url", fc.get("kb_url")))
            elif domain_key == "papers":
                urls_to_check.append(("url", rec.get("url")))
                cite = rec.get("doi_or_arxiv_id", "")
                if not (DOI_RE.match(cite) or ARXIV_RE.match(cite)):
                    stage2_errs.append(f"{cpath.name}:{lineno} ({rid}): invalid DOI/arXiv citation {cite!r}")
                else:
                    clean_cite = cite.replace("arXiv:", "").replace("arxiv:", "")
                    if clean_cite.lower() not in str(rec.get("url", "")).lower():
                        stage2_errs.append(f"{cpath.name}:{lineno} ({rid}): url does not reflect citation {cite!r}")

            for upath, uval in urls_to_check:
                if not is_valid_http_url(uval):
                    stage2_errs.append(f"{cpath.name}:{lineno} ({rid}): invalid URL at {upath}: {uval!r}")

    record_check("stage2_corpus", len(stage2_errs) == 0, {"counts": corpus_counts, "errors": stage2_errs[:20]})

    # ------------------------------------------------------------------
    # Stage 3: Secret & API-Key Scan Across research/
    # ------------------------------------------------------------------
    secret_hits: list[str] = []
    scanned_files = 0
    for fpath in sorted(RESEARCH_DIR.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix in {".sqlite", ".pyc", ".png"} or "__pycache__" in fpath.parts:
            continue
        if fpath.name.endswith(".sqlite-wal") or fpath.name.endswith(".sqlite-shm"):
            continue
        scanned_files += 1
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:  # noqa: BLE001
            secret_hits.append(f"{fpath.relative_to(REPO_ROOT)}: unreadable ({exc})")
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, pat in SECRET_RULES:
                if pat.search(line):
                    # Report ONLY path, line number, and rule name — never matched text!
                    secret_hits.append(f"{fpath.relative_to(REPO_ROOT)}:{lineno} matched {rule_name}")

    record_check("stage3_secrets", len(secret_hits) == 0, {"scanned_files": scanned_files, "hits": secret_hits})

    # ------------------------------------------------------------------
    # Stage 4: RAG SQLite DB, Manifest, Chunk Schema, Bloat & Isolation
    # ------------------------------------------------------------------
    stage4_errs: list[str] = []
    db_size_bytes = 0
    total_chunks = 0

    if rebuild_rag:
        build_rag.build_database(db_path=DB_PATH, max_db_mb=max_db_mb, quiet=True)
        det_tmp = DB_PATH.with_name("forma_print_kb.det_check.sqlite")
        try:
            s1 = build_rag.build_database(db_path=det_tmp, max_db_mb=max_db_mb, quiet=True)
            import hashlib

            h_main = hashlib.sha256(DB_PATH.read_bytes()).hexdigest()
            if h_main != s1["db_sha256"]:
                stage4_errs.append(f"Non-deterministic SQLite rebuild: {h_main} != {s1['db_sha256']}")
        finally:
            det_tmp.unlink(missing_ok=True)

    if not DB_PATH.exists():
        stage4_errs.append(f"Missing SQLite DB: {DB_PATH}")
    else:
        db_size_bytes = DB_PATH.stat().st_size
        max_bytes = int(max_db_mb * 1024 * 1024)
        if db_size_bytes > max_bytes:
            stage4_errs.append(f"DB size {db_size_bytes} bytes > max {max_bytes} bytes ({max_db_mb} MiB)")

        for sidecar in (Path(str(DB_PATH) + "-wal"), Path(str(DB_PATH) + "-shm")):
            if sidecar.exists():
                stage4_errs.append(f"Unexpected SQLite sidecar present: {sidecar.name}")

        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            integ = conn.execute("PRAGMA integrity_check;").fetchone()
            if not integ or integ[0] != "ok":
                stage4_errs.append(f"PRAGMA integrity_check failed: {integ}")

            manifest = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM kb_manifest").fetchall()}
            chunk_rows = conn.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall()
            total_chunks = len(chunk_rows)
            fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            vocab_count = conn.execute("SELECT COUNT(*) FROM vocab_idf").fetchone()[0]

            if int(manifest.get("total_chunks", -1)) != total_chunks:
                stage4_errs.append(f"Manifest total_chunks={manifest.get('total_chunks')} != chunks={total_chunks}")
            if fts_count != total_chunks:
                stage4_errs.append(f"chunks_fts count {fts_count} != chunks count {total_chunks}")
            if vocab_count == 0:
                stage4_errs.append("vocab_idf table is empty")

            src_counts = json.loads(manifest.get("source_records_json", "{}"))
            for k, expected in (("software", 59), ("manufacturers", 22), ("papers", 49)):
                if src_counts.get(k) != expected:
                    stage4_errs.append(f"Manifest source_records[{k!r}]={src_counts.get(k)} != {expected}")
            if int(src_counts.get("report_sections", 0)) < 1:
                stage4_errs.append("Manifest report_sections < 1")

            if "rag_chunks.schema.json" in schemas:
                chunk_validator, c_eng = make_validator(schemas["rag_chunks.schema.json"], stdlib_only=stdlib_only)
                for row in chunk_rows:
                    meta = json.loads(row["metadata_json"])
                    meta.setdefault("tech", json.loads(row["tech_json"]))
                    meta.setdefault("manufacturer", row["manufacturer"])
                    meta.setdefault("protocol", json.loads(row["protocol_json"]))
                    meta.setdefault("category", row["category"])
                    meta.setdefault("fault_code_prefix", json.loads(row["fault_prefix_json"]))
                    meta.setdefault("tags", json.loads(row["tags_json"]))
                    chunk_obj = {
                        "chunk_id": row["chunk_id"],
                        "domain": row["domain"],
                        "entity_id": row["entity_id"],
                        "title": row["title"],
                        "section": row["section"],
                        "text": row["text"],
                        "metadata": meta,
                        "source_url": row["source_url"],
                        "token_count": row["token_count"],
                        "embedding_ready_text": build_rag.format_embedding_ready_text(
                            row["domain"], row["entity_id"], row["section"], row["title"], row["text"]
                        ),
                        "embedding_dim": None,
                        "embedding_model": None,
                        "content_hash": row["content_hash"],
                    }
                    verrs = validate_record(chunk_validator, c_eng, chunk_obj)
                    if verrs:
                        stage4_errs.append(f"chunk {row['chunk_id']}: {verrs[0]}")
                        if len(stage4_errs) >= 15:
                            break
                    if build_rag.canonical_chunk_hash(chunk_obj) != row["content_hash"]:
                        stage4_errs.append(f"chunk {row['chunk_id']}: content_hash mismatch")
                        break
        finally:
            conn.close()

    # Bloat & prohibited blob check
    total_research_bytes = 0
    for fpath in RESEARCH_DIR.rglob("*"):
        if fpath.is_file() and "__pycache__" not in fpath.parts:
            total_research_bytes += fpath.stat().st_size
            if fpath.suffix.lower() in {".pdf", ".html", ".htm", ".zip", ".tar", ".gz"}:
                stage4_errs.append(f"Prohibited binary/HTML dump in research/: {fpath.relative_to(REPO_ROOT)}")
    if total_research_bytes > 5 * 1024 * 1024:
        stage4_errs.append(f"Total research/ size {total_research_bytes} bytes > 5 MiB cap")

    # Cargo / npm / .gitignore isolation checks
    cargo_toml = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m_def = re.search(r"default-members\s*=\s*\[([^\]]*)\]", cargo_toml, re.DOTALL)
    if not m_def:
        stage4_errs.append("Cargo.toml missing default-members")
    elif "forma-print" in m_def.group(1) or "research" in m_def.group(1):
        stage4_errs.append("Cargo.toml default-members must exclude forma-print and research")

    pkg_json = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    if any("research" in str(entry) for entry in pkg_json.get("files", [])):
        stage4_errs.append("package.json files must exclude research/")

    gitignore_lines = {ln.strip() for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    if ".env" not in gitignore_lines:
        stage4_errs.append(".gitignore must contain .env")

    record_check(
        "stage4_rag_db_and_isolation",
        len(stage4_errs) == 0,
        {
            "db_size_bytes": db_size_bytes,
            "total_research_bytes": total_research_bytes,
            "total_chunks": total_chunks,
            "errors": stage4_errs,
        },
    )

    # ------------------------------------------------------------------
    # Stage 5: Sample RAG Retrieval Suite & p95 < 100 ms Latency Check
    # ------------------------------------------------------------------
    stage5_errs: list[str] = []
    rag_queries_log: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    if DB_PATH.exists():
        test_cases = [
            {
                "name": "software_orcaslicer_3mf",
                "kwargs": {"query": "OrcaSlicer 3MF model_settings.config Metadata", "domain": "software", "top_k": 3},
                "expect_any_entity": {"orcaslicer"},
            },
            {
                "name": "software_manifold_repair",
                "kwargs": {"query": "Manifold watertight boolean mesh", "domain": "software", "top_k": 3},
                "expect_any_entity": {"manifold"},
            },
            {
                "name": "report_nurb_checks",
                "kwargs": {"query": "Shpigford nurb build123d checks.py probe.py", "domain": "report", "top_k": 3},
                "expect_any_entity": {"nurb_inspection"},
            },
            {
                "name": "manufacturer_bambu_mqtts_lidar",
                "kwargs": {"query": "Bambu Lab MQTTS FTPS LiDAR LAN mode", "domain": "manufacturer", "top_k": 3},
                "expect_any_entity": {"bambu_lab"},
                "expect_rank1": "bambu_lab",
            },
            {
                "name": "manufacturer_prusa_rest_fault",
                "kwargs": {"query": "PrusaLink HTTP REST API #31208", "domain": "manufacturer", "top_k": 3},
                "expect_any_entity": {"prusa_research"},
            },
            {
                "name": "manufacturer_exact_fault_hms",
                "kwargs": {"query": "HMS_0700-0100-0002-0002", "domain": "manufacturer", "top_k": 3},
                "expect_any_entity": {"bambu_lab"},
                "expect_rank1": "bambu_lab",
            },
            {
                "name": "manufacturer_eddy_sensor",
                "kwargs": {"query": "eddy current probe LDC1612 homing error", "domain": "manufacturer", "top_k": 3},
                "expect_any_entity": {"sovol", "bigtreetech"},
            },
            {
                "name": "paper_overhang_support",
                "kwargs": {"query": "bridging steady scaffoldings overhang support minimization", "domain": "paper", "top_k": 3},
                "expect_any_entity": {"dumas-2014-bridging-the-gap"},
            },
            {
                "name": "paper_hollowing_drainage",
                "kwargs": {"query": "enclosed voids hollowing drainage resin", "domain": "paper", "top_k": 3},
                "expect_any_category": {"hollowing_drainage_suction"},
            },
            {
                "name": "paper_decomposition_chopper",
                "kwargs": {"query": "Chopper partitioning interlocking parts", "domain": "paper", "top_k": 3},
                "expect_any_entity": {"luo-2012-chopper"},
            },
            {
                "name": "paper_diacritic_tows",
                "kwargs": {"query": "Töws", "top_k": 3},
                "expect_any_entity": {"delfs-2016-build-orientation"},
                "expect_rank1": "delfs-2016-build-orientation",
            },
            {
                "name": "paper_diacritic_substr_bache",
                "kwargs": {"query": "bache", "top_k": 5},
                "expect_all_entities": {"baecher-2012-articulated", "baecher-2014-spin-it"},
                "expect_only_entities": {"baecher-2012-articulated", "baecher-2014-spin-it"},
            },
            {
                "name": "paper_diacritic_substr_udig",
                "kwargs": {"query": "udig", "top_k": 3},
                "expect_any_entity": {"wu-2016-rhombic-infill"},
                "expect_only_entities": {"wu-2016-rhombic-infill"},
                "expect_rank1": "wu-2016-rhombic-infill",
            },
            {
                "name": "paper_diacritic_substr_erem",
                "kwargs": {"query": "erem", "top_k": 5},
                "expect_all_entities": {"dumas-2014-bridging-the-gap", "martinez-2016-voronoi-foams"},
            },
            {
                "name": "paper_diacritic_substr_onas",
                "kwargs": {"query": "onas", "top_k": 5},
                "expect_all_entities": {
                    "etienne-2019-curvislicer",
                    "livesu-2017-processing-pipeline",
                    "martinez-2016-voronoi-foams",
                },
            },
            {
                "name": "filter_msla_protocol_sdcp",
                "kwargs": {"query": "WebSocket file upload", "tech": "msla", "protocol": "sdcp", "top_k": 5},
                "expect_any_entity": {"elegoo", "phrozen"},
            },
            {
                "name": "filter_fault_prefix_er",
                "kwargs": {"query": "", "fault_prefix": "ER", "top_k": 5},
                "expect_any_entity": {"ultimaker"},
                "forbid_entities": {"lulzbot"},
            },
            {
                "name": "filter_fault_prefix_hash",
                "kwargs": {"query": "", "fault_prefix": "#", "top_k": 25},
                "expect_any_entity": {"prusa_research"},
                "expect_only_entities": {"prusa_research"},
                "forbid_entities": {
                    "ankermake_eufymake",
                    "anycubic",
                    "bambu_lab",
                    "bigtreetech",
                    "creality",
                    "duet3d",
                    "elegoo",
                    "flashforge",
                    "formlabs",
                    "lulzbot",
                    "makerbot",
                    "markforged",
                    "phrozen",
                    "qidi_tech",
                    "raise3d",
                    "ratrig",
                    "snapmaker",
                    "sovol",
                    "stratasys",
                    "ultimaker",
                    "voron_design",
                },
            },
            {
                "name": "edge_punctuation_operators",
                "kwargs": {"query": "c++ AND OR -test #31208", "top_k": 3},
                "expect_any_entity": {"prusa_research"},
            },
            {
                "name": "edge_empty_query",
                "kwargs": {"query": "", "top_k": 5},
                "expect_empty": True,
            },
            {
                "name": "edge_top_k_zero",
                "kwargs": {"query": "Bambu Lab", "top_k": 0},
                "expect_empty": True,
            },
            {
                "name": "edge_nonexistent_token",
                "kwargs": {"query": "qxqz_nonexistent_xylophobe_zz77", "top_k": 5},
                "expect_empty": True,
            },
        ]

        rag_conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            for tc in test_cases:
                res = query_rag.query_kb(db_path=DB_PATH, conn=rag_conn, **tc["kwargs"])
                latencies_ms.append(float(res["latency_ms"]))
                hits = res["results"]
                hit_entities = [h["entity_id"] for h in hits]
                rag_queries_log.append(
                    {
                        "name": tc["name"],
                        "latency_ms": res["latency_ms"],
                        "hit_count": len(hits),
                        "top_entities": hit_entities,
                    }
                )

                if tc.get("expect_empty"):
                    if hits:
                        stage5_errs.append(f"{tc['name']}: expected 0 hits, got {len(hits)}")
                    continue

                if not hits:
                    stage5_errs.append(f"{tc['name']}: expected hits, got 0")
                    continue

                for h in hits:
                    if not is_valid_http_url(h.get("source_url", "")):
                        stage5_errs.append(f"{tc['name']}: invalid hit source_url {h.get('source_url')!r}")

                if "expect_any_entity" in tc and not (set(hit_entities) & tc["expect_any_entity"]):
                    stage5_errs.append(
                        f"{tc['name']}: expected one of {sorted(tc['expect_any_entity'])}, got {hit_entities}"
                    )
                if "expect_all_entities" in tc and not tc["expect_all_entities"].issubset(set(hit_entities)):
                    stage5_errs.append(
                        f"{tc['name']}: missing required entities {sorted(tc['expect_all_entities'] - set(hit_entities))} from {hit_entities}"
                    )
                if "expect_only_entities" in tc and not set(hit_entities).issubset(tc["expect_only_entities"]):
                    stage5_errs.append(
                        f"{tc['name']}: expected only {sorted(tc['expect_only_entities'])}, got {hit_entities}"
                    )
                if "forbid_entities" in tc and (set(hit_entities) & tc["forbid_entities"]):
                    stage5_errs.append(
                        f"{tc['name']}: forbidden entities {sorted(set(hit_entities) & tc['forbid_entities'])} present in {hit_entities}"
                    )
                if "expect_rank1" in tc and hit_entities[0] != tc["expect_rank1"]:
                    stage5_errs.append(f"{tc['name']}: expected rank-1 {tc['expect_rank1']}, got {hit_entities[0]}")
                if "expect_any_category" in tc:
                    cats = {h["metadata"].get("category") for h in hits}
                    if not (cats & tc["expect_any_category"]):
                        stage5_errs.append(f"{tc['name']}: expected category in {tc['expect_any_category']}, got {cats}")

            # Regression check: whitespace-only filters must behave identically to unfiltered queries
            baseline_bambu = query_rag.query_kb("Bambu Lab", db_path=DB_PATH, conn=rag_conn, top_k=5)
            latencies_ms.append(float(baseline_bambu["latency_ms"]))
            baseline_ids = [h["chunk_id"] for h in baseline_bambu["results"]]
            for ws_label, ws_kwargs in (
                ("whitespace_filter_tech", {"tech": "   "}),
                ("whitespace_filter_manufacturer", {"manufacturer": "   "}),
                ("whitespace_filter_domain", {"domain": "   "}),
            ):
                ws_res = query_rag.query_kb("Bambu Lab", db_path=DB_PATH, conn=rag_conn, top_k=5, **ws_kwargs)
                latencies_ms.append(float(ws_res["latency_ms"]))
                ws_ids = [h["chunk_id"] for h in ws_res["results"]]
                rag_queries_log.append(
                    {
                        "name": ws_label,
                        "latency_ms": ws_res["latency_ms"],
                        "hit_count": len(ws_res["results"]),
                        "top_entities": [h["entity_id"] for h in ws_res["results"]],
                    }
                )
                if ws_ids != baseline_ids:
                    stage5_errs.append(f"{ws_label}: expected {baseline_ids}, got {ws_ids}")

            # Repeat queries to verify p95 latency < 100 ms over >= 20 runs
            for q in ("HMS_0700-0100-0002-0002", "OrcaSlicer 3MF", "Make It Stand CoM", "PrusaLink #31208", "nurb checks.py"):
                latencies_ms.append(float(query_rag.query_kb(q, db_path=DB_PATH, conn=rag_conn, top_k=5)["latency_ms"]))
        finally:
            rag_conn.close()

        # Lightweight :memory: synthetic edge-case guard (outside real-KB latencies_ms)
        mem_conn = sqlite3.connect(":memory:")
        try:
            mem_conn.executescript(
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
                    content='chunks', content_rowid='rowid',
                    tokenize='porter unicode61'
                );
                CREATE TABLE vocab_idf (
                    term_id INTEGER PRIMARY KEY,
                    term TEXT UNIQUE NOT NULL,
                    df INTEGER NOT NULL,
                    idf REAL NOT NULL
                );
                """
            )
            mem_conn.executemany(
                "INSERT INTO vocab_idf (term_id, term, df, idf) VALUES (?, ?, ?, ?)",
                [(1, "calibration", 1, 1.5), (2, "nozzle", 1, 2.0)],
            )
            mem_rows = [
                (
                    1, "pp:syn:tows", "paper", "syn_tows", "Compound Diacritic", "Body", "",
                    "We evaluated microTöws_unit in lab.", "https://example.org/tows", "orientation",
                    None, "[]", "[]", "[]", "[]", "{}", 6, "{}", 0.0, "h1",
                ),
                (
                    2, "pp:syn:filter", "paper", "syn_filter", "Ligature Token", "Body", "",
                    "Using a microﬁlter improves resin clarity.", "https://example.org/filter", "materials",
                    None, "[]", "[]", "[]", "[]", "{}", 6, "{}", 0.0, "h2",
                ),
                (
                    3, "mf:syn:calib", "manufacturer", "syn_calib", "Alpha Printer", "Config", "",
                    "Printer parameter reference.", "https://example.org/calib", "desktop",
                    "syn_calib", "[]", "[]", "[]", "[]", "{}", 3, '{"1" : 1.5}', 1.5, "h3",
                ),
                (
                    4, "mf:syn:ab", "manufacturer", "syn_ab", "Beta Printer", "Faults", "",
                    "Slash fault entry.", "https://example.org/ab", "desktop",
                    "syn_ab", "[]", "[]", "[]", "[]", '{"fault_codes":["A\\/B"]}', 3, "{}", 0.0, "h4",
                ),
                (
                    5, "mf:syn:ukey_tfidf", "manufacturer", "syn_ukey_tfidf", "Gamma Printer", "Parts", "",
                    "Component geometry check.", "https://example.org/ukey1", "desktop",
                    "syn_ukey_tfidf", "[]", "[]", "[]", "[]", "{}", 3, '{"\\u0032": 2.0}', 2.0, "h5",
                ),
                (
                    6, "mf:syn:ukey_fc", "manufacturer", "syn_ukey_fc", "Delta Printer", "Faults", "",
                    "Escaped key fault entry.", "https://example.org/ukey2", "desktop",
                    "syn_ukey_fc", "[]", "[]", "[]", "[]", '{"fault\\u005fcodes":["X99"]}', 4, "{}", 0.0, "h6",
                ),
            ]
            mem_conn.executemany(
                """
                INSERT INTO chunks (
                    rowid, chunk_id, domain, entity_id, title, section, tags_text, text,
                    source_url, category, manufacturer, tech_json, protocol_json,
                    fault_prefix_json, tags_json, metadata_json, token_count,
                    tfidf_json, tfidf_norm, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                mem_rows,
            )
            mem_conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild');")

            syn_cases = [
                ("syn_compound_tows", {"query": "tows"}, "pp:syn:tows", None),
                ("syn_ligature_filter", {"query": "filter"}, "pp:syn:filter", None),
                ("syn_tfidf_space_colon", {"query": "calibration"}, "mf:syn:calib", 1.0),
                ("syn_fault_slash_escape", {"query": "a/b"}, "mf:syn:ab", None),
                ("syn_tfidf_escaped_key", {"query": "nozzle"}, "mf:syn:ukey_tfidf", 1.0),
                ("syn_fault_escaped_key_query", {"query": "x99"}, "mf:syn:ukey_fc", None),
                ("syn_fault_escaped_key_prefix", {"query": "", "fault_prefix": "X"}, "mf:syn:ukey_fc", None),
            ]
            for syn_name, syn_kwargs, expected_chunk_id, expected_tfidf in syn_cases:
                syn_res = query_rag.query_kb(conn=mem_conn, top_k=5, **syn_kwargs)
                syn_hits = syn_res["results"]
                hit_ids = [h["chunk_id"] for h in syn_hits]
                if expected_chunk_id not in hit_ids:
                    stage5_errs.append(f"{syn_name}: expected {expected_chunk_id} in {hit_ids}")
                elif expected_tfidf is not None:
                    matched = next(h for h in syn_hits if h["chunk_id"] == expected_chunk_id)
                    if matched["tfidf_score"] != expected_tfidf:
                        stage5_errs.append(
                            f"{syn_name}: expected tfidf_score={expected_tfidf}, got {matched['tfidf_score']}"
                        )
        finally:
            mem_conn.close()

        sorted_lat = sorted(latencies_ms)
        p95_idx = max(0, math.ceil(0.95 * len(sorted_lat)) - 1)
        p95_ms = round(sorted_lat[p95_idx], 3)
        if p95_ms >= 100.0:
            stage5_errs.append(f"p95 query latency {p95_ms} ms >= 100.0 ms")

        # CLI error-handling regressions for query_rag.py (missing --db & --top-k <= 0)
        import subprocess  # noqa: PLC0415

        qscript = str(REPO_ROOT / "research" / "rag" / "query_rag.py")
        missing_db_json = subprocess.run(
            [sys.executable, qscript, "--query", "Bambu", "--db", str(DB_PATH.with_name("nonexistent_kb.sqlite")), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        if missing_db_json.returncode != 1 or "Traceback" in missing_db_json.stderr:
            stage5_errs.append(
                f"query_rag missing --db --json unexpected rc={missing_db_json.returncode} stderr={missing_db_json.stderr!r}"
            )
        else:
            try:
                err_obj = json.loads(missing_db_json.stdout)
                if not isinstance(err_obj.get("error"), str) or not err_obj["error"]:
                    stage5_errs.append(f"query_rag missing --db --json missing error field: {err_obj!r}")
            except json.JSONDecodeError as exc:
                stage5_errs.append(f"query_rag missing --db --json invalid JSON: {exc}")

        missing_db_plain = subprocess.run(
            [sys.executable, qscript, "--query", "Bambu", "--db", str(DB_PATH.with_name("nonexistent_kb.sqlite"))],
            capture_output=True,
            text=True,
            check=False,
        )
        if missing_db_plain.returncode != 1 or "Traceback" in missing_db_plain.stderr or not missing_db_plain.stderr.strip():
            stage5_errs.append(
                f"query_rag missing --db plain unexpected rc={missing_db_plain.returncode} stderr={missing_db_plain.stderr!r}"
            )

        for bad_k in ("0", "-3"):
            bad_topk = subprocess.run(
                [sys.executable, qscript, "--query", "Bambu", "--db", str(DB_PATH), "--top-k", bad_k, "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            if bad_topk.returncode == 0 or "Traceback" in bad_topk.stderr:
                stage5_errs.append(f"query_rag --top-k {bad_k} unexpected rc={bad_topk.returncode}")
            else:
                try:
                    err_obj = json.loads(bad_topk.stdout)
                    if not isinstance(err_obj.get("error"), str) or not err_obj["error"]:
                        stage5_errs.append(f"query_rag --top-k {bad_k} missing error field: {err_obj!r}")
                except json.JSONDecodeError as exc:
                    stage5_errs.append(f"query_rag --top-k {bad_k} invalid JSON: {exc}")
    else:
        p95_ms = 0.0
        stage5_errs.append("Skipped RAG queries because DB is missing")

    record_check(
        "stage5_rag_retrieval",
        len(stage5_errs) == 0,
        {"queries_run": len(rag_queries_log), "p95_latency_ms": p95_ms, "errors": stage5_errs},
    )

    duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "status": "pass" if not errors else "fail",
        "duration_ms": duration_ms,
        "validator_engine": engine_used,
        "counts": corpus_counts,
        "total_chunks": total_chunks,
        "db_size_bytes": db_size_bytes,
        "p95_latency_ms": p95_ms,
        "checks": checks,
        "rag_queries": rag_queries_log,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate forma-print research KB schemas, corpus, RAG DB & retrieval.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    parser.add_argument("--stdlib-only", action="store_true", help="Force built-in pure-stdlib Draft 2020-12 validator.")
    parser.add_argument("--rebuild-rag", action="store_true", help="Rebuild and verify bit-identical determinism before checks.")
    parser.add_argument("--max-db-mb", type=float, default=2.0, help="Maximum allowed SQLite DB size in MiB.")
    args = parser.parse_args(argv)

    report = run_validation(
        stdlib_only=args.stdlib_only,
        rebuild_rag=args.rebuild_rag,
        max_db_mb=args.max_db_mb,
    )

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"validate_kb: status={report['status'].upper()} | engine={report['validator_engine']} | "
            f"chunks={report['total_chunks']} | db={report['db_size_bytes']} B | "
            f"p95={report['p95_latency_ms']} ms | duration={report['duration_ms']} ms"
        )
        for chk in report["checks"]:
            mark = "PASS" if chk["passed"] else "FAIL"
            print(f"  [{mark}] {chk['name']}")
        if report["errors"]:
            print("Errors:")
            for err in report["errors"]:
                print(f"  - {err}")

    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
