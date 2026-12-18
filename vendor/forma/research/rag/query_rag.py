#!/usr/bin/env python3
"""Stdlib-only hybrid FTS5 BM25 + TF-IDF cosine RAG query engine for forma-print."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "research" / "rag" / "forma_print_kb.sqlite"

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "been", "being", "have", "has", "had", "into", "onto", "over", "under",
        "also", "such", "when", "where", "which", "while", "each", "all", "not",
        "but", "can", "use", "used", "using", "via", "per", "etc", "its", "their",
        "than", "then", "them", "they", "only", "both", "more", "most", "other",
        "some", "any", "may", "will", "should", "must", "non", "off", "out",
    }
)


_MN_RE = re.compile(r"[\u0300-\u036f\ufe20-\ufe2f]+")
_MAYBE_EXOTIC_MN_RE = re.compile(r"[^\x00-\u02ff\u1e00-\u20cf\u2100-\u27bf]")


def fold_diacritics(text: str) -> str:
    """Fold Unicode diacritics via NFKD decomposition to match SQLite unicode61."""
    if text.isascii():
        return text
    stripped = _MN_RE.sub("", unicodedata.normalize("NFKD", text))
    if _MAYBE_EXOTIC_MN_RE.search(stripped):
        return "".join(ch for ch in stripped if unicodedata.category(ch) != "Mn")
    return stripped


def tokenize(text: str) -> list[str]:
    """Match build_rag.py lexical tokenization deterministically."""
    cleaned = re.sub(r"https?://\S+", " ", fold_diacritics(text).lower())
    tokens: list[str] = []
    for tok in re.findall(r"[a-z0-9][a-z0-9_./-]*[a-z0-9]|[a-z0-9]{2,}", cleaned):
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        if any(sep in tok for sep in ("_", "-", ".", "/")):
            for part in re.split(r"[_./-]+", tok):
                if len(part) >= 2 and part != tok and part not in STOPWORDS:
                    tokens.append(part)
    return tokens


def sanitize_fts_tokens(query: str) -> list[str]:
    """Extract FTS5-safe alphanumeric/underscore tokens so punctuation never causes syntax errors."""
    raw = re.findall(r"[a-z0-9][a-z0-9_]*", fold_diacritics(query).lower())
    seen: set[str] = set()
    out: list[str] = []
    for tok in raw:
        if len(tok) >= 1 and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _norm_ident(val: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", fold_diacritics(val).lower())


def _make_snippet(text: str, query_tokens: list[str], max_len: int = 240) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_len:
        return compact

    if compact.isascii():
        lower = compact.lower()
        hit_pos = -1
        for tok in query_tokens:
            if len(tok) < 2:
                continue
            pos = lower.find(fold_diacritics(tok).lower())
            if pos != -1 and (hit_pos == -1 or pos < hit_pos):
                hit_pos = pos
    else:
        folded_chars: list[str] = []
        folded_to_orig: list[int] = []
        for orig_idx, ch in enumerate(compact):
            for dec in unicodedata.normalize("NFKD", ch):
                if unicodedata.category(dec) != "Mn":
                    folded_chars.append(dec.lower())
                    folded_to_orig.append(orig_idx)
        lower = "".join(folded_chars)

        hit_pos = -1
        for tok in query_tokens:
            if len(tok) < 2:
                continue
            folded_tok = fold_diacritics(tok).lower()
            pos = lower.find(folded_tok)
            if pos != -1:
                orig_pos = folded_to_orig[pos]
                if hit_pos == -1 or orig_pos < hit_pos:
                    hit_pos = orig_pos

    if hit_pos <= max_len // 3:
        cut = compact[:max_len].rsplit(" ", 1)[0]
        return f"{cut}..."

    start = max(0, hit_pos - max_len // 3)
    if start > 0:
        space_after = compact.find(" ", start)
        if space_after != -1 and space_after < hit_pos:
            start = space_after + 1
    end = min(len(compact), start + max_len)
    window = compact[start:end]
    if end < len(compact):
        window = window.rsplit(" ", 1)[0] + "..."
    if start > 0:
        window = "..." + window
    return window


def _reconstruct_metadata(row: sqlite3.Row) -> dict[str, Any]:
    meta = json.loads(row["metadata_json"])
    meta.setdefault("tech", json.loads(row["tech_json"]))
    meta.setdefault("manufacturer", row["manufacturer"])
    meta.setdefault("protocol", json.loads(row["protocol_json"]))
    meta.setdefault("category", row["category"])
    meta.setdefault("fault_code_prefix", json.loads(row["fault_prefix_json"]))
    meta.setdefault("tags", json.loads(row["tags_json"]))
    return meta


def _reconstruct_metadata_tuple(row: tuple[Any, ...]) -> dict[str, Any]:
    meta = json.loads(row[14])
    meta.setdefault("tech", json.loads(row[10]))
    meta.setdefault("manufacturer", row[9])
    meta.setdefault("protocol", json.loads(row[11]))
    meta.setdefault("category", row[8])
    meta.setdefault("fault_code_prefix", json.loads(row[12]))
    meta.setdefault("tags", json.loads(row[13]))
    return meta


def _matches_filters(
    row: sqlite3.Row,
    *,
    domain: str | None,
    tech: str | None,
    manufacturer: str | None,
    protocol: str | None,
    category: str | None,
    fault_prefix: str | None,
) -> tuple[bool, dict[str, Any]]:
    if domain and row["domain"].lower() != domain.strip().lower():
        return False, {}
    if category and row["category"].lower() != category.strip().lower():
        return False, {}

    if manufacturer:
        m_q = manufacturer.strip().lower()
        m_norm = _norm_ident(manufacturer)
        row_m = (row["manufacturer"] or "").lower()
        row_eid = row["entity_id"].lower()
        row_title_norm = _norm_ident(row["title"])
        if not (
            row_m == m_q
            or row_eid == m_q
            or (m_norm and (_norm_ident(row_m) == m_norm or _norm_ident(row_eid) == m_norm or m_norm in row_title_norm))
        ):
            return False, {}

    if tech:
        t_q = tech.strip().lower()
        if t_q == "fff":
            t_q = "fdm"
        tech_list = [x.lower() for x in json.loads(row["tech_json"])]
        if t_q not in tech_list:
            return False, {}

    if protocol:
        p_q = protocol.strip().lower()
        proto_list = [x.lower() for x in json.loads(row["protocol_json"])]
        if p_q not in proto_list and not any(p_q in p for p in proto_list):
            return False, {}

    meta = _reconstruct_metadata(row)
    if fault_prefix:
        fp_q = fault_prefix.strip().lower()
        fp_nohash = fp_q.lstrip("#")
        fp_list = [x.lower() for x in meta["fault_code_prefix"]]
        fc_list = [x.lower() for x in meta.get("fault_codes", [])]

        def _matches_fp(cand: str) -> bool:
            if len(fp_q) <= 3 and "error".startswith(fp_q) and (cand.startswith("error ") or cand.startswith("err:")):
                return False
            return cand.startswith(fp_q) or (bool(fp_nohash) and cand.lstrip("#").startswith(fp_nohash))

        matched_fp = any(_matches_fp(x) for x in (*fp_list, *fc_list))
        if not matched_fp:
            return False, {}

    return True, meta


def query_kb(
    query: str = "",
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    conn: sqlite3.Connection | None = None,
    domain: str | None = None,
    tech: str | None = None,
    manufacturer: str | None = None,
    protocol: str | None = None,
    category: str | None = None,
    fault_prefix: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Query the forma-print SQLite RAG knowledge base with hybrid BM25 + TF-IDF scoring."""
    t0 = time.perf_counter()
    resolved_db = Path(db_path)
    if conn is None and not resolved_db.exists():
        raise FileNotFoundError(f"RAG SQLite database not found: {resolved_db}")

    domain = (domain or "").strip() or None
    tech = (tech or "").strip() or None
    manufacturer = (manufacturer or "").strip() or None
    protocol = (protocol or "").strip() or None
    category = (category or "").strip() or None
    fault_prefix = (fault_prefix or "").strip() or None

    top_k = int(top_k)
    filters_active = any(
        v is not None for v in (domain, tech, manufacturer, protocol, category, fault_prefix)
    )
    filters_dict = {
        "domain": domain,
        "tech": tech,
        "manufacturer": manufacturer,
        "protocol": protocol,
        "category": category,
        "fault_prefix": fault_prefix,
    }

    if top_k <= 0:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "query": query,
            "filters": filters_dict,
            "total_candidates": 0,
            "latency_ms": elapsed_ms,
            "results": [],
        }

    fts_tokens = sanitize_fts_tokens(query)
    tfidf_tokens = tokenize(query)

    if not fts_tokens and not tfidf_tokens and not filters_active:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "query": query,
            "filters": filters_dict,
            "total_candidates": 0,
            "latency_ms": elapsed_ms,
            "results": [],
        }

    owns_conn = conn is None
    if owns_conn:
        conn = sqlite3.connect(f"file:{resolved_db}?mode=ro", uri=True)
    try:
        sql_clauses: list[str] = []
        sql_params: list[Any] = []
        if domain:
            sql_clauses.append("LOWER(domain) = ?")
            sql_params.append(domain.lower())
        if category:
            sql_clauses.append("LOWER(category) = ?")
            sql_params.append(category.lower())
        where_sql = f"WHERE {' AND '.join(sql_clauses)}" if sql_clauses else ""

        rows = conn.execute(
            f"""
            SELECT rowid, chunk_id, domain, entity_id, title, section, text,
                   source_url, category, manufacturer, tech_json, protocol_json,
                   fault_prefix_json, tags_json, metadata_json, tfidf_json, tfidf_norm
            FROM chunks
            {where_sql}
            ORDER BY chunk_id
            """,
            sql_params,
        ).fetchall()

        filtered: dict[int, tuple[Any, ...]] = {}
        if not (manufacturer or tech or protocol or fault_prefix):
            for row in rows:
                filtered[row[0]] = row
        else:
            m_q = manufacturer.lower() if manufacturer else ""
            m_norm = _norm_ident(manufacturer) if manufacturer else ""
            t_q = ("fdm" if tech.lower() == "fff" else tech.lower()) if tech else ""
            p_q = protocol.lower() if protocol else ""
            fp_q = fault_prefix.lower() if fault_prefix else ""
            fp_nohash = fp_q.lstrip("#") if fp_q else ""
            fp_err_guard = bool(fp_q) and len(fp_q) <= 3 and "error".startswith(fp_q)

            for row in rows:
                if manufacturer:
                    row_m = (row[9] or "").lower()
                    row_eid = row[3].lower()
                    if not (
                        row_m == m_q
                        or row_eid == m_q
                        or (
                            m_norm
                            and (
                                _norm_ident(row_m) == m_norm
                                or _norm_ident(row_eid) == m_norm
                                or m_norm in _norm_ident(row[4])
                            )
                        )
                    ):
                        continue

                if tech:
                    tech_raw = row[10]
                    if tech_raw == "[]":
                        continue
                    if t_q not in (x.lower() for x in json.loads(tech_raw)):
                        continue

                if protocol:
                    proto_raw = row[11]
                    if proto_raw == "[]":
                        continue
                    proto_list = [x.lower() for x in json.loads(proto_raw)]
                    if p_q not in proto_list and not any(p_q in p for p in proto_list):
                        continue

                if fault_prefix:
                    fp_raw = row[12]
                    meta_raw = row[14]
                    if fp_raw == "[]" and '"fault_codes"' not in meta_raw and '"fault_code_prefix"' not in meta_raw and "\\" not in meta_raw:
                        continue
                    if '"fault_code_prefix"' in meta_raw or '"fault_codes"' in meta_raw or "\\" in meta_raw:
                        meta_obj = json.loads(meta_raw)
                        fp_vals = meta_obj.get("fault_code_prefix")
                        if fp_vals is None:
                            fp_vals = json.loads(fp_raw)
                        fc_vals = meta_obj.get("fault_codes") or ()
                    else:
                        fp_vals = json.loads(fp_raw)
                        fc_vals = ()

                    matched_fp = False
                    for cand in (*fp_vals, *fc_vals):
                        cand_l = cand.lower()
                        if fp_err_guard and (cand_l.startswith("error ") or cand_l.startswith("err:")):
                            continue
                        if cand_l.startswith(fp_q) or (bool(fp_nohash) and cand_l.lstrip("#").startswith(fp_nohash)):
                            matched_fp = True
                            break
                    if not matched_fp:
                        continue

                filtered[row[0]] = row

        if not filtered:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "query": query,
                "filters": filters_dict,
                "total_candidates": 0,
                "latency_ms": elapsed_ms,
                "results": [],
            }

        # Metadata-only query (no query tokens, active metadata filters)
        if not fts_tokens and not tfidf_tokens:
            ordered = sorted(filtered.values(), key=lambda row: (row[2], row[3], row[1]))
            results = []
            for row in ordered[:top_k]:
                results.append(
                    {
                        "chunk_id": row[1],
                        "domain": row[2],
                        "entity_id": row[3],
                        "title": row[4],
                        "section": row[5],
                        "score": 1.0,
                        "bm25_score": 0.0,
                        "tfidf_score": 0.0,
                        "snippet": _make_snippet(row[6], []),
                        "source_url": row[7],
                        "metadata": _reconstruct_metadata_tuple(row),
                    }
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "query": query,
                "filters": filters_dict,
                "total_candidates": len(filtered),
                "latency_ms": elapsed_ms,
                "results": results,
            }

        # Stage 1: FTS5 BM25 retrieval
        bm25_raw_by_rowid: dict[int, float] = {}
        if fts_tokens:
            fts_expr = " OR ".join(f'"{tok}"' for tok in fts_tokens)
            fts_rows = conn.execute(
                """
                SELECT rowid, bm25(chunks_fts, 3.0, 1.5, 2.5, 2.0, 1.0) AS raw_bm25
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                """,
                (fts_expr,),
            ).fetchall()
            for r in fts_rows:
                rid = r[0]
                if rid in filtered:
                    bm25_raw_by_rowid[rid] = max(0.0, -float(r[1]))

        max_bm25 = max(bm25_raw_by_rowid.values(), default=0.0)

        # Stage 2: Query TF-IDF vector using vocab_idf (fetch only matched terms)
        q_tfidf_vec: dict[int, float] = {}
        q_tfidf_norm = 0.0
        if tfidf_tokens:
            q_tf: dict[str, int] = {}
            for t in tfidf_tokens:
                q_tf[t] = q_tf.get(t, 0) + 1
            placeholders = ",".join("?" for _ in q_tf)
            term_rows = conn.execute(
                f"SELECT term_id, term, idf FROM vocab_idf WHERE term IN ({placeholders})",
                list(q_tf.keys()),
            ).fetchall()
            sq_sum = 0.0
            for tr in term_rows:
                w = (1.0 + math.log(q_tf[tr[1]])) * float(tr[2])
                q_tfidf_vec[int(tr[0])] = w
                sq_sum += w * w
            q_tfidf_norm = math.sqrt(sq_sum)

        # Evaluate candidates (FTS5 hits, or all filtered candidates if FTS5 hits are sparse)
        if len(bm25_raw_by_rowid) >= max(top_k * 5, 25):
            candidate_rids = list(bm25_raw_by_rowid.keys())
        else:
            candidate_rids = list(filtered.keys())

        q_lower = re.sub(r"\s+", " ", fold_diacritics(query.strip()).lower())
        q_code_tokens = [t for t in re.findall(r"[a-z0-9#_.-]{3,}", q_lower)]
        q_tfidf_keys = tuple((f'"{tid}"', str(tid), qw) for tid, qw in q_tfidf_vec.items())

        scored_candidates: list[tuple[float, float, float, str, tuple[Any, ...]]] = []
        for rid in candidate_rids:
            row = filtered[rid]
            bm25_raw = bm25_raw_by_rowid.get(rid, 0.0)
            bm25_norm = (bm25_raw / max_bm25) if max_bm25 > 0.0 else 0.0

            tfidf_cos = 0.0
            doc_norm = float(row[16])
            if q_tfidf_norm > 0.0 and doc_norm > 0.0:
                tfidf_raw = row[15]
                if any(k_pat in tfidf_raw for k_pat, _, _ in q_tfidf_keys) or "\\" in tfidf_raw:
                    doc_vec = json.loads(tfidf_raw)
                    dot = 0.0
                    for _, tid_str, qw in q_tfidf_keys:
                        dw = doc_vec.get(tid_str)
                        if dw is not None:
                            dot += qw * float(dw)
                    if dot > 0.0:
                        tfidf_cos = min(1.0, dot / (q_tfidf_norm * doc_norm))

            exact_bonus = 0.0
            if q_lower:
                fault_codes_lower: list[str] = []
                meta_raw = row[14]
                if '"fault_codes"' in meta_raw or "\\" in meta_raw:
                    if "\\" in meta_raw:
                        fault_codes_lower = [
                            fold_diacritics(fc).lower() for fc in (json.loads(meta_raw).get("fault_codes") or ())
                        ]
                    else:
                        meta_lower = meta_raw.lower() if meta_raw.isascii() else fold_diacritics(meta_raw).lower()
                        if q_lower in meta_lower or any(tok in meta_lower for tok in q_code_tokens):
                            fault_codes_lower = [
                                fold_diacritics(fc).lower() for fc in (json.loads(meta_raw).get("fault_codes") or ())
                            ]

                if fault_codes_lower and any(q_lower == fc or q_lower in fc for fc in fault_codes_lower):
                    exact_bonus = 0.25
                else:
                    title_raw = row[4]
                    eid_raw = row[3]
                    title_lower = title_raw.lower() if title_raw.isascii() else fold_diacritics(title_raw).lower()
                    eid_lower = eid_raw.lower() if eid_raw.isascii() else fold_diacritics(eid_raw).lower()
                    if q_lower in title_lower or q_lower in eid_lower:
                        exact_bonus = 0.18
                    else:
                        sec_raw = row[5]
                        sec_lower = sec_raw.lower() if sec_raw.isascii() else fold_diacritics(sec_raw).lower()
                        in_sec_or_text = q_lower in sec_lower
                        if not in_sec_or_text:
                            text_raw = row[6]
                            if text_raw.isascii():
                                in_sec_or_text = q_lower in text_raw.lower()
                            elif q_lower in text_raw.lower():
                                in_sec_or_text = True
                            else:
                                in_sec_or_text = q_lower in fold_diacritics(text_raw).lower()
                        if in_sec_or_text:
                            exact_bonus = 0.12
                        elif fault_codes_lower and any(tok in fault_codes_lower for tok in q_code_tokens):
                            exact_bonus = 0.15

            if bm25_norm == 0.0 and tfidf_cos == 0.0 and exact_bonus == 0.0:
                continue

            hybrid = round(0.55 * bm25_norm + 0.45 * tfidf_cos + exact_bonus, 6)
            scored_candidates.append(
                (hybrid, round(bm25_norm, 6), round(tfidf_cos, 6), row[1], row)
            )

        scored_candidates.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        snippet_tokens = fts_tokens or tfidf_tokens
        results = []
        for hybrid, bm25_norm, tfidf_cos, _, row in scored_candidates[:top_k]:
            results.append(
                {
                    "chunk_id": row[1],
                    "domain": row[2],
                    "entity_id": row[3],
                    "title": row[4],
                    "section": row[5],
                    "score": hybrid,
                    "bm25_score": bm25_norm,
                    "tfidf_score": tfidf_cos,
                    "snippet": _make_snippet(row[6], snippet_tokens),
                    "source_url": row[7],
                    "metadata": _reconstruct_metadata_tuple(row),
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "query": query,
            "filters": filters_dict,
            "total_candidates": len(scored_candidates),
            "latency_ms": elapsed_ms,
            "results": results,
        }
    finally:
        if owns_conn:
            conn.close()


search = query_kb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Query the forma-print SQLite FTS5 + TF-IDF RAG knowledge base.")
    parser.add_argument("--query", default="", help="Search query text.")
    parser.add_argument("--domain", choices=["software", "manufacturer", "paper", "report"], default=None)
    parser.add_argument("--tech", default=None, help="Technology filter (e.g. fdm, msla, sla, sls).")
    parser.add_argument("--manufacturer", default=None, help="Manufacturer ID or name filter.")
    parser.add_argument("--protocol", default=None, help="Protocol filter (e.g. mqtt, mqtts, rest, sdcp).")
    parser.add_argument("--category", default=None, help="Category or segment filter.")
    parser.add_argument("--fault-prefix", dest="fault_prefix", default=None, help="Fault code prefix filter.")
    parser.add_argument("--top-k", dest="top_k", type=int, default=5, help="Maximum number of results.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to forma_print_kb.sqlite.")
    parser.add_argument("--json", action="store_true", help="Emit JSON response.")
    args = parser.parse_args(argv)

    def _emit_error(msg: str, code: int = 1) -> int:
        if args.json:
            print(json.dumps({"error": msg}, indent=2, ensure_ascii=False))
        else:
            print(f"error: {msg}", file=sys.stderr)
        return code

    if args.top_k <= 0:
        return _emit_error(f"--top-k must be > 0, got {args.top_k}", code=2)

    try:
        response = query_kb(
            query=args.query,
            db_path=args.db,
            domain=args.domain,
            tech=args.tech,
            manufacturer=args.manufacturer,
            protocol=args.protocol,
            category=args.category,
            fault_prefix=args.fault_prefix,
            top_k=args.top_k,
        )
    except (FileNotFoundError, sqlite3.Error, ValueError) as exc:
        return _emit_error(str(exc), code=1)

    if args.json:
        print(json.dumps(response, indent=2, ensure_ascii=False))
    else:
        print(
            f"Query: {response['query']!r} | hits={len(response['results'])} "
            f"(candidates={response['total_candidates']}, latency={response['latency_ms']} ms)"
        )
        for idx, res in enumerate(response["results"], start=1):
            print(
                f"{idx}. [{res['domain']}] {res['entity_id']} — {res['section']} "
                f"(score={res['score']:.4f}, bm25={res['bm25_score']:.3f}, tfidf={res['tfidf_score']:.3f})"
            )
            print(f"   {res['snippet']}")
            print(f"   source: {res['source_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
