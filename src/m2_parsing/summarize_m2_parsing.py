#!/usr/bin/env python3
"""Summarize Milestone 2 (Parsing & Structuring) JSONL outputs into lightweight
files ready for Jupyter Book auto-generated tables and charts.

Outputs written to --out-dir:
  1. parsing_stats.json       - Aggregate corpus, coverage, deduplication, hierarchy, and storage metrics.
  2. m2_per_paper_summary.csv - Per-publication summary (1 row/paper) for distributions & histograms.
  3. m2_sample_paper.json     - Single multi-version sample paper for Jupyter Book visualization.

Usage (inside Thuan54/arxiv-citation repo):
  python summarize_m2_parsing.py \
      --elements data/processed/elements.jsonl \
      --hierarchy data/processed/hierarchy.jsonl \
      --versions data/processed/versions.jsonl \
      --bibtex data/parsed/bibtex.jsonl \
      --bibtex-stats data/parsed/bibtex_stats.json \
      --papers data/metadata/papers.jsonl \
      --out-dir docs/02_parsing/stats

"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    """Stream JSON objects line by line, skipping blank lines."""
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"[WARN] Skipping malformed JSON at {path.name}:{line_no}: {exc}",
                    file=sys.stderr,
                )


def first_present(record: Dict[str, Any], keys: Tuple[str, ...], default: Any = None) -> Any:
    """Return the first non-None value among candidate keys."""
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return default


def resolve_default_paths() -> Dict[str, Optional[Path]]:
    """Try importing src.config from Thuan54/arxiv-citation; fall back to standard paths."""
    defaults: Dict[str, Optional[Path]] = {
        "elements": Path("data/processed/elements.jsonl"),
        "hierarchy": Path("data/processed/hierarchy.jsonl"),
        "versions": Path("data/processed/versions.jsonl"),
        "bibtex": Path("data/parsed/bibtex.jsonl"),
        "bibtex_entries": Path("data/parsed/bibtex_entries.jsonl"),
        "bibtex_stats": Path("data/parsed/bibtex_stats.json"),
        "papers": Path("data/metadata/papers.jsonl"),
    }
    cwd = Path.cwd()
    if str(cwd) not in sys.path:
        sys.path.insert(0, str(cwd))
    try:
        import src.config as cfg  # type: ignore

        mapping = {
            "elements": ("ELEMENTS_FILE",),
            "hierarchy": ("HIERARCHY_FILE",),
            "versions": ("PARSED_VERSIONS_FILE", "VERSIONS_FILE"),
            "bibtex": ("BIBTEX_FILE",),
            "bibtex_entries": ("BIBTEX_ENTRIES_FILE",),
            "bibtex_stats": ("BIBTEX_STATS_FILE",),
            "papers": ("JSONL_FILE", "PAPERS_TABLE_FILE"),
        }
        for target, attr_names in mapping.items():
            for attr in attr_names:
                val = getattr(cfg, attr, None)
                if val:
                    defaults[target] = Path(val)
                    break
    except Exception:
        pass
    return defaults


def compute_tree_depth(edges: List[Tuple[str, Optional[str]]]) -> int:
    """Compute maximum depth of a version's hierarchy tree from (element_id, parent_id) pairs."""
    if not edges:
        return 0
    parent_of: Dict[str, Optional[str]] = {}
    for elem_id, parent_id in edges:
        parent_of[str(elem_id)] = None if parent_id in (None, "") else str(parent_id)

    memo: Dict[str, int] = {}

    def depth(node: str) -> int:
        if node in memo:
            return memo[node]
        seen: Set[str] = set()
        curr: Optional[str] = node
        chain: List[str] = []
        while curr is not None and curr not in memo and curr not in seen:
            seen.add(curr)
            chain.append(curr)
            curr = parent_of.get(curr)
        base = memo[curr] if (curr is not None and curr in memo) else (1 if curr is not None else 0)
        for idx, n in enumerate(reversed(chain), start=1):
            memo[n] = base + idx
        return memo[node]

    max_d = 0
    for node in parent_of:
        d = depth(node)
        if d > max_d:
            max_d = d
    return max_d


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return float(sorted_vals[f])
    return float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))


def read_crawled_versions(papers_path: Optional[Path]) -> Dict[str, Set[str]]:
    """Read expected crawled versions per paper from M1 papers.jsonl (if available)."""
    crawled: Dict[str, Set[str]] = defaultdict(set)
    if not papers_path or not papers_path.exists():
        return crawled
    for rec in iter_jsonl(papers_path):
        pid = first_present(rec, ("arxiv_id", "paper_id", "id"))
        if not pid:
            continue
        pid = str(pid)
        versions = rec.get("versions")
        if isinstance(versions, list) and versions:
            for idx, v in enumerate(versions, start=1):
                if isinstance(v, dict):
                    vlabel = first_present(v, ("version", "version_id", "name"), f"v{idx}")
                else:
                    vlabel = str(v)
                crawled[pid].add(str(vlabel))
        elif isinstance(versions, dict) and versions:
            for k in versions.keys():
                crawled[pid].add(str(k))
        else:
            vlabel = first_present(rec, ("version", "version_id"))
            if vlabel:
                crawled[pid].add(str(vlabel))
            else:
                # Fallback for papers_table.jsonl (submission + revised_dates)
                revised = rec.get("revised_dates")
                n_ver = 1 + (len(revised) if isinstance(revised, list) else 0)
                for i in range(1, n_ver + 1):
                    crawled[pid].add(f"v{i}")
    return crawled


def is_success_status(status: Any) -> bool:
    if status is None:
        return True
    s = str(status).strip().lower()
    return s in {"ok", "success", "parsed", "complete", "completed", "done", "true"}


def main() -> None:
    defaults = resolve_default_paths()

    parser = argparse.ArgumentParser(
        description="Summarize Milestone 2 JSONL outputs for Jupyter Book reporting."
    )
    parser.add_argument("--elements", type=Path, default=defaults["elements"], help="Path to elements.jsonl")
    parser.add_argument("--hierarchy", type=Path, default=defaults["hierarchy"], help="Path to hierarchy.jsonl")
    parser.add_argument("--versions", type=Path, default=defaults["versions"], help="Path to parsed_versions.jsonl")
    parser.add_argument("--bibtex", type=Path, default=defaults["bibtex"], help="Path to bibtex.jsonl")
    parser.add_argument("--bibtex-entries", type=Path, default=defaults["bibtex_entries"], help="Optional path to bibtex_entries.jsonl (for size reporting)")
    parser.add_argument("--bibtex-stats", type=Path, default=defaults["bibtex_stats"], help="Path to bibtex_stats.json")
    parser.add_argument("--papers", type=Path, default=defaults["papers"], help="Optional M1 papers.jsonl for version coverage denominator")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/02_parsing/stats"), help="Output directory for summary files")
    parser.add_argument("--sample-arxiv-id", type=str, default=None, help="Optional arXiv ID to export as sample paper")
    args = parser.parse_args()

    for label, p in [("elements", args.elements), ("hierarchy", args.hierarchy)]:
        if not p or not p.exists():
            print(f"[ERROR] Required input '{label}' not found at: {p}", file=sys.stderr)
            sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Optional M1 crawled versions denominator
    crawled_versions = read_crawled_versions(args.papers)

    # 2. Stream parsed_versions.jsonl (if present)
    version_status_counts: Counter[str] = Counter()
    ref_status_counts: Counter[str] = Counter()
    version_records_by_paper: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    parsed_ok_versions_by_paper: Dict[str, Set[str]] = defaultdict(set)
    all_seen_versions_by_paper: Dict[str, Set[str]] = defaultdict(set)
    ref_statuses_by_paper: Dict[str, Set[str]] = defaultdict(set)
    total_reported_element_count = 0
    total_ref_files_scanned = 0
    total_ref_errors = 0

    if args.versions and args.versions.exists():
        print(f"[INFO] Reading versions: {args.versions}")
        for rec in iter_jsonl(args.versions):
            pid = str(first_present(rec, ("arxiv_id", "paper_id", "id"), ""))
            ver = str(first_present(rec, ("version", "version_id"), "v1"))
            if not pid:
                continue
            status = str(first_present(rec, ("status", "parse_status"), "ok"))
            ref_status = first_present(rec, ("reference_extraction_status", "ref_status"))
            elem_cnt = int(first_present(rec, ("element_count", "num_elements"), 0) or 0)

            version_status_counts[status] += 1
            if ref_status is not None:
                ref_status_counts[str(ref_status)] += 1
                ref_statuses_by_paper[pid].add(str(ref_status))
            total_reported_element_count += elem_cnt
            total_ref_files_scanned += int(rec.get("reference_files_scanned") or 0)
            errs = rec.get("reference_extraction_errors")
            if isinstance(errs, list):
                total_ref_errors += len(errs)
            elif isinstance(errs, int):
                total_ref_errors += errs

            all_seen_versions_by_paper[pid].add(ver)
            if is_success_status(status):
                parsed_ok_versions_by_paper[pid].add(ver)
            version_records_by_paper[pid].append(
                {"version": ver, "status": status, "element_count": elem_cnt, "ref_status": ref_status}
            )
    else:
        print(f"[WARN] Versions file not found ({args.versions}); deriving parsed versions from hierarchy.jsonl.")

    # 3. Stream elements.jsonl
    print(f"[INFO] Reading elements: {args.elements}")
    unique_elements_total = 0
    elements_by_kind: Counter[str] = Counter()
    unique_elements_by_paper: Counter[str] = Counter()
    content_lengths: List[int] = []

    for rec in iter_jsonl(args.elements):
        pid = str(first_present(rec, ("arxiv_id", "paper_id"), ""))
        kind = str(first_present(rec, ("kind", "element_type", "type"), "unknown"))
        content = first_present(rec, ("content", "text"), "")

        unique_elements_total += 1
        elements_by_kind[kind] += 1
        if pid:
            unique_elements_by_paper[pid] += 1
        if isinstance(content, str):
            content_lengths.append(len(content))

    # 4. Stream hierarchy.jsonl
    print(f"[INFO] Reading hierarchy: {args.hierarchy}")
    total_hierarchy_nodes = 0
    hierarchy_nodes_by_paper: Counter[str] = Counter()
    edges_by_paper_version: Dict[Tuple[str, str], List[Tuple[str, Optional[str]]]] = defaultdict(list)

    for rec in iter_jsonl(args.hierarchy):
        pid = str(first_present(rec, ("arxiv_id", "paper_id"), ""))
        ver = str(first_present(rec, ("version", "version_id"), "v1"))
        elem_id = first_present(rec, ("element_id", "id", "node_id"))
        parent_id = first_present(rec, ("parent_id", "parent"))

        total_hierarchy_nodes += 1
        if pid:
            hierarchy_nodes_by_paper[pid] += 1
            all_seen_versions_by_paper[pid].add(ver)
            if not args.versions or not args.versions.exists():
                parsed_ok_versions_by_paper[pid].add(ver)
            if elem_id is not None:
                edges_by_paper_version[(pid, ver)].append((str(elem_id), None if parent_id is None else str(parent_id)))

    # Compute tree depth per (paper, version)
    print(f"[INFO] Computing hierarchy tree depths across {len(edges_by_paper_version):,} versions...")
    version_depths: List[int] = []
    max_depth_by_paper: Dict[str, int] = defaultdict(int)
    for (pid, _ver), edges in edges_by_paper_version.items():
        d = compute_tree_depth(edges)
        version_depths.append(d)
        if d > max_depth_by_paper[pid]:
            max_depth_by_paper[pid] = d
    # Free edge map immediately
    edges_by_paper_version.clear()

    # 5. Stream bibtex.jsonl (if present) for per-paper counts
    bibtex_entries_by_paper: Counter[str] = Counter()
    if args.bibtex and args.bibtex.exists():
        print(f"[INFO] Reading bibtex: {args.bibtex}")
        for rec in iter_jsonl(args.bibtex):
            pid = str(first_present(rec, ("arxiv_id", "paper_id"), ""))
            if pid:
                bibtex_entries_by_paper[pid] += 1

    # 6. Load bibtex_stats.json (if present)
    bibtex_stats: Optional[Dict[str, Any]] = None
    if args.bibtex_stats and args.bibtex_stats.exists():
        with args.bibtex_stats.open("r", encoding="utf-8") as fh:
            bibtex_stats = json.load(fh)

    # 7. Combine per-paper metrics & compute version coverage
    all_papers: Set[str] = (
        set(crawled_versions.keys())
        | set(all_seen_versions_by_paper.keys())
        | set(unique_elements_by_paper.keys())
        | set(hierarchy_nodes_by_paper.keys())
        | set(bibtex_entries_by_paper.keys())
    )

    per_paper_rows: List[Dict[str, Any]] = []
    version_count_hist: Counter[int] = Counter()
    coverage_values: List[float] = []
    papers_full_coverage = 0
    papers_partial_coverage = 0
    papers_zero_coverage = 0
    papers_parsed_success = 0

    for pid in sorted(all_papers):
        expected_vers = crawled_versions.get(pid) or all_seen_versions_by_paper.get(pid) or set()
        parsed_vers = parsed_ok_versions_by_paper.get(pid, set())
        total_v = len(expected_vers)
        parsed_v = len(parsed_vers)
        cov_pct = round((parsed_v / total_v) * 100.0, 2) if total_v > 0 else 0.0

        version_count_hist[total_v] += 1
        coverage_values.append(cov_pct)
        if parsed_v > 0:
            papers_parsed_success += 1
        if total_v > 0 and parsed_v >= total_v:
            papers_full_coverage += 1
        elif parsed_v > 0:
            papers_partial_coverage += 1
        else:
            papers_zero_coverage += 1

        h_nodes = hierarchy_nodes_by_paper[pid]
        u_elems = unique_elements_by_paper[pid]
        red_pct = round(((h_nodes - u_elems) / h_nodes) * 100.0, 2) if h_nodes > 0 else 0.0

        per_paper_rows.append(
            {
                "arxiv_id": pid,
                "total_versions": total_v,
                "parsed_versions": parsed_v,
                "version_coverage_pct": cov_pct,
                "hierarchy_nodes_total": h_nodes,
                "unique_elements": u_elems,
                "dedup_reduction_pct": red_pct,
                "max_tree_depth": max_depth_by_paper.get(pid, 0),
                "bibtex_entries": bibtex_entries_by_paper[pid],
                "ref_extraction_statuses": ";".join(sorted(ref_statuses_by_paper.get(pid, set()))),
            }
        )

    # Write per-paper CSV
    csv_path = args.out_dir / "m2_per_paper_summary.csv"
    fieldnames = [
        "arxiv_id",
        "total_versions",
        "parsed_versions",
        "version_coverage_pct",
        "hierarchy_nodes_total",
        "unique_elements",
        "dedup_reduction_pct",
        "max_tree_depth",
        "bibtex_entries",
        "ref_extraction_statuses",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_paper_rows)

    # 8. Aggregate statistics
    total_papers = len(all_papers)
    total_expected_versions = sum(r["total_versions"] for r in per_paper_rows)
    total_parsed_versions = sum(r["parsed_versions"] for r in per_paper_rows)
    dedup_reduction_pct = (
        round(((total_hierarchy_nodes - unique_elements_total) / total_hierarchy_nodes) * 100.0, 2)
        if total_hierarchy_nodes > 0
        else 0.0
    )

    sorted_depths = sorted(float(d) for d in version_depths)
    sorted_lengths = sorted(float(x) for x in content_lengths)

    storage_files = {
        "elements.jsonl": args.elements,
        "hierarchy.jsonl": args.hierarchy,
        "parsed_versions.jsonl": args.versions,
        "bibtex.jsonl": args.bibtex,
        "bibtex_entries.jsonl": args.bibtex_entries,
        "bibtex_stats.json": args.bibtex_stats,
    }
    storage_bytes: Dict[str, int] = {}
    for name, p in storage_files.items():
        if p and p.exists():
            storage_bytes[name] = p.stat().st_size

    parsing_stats: Dict[str, Any] = {
        "corpus_summary": {
            "total_publications": total_papers,
            "publications_parsed_successfully": papers_parsed_success,
            "publication_success_rate_pct": round((papers_parsed_success / total_papers) * 100.0, 2) if total_papers else 0.0,
            "total_expected_versions": total_expected_versions,
            "total_parsed_versions": total_parsed_versions,
            "version_success_rate_pct": round((total_parsed_versions / total_expected_versions) * 100.0, 2) if total_expected_versions else 0.0,
            "version_status_counts": dict(version_status_counts.most_common()),
            "reference_extraction_status_counts": dict(ref_status_counts.most_common()),
            "total_reference_files_scanned": total_ref_files_scanned,
            "total_reference_extraction_errors": total_ref_errors,
            "coverage_denominator_source": str(args.papers) if (args.papers and args.papers.exists()) else "parsed_versions_and_hierarchy",
        },
        "version_coverage": {
            "mean_coverage_pct": round(statistics.mean(coverage_values), 2) if coverage_values else 0.0,
            "median_coverage_pct": round(statistics.median(coverage_values), 2) if coverage_values else 0.0,
            "publications_full_coverage_100pct": papers_full_coverage,
            "publications_partial_coverage": papers_partial_coverage,
            "publications_zero_coverage": papers_zero_coverage,
            "publications_by_version_count": {str(k): v for k, v in sorted(version_count_hist.items())},
        },
        "elements_deduplication": {
            "elements_before_dedup_hierarchy_nodes": total_hierarchy_nodes,
            "elements_before_dedup_reported_version_sum": total_reported_element_count,
            "elements_after_dedup_unique": unique_elements_total,
            "duplicates_removed": max(0, total_hierarchy_nodes - unique_elements_total),
            "dedup_reduction_pct": dedup_reduction_pct,
            "avg_hierarchy_nodes_per_parsed_version": round(total_hierarchy_nodes / total_parsed_versions, 2) if total_parsed_versions else 0.0,
            "avg_unique_elements_per_parsed_paper": round(unique_elements_total / papers_parsed_success, 2) if papers_parsed_success else 0.0,
            "elements_by_kind": dict(elements_by_kind.most_common()),
            "content_char_length": {
                "mean": round(statistics.mean(content_lengths), 2) if content_lengths else 0.0,
                "median": round(percentile(sorted_lengths, 50), 2),
                "p95": round(percentile(sorted_lengths, 95), 2),
                "max": int(sorted_lengths[-1]) if sorted_lengths else 0,
            },
        },
        "hierarchy_tree": {
            "versions_measured": len(version_depths),
            "mean_depth": round(statistics.mean(version_depths), 2) if version_depths else 0.0,
            "median_depth": round(percentile(sorted_depths, 50), 2),
            "p95_depth": round(percentile(sorted_depths, 95), 2),
            "max_depth": int(sorted_depths[-1]) if sorted_depths else 0,
        },
        "storage": {
            "files_bytes": storage_bytes,
            "total_bytes": sum(storage_bytes.values()),
            "total_mb": round(sum(storage_bytes.values()) / (1024 * 1024), 2),
        },
    }

    if bibtex_stats is not None:
        parsing_stats["bibtex_summary"] = {
            "entries_before": bibtex_stats.get("entries_before"),
            "entries_after": bibtex_stats.get("entries_after"),
            "reduction_pct": bibtex_stats.get("reduction_pct"),
            "within_version_duplicates": bibtex_stats.get("within_version_duplicates"),
            "cross_version_duplicates": bibtex_stats.get("cross_version_duplicates"),
            "renamed_cite_keys": bibtex_stats.get("renamed_cite_keys"),
            "ambiguous_keys": bibtex_stats.get("ambiguous_keys"),
            "parse_errors": bibtex_stats.get("parse_errors"),
        }

    stats_path = args.out_dir / "parsing_stats.json"
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(parsing_stats, fh, indent=2, ensure_ascii=False)

    # 9. Export 1 clean multi-version sample paper for Jupyter Book visualization
    sample_id = args.sample_arxiv_id
    if not sample_id:
        candidates = [
            r
            for r in per_paper_rows
            if r["parsed_versions"] >= 2 and 15 <= r["unique_elements"] <= 200 and r["bibtex_entries"] >= 3
        ]
        if not candidates:
            candidates = [r for r in per_paper_rows if r["parsed_versions"] >= 2 and r["unique_elements"] > 0]
        if not candidates:
            candidates = [r for r in per_paper_rows if r["unique_elements"] > 0]
        if candidates:
            sample_id = candidates[0]["arxiv_id"]

    if sample_id:
        sample_elements: List[Dict[str, Any]] = []
        for rec in iter_jsonl(args.elements):
            if str(first_present(rec, ("arxiv_id", "paper_id"), "")) == sample_id:
                sample_elements.append(rec)
                if len(sample_elements) >= 60:
                    break

        sample_hierarchy: List[Dict[str, Any]] = []
        for rec in iter_jsonl(args.hierarchy):
            if str(first_present(rec, ("arxiv_id", "paper_id"), "")) == sample_id:
                sample_hierarchy.append(rec)
                if len(sample_hierarchy) >= 120:
                    break

        sample_bibtex: List[Dict[str, Any]] = []
        if args.bibtex and args.bibtex.exists():
            for rec in iter_jsonl(args.bibtex):
                if str(first_present(rec, ("arxiv_id", "paper_id"), "")) == sample_id:
                    sample_bibtex.append(rec)
                    if len(sample_bibtex) >= 20:
                        break

        sample_payload = {
            "arxiv_id": sample_id,
            "summary": next((r for r in per_paper_rows if r["arxiv_id"] == sample_id), {}),
            "versions": version_records_by_paper.get(sample_id, []),
            "elements_sample": sample_elements,
            "hierarchy_sample": sample_hierarchy,
            "bibtex_sample": sample_bibtex,
        }
        sample_path = args.out_dir / "m2_sample_paper.json"
        with sample_path.open("w", encoding="utf-8") as fh:
            json.dump(sample_payload, fh, indent=2, ensure_ascii=False)
        print(f"[OK] Sample paper exported: {sample_path} ({sample_id})")

    print(f"[OK] Aggregate stats written: {stats_path}")
    print(f"[OK] Per-paper CSV written:   {csv_path} ({len(per_paper_rows):,} rows)")


if __name__ == "__main__":
    main()