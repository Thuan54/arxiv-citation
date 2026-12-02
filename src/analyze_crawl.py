"""Summarize crawl completeness, source sizes, and reference coverage."""
import argparse
import json
from pathlib import Path

from config import IDS_FILE, JSONL_FILE, S2_REFERENCES_FILE
from helper import clean_arxiv_id


def _read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def analyze_crawl(
    ids_file=IDS_FILE,
    papers_file=JSONL_FILE,
    s2_file=S2_REFERENCES_FILE,
):
    ids_path = Path(ids_file)
    assigned = (
        {
            clean_arxiv_id(line)
            for line in ids_path.read_text(encoding="utf-8").splitlines()
            if clean_arxiv_id(line)
        }
        if ids_path.exists()
        else set()
    )
    papers = _read_jsonl(Path(papers_file))
    paper_ids = {paper.get("arxiv_id") for paper in papers}
    enrichments = {
        row["arxiv_id"]: row
        for row in _read_jsonl(Path(s2_file))
        if row.get("arxiv_id") in paper_ids
    }

    fully_successful = 0
    sizes_before = []
    sizes_after = []
    papers_with_complete_size_data = 0
    for paper in papers:
        versions = paper.get("versions", [])
        if paper.get("arxiv_id") in assigned and versions and all(
            version.get("metadata_status") == "success"
            and version.get("source_status") == "success"
            for version in versions
        ):
            fully_successful += 1

        before = [
            version.get("source_size_before_filter_bytes")
            for version in versions
        ]
        after = [
            version.get("source_size_after_filter_bytes")
            for version in versions
        ]
        if (
            versions
            and all(isinstance(value, int) for value in before)
            and all(isinstance(value, int) for value in after)
        ):
            sizes_before.append(sum(before))
            sizes_after.append(sum(after))
            papers_with_complete_size_data += 1

    references_total = sum(
        len(row.get("s2_references") or [])
        for row in enrichments.values()
    )
    paper_count = len(papers)
    reference_success_count = len(enrichments)
    return {
        "assigned_papers": len(assigned),
        "crawled_papers": paper_count,
        "fully_successful_papers": fully_successful,
        "overall_success_rate": _ratio(fully_successful, len(assigned)),
        "crawl_failure_or_missing_count": max(
            len(assigned) - fully_successful,
            0,
        ),
        "source_size": {
            "papers_with_complete_measurements": papers_with_complete_size_data,
            "papers_without_complete_measurements": (
                paper_count - papers_with_complete_size_data
            ),
            "average_before_source_filter_bytes": (
                round(sum(sizes_before) / len(sizes_before))
                if sizes_before else None
            ),
            "average_after_source_filter_bytes": (
                round(sum(sizes_after) / len(sizes_after))
                if sizes_after else None
            ),
        },
        "references": {
            "papers_with_successful_s2_metadata": reference_success_count,
            "s2_metadata_success_rate": _ratio(
                reference_success_count,
                paper_count,
            ),
            "references_total": references_total,
            "average_references_per_crawled_paper": _ratio(
                references_total,
                paper_count,
            ),
            "average_references_per_s2_success": _ratio(
                references_total,
                reference_success_count,
            ),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    rendered = json.dumps(analyze_crawl(), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
