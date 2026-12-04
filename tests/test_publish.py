"""Unit and end-to-end tests for Phase 7 Hugging Face dataset export & validation."""

from __future__ import annotations

import sys
import json
from pathlib import Path
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.m3_matching.publish import (
    TABLE_NAMES,
    compute_mrr5_from_rows,
    export_all_tables,
    get_table_schemas,
    normalize_bibtex_row,
    normalize_hierarchy_row,
    normalize_prediction_row,
    parse_version_int,
    parse_year_int,
    render_dataset_card,
    validate_dataset,
)



def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_mini_corpus(tmp_path: Path) -> Dict[str, Path]:
    """Create a complete miniature 3-publication split corpus + 1 unlabeled paper."""
    papers_path = tmp_path / "papers_table.jsonl"
    refs_path = tmp_path / "references_table.jsonl"
    elems_path = tmp_path / "elements.jsonl"
    hier_path = tmp_path / "hierarchy.jsonl"
    bib_path = tmp_path / "bibtex.jsonl"
    models_dir = tmp_path / "models"
    splits_path = tmp_path / "splits_auto.json"
    models_dir.mkdir(parents=True, exist_ok=True)

    _write_jsonl(papers_path, [
        {
            "arxiv_id": "2301.00001",
            "title": "Train Paper",
            "authors": ["Alice Smith", "Bob Jones"],
            "submission_date": "2023-01-01",
            "revised_dates": ["2023-02-01"],
            "venue": "NeurIPS 2023",
        },
        {
            "arxiv_id": "2301.00002",
            "title": "Valid Paper",
            "authors": ["Carol Lee"],
            "submission_date": "2023-01-02",
            "revised_dates": [],
            "venue": None,
        },
        {
            "arxiv_id": "2301.00003",
            "title": "Test Paper",
            "authors": ["Dan Kim"],
            "submission_date": "2023-01-03",
            "revised_dates": None,
            "venue": "ICLR 2024",
        },
        {
            # Unlabeled 4th paper: appears in M1/M2 tables, NOT in predictions
            "arxiv_id": "2301.00004",
            "title": "Unlabeled Paper",
            "authors": ["Eve Chen"],
            "submission_date": "2023-01-04",
            "revised_dates": [],
            "venue": None,
        },
    ])

    _write_jsonl(refs_path, [
        {"arxiv_id": "2301.00001", "ref_arxiv_id": "1706.03762", "ref_title": "Attention Is All You Need", "ref_authors": ["Vaswani"], "ref_submission_date": "2017-06-12", "ref_s2_id": "s2_1"},
        {"arxiv_id": "2301.00001", "ref_arxiv_id": "1810.04805", "ref_title": "BERT", "ref_authors": ["Devlin"], "ref_submission_date": "2018-10-11", "ref_s2_id": "s2_2"},
        # Duplicate reference row -> deduplicated cleanly
        {"arxiv_id": "2301.00001", "ref_arxiv_id": "1706.03762", "ref_title": "Attention Is All You Need", "ref_authors": ["Vaswani"], "ref_submission_date": "2017-06-12", "ref_s2_id": "s2_1"},
        # Non-arXiv row -> skipped cleanly
        {"arxiv_id": "2301.00001", "ref_arxiv_id": None, "ref_title": "Book", "ref_authors": [], "ref_submission_date": None, "ref_s2_id": "s2_x"},
        {"arxiv_id": "2301.00002", "ref_arxiv_id": "1512.03385", "ref_title": "ResNet", "ref_authors": ["He"], "ref_submission_date": "2015-12-10", "ref_s2_id": "s2_3"},
        {"arxiv_id": "2301.00003", "ref_arxiv_id": "2005.14165", "ref_title": "GPT-3", "ref_authors": ["Brown"], "ref_submission_date": "2020-05-28", "ref_s2_id": "s2_4"},
    ])

    _write_jsonl(elems_path, [
        {"element_id": "2301-00001#root1", "arxiv_id": "2301.00001", "kind": "document", "content": "Root v1"},
        {"element_id": "2301-00001#h1", "arxiv_id": "2301.00001", "kind": "heading", "content": "Introduction"},
        {"element_id": "2301-00001#s1", "arxiv_id": "2301.00001", "kind": "sentence", "content": "We study citations."},
        {"element_id": "2301-00002#root1", "arxiv_id": "2301.00002", "kind": "document", "content": "Root v1"},
        {"element_id": "2301-00002#s1", "arxiv_id": "2301.00002", "kind": "sentence", "content": "Residual networks."},
    ])

    _write_jsonl(hier_path, [
        {"arxiv_id": "2301.00001", "version": "v1", "element_id": "2301-00001#h1", "parent_id": "2301-00001#root1"},
        {"arxiv_id": "2301.00001", "version": 1, "element_id": "2301-00001#s1", "parent_id": "2301-00001#h1"},
        {"arxiv_id": "2301.00002", "version": "1", "element_id": "2301-00002#s1", "parent_id": "2301-00002#root1"},
    ])

    _write_jsonl(bib_path, [
        {"arxiv_id": "2301.00001", "citation_key": "vaswani2017", "entry_type": "InProceedings", "title": "Attention Is All You Need", "authors": ["Ashish Vaswani"], "year": "2017", "doi": None, "journal": "NeurIPS", "url": None},
        {"arxiv_id": "2301.00001", "citation_key": "nomatch_book", "entry_type": "book", "title": "Pattern Recognition", "authors": ["Bishop"], "year": 2006, "doi": None, "journal": None, "url": None},
        {"arxiv_id": "2301.00002", "citation_key": "he2016", "entry_type": "article", "title": "Deep Residual Learning", "authors": ["Kaiming He"], "year": 2016.0, "doi": "10.1109/CVPR.2016.90", "journal": "CVPR", "url": None},
        {"arxiv_id": "2301.00003", "citation_key": "brown2020", "entry_type": "article", "title": "Language Models are Few-Shot Learners", "authors": ["Tom Brown"], "year": "2020a", "doi": None, "journal": None, "url": None},
    ])

    splits_path.write_text(
        json.dumps({
            "train": ["2301.00001"],
            "valid": ["2301.00002"],
            "test": ["2301.00003"],
        }),
        encoding="utf-8",
    )

    # Include extra diagnostic columns to verify they are stripped on export
    pq.write_table(
        pa.Table.from_pylist([
            {
                "arxiv_id": "2301.00001",
                "partition": "train",
                "citation_key": "vaswani2017",
                "groundtruth_arxiv_id": "1706.03762",
                "cand_1": "1706.03762",
                "cand_2": "1810.04805",
                "cand_3": None,
                "cand_4": None,
                "cand_5": None,
                "p_has_match": 0.99,
                "m5_assigned_ref": "1706.03762",
            },
            {
                "arxiv_id": "2301.00001",
                "partition": "train",
                "citation_key": "nomatch_book",
                "groundtruth_arxiv_id": None,
                "cand_1": "1810.04805",
                "cand_2": "1706.03762",
                "cand_3": None,
                "cand_4": None,
                "cand_5": None,
                "p_has_match": 0.02,
                "m5_assigned_ref": None,
            },
        ]),
        models_dir / "train_oof_predictions.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([
            {
                "arxiv_id": "2301.00002",
                "partition": "valid",
                "citation_key": "he2016",
                "groundtruth_arxiv_id": "1512.03385",
                "cand_1": "1512.03385",
                "cand_2": None,
                "cand_3": None,
                "cand_4": None,
                "cand_5": None,
                "p_has_match": 0.98,
                "m5_assigned_ref": "1512.03385",
            },
        ]),
        models_dir / "valid_predictions.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([
            {
                "arxiv_id": "2301.00003",
                "partition": "test",
                "citation_key": "brown2020",
                "groundtruth_arxiv_id": "2005.14165",
                "cand_1": "2005.14165",
                "cand_2": None,
                "cand_3": None,
                "cand_4": None,
                "cand_5": None,
                "p_has_match": 0.97,
                "m5_assigned_ref": "2005.14165",
            },
        ]),
        models_dir / "test_predictions.parquet",
    )

    return {
        "papers": papers_path,
        "references": refs_path,
        "elements": elems_path,
        "hierarchy": hier_path,
        "bibtex": bib_path,
        "models_dir": models_dir,
        "splits": splits_path,
    }


def test_coercion_helpers():
    assert parse_version_int("v2") == 2
    assert parse_version_int("1") == 1
    assert parse_version_int(3) == 3
    assert parse_version_int("bad") is None

    assert parse_year_int("2020a") == 2020
    assert parse_year_int(2019.0) == 2019
    assert parse_year_int("99") is None

    row = normalize_hierarchy_row({
        "arxiv_id": "2301.00001",
        "version": "v2",
        "element_id": "e1",
        "parent_id": "p1",
    })
    assert row is not None and row["version"] == 2
    assert normalize_hierarchy_row(
        {"arxiv_id": "2301.00001", "version": 1, "element_id": "e1", "parent_id": None}
    ) is None

    bib = normalize_bibtex_row({
        "arxiv_id": "2301.00001",
        "citation_key": "k1",
        "entry_type": "Article",
        "year": "2021",
        "authors": None,
    })
    assert bib is not None and bib["entry_type"] == "article" and bib["year"] == 2021 and bib["authors"] == []

    pred = normalize_prediction_row({
        "arxiv_id": "2301.00001",
        "partition": "valid",
        "citation_key": "k1",
        "groundtruth_arxiv_id": "1706.03762",
        "cand_1": "1706.03762",
        "cand_2": "1706.03762",  # duplicate candidate collapses
        "cand_3": "1810.04805",
        "cand_4": "",
        "cand_5": None,
    })
    assert pred is not None
    assert [pred[f"cand_{i}"] for i in range(1, 6)] == ["1706.03762", "1810.04805", None, None, None]


def test_export_validate_and_readme_end_to_end(tmp_path: Path):
    paths = _build_mini_corpus(tmp_path)
    out_dir = tmp_path / "hf_dataset"

    export_summary = export_all_tables(
        out_dir=out_dir,
        papers_path=paths["papers"],
        references_path=paths["references"],
        elements_path=paths["elements"],
        hierarchy_path=paths["hierarchy"],
        bibtex_path=paths["bibtex"],
        models_dir=paths["models_dir"],
        splits_path=paths["splits"],
        shard_rows=2,
    )

    assert export_summary["papers"]["rows"] == 4
    assert export_summary["papers"]["shards"] == 2
    assert export_summary["references"]["rows"] == 4
    assert export_summary["references"]["dropped_duplicates"] == 1
    assert export_summary["references"]["skipped_invalid"] == 1
    assert export_summary["elements"]["rows"] == 5
    assert export_summary["elements"]["shards"] == 3
    assert export_summary["predictions"]["rows"] == 4

    pred_schema = pq.read_schema(out_dir / "data" / "predictions" / "part-00000.parquet")
    assert pred_schema.names == get_table_schemas()["predictions"].names

    validation = validate_dataset(out_dir, splits_path=paths["splits"])
    assert validation["passed"], f"Unexpected validation errors: {validation['errors']}"
    assert validation["predictions_by_partition"]["train"]["mrr5_matchable"] == 1.0
    assert validation["predictions_by_partition"]["train"]["mrr5_all"] == 0.5
    assert validation["predictions_by_partition"]["valid"]["mrr5_all"] == 1.0
    assert validation["predictions_by_partition"]["test"]["mrr5_all"] == 1.0

    readme = render_dataset_card(validation, repo_id="team/arxiv-matching")
    for name in TABLE_NAMES:
        assert f"- config_name: {name}" in readme
        assert f"path: data/{name}/*.parquet" in readme
    assert "team/arxiv-matching" in readme


def test_validator_catches_fk_and_leakage_violations(tmp_path: Path):
    paths = _build_mini_corpus(tmp_path)
    out_dir = tmp_path / "hf_dataset"
    export_all_tables(
        out_dir=out_dir,
        papers_path=paths["papers"],
        references_path=paths["references"],
        elements_path=paths["elements"],
        hierarchy_path=paths["hierarchy"],
        bibtex_path=paths["bibtex"],
        models_dir=paths["models_dir"],
        splits_path=paths["splits"],
        shard_rows=100,
    )

    schemas = get_table_schemas()
    bad_pred_rows = [
        {
            "arxiv_id": "2301.00001",
            "partition": "train",
            "citation_key": "vaswani2017",
            "groundtruth_arxiv_id": "1706.03762",
            "cand_1": "9999.99999",  # unknown ref
            "cand_2": "9999.99999",  # duplicate within row
            "cand_3": None,
            "cand_4": None,
            "cand_5": None,
        },
        {
            "arxiv_id": "2301.00001",  # partition leakage!
            "partition": "valid",
            "citation_key": "nomatch_book",
            "groundtruth_arxiv_id": None,
            "cand_1": "1706.03762",
            "cand_2": None,
            "cand_3": None,
            "cand_4": None,
            "cand_5": None,
        },
    ]
    arrays = []
    for f in schemas["predictions"]:
        vals = [r[f.name] for r in bad_pred_rows]
        if pa.types.is_dictionary(f.type):
            arrays.append(pa.array(vals, type=pa.string()).dictionary_encode().cast(f.type))
        else:
            arrays.append(pa.array(vals, type=f.type))
    pq.write_table(
        pa.Table.from_arrays(arrays, schema=schemas["predictions"]),
        out_dir / "data" / "predictions" / "part-00000.parquet",
    )

    bad_hier = pa.Table.from_arrays(
        [
            pa.array(["2301.00001"], type=pa.string()),
            pa.array([1], type=pa.int32()),
            pa.array(["2301-00001#s1"], type=pa.string()),
            pa.array(["2301-00001#MISSING_PARENT"], type=pa.string()),
        ],
        schema=schemas["hierarchy"],
    )
    pq.write_table(bad_hier, out_dir / "data" / "hierarchy" / "part-00000.parquet")

    report = validate_dataset(out_dir, splits_path=paths["splits"], allow_missing_test=True)
    assert not report["passed"]
    joined = "\n".join(report["errors"])
    assert "multiple partitions" in joined
    assert "missing from references" in joined
    assert "duplicate candidates" in joined
    assert "parent_id missing from elements" in joined


def test_missing_test_requires_explicit_flag(tmp_path: Path):
    paths = _build_mini_corpus(tmp_path)
    (paths["models_dir"] / "test_predictions.parquet").unlink()

    with pytest.raises(FileNotFoundError, match="--eval-test"):
        export_all_tables(
            out_dir=tmp_path / "hf_fail",
            papers_path=paths["papers"],
            references_path=paths["references"],
            elements_path=paths["elements"],
            hierarchy_path=paths["hierarchy"],
            bibtex_path=paths["bibtex"],
            models_dir=paths["models_dir"],
            splits_path=paths["splits"],
            allow_missing_test=False,
        )

    out_dry = tmp_path / "hf_dry"
    export_all_tables(
        out_dir=out_dry,
        papers_path=paths["papers"],
        references_path=paths["references"],
        elements_path=paths["elements"],
        hierarchy_path=paths["hierarchy"],
        bibtex_path=paths["bibtex"],
        models_dir=paths["models_dir"],
        splits_path=paths["splits"],
        allow_missing_test=True,
    )
    validation = validate_dataset(out_dry, splits_path=paths["splits"], allow_missing_test=True)
    assert validation["passed"], validation["errors"]


def test_compute_mrr5_from_rows():
    m = compute_mrr5_from_rows([
        {"groundtruth_arxiv_id": "a", "cand_1": "a", "cand_2": "b", "cand_3": None, "cand_4": None, "cand_5": None},
        {"groundtruth_arxiv_id": "b", "cand_1": "a", "cand_2": "b", "cand_3": None, "cand_4": None, "cand_5": None},
        {"groundtruth_arxiv_id": None, "cand_1": "a", "cand_2": None, "cand_3": None, "cand_4": None, "cand_5": None},
    ])
    assert m["n_entries"] == 3
    assert m["n_matchable"] == 2
    assert m["mrr5_matchable"] == 0.75
    assert m["mrr5_all"] == 0.5
    assert m["hit1_matchable"] == 0.5
    assert m["hit5_matchable"] == 1.0


def test_load_split_partitions_supports_unified_manifests(tmp_path: Path):
    from src.m3_matching.publish import load_split_partitions

    std_path = tmp_path / "splits.json"
    std_path.write_text(
        json.dumps({
            "mode": "standard",
            "partitions": {
                "train": {"manual": ["p1"], "auto": ["p2"]},
                "valid": {"manual": ["p3"], "auto": []},
                "test": {"manual": [], "auto": ["p4"]},
            },
            "splits": {"train": ["p1", "p2"], "valid": ["p3"], "test": ["p4"]},
            "pub_to_split": {"p1": "train", "p2": "train", "p3": "valid", "p4": "test"},
        }),
        encoding="utf-8",
    )
    assert load_split_partitions(std_path) == {
        "p1": "train",
        "p2": "train",
        "p3": "valid",
        "p4": "test",
    }

    leak_path = tmp_path / "leak.json"
    leak_path.write_text(
        json.dumps({
            "partitions": {
                "train": {"manual": ["p1"], "auto": []},
                "valid": {"manual": ["p1"], "auto": []},
                "test": {"manual": [], "auto": ["p2"]},
            }
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Split leakage"):
        load_split_partitions(leak_path)