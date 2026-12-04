"""Unit tests for Milestone 3 Phase 5 & Phase 6."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.m3_matching.evaluate import (  # noqa: E402
    paired_publication_bootstrap_test,
    partition_feature_groups,
    publication_bootstrap_ci,
)
from src.m3_matching.inspect_errors import score_audit_csv  # noqa: E402
from src.m3_matching.models import (  # noqa: E402
    apply_asymmetric_hard_stress,
    apply_m5_collective,
    compute_b1_lexical_score,
    evaluate_collisions,
    evaluate_ranking_dual,
    standardize_fold_scores,
    tune_m5_hyperparams,
)
from src.m3_matching.sampling import build_auto_only_manifest, validate_splits  # noqa: E402


def test_stratified_pub_split_zero_leakage_and_ratios():
    pub_stats = {
        f"2408.{i:05d}": {
            "n_entries": float(10 + (i % 60)),
            "n_matched": float(5 + (i % 20)),
            "match_rate": float(5 + (i % 20)) / float(10 + (i % 60)),
        }
        for i in range(100)
    }
    manifest = build_auto_only_manifest(
        pub_stats, train_frac=0.70, valid_frac=0.15, test_frac=0.15, seed=42
    )
    splits = manifest["splits"]
    validate_splits(splits)
    assert len(splits["train"]) + len(splits["valid"]) + len(splits["test"]) == 100
    assert set(splits["train"]).isdisjoint(splits["valid"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["valid"]).isdisjoint(splits["test"])


def test_fold_score_standardization_aligns_early_stopped_folds():
    f1_tr = np.array([-0.2, 0.0, 0.2, 0.4])
    f2_tr = np.array([-5.0, 0.0, 5.0, 10.0])

    (f1_va,) = standardize_fold_scores(f1_tr, np.array([0.4, -0.2]))
    (f2_va,) = standardize_fold_scores(f2_tr, np.array([10.0, -5.0]))
    assert f1_va is not None and f2_va is not None
    assert np.allclose(f1_va, f2_va, atol=1e-6)


def test_hungarian_resolves_collision_and_decoupled_tuning_preserves_recall():
    rows = [
        {"arxiv_id": "p1", "citation_key": "e0", "ref_arxiv_id": "c0", "label": 1, "m4_score": 3.0, "p_has_match": 0.98},
        {"arxiv_id": "p1", "citation_key": "e0", "ref_arxiv_id": "c1", "label": 0, "m4_score": -1.0, "p_has_match": 0.98},
        {"arxiv_id": "p1", "citation_key": "e1", "ref_arxiv_id": "c0", "label": 0, "m4_score": 1.2, "p_has_match": 0.95},
        {"arxiv_id": "p1", "citation_key": "e1", "ref_arxiv_id": "c1", "label": 1, "m4_score": 1.0, "p_has_match": 0.95},
        {"arxiv_id": "p1", "citation_key": "e2", "ref_arxiv_id": "c0", "label": 0, "m4_score": -2.0, "p_has_match": 0.08},
        {"arxiv_id": "p1", "citation_key": "e2", "ref_arxiv_id": "c1", "label": 0, "m4_score": -2.5, "p_has_match": 0.08},
    ]
    df = pd.DataFrame(rows)

    tuned = tune_m5_hyperparams(
        df,
        temperatures=(0.5, 1.0),
        taus=(0.15, 0.25, 0.35),
        alphas=(0.0, 0.30, 0.50),
    )
    assert tuned["alpha"] > 0.0
    assert tuned["valid_mrr5_matchable"] == pytest.approx(1.0, abs=1e-4)
    assert tuned["valid_gated_recall_at_1"] == pytest.approx(1.0, abs=1e-4)

    m5_df = apply_m5_collective(
        df,
        tau=tuned["tau"],
        alpha=tuned["alpha"],
        temperature=tuned["temperature"],
    )
    coll = evaluate_collisions(m5_df)
    assert coll["m4_collision_mrr5"] == pytest.approx(0.75, abs=1e-4)
    assert coll["m5_collision_mrr5"] == pytest.approx(1.0, abs=1e-4)
    assert coll["m5_duplicate_assigned_rate"] == 0.0


def test_asymmetric_hard_stress_actually_degrades_b1():
    rows = []
    for i in range(60):
        pub = f"p{i // 10}"
        ck = f"e{i}"
        for j in range(3):
            is_pos = 1 if j == 0 else 0
            rows.append({
                "arxiv_id": pub,
                "citation_key": ck,
                "ref_arxiv_id": f"c{j}",
                "label": is_pos,
                "arxiv_eq": float(is_pos),
                "doi_eq": 0.0,
                "title_word_tfidf_cos": 0.95 if is_pos else 0.05,
                "raw_cand_title_cov": 0.92 if is_pos else 0.05,
                "first_surname_jw": 0.95 if is_pos else 0.25,
                "surname_containment": 0.90 if is_pos else 0.10,
                "year_diff_abs": 0.0 if is_pos else 3.0,
                "year_exact": float(is_pos),
            })
    clean = pd.DataFrame(rows)
    clean["b1_score"] = compute_b1_lexical_score(clean, exclude_ids=True)
    assert evaluate_ranking_dual(clean, "b1_score")["mrr5_matchable"] == 1.0

    stressed = apply_asymmetric_hard_stress(clean, seed=42)
    assert (stressed["arxiv_eq"] == 0.0).all()
    stressed["b1_score"] = compute_b1_lexical_score(stressed, exclude_ids=True)
    assert evaluate_ranking_dual(stressed, "b1_score")["hit1_matchable"] < 0.95


def test_publication_bootstrap_ci_and_feature_groups():
    rows = []
    for p in range(10):
        for e in range(4):
            rows.append({
                "arxiv_id": f"pub_{p}", "citation_key": f"k_{e}", "ref_arxiv_id": "c0",
                "label": 1, "m4_score": 1.0 if e < 3 else 0.2, "m5_score": 1.0,
            })
            rows.append({
                "arxiv_id": f"pub_{p}", "citation_key": f"k_{e}", "ref_arxiv_id": "c1",
                "label": 0, "m4_score": 0.5, "m5_score": 0.1,
            })
    df = pd.DataFrame(rows)
    ci = publication_bootstrap_ci(df, "m4_score", n_boot=200, seed=42)
    assert ci["mrr5_matchable"]["ci_low"] <= ci["mrr5_matchable"]["point"] <= ci["mrr5_matchable"]["ci_high"]

    diff = paired_publication_bootstrap_test(df, "m5_score", "m4_score", n_boot=200, seed=42)
    assert diff["delta_mrr5_matchable"] > 0.0

    groups = partition_feature_groups([
        "arxiv_eq", "doi_eq", "title_word_tfidf_cos", "first_surname_jw",
        "year_diff_abs", "raw_cand_title_cov",
    ])
    assert set(groups.keys()) == {"Identifiers", "Title", "Authors", "Year & Venue", "Raw-Text Fallbacks"}


def test_score_audit_csv_horvitz_thompson(tmp_path: Path):
    audit_path = tmp_path / "audit.csv"
    fieldnames = [
        "sample_id", "strata", "stratum_pop_n", "arxiv_id", "citation_key",
        "auto_label_ref", "p_has_match", "m5_cand_1", "m5_cand_2",
        "m5_cand_3", "m5_cand_4", "m5_cand_5", "human_verdict", "human_true_ref",
    ]
    sample_rows = [
        {"sample_id": 1, "strata": "auto_matched", "stratum_pop_n": 100, "arxiv_id": "p1", "citation_key": "k1",
         "auto_label_ref": "r1", "p_has_match": 0.99, "m5_cand_1": "r1", "m5_cand_2": "r2", "m5_cand_3": "", "m5_cand_4": "", "m5_cand_5": "",
         "human_verdict": "match", "human_true_ref": "r1"},
        {"sample_id": 2, "strata": "auto_matched", "stratum_pop_n": 100, "arxiv_id": "p1", "citation_key": "k2",
         "auto_label_ref": "r2", "p_has_match": 0.98, "m5_cand_1": "r2", "m5_cand_2": "r1", "m5_cand_3": "", "m5_cand_4": "", "m5_cand_5": "",
         "human_verdict": "match", "human_true_ref": "r2"},
        {"sample_id": 3, "strata": "rule_none", "stratum_pop_n": 100, "arxiv_id": "p2", "citation_key": "k3",
         "auto_label_ref": "", "p_has_match": 0.90, "m5_cand_1": "r9", "m5_cand_2": "r3", "m5_cand_3": "", "m5_cand_4": "", "m5_cand_5": "",
         "human_verdict": "match", "human_true_ref": "r3"},
        {"sample_id": 4, "strata": "rule_none", "stratum_pop_n": 100, "arxiv_id": "p2", "citation_key": "k4",
         "auto_label_ref": "", "p_has_match": 0.05, "m5_cand_1": "r9", "m5_cand_2": "r3", "m5_cand_3": "", "m5_cand_4": "", "m5_cand_5": "",
         "human_verdict": "no_match", "human_true_ref": ""},
    ]
    with audit_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sample_rows)

    res = score_audit_csv(audit_path, has_match_threshold=0.45)
    assert res["auto_label_precision"] == 1.0
    assert res["rule_none_false_negative_rate"] == 0.5
    assert res["estimated_true_match_rate"] == pytest.approx(0.75, abs=1e-4)
    assert res["audited_mrr5_matchable_weighted"] == pytest.approx(125.0 / 150.0, abs=1e-4)
    assert res["audited_has_match_f1"] == 1.0


def test_discover_feature_cols_excludes_has_label_and_meta():
    from src.m3_matching.models import discover_feature_cols

    df = pd.DataFrame({
        "arxiv_id": ["p1"],
        "partition": ["train"],
        "source_pool": ["auto"],
        "citation_key": ["k1"],
        "ref_arxiv_id": ["r1"],
        "has_label": [True],
        "groundtruth_arxiv_id": ["r1"],
        "label": [1],
        "title_word_tfidf_cos": [0.9],
        "year_eq": [1.0],
    })
    cols = discover_feature_cols(df)
    assert cols == ["title_word_tfidf_cos", "year_eq"]


def test_m5_preserves_second_candidate_above_unrelated_zeros():
    rows = [
        # Two close candidates c0 and c1 contested by e0 and e1, plus 5 unrelated candidates
        {"arxiv_id": "p1", "citation_key": "e0", "ref_arxiv_id": "c0", "label": 0, "m4_score": 7.1, "p_has_match": 0.99},
        {"arxiv_id": "p1", "citation_key": "e0", "ref_arxiv_id": "c1", "label": 1, "m4_score": 6.2, "p_has_match": 0.99},
        {"arxiv_id": "p1", "citation_key": "e1", "ref_arxiv_id": "c0", "label": 1, "m4_score": 6.0, "p_has_match": 0.99},
        {"arxiv_id": "p1", "citation_key": "e1", "ref_arxiv_id": "c1", "label": 0, "m4_score": 6.8, "p_has_match": 0.99},
    ]
    for e in ("e0", "e1"):
        for u in range(5):
            rows.append({
                "arxiv_id": "p1",
                "citation_key": e,
                "ref_arxiv_id": f"000{u}.00001",
                "label": 0,
                "m4_score": -6.0 - u,
                "p_has_match": 0.99,
            })
    df = pd.DataFrame(rows)
    m5_df = apply_m5_collective(df, tau=0.25, alpha=0.30, temperature=0.25)
    ev = evaluate_ranking_dual(m5_df, "m5_score")
    assert ev["hit5_matchable"] == 1.0
    assert ev["mrr5_matchable"] >= 0.5


def test_canonical_features_used_in_has_match_and_hard_stress():
    from src.m3_matching.has_match import build_entry_meta_features

    rows = []
    for i in range(25):
        for j in range(2):
            pos = 1 if j == 0 else 0
            rows.append({
                "arxiv_id": "p1",
                "citation_key": f"e{i}",
                "ref_arxiv_id": f"c{j}",
                "label": pos,
                "m4_score": 2.0 if pos else -1.0,
                "title_exact": float(pos),
                "title_main_exact": float(pos),
                "title_tok_jaccard": 0.95 if pos else 0.05,
                "title_tok_containment": 0.95 if pos else 0.05,
                "title_char_ngram_cos": 0.95 if pos else 0.05,
                "title_lcs_ratio": 0.95 if pos else 0.05,
                "surname_jaccard": 0.90 if pos else 0.0,
                "year_eq": float(pos),
                "venue_tok_jaccard": 0.80 if pos else 0.0,
            })
    df = pd.DataFrame(rows)
    _, meta_cols = build_entry_meta_features(df)
    for expected_col in (
        "top1_title_char_ngram_cos",
        "top1_title_lcs_ratio",
        "top1_title_tok_jaccard",
        "top1_surname_jaccard",
        "top1_year_eq",
        "top1_venue_tok_jaccard",
    ):
        assert expected_col in meta_cols

    stressed = apply_asymmetric_hard_stress(df, seed=7)
    # Canonical parsed title columns like title_main_exact & title_tok_jaccard must also be corrupted
    assert (stressed.loc[stressed["label"] == 1, "title_main_exact"] < 1.0).any()
    assert (stressed.loc[stressed["label"] == 1, "title_tok_jaccard"] < 0.95).any()