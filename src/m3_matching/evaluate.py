"""Phase 6: Statistical Evaluation, Feature-Group Ablations & Poster Plots.

100% Classical ML evaluation suite for Milestone 3 (Reference Matching).
Generates:
  1. `data/matching/analysis/phase6_evaluation.json`
     - Publication-clustered 95% bootstrap CIs (1,000 resamples by `arxiv_id`)
     - Paired publication-clustered significance tests (M5 - M4, M4 - B1, M3 - B1)
     - Drop-one-feature-group ablation study (Clean Valid & Asymmetric Hard Stress)
  2. Four publication-ready plots (300 DPI PNG + vector SVG) in `data/matching/plots/`:
     - `01_model_ladder_clean_vs_stress.{png,svg}`
     - `02_has_match_pr_and_calibration.{png,svg}`
     - `03_feature_importance_and_ablation.{png,svg}`
     - `04_collision_and_score_separation.{png,svg}`

Fixes over initial version:
  - Plot 01: Uses dynamic `eval_report["split_counts"]["valid_pubs"]` instead of
    hardcoded "112 Unseen Papers", and moves legend above axes to avoid overlap.
  - Plot 02: Labels curve/calibration dynamically from `eval_report["has_match"]["best_model"]`
    (e.g., H1_logreg vs H2_lgbm_calibrated) so metrics match model name.
  - Plot 03: Places ablation legend below axes so it never obscures "Drop Identifiers".
  - Plot 04: Falls back to Duplicate Assignment Rate (%) across Train OOF / Valid / Stress
    when Valid/Stress have 0 matchable collision entries (avoids blank left panel).
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, precision_recall_curve

# Ensure repository root is importable when invoked as script or module
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from src.m3_matching.has_match import (
        expected_calibration_error,
        train_and_evaluate_has_match,
    )
    from src.m3_matching.models import (
        apply_asymmetric_hard_stress,
        discover_feature_cols,
        evaluate_ranking_dual,
        fit_stage1_models,
    )
    from src.m3_matching.sampling import load_pub_to_split
except ImportError:  # Allow standalone syntax/plotting tests without full repo
    expected_calibration_error = None  # type: ignore
    train_and_evaluate_has_match = None  # type: ignore
    apply_asymmetric_hard_stress = None  # type: ignore
    discover_feature_cols = None  # type: ignore
    evaluate_ranking_dual = None  # type: ignore
    fit_stage1_models = None  # type: ignore
    load_pub_to_split = None  # type: ignore


PALETTE = {
    "B1": "#64748B",
    "M3": "#2563EB",
    "M4": "#1F77B4",
    "M5": "#0F766E",
    "match": "#2E8B57",
    "nomatch": "#E67E22",
    "accent": "#C0392B",
    "dark": "#1E293B",
    "grid": "#E2E8F0",
}

MODEL_DISPLAY_NAMES = {
    "H0_score_threshold": "H0 Raw M4 Score Baseline",
    "H1_logreg": "H1 Logistic Regression (Stage-1.5)",
    "H2_lgbm_calibrated": "H2 Calibrated LGBM (Stage-1.5)",
}


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "xtick.color": PALETTE["dark"],
            "ytick.color": PALETTE["dark"],
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _first_existing_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _per_pub_ranking_stats(
    pair_df: pd.DataFrame,
    score_col: str,
    k: int = 5,
) -> pd.DataFrame:
    """Compute per-publication (n_entries, n_matchable, rr_sum, hit1_sum)."""
    label_col = _first_existing_col(pair_df, ("label", "is_match", "y"))
    if label_col is None:
        raise KeyError("pair_df missing binary label column ('label', 'is_match', or 'y').")

    work = pair_df[["arxiv_id", "citation_key", "ref_arxiv_id", score_col, label_col]].copy()
    work = work.sort_values(
        by=["arxiv_id", "citation_key", score_col, "ref_arxiv_id"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    work["_rank"] = work.groupby(["arxiv_id", "citation_key"]).cumcount() + 1

    pos = work[work[label_col] == 1]
    best_pos = (
        pos.groupby(["arxiv_id", "citation_key"], as_index=False)["_rank"]
        .min()
        .rename(columns={"_rank": "_pos_rank"})
    )

    entries = work[["arxiv_id", "citation_key"]].drop_duplicates()
    entries = entries.merge(best_pos, on=["arxiv_id", "citation_key"], how="left")
    entries["is_matchable"] = entries["_pos_rank"].notna().astype(int)
    entries["rr"] = np.where(
        entries["_pos_rank"].notna() & (entries["_pos_rank"] <= k),
        1.0 / entries["_pos_rank"].fillna(np.inf),
        0.0,
    )
    entries["hit1"] = np.where(entries["_pos_rank"] == 1, 1.0, 0.0)

    per_pub = (
        entries.groupby("arxiv_id", as_index=False)
        .agg(
            n_entries=("citation_key", "count"),
            n_matchable=("is_matchable", "sum"),
            rr_sum=("rr", "sum"),
            hit1_sum=("hit1", "sum"),
        )
        .sort_values("arxiv_id")
        .reset_index(drop=True)
    )
    return per_pub


def publication_bootstrap_ci(
    pair_df: pd.DataFrame,
    score_col: str,
    n_boot: int = 1000,
    seed: int = 42,
    k: int = 5,
) -> Dict[str, Any]:
    """Publication-clustered 95% bootstrap CI resampling `arxiv_id` with replacement."""
    per_pub = _per_pub_ranking_stats(pair_df, score_col=score_col, k=k)
    n_pubs = len(per_pub)
    if n_pubs == 0:
        return {
            "n_pubs": 0,
            "mrr5_all": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "mrr5_matchable": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "hit1_matchable": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0},
        }

    n_ent = per_pub["n_entries"].to_numpy(dtype=float)
    n_mat = per_pub["n_matchable"].to_numpy(dtype=float)
    rr_s = per_pub["rr_sum"].to_numpy(dtype=float)
    h1_s = per_pub["hit1_sum"].to_numpy(dtype=float)

    pt_all = float(rr_s.sum() / max(n_ent.sum(), 1.0))
    pt_mat = float(rr_s.sum() / max(n_mat.sum(), 1.0))
    pt_h1 = float(h1_s.sum() / max(n_mat.sum(), 1.0))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_pubs, size=(n_boot, n_pubs))

    b_ent = n_ent[idx].sum(axis=1)
    b_mat = n_mat[idx].sum(axis=1)
    b_rr = rr_s[idx].sum(axis=1)
    b_h1 = h1_s[idx].sum(axis=1)

    mrr_all_b = np.divide(b_rr, np.maximum(b_ent, 1.0))
    valid_mat = b_mat > 0
    mrr_mat_b = np.where(valid_mat, np.divide(b_rr, np.maximum(b_mat, 1.0)), np.nan)
    h1_mat_b = np.where(valid_mat, np.divide(b_h1, np.maximum(b_mat, 1.0)), np.nan)

    def _ci(arr: np.ndarray, pt: float) -> Dict[str, float]:
        clean = arr[~np.isnan(arr)]
        if len(clean) == 0:
            return {"point": round(pt, 4), "ci_low": round(pt, 4), "ci_high": round(pt, 4)}
        lo, hi = np.percentile(clean, [2.5, 97.5])
        return {"point": round(pt, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}

    return {
        "n_pubs": int(n_pubs),
        "mrr5_all": _ci(mrr_all_b, pt_all),
        "mrr5_matchable": _ci(mrr_mat_b, pt_mat),
        "hit1_matchable": _ci(h1_mat_b, pt_h1),
    }


def paired_publication_bootstrap_test(
    pair_df: pd.DataFrame,
    score_col_a: str,
    score_col_b: str,
    n_boot: int = 1000,
    seed: int = 42,
    k: int = 5,
) -> Dict[str, Any]:
    """Paired publication-clustered bootstrap test for Delta = metric(A) - metric(B)."""
    stats_a = _per_pub_ranking_stats(pair_df, score_col=score_col_a, k=k)
    stats_b = _per_pub_ranking_stats(pair_df, score_col=score_col_b, k=k)
    merged = stats_a.merge(stats_b, on="arxiv_id", suffixes=("_a", "_b"))
    n_pubs = len(merged)
    if n_pubs == 0:
        return {
            "delta_mrr5_matchable": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "delta_hit1_matchable": 0.0,
            "p_value_two_sided": 1.0,
        }

    n_mat = merged["n_matchable_a"].to_numpy(dtype=float)
    rr_a = merged["rr_sum_a"].to_numpy(dtype=float)
    rr_b = merged["rr_sum_b"].to_numpy(dtype=float)
    h1_a = merged["hit1_sum_a"].to_numpy(dtype=float)
    h1_b = merged["hit1_sum_b"].to_numpy(dtype=float)

    denom = max(n_mat.sum(), 1.0)
    pt_delta_mrr = float((rr_a.sum() - rr_b.sum()) / denom)
    pt_delta_h1 = float((h1_a.sum() - h1_b.sum()) / denom)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_pubs, size=(n_boot, n_pubs))
    b_mat = n_mat[idx].sum(axis=1)
    valid = b_mat > 0
    b_delta_mrr = np.where(
        valid,
        (rr_a[idx].sum(axis=1) - rr_b[idx].sum(axis=1)) / np.maximum(b_mat, 1.0),
        np.nan,
    )
    clean = b_delta_mrr[~np.isnan(b_delta_mrr)]
    if len(clean) == 0:
        lo, hi, p_val = pt_delta_mrr, pt_delta_mrr, 1.0
    else:
        lo, hi = np.percentile(clean, [2.5, 97.5])
        p_pos = float(np.mean(clean <= 0.0))
        p_neg = float(np.mean(clean >= 0.0))
        p_val = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "delta_mrr5_matchable": round(pt_delta_mrr, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "delta_hit1_matchable": round(pt_delta_h1, 4),
        "p_value_two_sided": round(float(p_val), 4),
    }


def partition_feature_groups(feature_cols: Sequence[str]) -> Dict[str, List[str]]:
    """Partition numeric pair features into 5 interpretable groups for ablation."""
    groups: Dict[str, List[str]] = {
        "Identifiers": [],
        "Title": [],
        "Authors": [],
        "Year & Venue": [],
        "Raw-Text Fallbacks": [],
    }
    id_exact_cols = {"arxiv_eq", "doi_eq", "arxiv_in_raw", "doi_in_raw", "id_conflict"}
    for col in feature_cols:
        lc = col.lower()
        if lc.startswith("raw_"):
            groups["Raw-Text Fallbacks"].append(col)
        elif lc in id_exact_cols or "s2_id" in lc:
            groups["Identifiers"].append(col)
        elif any(tok in lc for tok in ("surname", "author", "initial", "et_al")):
            groups["Authors"].append(col)
        elif any(tok in lc for tok in ("title", "bm25")):
            groups["Title"].append(col)
        else:
            groups["Year & Venue"].append(col)
    return {k: v for k, v in groups.items() if v}


def _call_with_supported_kwargs(fn, *args, **kwargs):
    """Call `fn` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered = kwargs if has_var_kw else {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def run_feature_group_ablations(
    train_raw: pd.DataFrame,
    valid_raw: pd.DataFrame,
    seed: int = 42,
) -> Dict[str, Any]:
    """Drop-one-feature-group ablation study on Clean Valid & Asymmetric Hard Stress."""
    if any(
        fn is None
        for fn in (
            discover_feature_cols,
            apply_asymmetric_hard_stress,
            fit_stage1_models,
            train_and_evaluate_has_match,
            evaluate_ranking_dual,
        )
    ):
        raise RuntimeError("Missing src.m3_matching modules required for ablations.")

    all_feats = _call_with_supported_kwargs(discover_feature_cols, train_raw, exclude_ids=False)
    groups = partition_feature_groups(all_feats)
    stress_raw = _call_with_supported_kwargs(apply_asymmetric_hard_stress, valid_raw, seed=seed)

    fit_params = list(inspect.signature(fit_stage1_models).parameters.keys())
    has_test_arg = len(fit_params) >= 3 and "test" in fit_params[2].lower()

    def _fit_stage1(
        tr_df: pd.DataFrame,
        va_df: pd.DataFrame,
        te_df: Optional[pd.DataFrame],
        cols: List[str],
        exclude_ids: bool,
    ):
        if has_test_arg:
            out = _call_with_supported_kwargs(
                fit_stage1_models,
                tr_df,
                va_df,
                te_df,
                cols,
                n_splits=5,
                seed=seed,
                exclude_ids=exclude_ids,
            )
            return out[0], out[1], out[2]
        out_va = _call_with_supported_kwargs(
            fit_stage1_models, tr_df, va_df, cols, n_splits=5, seed=seed, exclude_ids=exclude_ids
        )
        out_te = (
            _call_with_supported_kwargs(
                fit_stage1_models, tr_df, te_df, cols, n_splits=5, seed=seed, exclude_ids=exclude_ids
            )
            if te_df is not None
            else (None, None)
        )
        return out_va[0], out_va[1], out_te[1]

    def _extract_hm_f1(hm_out: Any, split: str = "valid") -> float:
        res = hm_out[0] if isinstance(hm_out, tuple) else hm_out
        if hasattr(res, "metrics") and hasattr(res, "best_model_name"):
            best_k = getattr(res, "best_model_name", None)
            metrics = getattr(res, "metrics", {})
            split_m = metrics.get(split, {})
            if best_k and isinstance(split_m, dict) and best_k in split_m:
                return float(split_m[best_k].get("f1", 0.0))
        if isinstance(res, dict):
            best_k = res.get("best_model")
            metrics = res.get("metrics", {})
            valid_m = metrics.get(split, metrics)
            if best_k and isinstance(valid_m, dict) and best_k in valid_m:
                return float(valid_m[best_k]["f1"])
            if "f1" in res:
                return float(res["f1"])
        return 0.0

    def _eval_subset(subset_cols: List[str], exclude_ids: bool) -> Dict[str, float]:
        tr, va, va_stress = _fit_stage1(train_raw, valid_raw, stress_raw, subset_cols, exclude_ids)
        assert va_stress is not None
        hm_res = _call_with_supported_kwargs(
            train_and_evaluate_has_match,
            tr,
            va,
            va_stress,
            score_col="m4_score",
            seed=seed,
            exclude_id_features=exclude_ids,
            exclude_ids=exclude_ids,
        )
        rk_clean = evaluate_ranking_dual(va, "m4_score")
        rk_stress = evaluate_ranking_dual(va_stress, "m4_score")
        return {
            "clean_mrr5": float(rk_clean["mrr5_matchable"]),
            "clean_has_match_f1": _extract_hm_f1(hm_res, split="valid"),
            "stress_mrr5": float(rk_stress["mrr5_matchable"]),
            "stress_has_match_f1": _extract_hm_f1(hm_res, split="test"),
        }

    full_res = _eval_subset(all_feats, exclude_ids=False)
    ablation_results: Dict[str, Any] = {"Full_Model": full_res, "groups": {}}

    for gname, gcols in groups.items():
        keep_cols = [c for c in all_feats if c not in set(gcols)]
        if not keep_cols:
            continue
        res = _eval_subset(keep_cols, exclude_ids=(gname == "Identifiers"))
        ablation_results["groups"][gname] = {
            "n_dropped": len(gcols),
            "dropped_cols": gcols,
            **res,
            "delta_clean_mrr5": round(res["clean_mrr5"] - full_res["clean_mrr5"], 4),
            "delta_clean_has_match_f1": round(
                res["clean_has_match_f1"] - full_res["clean_has_match_f1"], 4
            ),
            "delta_stress_mrr5": round(res["stress_mrr5"] - full_res["stress_mrr5"], 4),
            "delta_stress_has_match_f1": round(
                res["stress_has_match_f1"] - full_res["stress_has_match_f1"], 4
            ),
        }
    return ablation_results


def plot_01_model_ladder(
    eval_report: Dict[str, Any],
    ci_clean: Dict[str, Any],
    ci_stress: Dict[str, Any],
    out_dir: Path,
) -> None:
    """Plot 01: Clean Valid vs. Asymmetric Hard-Citation Stress Model Ladder."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)

    n_valid_pubs = eval_report.get("split_counts", {}).get("valid_pubs", "?")
    valid_ladder = eval_report.get("valid_ladder", {})
    stress_ladder = eval_report.get("stress_benchmark", {}).get("asymmetric_hard_stress", {})

    panels = [
        (
            axes[0],
            f"Clean Valid ({n_valid_pubs} Unseen Papers)",
            valid_ladder,
            [
                ("B1\nLexical", "B1_lexical"),
                ("M3\nLogReg", "M3_logreg"),
                ("M4\nLGBM Rank", "M4_lgbm_rank"),
                ("M5\nCollective", "M5_collective"),
            ],
            ci_clean,
        ),
        (
            axes[1],
            "Asymmetric Hard-Citation Stress (IDs Masked)",
            stress_ladder,
            [
                ("B1\nLexical", "B1_no_id"),
                ("M3\nLogReg", "M3_no_id"),
                ("M4\nLGBM Rank", "M4_no_id"),
                ("M5\nCollective", "M5_no_id"),
            ],
            ci_stress,
        ),
    ]

    x = np.arange(4)
    width = 0.36

    for ax, title, ladder, specs, ci_map in panels:
        mrr_mat = [float(ladder.get(k, {}).get("mrr5_matchable", 0.0)) for _, k in specs]
        mrr_all = [float(ladder.get(k, {}).get("mrr5_all", 0.0)) for _, k in specs]
        oracle = float(ladder.get(specs[0][1], {}).get("oracle_ceiling", 0.0))

        err_lo = []
        err_hi = []
        for idx_s, (_, key) in enumerate(specs):
            ci_obj = ci_map.get(key, {}).get("mrr5_matchable")
            if ci_obj:
                err_lo.append(max(0.0, mrr_mat[idx_s] - float(ci_obj["ci_low"])))
                err_hi.append(max(0.0, float(ci_obj["ci_high"]) - mrr_mat[idx_s]))
            else:
                err_lo.append(0.0)
                err_hi.append(0.0)

        bars_mat = ax.bar(
            x - width / 2,
            mrr_mat,
            width,
            color=PALETTE["M4"],
            label="MRR@5 (Matchable Only)",
            yerr=[err_lo, err_hi] if any(e > 0 for e in err_lo + err_hi) else None,
            capsize=4,
            error_kw={"elinewidth": 1.1, "ecolor": PALETTE["dark"]},
        )
        bars_all = ax.bar(
            x + width / 2,
            mrr_all,
            width,
            color=PALETTE["nomatch"],
            label="MRR@5 (All Labelled)",
        )

        ax.axhline(
            oracle,
            linestyle="--",
            linewidth=1.3,
            color=PALETTE["accent"],
            label=f"All-Labelled Oracle Ceiling ({oracle:.3f})",
        )

        for b, val in zip(bars_mat, mrr_mat):
            ax.text(
                b.get_x() + b.get_width() / 2,
                min(1.06, val + 0.03),
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=PALETTE["dark"],
            )
        for b, val in zip(bars_all, mrr_all):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 0.025,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#9A3412",
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in specs])
        ax.set_ylim(0.0, 1.15)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("MRR@5 Score")
    fig.suptitle(
        "Reference Matching Model Ladder: Dual MRR@5 Evaluation",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Single shared legend above panels so orange M4/M5 bars are never covered
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])
    _save_fig(fig, out_dir, "01_model_ladder_clean_vs_stress")


def plot_02_has_match_pr_and_calibration(
    hm_entries_df: pd.DataFrame,
    eval_report: Dict[str, Any],
    out_dir: Path,
) -> None:
    """Plot 02: Stage-1.5 Has-Match PR Curve & 10-bin Reliability Diagram."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    hm_meta = eval_report.get("has_match", {})
    best_key = hm_meta.get("best_model", "H1_logreg")
    best_label = MODEL_DISPLAY_NAMES.get(best_key, best_key)
    valid_metrics = hm_meta.get("metrics", {}).get("valid", {})
    best_m = valid_metrics.get(best_key, {})
    h0_m = valid_metrics.get("H0_score_threshold", {})

    y_col = _first_existing_col(hm_entries_df, ("y_has_match", "has_match", "y_true", "label", "is_matchable"))
    p_col = _first_existing_col(
        hm_entries_df,
        ("p_has_match", "p_best", f"p_{best_key}", "p_h1", "p_h2", "prob"),
    )
    raw_col = _first_existing_col(hm_entries_df, ("top1_score", "m4_top1_score", "h0_score", "raw_score"))

    if y_col is None or p_col is None:
        raise KeyError(
            f"valid_has_match_entries missing required columns. Found: {list(hm_entries_df.columns)}"
        )

    y_true = hm_entries_df[y_col].to_numpy(dtype=int)
    p_best = hm_entries_df[p_col].to_numpy(dtype=float)

    prec_b, rec_b, _ = precision_recall_curve(y_true, p_best)
    pr_auc_best = float(best_m.get("pr_auc", average_precision_score(y_true, p_best)))

    axes[0].plot(
        rec_b,
        prec_b,
        color=PALETTE["M4"],
        linewidth=2.0,
        label=f"{best_label} (PR-AUC={pr_auc_best:.4f})",
    )

    if raw_col is not None:
        p_h0 = expit(hm_entries_df[raw_col].to_numpy(dtype=float))
        prec_0, rec_0, _ = precision_recall_curve(y_true, p_h0)
        pr_auc_h0 = float(h0_m.get("pr_auc", average_precision_score(y_true, p_h0)))
        axes[0].plot(
            rec_0,
            prec_0,
            color=PALETTE["B1"],
            linestyle="--",
            linewidth=1.5,
            label=f"H0 Raw M4 Score Baseline (PR-AUC={pr_auc_h0:.4f})",
        )

    t_star = float(best_m.get("threshold", hm_meta.get("threshold_t", 0.5)))
    f1_star = float(best_m.get("f1", 0.0))
    prec_star = float(best_m.get("precision", 0.0))
    rec_star = float(best_m.get("recall", 0.0))
    axes[0].scatter(
        [rec_star],
        [prec_star],
        color=PALETTE["accent"],
        s=55,
        zorder=5,
        label=f"Tuned t*={t_star:.3f} (F1={f1_star:.4f})",
    )

    axes[0].set_title("Stage-1.5 Has-Match Precision-Recall (Valid)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend(loc="lower left", fontsize=8.8)

    # Panel 2: 10-bin Reliability Diagram
    bins = np.linspace(0.0, 1.0, 11)
    bin_ids = np.clip(np.digitize(p_best, bins[1:-1], right=False), 0, 9)
    mean_pred: List[float] = []
    emp_frac: List[float] = []
    for b in range(10):
        mask = bin_ids == b
        if np.any(mask):
            mean_pred.append(float(np.mean(p_best[mask])))
            emp_frac.append(float(np.mean(y_true[mask])))

    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", label="Perfect Calibration")
    axes[1].plot(
        mean_pred,
        emp_frac,
        marker="o",
        linewidth=2.0,
        color=PALETTE["M4"],
        label=best_label,
    )

    ece_val = float(best_m.get("ece_10bin", 0.0))
    brier_val = float(best_m.get("brier", float(np.mean((p_best - y_true) ** 2))))
    axes[1].text(
        0.05,
        0.93,
        f"Model: {best_key}\n10-bin ECE = {ece_val:.4f}\nBrier Score = {brier_val:.4f}\nValid N = {len(y_true)}",
        transform=axes[1].transAxes,
        va="top",
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    axes[1].set_title("Has-Match Probability Calibration (Reliability)")
    axes[1].set_xlabel("Mean Predicted Probability P(has_match)")
    axes[1].set_ylabel("Empirical Match Fraction")
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].legend(loc="lower right", fontsize=8.8)

    fig.tight_layout()
    _save_fig(fig, out_dir, "02_has_match_pr_and_calibration")


def plot_03_feature_importance_and_ablation(
    eval_report: Dict[str, Any],
    ablations: Optional[Dict[str, Any]],
    out_dir: Path,
) -> None:
    """Plot 03: Top-8 Stage-1 Feature Gain & Drop-One-Feature-Group Ablation."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # Panel 1: Top-8 Stage-1 LightGBM Split Gain Share (%)
    gain_dict = eval_report.get("top_10_stage1_features_gain", {})
    top8 = sorted(gain_dict.items(), key=lambda kv: kv[1], reverse=True)[:8]
    total_gain = sum(v for _, v in top8) or 1.0
    names = [k for k, _ in top8][::-1]
    shares = [100.0 * v / total_gain for _, v in top8][::-1]

    bars = axes[0].barh(names, shares, color=PALETTE["M4"], height=0.62)
    for b, val in zip(bars, shares):
        axes[0].text(
            val + 0.6,
            b.get_y() + b.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9.2,
            color=PALETTE["dark"],
        )
    axes[0].set_xlim(0.0, max(shares + [10.0]) * 1.18)
    axes[0].set_xlabel("Share of Top-8 Total Split Gain (%)")
    axes[0].set_title("Stage-1 LightGBM Ranker: Top Feature Importance")
    axes[0].set_axisbelow(True)

    # Panel 2: Drop-One-Feature-Group Ablation Study (Hard Stress)
    groups_map = (ablations or {}).get("groups", {})
    if groups_map:
        g_order = sorted(
            groups_map.keys(),
            key=lambda g: abs(groups_map[g].get("delta_stress_mrr5", 0.0))
            + abs(groups_map[g].get("delta_stress_has_match_f1", 0.0)),
        )
        y = np.arange(len(g_order))
        h = 0.34
        d_mrr = [float(groups_map[g].get("delta_stress_mrr5", 0.0)) for g in g_order]
        d_f1 = [float(groups_map[g].get("delta_stress_has_match_f1", 0.0)) for g in g_order]

        axes[1].barh(y - h / 2, d_mrr, height=h, color=PALETTE["nomatch"], label="Δ MRR@5 (Hard Stress)")
        axes[1].barh(y + h / 2, d_f1, height=h, color=PALETTE["accent"], label="Δ Has-Match F1 (Hard Stress)")
        axes[1].axvline(0.0, color=PALETTE["dark"], linewidth=1.1)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels([f"Drop {g}" for g in g_order])
        axes[1].set_xlabel("Metric Change vs. Full Model (Negative = Group Helps)")
        axes[1].set_title("Drop-One-Feature-Group Ablation Study")
        axes[1].set_axisbelow(True)
        # Legend placed cleanly below axis so bottom bars are never occluded
        axes[1].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=2,
            frameon=True,
            fontsize=9.0,
        )
    else:
        axes[1].text(
            0.5,
            0.5,
            "Ablations skipped (--skip-ablations).\nRe-run without --skip-ablations to populate.",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
            fontsize=10.0,
            color=PALETTE["B1"],
        )
        axes[1].set_title("Drop-One-Feature-Group Ablation Study")
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    _save_fig(fig, out_dir, "03_feature_importance_and_ablation")


def plot_04_collision_and_score_separation(
    hm_entries_df: pd.DataFrame,
    eval_report: Dict[str, Any],
    out_dir: Path,
) -> None:
    """Plot 04: Stage-2 M5 Collision Resolution & Entry-Level Matchability Separation."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    c_valid = eval_report.get("m5_collisions_valid", {})
    c_stress = (
        eval_report.get("stress_benchmark", {})
        .get("asymmetric_hard_stress", {})
        .get("m5_collisions", {})
    )
    c_oof = eval_report.get("m5_collisions_train_oof", {})

    has_valid_matchable_coll = (
        int(c_valid.get("n_matchable_collision_entries", 0)) > 0
        or int(c_stress.get("n_matchable_collision_entries", 0)) > 0
    )

    if has_valid_matchable_coll:
        labels = ["Valid Coll.\nMRR@5", "Valid Coll.\nHit@1", "Stress Coll.\nMRR@5", "Stress Coll.\nHit@1"]
        m4_vals = [
            float(c_valid.get("m4_collision_mrr5", 0.0)),
            float(c_valid.get("m4_collision_hit1", 0.0)),
            float(c_stress.get("m4_collision_mrr5", 0.0)),
            float(c_stress.get("m4_collision_hit1", 0.0)),
        ]
        m5_vals = [
            float(c_valid.get("m5_collision_mrr5", 0.0)),
            float(c_valid.get("m5_collision_hit1", 0.0)),
            float(c_stress.get("m5_collision_mrr5", 0.0)),
            float(c_stress.get("m5_collision_hit1", 0.0)),
        ]
        x = np.arange(len(labels))
        w = 0.35
        b1 = axes[0].bar(x - w / 2, m4_vals, w, color=PALETTE["nomatch"], label="M4 Pairwise Ranker")
        b2 = axes[0].bar(x + w / 2, m5_vals, w, color=PALETTE["M4"], label="M5 Calibrated Hungarian")
        axes[0].bar_label(b1, fmt="%.3f", padding=3, fontsize=8.8)
        axes[0].bar_label(b2, fmt="%.3f", padding=3, fontsize=8.8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels)
        axes[0].set_ylabel("Score on Colliding Entries")
        axes[0].set_ylim(0.0, 1.15)
        axes[0].set_title(
            f"Stage-2 M5 Collision Resolution (Valid={c_valid.get('n_collision_groups', 0)}, "
            f"Stress={c_stress.get('n_collision_groups', 0)} groups)"
        )
        axes[0].legend(loc="lower right", fontsize=9.0)
    else:
        # Honest fallback when Valid/Stress have 0 matchable collision entries:
        # show M4 vs M5 Duplicate Assignment Rate (%) across Train OOF, Clean Valid, and Hard Stress
        splits = [
            f"Train OOF\n({c_oof.get('n_collision_groups', 0)} grps)",
            f"Clean Valid\n({c_valid.get('n_collision_groups', 0)} grps)",
            f"Hard Stress\n({c_stress.get('n_collision_groups', 0)} grps)",
        ]
        m4_dup = [
            float(c_oof.get("m4_duplicate_top1_rate", 0.0)) * 100.0,
            float(c_valid.get("m4_duplicate_top1_rate", 0.0)) * 100.0,
            float(c_stress.get("m4_duplicate_top1_rate", 0.0)) * 100.0,
        ]
        m5_dup = [
            float(c_oof.get("m5_duplicate_assigned_rate", 0.0)) * 100.0,
            float(c_valid.get("m5_duplicate_assigned_rate", 0.0)) * 100.0,
            float(c_stress.get("m5_duplicate_assigned_rate", 0.0)) * 100.0,
        ]
        x = np.arange(len(splits))
        w = 0.35
        b1 = axes[0].bar(x - w / 2, m4_dup, w, color=PALETTE["nomatch"], label="M4 Pairwise Ranker")
        b2 = axes[0].bar(x + w / 2, m5_dup, w, color=PALETTE["M4"], label="M5 Calibrated Hungarian")
        axes[0].bar_label(b1, fmt="%.2f%%", padding=3, fontsize=9.0)
        axes[0].bar_label(b2, fmt="%.2f%%", padding=3, fontsize=9.0)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(splits)
        axes[0].set_ylabel("Duplicate Top-1 Assignment Rate (%)")
        axes[0].set_ylim(0.0, max(m4_dup + [1.0]) * 1.35)
        axes[0].set_title("Stage-2 M5 Duplicate Citation Elimination")
        axes[0].legend(loc="upper left", fontsize=9.0)

    axes[0].set_axisbelow(True)

    # Panel 2: Entry-Level Matchability Separation (Valid Split)
    y_col = _first_existing_col(hm_entries_df, ("y_has_match", "has_match", "y_true", "label", "is_matchable"))
    p_col = _first_existing_col(
        hm_entries_df,
        ("p_has_match", "p_best", "p_h1", "p_h2", "prob"),
    )
    if y_col is None or p_col is None:
        raise KeyError("valid_has_match_entries missing probability/label columns for Plot 04.")

    y_true = hm_entries_df[y_col].to_numpy(dtype=int)
    p_best = hm_entries_df[p_col].to_numpy(dtype=float)
    pos_probs = p_best[y_true == 1]
    neg_probs = p_best[y_true == 0]

    hm_meta = eval_report.get("has_match", {})
    best_key = hm_meta.get("best_model", "H1_logreg")
    t_star = float(
        hm_meta.get("metrics", {}).get("valid", {}).get(best_key, {}).get(
            "threshold", hm_meta.get("threshold_t", 0.5)
        )
    )

    bins = np.linspace(0.0, 1.0, 26)
    axes[1].hist(
        neg_probs,
        bins=bins,
        color=PALETTE["nomatch"],
        alpha=0.85,
        label=f"No-Match / rule_none (n={len(neg_probs)})",
    )
    axes[1].hist(
        pos_probs,
        bins=bins,
        color=PALETTE["match"],
        alpha=0.85,
        label=f"Matchable Entries (n={len(pos_probs)})",
    )
    axes[1].axvline(
        t_star,
        color=PALETTE["dark"],
        linestyle="--",
        linewidth=1.8,
        label=f"Decision Threshold t*={t_star:.3f}",
    )
    axes[1].set_yscale("log")
    axes[1].set_xlabel(f"Predicted P(has_match) [{best_key}]")
    axes[1].set_ylabel("Entry Count (Log Scale)")
    axes[1].set_title("Entry-Level Matchability Separation (Valid Split)")
    axes[1].legend(loc="upper center", fontsize=8.8)
    axes[1].set_axisbelow(True)

    fig.tight_layout()
    _save_fig(fig, out_dir, "04_collision_and_score_separation")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Phase 6: Bootstrap CIs, paired tests, feature-group ablations, and poster plots."
    )
    parser.add_argument("--models-dir", type=Path, default=Path("data/matching/models"))
    parser.add_argument("--features", type=Path, default=Path("data/matching/pair_features.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/matching/splits.json"))
    parser.add_argument("--plots-dir", type=Path, default=Path("data/matching/plots"))
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("data/matching/analysis/phase6_evaluation.json"),
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    eval_report_path = args.models_dir / "eval_report.json"
    valid_pairs_path = args.models_dir / "valid_scored_pairs.parquet"
    stress_pairs_path = args.models_dir / "stress_scored_pairs.parquet"
    hm_entries_path = args.models_dir / "valid_has_match_entries.parquet"

    eval_report = json.loads(eval_report_path.read_text(encoding="utf-8"))
    valid_pairs = pd.read_parquet(valid_pairs_path)
    stress_pairs = pd.read_parquet(stress_pairs_path)
    hm_entries = pd.read_parquet(hm_entries_path)

    # 1. Publication-clustered 95% Bootstrap CIs
    clean_score_cols = {
        "B1_lexical": _first_existing_col(valid_pairs, ("b1_score", "B1_lexical")),
        "M3_logreg": _first_existing_col(valid_pairs, ("m3_score", "M3_logreg")),
        "M4_lgbm_rank": _first_existing_col(valid_pairs, ("m4_score", "M4_lgbm_rank")),
        "M5_collective": _first_existing_col(valid_pairs, ("m5_score", "M5_collective")),
    }
    stress_score_cols = {
        "B1_no_id": _first_existing_col(stress_pairs, ("b1_score", "b1_no_id_score", "B1_no_id")),
        "M3_no_id": _first_existing_col(stress_pairs, ("m3_score", "m3_no_id_score", "M3_no_id")),
        "M4_no_id": _first_existing_col(stress_pairs, ("m4_score", "m4_no_id_score", "M4_no_id")),
        "M5_no_id": _first_existing_col(stress_pairs, ("m5_score", "m5_no_id_score", "M5_no_id")),
    }

    ci_clean = {
        k: publication_bootstrap_ci(valid_pairs, col, n_boot=args.n_boot, seed=args.seed)
        for k, col in clean_score_cols.items()
        if col is not None
    }
    ci_stress = {
        k: publication_bootstrap_ci(stress_pairs, col, n_boot=args.n_boot, seed=args.seed)
        for k, col in stress_score_cols.items()
        if col is not None
    }

    # 2. Paired Significance Tests
    paired_tests: Dict[str, Any] = {"clean_valid": {}, "hard_stress": {}}
    if clean_score_cols["M5_collective"] and clean_score_cols["M4_lgbm_rank"]:
        paired_tests["clean_valid"]["M5_vs_M4"] = paired_publication_bootstrap_test(
            valid_pairs,
            clean_score_cols["M5_collective"],
            clean_score_cols["M4_lgbm_rank"],
            n_boot=args.n_boot,
            seed=args.seed,
        )
    if clean_score_cols["M4_lgbm_rank"] and clean_score_cols["B1_lexical"]:
        paired_tests["clean_valid"]["M4_vs_B1"] = paired_publication_bootstrap_test(
            valid_pairs,
            clean_score_cols["M4_lgbm_rank"],
            clean_score_cols["B1_lexical"],
            n_boot=args.n_boot,
            seed=args.seed,
        )
    if stress_score_cols["M5_no_id"] and stress_score_cols["M4_no_id"]:
        paired_tests["hard_stress"]["M5_vs_M4"] = paired_publication_bootstrap_test(
            stress_pairs,
            stress_score_cols["M5_no_id"],
            stress_score_cols["M4_no_id"],
            n_boot=args.n_boot,
            seed=args.seed,
        )
    if stress_score_cols["M4_no_id"] and stress_score_cols["B1_no_id"]:
        paired_tests["hard_stress"]["M4_vs_B1"] = paired_publication_bootstrap_test(
            stress_pairs,
            stress_score_cols["M4_no_id"],
            stress_score_cols["B1_no_id"],
            n_boot=args.n_boot,
            seed=args.seed,
        )
    if stress_score_cols["M3_no_id"] and stress_score_cols["B1_no_id"]:
        paired_tests["hard_stress"]["M3_vs_B1"] = paired_publication_bootstrap_test(
            stress_pairs,
            stress_score_cols["M3_no_id"],
            stress_score_cols["B1_no_id"],
            n_boot=args.n_boot,
            seed=args.seed,
        )

    # 3. Drop-One-Feature-Group Ablations
    ablations: Optional[Dict[str, Any]] = None
    if not args.skip_ablations:
        if load_pub_to_split is None:
            raise RuntimeError("load_pub_to_split unavailable; run inside repository root.")
        feat_df = pd.read_parquet(args.features)
        if "has_label" in feat_df.columns:
            feat_df = feat_df[feat_df["has_label"].astype(bool)].copy()
        if "label" in feat_df.columns:
            feat_df = feat_df[feat_df["label"] >= 0].copy()
        pub_to_split = load_pub_to_split(args.splits)
        feat_df["_split"] = feat_df["arxiv_id"].astype(str).map(pub_to_split)
        train_raw = feat_df[feat_df["_split"] == "train"].drop(columns=["_split"])
        valid_raw = feat_df[feat_df["_split"] == "valid"].drop(columns=["_split"])
        ablations = run_feature_group_ablations(train_raw, valid_raw, seed=args.seed)
    elif args.out_json.exists():
        try:
            prev = json.loads(args.out_json.read_text(encoding="utf-8"))
            ablations = prev.get("ablations")
        except Exception:
            ablations = None

    payload = {
        "n_boot": args.n_boot,
        "seed": args.seed,
        "valid_pubs": eval_report.get("split_counts", {}).get("valid_pubs"),
        "bootstrap_ci": {"clean_valid": ci_clean, "hard_stress": ci_stress},
        "paired_tests": paired_tests,
        "ablations": ablations,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 4. Generate all 4 Poster Plots (PNG 300 DPI + SVG)
    plot_01_model_ladder(eval_report, ci_clean, ci_stress, args.plots_dir)
    plot_02_has_match_pr_and_calibration(hm_entries, eval_report, args.plots_dir)
    plot_03_feature_importance_and_ablation(eval_report, ablations, args.plots_dir)
    plot_04_collision_and_score_separation(hm_entries, eval_report, args.plots_dir)

    print(f"[OK] Phase 6 evaluation JSON -> {args.out_json}")
    print(f"[OK] Poster plots (PNG + SVG) -> {args.plots_dir}")


if __name__ == "__main__":
    main()