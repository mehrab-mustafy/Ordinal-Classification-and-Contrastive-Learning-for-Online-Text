"""
report_utils.py — Progress report utility functions for Data Collective CS 418.

Import everything with:
    from report_utils import *
"""

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from IPython.display import display, Image

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(".").resolve()
DATA_DIR = ROOT / "data" / "yelp_review_subset_25k"
PRED_DIR = ROOT / "outputs" / "predictions"

baseline_path = PRED_DIR / "test_preds_baseline_yelp_review_subset_25k.csv"
main_path = PRED_DIR / "test_preds_main_yelp_review_subset_25k.csv"


# ---------------------------------------------------------------------------
# Section 3 — Data loading
# ---------------------------------------------------------------------------

def load_splits():
    """Return dict of {split: row_count} for train/dev/test."""
    splits = {}
    for split in ["train", "dev", "test"]:
        p = DATA_DIR / f"{split}.json"
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        splits[split] = len(raw.values() if isinstance(raw, dict) else raw)
    return splits


def load_predictions():
    """
    Load and validate baseline + main prediction CSVs.

    Returns
    -------
    baseline, main : pd.DataFrame
    y_true, y_base, y_main : np.ndarray
    quality : pd.DataFrame  (missing-value / dtype summary)
    """
    baseline = pd.read_csv(baseline_path)
    main = pd.read_csv(main_path)

    assert len(baseline) == len(main), "Length mismatch"
    assert (baseline["id"].values == main["id"].values).all(), "ID mismatch"
    assert (baseline["ori_label_id"].values == main["ori_label_id"].values).all(), "Gold mismatch"

    y_true = baseline["ori_label_id"].to_numpy()
    y_base = baseline["pred_label_id"].to_numpy()
    y_main = main["pred_label_id"].to_numpy()

    quality = pd.DataFrame({
        "baseline_missing": baseline.isna().sum(),
        "main_missing": main.isna().sum(),
        "baseline_dtype": baseline.dtypes.astype(str),
        "main_dtype": main.dtypes.astype(str),
    })
    return baseline, main, y_true, y_base, y_main, quality


# ---------------------------------------------------------------------------
# Section 3 — EDA: TF-IDF centroid lexical overlap
# ---------------------------------------------------------------------------

def plot_tfidf_cosine_heatmap():
    """
    Compute per-label TF-IDF centroids on the Yelp dev set and plot a
    cosine-similarity heatmap.  Adjacent pairs are highlighted with blue borders.
    Saves figure to figures/yelp_tfidf_cosine_heatmap.png.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    from scipy.spatial.distance import cosine as cosine_dist
    import matplotlib.ticker as mticker

    LABEL_NAMES = {0: "1★", 1: "2★", 2: "3★", 3: "4★", 4: "5★"}
    N_LABELS = 5

    dev_path = ROOT / "data" / "yelp_review" / "dev.json"
    df = pd.read_json(dev_path, orient="index")

    vec = TfidfVectorizer(max_features=30_000, sublinear_tf=True,
                          min_df=5, stop_words="english")
    tfidf_normed = normalize(vec.fit_transform(df["ori"]), norm="l2")

    centroids = {
        label: np.asarray(tfidf_normed[df["label"].values == label].mean(axis=0)).flatten()
        for label in range(N_LABELS)
    }

    sim = np.array([[1 - cosine_dist(centroids[i], centroids[j])
                     for j in range(N_LABELS)] for i in range(N_LABELS)])

    ticks = [LABEL_NAMES[i] for i in range(N_LABELS)]
    mask_diag = np.eye(N_LABELS, dtype=bool)
    vmin, vmax = sim[~mask_diag].min(), sim[~mask_diag].max()

    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(pd.DataFrame(sim, index=ticks, columns=ticks),
                annot=True, fmt=".2f", cmap="YlOrRd",
                vmin=vmin, vmax=vmax,
                linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"label": "Cosine similarity"})

    for i in range(N_LABELS - 1):
        for r, c in [(i, i + 1), (i + 1, i)]:
            ax.add_patch(plt.Rectangle((c, r), 1, 1,
                                       fill=False, edgecolor="steelblue", lw=2.5))

    ax.set_title("TF-IDF Centroid Cosine Similarity — Yelp Dev Set\n"
                 "(blue borders = adjacent label pairs)", pad=10)
    ax.set_xlabel("Label"); ax.set_ylabel("Label")
    plt.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    plt.savefig("figures/yelp_tfidf_cosine_heatmap.png", dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Section 4 — EDA: label distribution
# ---------------------------------------------------------------------------

def plot_label_distribution(baseline, main):
    """Plot true-label distribution and predicted-label distributions side by side."""
    label_order = sorted(baseline["ori_label_id"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))

    sns.countplot(x="ori_label_id", data=baseline, order=label_order,
                  color="#4C72B0", ax=axes[0])
    axes[0].set_title("True Label Distribution (Test)")
    axes[0].set_xlabel("True label id")

    pred_df = pd.DataFrame({
        "label_id": pd.concat([baseline["pred_label_id"], main["pred_label_id"]], ignore_index=True),
        "model": ["Baseline"] * len(baseline) + ["Main (LCL)"] * len(main),
    })
    sns.countplot(data=pred_df, x="label_id", hue="model", order=label_order, ax=axes[1])
    axes[1].set_title("Distribution of Predicted Labels")
    axes[1].set_xlabel("Predicted label id")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Section 5 — Overall + per-class metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_base, y_main):
    """
    Compute overall metrics using eval_metrics.compute_classification_metrics.

    Returns summary DataFrame with delta columns.
    """
    sys.path.append(str((ROOT / "codes").resolve()))
    from eval_metrics import compute_classification_metrics

    metrics_base = compute_classification_metrics(y_true, y_base, num_classes=5)
    metrics_main = compute_classification_metrics(y_true, y_main, num_classes=5)

    summary = pd.DataFrame([metrics_base, metrics_main], index=["Baseline", "Main"])
    summary["acc_delta_vs_baseline"] = summary["accuracy"] - summary.loc["Baseline", "accuracy"]
    summary["mae_delta_vs_baseline"] = summary["mae"] - summary.loc["Baseline", "mae"]
    return summary


def plot_overall_metrics(summary):
    """Bar panel comparing Baseline vs LCL across five key metrics."""
    metric_specs = [
        ("accuracy", "Accuracy", False),
        ("macro_f1", "Macro F1", False),
        ("mae", "MAE", True),
        ("quadratic_weighted_kappa", "QWK", False),
        ("cem_ord", "CEM-ORD", False),
    ]

    fig, axes = plt.subplots(1, len(metric_specs), figsize=(10, 3))
    colors = ["#4C72B0", "#DD8452"]

    for ax, (col, label, lower_better) in zip(axes, metric_specs):
        vals = [summary.loc["Baseline", col], summary.loc["Main", col]]
        bars = ax.bar(["Baseline", "LCL"], vals, color=colors, width=0.5,
                      edgecolor="black", linewidth=0.8)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(min(vals) * 0.95, max(vals) * 1.07)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=9)
        winner_idx = int(vals[1] < vals[0]) if lower_better else int(vals[1] > vals[0])
        bars[winner_idx].set_linewidth(2.0)

    plt.suptitle("Baseline vs. LCL Model — Overall Metrics",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def compute_per_class(y_true, y_base, y_main):
    """Return per-class precision/recall/F1 for both models."""
    rep_base = classification_report(y_true, y_base, output_dict=True, zero_division=0)
    rep_main = classification_report(y_true, y_main, output_dict=True, zero_division=0)

    rows = []
    for c in sorted(set(y_true)):
        k = str(int(c))
        rows.append({
            "label": int(c),
            "baseline_precision": rep_base[k]["precision"],
            "baseline_recall":    rep_base[k]["recall"],
            "baseline_f1":        rep_base[k]["f1-score"],
            "lcl_precision":      rep_main[k]["precision"],
            "lcl_recall":         rep_main[k]["recall"],
            "lcl_f1":             rep_main[k]["f1-score"],
        })
    return pd.DataFrame(rows)


def plot_per_class_f1(per_class):
    """Grouped bar chart of per-class F1 scores."""
    fig, ax = plt.subplots(1, 1, figsize=(6, 3))
    width = 0.35
    x = np.arange(len(per_class))

    ax.bar(x - width / 2, per_class["baseline_f1"], width, label="Baseline", color="#4C72B0")
    ax.bar(x + width / 2, per_class["lcl_f1"],      width, label="LCL",      color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(per_class["label"])
    ax.set_xlabel("True Label")
    ax.set_ylabel("F1-score")
    ax.set_title("Per-Class F1: Baseline vs LCL")
    ax.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Section 6 — Confusion / drift heatmaps
# ---------------------------------------------------------------------------

def plot_confusion_heatmaps(y_true, y_base, y_main):
    """Row-normalised confusion matrices + difference heatmap."""
    labels = sorted(np.unique(y_true))
    cm_base = confusion_matrix(y_true, y_base, labels=labels, normalize="true")
    cm_main = confusion_matrix(y_true, y_main, labels=labels, normalize="true")
    cm_diff = cm_main - cm_base

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))

    sns.heatmap(cm_base, annot=True, fmt=".2f", cmap="Blues",  cbar=False, ax=axes[0])
    axes[0].set_title("Baseline Heatmap"); axes[0].set_xlabel("Pred"); axes[0].set_ylabel("True")

    sns.heatmap(cm_main, annot=True, fmt=".2f", cmap="Oranges", cbar=False, ax=axes[1])
    axes[1].set_title("LCL Heatmap");      axes[1].set_xlabel("Pred"); axes[1].set_ylabel("True")

    sns.heatmap(cm_diff, annot=True, fmt=".2f", cmap="RdYlGn", center=0, cbar=False, ax=axes[2])
    axes[2].set_title("Difference (LCL − Baseline)"); axes[2].set_xlabel("Pred"); axes[2].set_ylabel("True")

    plt.suptitle("Label Drift Heatmaps: Where Does Each Model Mis-predict?",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Section 7 — Ordinal error analysis
# ---------------------------------------------------------------------------

def plot_signed_drift(y_true, y_base, y_main):
    """Bar chart of signed drift (pred − true) distribution; returns plot_df."""
    signed_base = y_base - y_true
    signed_main = y_main - y_true

    all_d = sorted(set(signed_base).union(set(signed_main)))
    plot_df = pd.DataFrame({
        "drift":    all_d,
        "Baseline": [(signed_base == d).mean() for d in all_d],
        "Main":     [(signed_main == d).mean() for d in all_d],
    })
    plot_melt = plot_df.melt(id_vars="drift", var_name="model", value_name="fraction")

    plt.figure(figsize=(6, 3))
    sns.barplot(data=plot_melt, x="drift", y="fraction", hue="model")
    plt.title("Signed Drift Distribution")
    plt.ylabel("Fraction of test samples")
    plt.tight_layout()
    plt.show()
    return plot_df, signed_base, signed_main


def plot_drift_and_severity(y_true, y_base, y_main):
    """
    Combined subplot: absolute drift distribution (left) + severe error rate (right).
    Returns hyp_df with severe error counts and rates.
    """
    signed_base = y_base - y_true
    signed_main = y_main - y_true
    abs_drift_base = np.abs(signed_base)
    abs_drift_main = np.abs(signed_main)

    abs_vals = sorted(set(abs_drift_base).union(set(abs_drift_main)))
    abs_df = pd.DataFrame({
        "abs_drift": abs_vals,
        "Baseline":  [(abs_drift_base == d).mean() for d in abs_vals],
        "Main":      [(abs_drift_main == d).mean() for d in abs_vals],
    })
    abs_melt = abs_df.melt(id_vars="abs_drift", var_name="model", value_name="fraction")

    n_test   = len(y_true)
    sev_base = int((abs_drift_base >= 2).sum())
    sev_main = int((abs_drift_main >= 2).sum())
    hyp_df = pd.DataFrame({
        "Model": ["Baseline", "Main"],
        "Severe errors (>=2)": [sev_base, sev_main],
        "Rate": [sev_base / n_test, sev_main / n_test],
    })

    fig, axes = plt.subplots(1, 2, figsize=(9, 3),
                             gridspec_kw={"width_ratios": [2, 1]})

    sns.barplot(data=abs_melt, x="abs_drift", y="fraction", hue="model", ax=axes[0])
    axes[0].set_title("Absolute Drift Distribution")
    axes[0].set_xlabel("|pred − true|")
    axes[0].set_ylabel("Fraction of test samples")

    sns.barplot(data=hyp_df, x="Model", y="Rate", hue="Model", legend=False,
                ax=axes[1], palette=["#4C72B0", "#DD8452"], width=0.4)
    axes[1].set_title("Severe Error Rate  (|drift| ≥ 2)")
    axes[1].set_ylabel("Rate")
    axes[1].set_ylim(0.035, 0.040)

    plt.tight_layout()
    plt.show()
    return hyp_df


def compute_per_true_drift(y_true, y_base, y_main):
    """Return per-true-label mean absolute drift table."""
    df_cmp = pd.DataFrame({
        "true":         y_true,
        "baseline_pred": y_base,
        "main_pred":     y_main,
    })
    df_cmp["baseline_abs_drift"] = np.abs(df_cmp["baseline_pred"] - df_cmp["true"])
    df_cmp["main_abs_drift"]     = np.abs(df_cmp["main_pred"]     - df_cmp["true"])

    per_true = df_cmp.groupby("true").agg(
        baseline_mae=("baseline_abs_drift", "mean"),
        main_mae=    ("main_abs_drift",     "mean"),
        n=           ("true",               "size"),
    ).reset_index()
    per_true["improvement_main_minus_baseline"] = per_true["main_mae"] - per_true["baseline_mae"]
    return per_true


def plot_per_true_drift(per_true):
    """Grouped bar chart of per-true-label mean absolute drift."""
    pt = per_true.melt(id_vars=["true", "n"],
                       value_vars=["baseline_mae", "main_mae"],
                       var_name="model", value_name="mean_abs_drift")
    plt.figure(figsize=(6, 3))
    sns.barplot(data=pt, x="true", y="mean_abs_drift", hue="model")
    plt.title("Per-True-Label Mean Absolute Drift")
    plt.xlabel("True label")
    plt.ylabel("Mean |pred−true|")
    plt.tight_layout()
    plt.show()


def compute_pairwise(baseline, y_true, y_base, y_main):
    """
    Build per-example pairwise outcome table and summary.

    Returns df_pair, pairwise_summary.
    """
    df_pair = pd.DataFrame({
        "id":           baseline["id"],
        "true":         y_true,
        "baseline_pred": y_base,
        "main_pred":     y_main,
    })
    df_pair["baseline_correct"]    = df_pair["baseline_pred"] == df_pair["true"]
    df_pair["main_correct"]        = df_pair["main_pred"]     == df_pair["true"]
    df_pair["baseline_abs_drift"]  = np.abs(df_pair["baseline_pred"] - df_pair["true"])
    df_pair["main_abs_drift"]      = np.abs(df_pair["main_pred"]     - df_pair["true"])
    df_pair["abs_drift_improvement"] = df_pair["baseline_abs_drift"] - df_pair["main_abs_drift"]

    main_wins  = df_pair[ df_pair["main_correct"] & ~df_pair["baseline_correct"]]
    main_loses = df_pair[~df_pair["main_correct"] &  df_pair["baseline_correct"]]
    both_right = df_pair[ df_pair["main_correct"] &  df_pair["baseline_correct"]]
    both_wrong = df_pair[~df_pair["main_correct"] & ~df_pair["baseline_correct"]]

    pairwise_summary = pd.DataFrame({
        "bucket": ["LCL wins", "LCL loses", "Both right", "Both wrong"],
        "count":  [len(main_wins), len(main_loses), len(both_right), len(both_wrong)],
    })
    pairwise_summary["fraction"] = pairwise_summary["count"] / len(df_pair)
    return df_pair, pairwise_summary


def plot_pairwise(pairwise_summary):
    """Bar chart of pairwise outcome buckets."""
    plt.figure(figsize=(5, 3))
    sns.barplot(data=pairwise_summary, x="bucket", y="fraction", hue="bucket", legend=False, palette="Set2")
    plt.title("Pairwise Outcome Buckets")
    plt.ylabel("Fraction of test set")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Section 8 — Confidence & error diagnostics
# ---------------------------------------------------------------------------

def _get_confidence(df):
    if "confidence" in df.columns:
        return df["confidence"].to_numpy()
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    if prob_cols:
        return np.max(df[prob_cols].to_numpy(), axis=1)
    return None


def reliability_analysis(baseline, main, y_true, y_base, y_main):
    """Reliability diagrams (if confidence columns present); else prints a note."""
    b_conf = _get_confidence(baseline)
    m_conf = _get_confidence(main)

    if b_conf is None:
        print("Reliability/ECE not computed: prediction files do not include confidence/probability columns.")
        print("For final report, we will export logits/probabilities during inference to add calibrated reliability plots.")
        return

    def reliability_curve(conf, pred, true, n_bins=10):
        bins = np.linspace(0, 1, n_bins + 1)
        idx  = np.digitize(conf, bins, right=True)
        records = []
        for b in range(1, n_bins + 1):
            mask = idx == b
            if mask.sum() == 0:
                records.append((b, np.nan, np.nan, 0)); continue
            records.append((b, conf[mask].mean(), (pred[mask] == true[mask]).mean(), int(mask.sum())))
        return pd.DataFrame(records, columns=["bin", "avg_conf", "accuracy", "count"])

    def ece(df):
        valid = df.dropna(); n = valid["count"].sum()
        return np.nan if n == 0 else ((valid["count"] / n) * np.abs(valid["avg_conf"] - valid["accuracy"])).sum()

    rel_b = reliability_curve(b_conf, y_base, y_true); ece_b = ece(rel_b)
    rel_m = reliability_curve(m_conf, y_main, y_true); ece_m = ece(rel_m)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharex=True, sharey=True)
    for ax, rel, name, color, e in [
        (axes[0], rel_b, "Baseline", "#4C72B0", ece_b),
        (axes[1], rel_m, "LCL",      "#DD8452", ece_m),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.plot(rel["avg_conf"], rel["accuracy"], marker="o", color=color)
        ax.set_title(f"{name} Reliability (ECE={e:.3f})")
        ax.set_xlabel("Confidence")
    axes[0].set_ylabel("Accuracy")
    plt.tight_layout()
    plt.show()


def high_conf_analysis(baseline, main, y_true, y_base, y_main):
    """High-confidence mistake analysis (falls back to severe-error count if no confidence column)."""
    b_conf = _get_confidence(baseline)
    m_conf = _get_confidence(main)

    if b_conf is None:
        print("High-confidence mistake analysis skipped: no confidence/probability columns available.")
        print("Fallback: severe mistakes (|pred−true| >= 2), independent of confidence.")
        fallback = pd.DataFrame({
            "model": ["Baseline", "Main"],
            "severe_errors_|pred-true|>=2": [
                (np.abs(y_base - y_true) >= 2).sum(),
                (np.abs(y_main - y_true) >= 2).sum(),
            ],
        })
        display(fallback)
        return

    def hcm(df, y_pred, y_true_arr, conf, threshold=0.9):
        out = pd.DataFrame({
            "id": df["id"], "true": y_true_arr, "pred": y_pred, "confidence": conf,
        })
        return out[(out["pred"] != out["true"]) & (out["confidence"] >= threshold)].sort_values("confidence", ascending=False)

    hcm_base = hcm(baseline, y_base, y_true, b_conf)
    hcm_main = hcm(main,     y_main, y_true, m_conf)
    display(pd.DataFrame({
        "model":                    ["Baseline", "Main"],
        "high_conf_mistakes_>=0.9": [len(hcm_base), len(hcm_main)],
    }))


def error_flip_analysis(df_pair):
    """Return flip-summary table (cases where one model is right and the other wrong)."""
    flip_main_fixes  = df_pair[ df_pair["main_correct"] & ~df_pair["baseline_correct"]]
    flip_main_breaks = df_pair[~df_pair["main_correct"] &  df_pair["baseline_correct"]]

    flip_summary = pd.DataFrame({
        "flip_type": ["Baseline wrong → LCL correct", "Baseline correct → LCL wrong"],
        "count":     [len(flip_main_fixes), len(flip_main_breaks)],
    })
    flip_summary["fraction"] = flip_summary["count"] / len(df_pair)
    return flip_summary


def plot_diagnostics_panel():
    """Display reliability diagrams, high-confidence mistakes, and error-flip figures in a single panel."""
    import matplotlib.image as mpimg

    fig = plt.figure(figsize=(9, 5))

    ax1 = fig.add_subplot(2, 1, 1)
    ax1.imshow(mpimg.imread('figures/mehrab_reliability_diagrams.png'))
    ax1.axis('off')
    ax1.set_title('Reliability Diagrams', fontsize=9)

    ax2 = fig.add_subplot(2, 2, 3)
    ax2.imshow(mpimg.imread('figures/mehrab_high_confidence_mistakes.png'))
    ax2.axis('off')
    ax2.set_title('High-Confidence Mistakes', fontsize=9)

    ax3 = fig.add_subplot(2, 2, 4)
    ax3.imshow(mpimg.imread('figures/mehrab_error_flip_2x2.png'))
    ax3.axis('off')
    ax3.set_title('Error-Flip Analysis', fontsize=9)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Section 9 — Hypothesis check
# ---------------------------------------------------------------------------

def hypothesis_check(y_true, y_base, y_main):
    """
    Test whether LCL reduces severe ordinal mistakes (|pred−true| >= 2).

    Returns hyp_df summary and plots count + rate bars.
    """
    err_base  = np.abs(y_base - y_true)
    err_main  = np.abs(y_main - y_true)
    n_test    = len(y_true)
    sev_base  = int((err_base >= 2).sum())
    sev_main  = int((err_main >= 2).sum())

    hyp_df = pd.DataFrame({
        "Model":                ["Baseline", "Main"],
        "Severe errors (>=2)":  [sev_base, sev_main],
        "Rate":                 [sev_base / n_test, sev_main / n_test],
    })

    fig, ax = plt.subplots(1, 2, figsize=(5, 3))
    sns.barplot(data=hyp_df, x="Model", y="Severe errors (>=2)", hue="Model", legend=False, ax=ax[0], palette=["#4C72B0", "#DD8452"], width=0.4)
    ax[0].set_title("Count of Severe Errors")
    ax[0].set_ylim(150, 205)

    sns.barplot(data=hyp_df, x="Model", y="Rate", hue="Model", legend=False, ax=ax[1], palette=["#4C72B0", "#DD8452"], width=0.4)
    ax[1].set_title("Rate of Severe Errors")
    ax[1].set_ylim(0.035, 0.040)

    plt.tight_layout()
    plt.show()
    return hyp_df
