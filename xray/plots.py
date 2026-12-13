"""
SECTION — PUBLICATION-QUALITY VISUALIZATION (Phase 17)
=========================================================
Consistent fonts/sizes/DPI across every figure the framework produces.
Every save_figure() call writes a 300 DPI PNG (raster) alongside a PDF
(vector) so figures are usable directly in a manuscript.

Proper one-vs-rest multiclass ROC/PR (Phase 7): curves here are always
computed per class and macro-averaged via interpolation — never by
raveling/flattening the (samples, classes) probability matrix into one
micro-averaged blob, which is the misleading shortcut the original script used.
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

matplotlib.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf"]


def save_figure(fig, path_no_ext: str, formats=("png", "pdf")):
    os.makedirs(os.path.dirname(path_no_ext) or ".", exist_ok=True)
    for fmt in formats:
        fig.savefig(f"{path_no_ext}.{fmt}", bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Dataset (Phase 17 #1)
# ============================================================
def plot_class_distribution(dist_df, out_path_no_ext):
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot = dist_df.pivot(index="class", columns="split", values="count").fillna(0)
    pivot.plot(kind="bar", ax=ax, color=_PALETTE[:len(pivot.columns)], edgecolor="black")
    ax.set_ylabel("Number of images")
    ax.set_title("Dataset Class Distribution by Split")
    ax.legend(title="Split")
    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Training curves (Phase 17 #5)
# ============================================================
def plot_training_curves(history, model_name, out_path_no_ext):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], label="Train Loss", marker="o", color="red")
    ax1.plot(history["val_loss"], label="Val Loss", marker="s", color="blue")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title(f"{model_name} - Loss Curve")
    ax1.legend()

    ax2.plot(history["val_acc"], label="Val Accuracy", marker="o", color="green")
    ax2.plot(history["val_macro_f1"], label="Val Macro-F1", marker="s", color="purple")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Score")
    ax2.set_title(f"{model_name} - Validation Accuracy & Macro-F1")
    ax2.legend()

    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Confusion matrix, raw + normalized (Phase 17 #6)
# ============================================================
def plot_confusion_matrix(y_true, y_pred, class_names, title, out_path_no_ext):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=ax1, cbar=False)
    ax1.set_title(f"{title} - Counts")
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=ax2, vmin=0, vmax=1)
    ax2.set_title(f"{title} - Row-Normalized")
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("True")

    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Proper one-vs-rest ROC / PR (Phase 7 + Phase 17 #7/#8)
# ============================================================
def _macro_average_roc(y_bin, y_prob, num_classes):
    fprs, tprs = [], []
    for i in range(num_classes):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        fprs.append(fpr); tprs.append(tpr)

    if not fprs:
        return None, None, None

    all_fpr = np.unique(np.concatenate(fprs))
    mean_tpr = np.zeros_like(all_fpr)
    for fpr, tpr in zip(fprs, tprs):
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= len(fprs)
    return all_fpr, mean_tpr, auc(all_fpr, mean_tpr)


def _macro_average_pr(y_bin, y_prob, num_classes, n_points=200):
    recall_grid = np.linspace(0, 1, n_points)
    precisions = []
    for i in range(num_classes):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        order = np.argsort(recall)
        precisions.append(np.interp(recall_grid, recall[order], precision[order]))

    if not precisions:
        return None, None
    mean_precision = np.mean(precisions, axis=0)
    return recall_grid, mean_precision


def plot_roc_pr_per_model(y_true, y_prob, class_names, model_name, out_dir):
    num_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    safe_name = model_name.lower().replace(" ", "_")

    # ROC
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, cn in enumerate(class_names):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, label=f"{cn} (AUC={auc(fpr, tpr):.3f})",
                color=_PALETTE[i % len(_PALETTE)], linewidth=1.5)
    macro_fpr, macro_tpr, macro_auc = _macro_average_roc(y_bin, y_prob, num_classes)
    if macro_fpr is not None:
        ax.plot(macro_fpr, macro_tpr, label=f"Macro-average (AUC={macro_auc:.3f})",
                color="black", linewidth=2.5, linestyle="--")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_name} - One-vs-Rest ROC Curves")
    ax.legend(loc="lower right")
    plt.tight_layout()
    save_figure(fig, os.path.join(out_dir, f"{safe_name}_roc_curves"))

    # PR
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, cn in enumerate(class_names):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(recall, precision, label=f"{cn}", color=_PALETTE[i % len(_PALETTE)], linewidth=1.5)
    macro_recall, macro_precision = _macro_average_pr(y_bin, y_prob, num_classes)
    if macro_recall is not None:
        ax.plot(macro_recall, macro_precision, label="Macro-average",
                color="black", linewidth=2.5, linestyle="--")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"{model_name} - One-vs-Rest Precision-Recall Curves")
    ax.legend(loc="lower left")
    plt.tight_layout()
    save_figure(fig, os.path.join(out_dir, f"{safe_name}_pr_curves"))


def plot_model_comparison_roc(results_dict, class_names, out_path_no_ext):
    """Macro-averaged (interpolated) ROC per model, overlaid — NOT a raveled
    micro-average across the flattened probability matrix."""
    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(8, 7))
    for idx, (name, result) in enumerate(results_dict.items()):
        y_bin = label_binarize(result["labels"], classes=list(range(num_classes)))
        fpr, tpr, macro_auc = _macro_average_roc(y_bin, result["probabilities"], num_classes)
        if fpr is None:
            continue
        ax.plot(fpr, tpr, label=f"{name} (macro-AUC={macro_auc:.3f})",
                color=_PALETTE[idx % len(_PALETTE)], linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Model Comparison - Macro-Averaged ROC (One-vs-Rest)")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


def plot_model_comparison_pr(results_dict, class_names, out_path_no_ext):
    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(8, 7))
    for idx, (name, result) in enumerate(results_dict.items()):
        y_bin = label_binarize(result["labels"], classes=list(range(num_classes)))
        recall, precision = _macro_average_pr(y_bin, result["probabilities"], num_classes)
        if recall is None:
            continue
        ax.plot(recall, precision, label=name, color=_PALETTE[idx % len(_PALETTE)], linewidth=2)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Model Comparison - Macro-Averaged Precision-Recall (One-vs-Rest)")
    ax.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Calibration reliability diagram (Phase 8 + Phase 17 #10)
# ============================================================
def plot_calibration_curve(bin_stats, model_name, out_path_no_ext, ece=None, brier=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    centers, accs, confs = [], [], []
    for b in bin_stats:
        if b["count"] == 0:
            continue
        centers.append((b["bin_lower"] + b["bin_upper"]) / 2)
        accs.append(b["accuracy"])
        confs.append(b["avg_confidence"])

    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect calibration")
    ax.bar(centers, accs, width=0.08, edgecolor="black", alpha=0.75, label="Accuracy per bin",
           color="#1f77b4")
    ax.scatter(confs, accs, color="red", zorder=5, label="Confidence vs. accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")

    subtitle = model_name
    if ece is not None:
        subtitle += f" | ECE={ece:.4f}"
    if brier is not None:
        subtitle += f" | Brier={brier:.4f}"
    ax.set_title(f"Reliability Diagram - {subtitle}")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Model comparison bar chart, keyed to MACRO-F1 (Phase 6 primary metric)
# ============================================================
def plot_model_comparison_bar(results_dict, out_path_no_ext):
    names = list(results_dict.keys())
    macro_f1 = [results_dict[n]["metrics"]["macro_f1"] for n in names]
    ci_lower = [results_dict[n]["macro_f1_ci"][1] for n in names]
    ci_upper = [results_dict[n]["macro_f1_ci"][2] for n in names]
    inference_times = [results_dict[n].get("inference_time_ms", 0.0) for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    bars = ax1.bar(range(len(names)), macro_f1, color="steelblue", edgecolor="black", alpha=0.85)
    ax1.errorbar(
        range(len(names)), macro_f1,
        yerr=[[macro_f1[i] - ci_lower[i] for i in range(len(names))],
              [ci_upper[i] - macro_f1[i] for i in range(len(names))]],
        fmt="none", color="red", capsize=6, linewidth=2, label="95% Bootstrap CI",
    )
    ax1.set_xticks(range(len(names))); ax1.set_xticklabels(names, rotation=45, ha="right")
    ax1.set_ylabel("Macro-F1"); ax1.set_ylim([0, 1])
    ax1.set_title("Model Comparison - Macro-F1 (primary selection metric)")
    ax1.legend()
    for bar, v in zip(bars, macro_f1):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{v:.3f}",
                  ha="center", va="bottom", fontsize=8, fontweight="bold")

    bars2 = ax2.bar(range(len(names)), inference_times, color="salmon", edgecolor="black", alpha=0.85)
    ax2.set_xticks(range(len(names))); ax2.set_xticklabels(names, rotation=45, ha="right")
    ax2.set_ylabel("Inference Time (ms/image)")
    ax2.set_title("Model Comparison - Inference Time")
    for bar, t in zip(bars2, inference_times):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2, f"{t:.1f}ms",
                  ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Grad-CAM / Grad-CAM++ comparison panel (Phase 11 + Phase 17 #12/#13)
# ============================================================
def plot_gradcam_panel(raw_img_np, cam_comparison, activation_result, model_name,
                        pred_label, out_path_no_ext, lung_mask=None):
    """4-panel layout (original / Grad-CAM / Grad-CAM++ / activation extent) —
    unchanged from Stage 1 when lung_mask is None. Passing a real lung mask
    (Stage 2, xray.segmentation) extends this to the full 6-panel Phase 11
    layout by adding the lung mask itself and a Grad-CAM++-on-lung-mask view."""
    import matplotlib.patches as patches

    n_panels = 6 if lung_mask is not None else 4
    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 4.5))

    axes[0].imshow(raw_img_np); axes[0].set_title("Original"); axes[0].axis("off")

    axes[1].imshow(cam_comparison["gradcam_overlay"])
    axes[1].set_title("Grad-CAM"); axes[1].axis("off")

    axes[2].imshow(cam_comparison["gradcampp_overlay"])
    axes[2].set_title("Grad-CAM++ (primary)"); axes[2].axis("off")

    axes[3].imshow(cam_comparison["gradcampp_overlay"])
    if activation_result.get("bbox") is not None:
        x, y, w, h = activation_result["bbox"]
        axes[3].add_patch(patches.Rectangle((x, y), w, h, linewidth=2, edgecolor="red", facecolor="none"))
    region_label = "lung region" if activation_result["used_lung_segmentation"] else "foreground heuristic (not a validated lung segmentation)"
    axes[3].set_title(
        f"Activation extent: {activation_result['activation_pct']:.1f}% of {region_label}\n"
        f"({activation_result['activation_level']})", fontsize=8
    )
    axes[3].axis("off")

    if lung_mask is not None:
        axes[4].imshow(raw_img_np)
        axes[4].imshow(lung_mask, cmap="Greens", alpha=0.45)
        axes[4].set_title("Predicted lung mask\n(inference-only, no ground truth — see disclaimer)", fontsize=8)
        axes[4].axis("off")

        axes[5].imshow(cam_comparison["gradcampp_overlay"])
        axes[5].contour(lung_mask, colors="lime", linewidths=1.5)
        ratio = activation_result.get("lung_region_activation_ratio")
        ratio_txt = f"{ratio * 100:.1f}%" if ratio is not None else "n/a"
        axes[5].set_title(f"Grad-CAM++ + lung mask\n{ratio_txt} of activation inside lung region", fontsize=8)
        axes[5].axis("off")

    fig.suptitle(f"{model_name} - Prediction: {pred_label}", fontweight="bold")
    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Lung segmentation example grid (Phase 4 + Phase 17 #3)
# ============================================================
def plot_lung_segmentation_examples(examples, out_path_no_ext):
    """examples: list of dicts {raw_img_np, lung_mask, roi_crop, class_name}.
    Each row: original / predicted mask overlay / lung ROI crop."""
    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = axes[None, :]
    for i, ex in enumerate(examples):
        axes[i, 0].imshow(ex["raw_img_np"]); axes[i, 0].axis("off")
        axes[i, 0].set_title(f"Original ({ex['class_name']})" if i == 0 else ex["class_name"], fontsize=9)

        axes[i, 1].imshow(ex["raw_img_np"])
        axes[i, 1].imshow(ex["lung_mask"], cmap="Greens", alpha=0.45)
        axes[i, 1].axis("off")
        if i == 0:
            axes[i, 1].set_title("Predicted lung mask\n(inference-only)", fontsize=9)

        axes[i, 2].imshow(ex["roi_crop"]); axes[i, 2].axis("off")
        if i == 0:
            axes[i, 2].set_title("Lung ROI crop", fontsize=9)

    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Lung-region Grad-CAM++ activation ratio (Phase 12 + Phase 17)
# ============================================================
def plot_lung_region_activation_boxplot(df, out_path_no_ext):
    """df: quantitative_activation_analysis.csv loaded as a DataFrame, with
    columns 'model' and 'lung_region_activation_ratio' (may contain NaN when
    segmentation wasn't available for a given sample)."""
    sub = df.dropna(subset=["lung_region_activation_ratio"])
    if sub.empty:
        return None
    models = sorted(sub["model"].unique())
    data = [sub.loc[sub["model"] == m, "lung_region_activation_ratio"] * 100 for m in models]

    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(models)), 6))
    ax.boxplot(data, labels=models, showmeans=True)
    ax.set_ylabel("Grad-CAM++ activation inside predicted lung region (%)")
    ax.set_title("Lung-Region Activation Ratio by Model\n(inference-only segmentation — see disclaimer)")
    ax.set_xticklabels(models, rotation=45, ha="right")
    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Error analysis (Phase 14 + Phase 17 #14)
# ============================================================
def plot_confused_pairs(confused_df, model_name, out_path_no_ext, top_n=10):
    top = confused_df.head(top_n)
    if top.empty:
        return None
    labels = [f"{r.true_class}\n-> {r.pred_class}" for r in top.itertuples()]
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(top)), 5))
    ax.bar(range(len(top)), top["count"], color="#d62728", edgecolor="black", alpha=0.85)
    ax.set_xticks(range(len(top))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Misclassification count")
    ax.set_title(f"{model_name} - Most-Confused Class Pairs")
    plt.tight_layout()
    save_figure(fig, out_path_no_ext)


# ============================================================
# Full-image vs Lung-ROI ablation (Phase 15 + Phase 17 #15)
# ============================================================
def plot_ablation_comparison(ablation_rows, out_path_no_ext):
    """ablation_rows: list of dicts with keys 'model', 'condition'
    ('Full X-ray' / 'Lung-ROI'), 'macro_f1'."""
    models = sorted({r["model"] for r in ablation_rows})
    conditions = ["Full X-ray", "Lung-ROI"]
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(models)), 6))
    for i, cond in enumerate(conditions):
        vals = [next((r["macro_f1"] for r in ablation_rows
                      if r["model"] == m and r["condition"] == cond), np.nan) for m in models]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=cond,
                       edgecolor="black", alpha=0.85)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("Macro-F1"); ax.set_ylim([0, 1])
    ax.set_title("Ablation: Full X-ray vs. Lung-ROI Preprocessing")
    ax.legend()
    plt.tight_layout()
    save_figure(fig, out_path_no_ext)
