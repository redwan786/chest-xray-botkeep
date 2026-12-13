"""
SECTION — QUANTITATIVE GRAD-CAM++ / LUNG-REGION ANALYSIS (Stage 2, Phase 12)
================================================================================
Goes beyond the Stage 1 qualitative Grad-CAM++ panels (5 example images) to
compute activation-extent statistics over a larger, randomly sampled slice of
the ACTUAL test set, for every trained model, reusing one lung-segmentation
pass per image (segmentation doesn't depend on the classifier, so we don't
redundantly re-run it once per model).

Terminology discipline carried over from xray.gradcam: this reports
"activation extent" / "lung-region activation ratio" — never "% infected" or
"severity" — and explicitly records whether a real lung segmentation was
available (`used_lung_segmentation`) for every row, so qualitative
(heuristic-only) and quantitative (segmentation-backed) runs are never
silently mixed together without being labelled.
"""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from xray import config
from xray import segmentation as lung_seg
from xray.gradcam import calculate_activation_extent, compute_cam


def run_quantitative_activation_analysis(models_dict, test_dataset, class_names, device,
                                          out_dir, n_samples=100, seed=42, image_size=224,
                                          cache_dir=None):
    cache_dir = cache_dir or config.SEGMENTATION_CACHE_DIR
    rng = np.random.RandomState(seed)
    n = min(n_samples, len(test_dataset))
    indices = rng.choice(len(test_dataset), n, replace=False)

    seg_available = lung_seg.is_available()
    if not seg_available:
        print("  torchxrayvision not installed — quantitative activation analysis will use "
              "the Stage 1 foreground heuristic only (used_lung_segmentation=False everywhere). "
              "Install with `pip install torchxrayvision` for lung-region-backed statistics.")

    rows = []
    for idx in indices:
        img_tensor, true_label = test_dataset[idx]
        raw_path = test_dataset.imgs[idx][0]
        raw_img_uint8 = np.array(Image.open(raw_path).convert("RGB").resize((image_size, image_size)))
        raw_img_np = raw_img_uint8 / 255.0
        input_tensor = img_tensor.unsqueeze(0).to(device)

        lung_mask = None
        seg_error = None
        if seg_available:
            seg_result = lung_seg.segment_with_cache(raw_path, cache_dir, working_shape=(image_size, image_size))
            if seg_result["success"]:
                lung_mask = seg_result["lung_mask"]
            else:
                seg_error = seg_result["error"]

        for model_key, model in models_dict.items():
            model.eval()
            with torch.no_grad():
                pred = torch.argmax(model(input_tensor), dim=1).item()

            heatmap = compute_cam(model, model_key, input_tensor, method="gradcam++")
            activation = calculate_activation_extent(heatmap, raw_img_np, lung_mask=lung_mask)

            rows.append({
                "sample_index": int(idx), "model": model_key,
                "true_class": class_names[true_label], "pred_class": class_names[pred],
                "correct": true_label == pred,
                "activation_pct": activation["activation_pct"],
                "activation_level": activation["activation_level"],
                "used_lung_segmentation": activation["used_lung_segmentation"],
                "lung_region_activation_ratio": activation.get("lung_region_activation_ratio"),
                "segmentation_error": seg_error,
            })

    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "quantitative_activation_analysis.csv")
    df.to_csv(csv_path, index=False)

    summary = (
        df.groupby("model")
        .agg(mean_activation_pct=("activation_pct", "mean"),
             median_activation_pct=("activation_pct", "median"),
             mean_lung_region_ratio=("lung_region_activation_ratio", "mean"),
             n_samples=("activation_pct", "count"))
        .reset_index()
    )
    summary_path = os.path.join(out_dir, "quantitative_activation_summary.csv")
    summary.to_csv(summary_path, index=False)

    return df, summary


# ============================================================
# Deletion-based faithfulness (Stage 12, Phase 12)
# ============================================================
# Standard, well-established sanity check for saliency explanations
# (Petsiuk et al., 2018 "RISE"-style deletion metric): rank spatial patches
# by Grad-CAM++ activation, progressively zero out the most-activated
# patches first, and track how fast the model's predicted-class probability
# collapses. A LOW deletion-AUC means the highlighted region is actually
# driving the prediction (faithful); a HIGH deletion-AUC means the model's
# score barely changes even after removing what Grad-CAM++ called important
# (the explanation may be decorative). This is a property of THIS model's
# explanation, not a claim about lesion localization accuracy — no lesion
# ground truth is used or required here.
def deletion_faithfulness(model, model_key, input_tensor, heatmap, target_class,
                           n_steps: int = 10, patch_size: int = 16, baseline_value: float = 0.0,
                           order_override=None):
    model.eval()
    _, _, h, w = input_tensor.shape
    n_ph, n_pw = h // patch_size, w // patch_size

    patch_scores = np.zeros((n_ph, n_pw), dtype=np.float32)
    for i in range(n_ph):
        for j in range(n_pw):
            patch_scores[i, j] = heatmap[i * patch_size:(i + 1) * patch_size,
                                          j * patch_size:(j + 1) * patch_size].mean()
    if order_override is not None:
        # Random-deletion baseline: caller supplies a patch order (e.g. a random
        # permutation) so the SAME deletion machinery is used for both curves.
        order = [tuple(p) for p in order_override]
    else:
        order = [tuple(p) for p in np.dstack(
            np.unravel_index(np.argsort(-patch_scores.ravel()), patch_scores.shape))[0]]
    total_patches = len(order)
    step_size = max(1, total_patches // n_steps)

    working = input_tensor.clone()
    fractions, probs_curve = [0.0], []
    with torch.no_grad():
        probs_curve.append(torch.softmax(model(working), dim=1)[0, target_class].item())

    n_deleted = 0
    while n_deleted < total_patches:
        next_n = min(n_deleted + step_size, total_patches)
        for idx in range(n_deleted, next_n):
            i, j = order[idx]
            working[:, :, i * patch_size:(i + 1) * patch_size,
                     j * patch_size:(j + 1) * patch_size] = baseline_value
        n_deleted = next_n
        with torch.no_grad():
            probs_curve.append(torch.softmax(model(working), dim=1)[0, target_class].item())
        fractions.append(n_deleted / total_patches)

    # NumPy 2.0 removed np.trapz; it was renamed np.trapezoid with an
    # identical signature. Resolve whichever one exists so this file
    # works on NumPy 1.x and 2.x without pinning the dependency.
    _trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    deletion_auc = float(_trapz_fn(probs_curve, fractions))
    return {"deletion_auc": deletion_auc, "fractions": fractions, "probs_curve": probs_curve}


def run_faithfulness_analysis(models_dict, test_dataset, class_names, device,
                               out_dir, n_samples=50, n_steps=10, seed=42, image_size=224,
                               n_random_orders=5, patch_size=16):
    """Deletion-AUC per (model, sample), using each model's OWN Grad-CAM++
    heatmap and OWN predicted class — a faithfulness check of that model's
    explanation, not a cross-model localization benchmark.

    Also computes a RANDOM-deletion baseline (same procedure, patches removed in
    a random order, averaged over `n_random_orders` permutations). A Grad-CAM++
    explanation is only evidence of faithfulness if its deletion-AUC is lower
    than this baseline (paired Wilcoxon test reported in the summary)."""
    from scipy.stats import wilcoxon

    rng = np.random.RandomState(seed)
    n = min(n_samples, len(test_dataset))
    indices = rng.choice(len(test_dataset), n, replace=False)
    h = w = image_size
    grid = [(i, j) for i in range(h // patch_size) for j in range(w // patch_size)]

    rows = []
    for idx in indices:
        img_tensor, _ = test_dataset[idx]
        input_tensor = img_tensor.unsqueeze(0).to(device)

        for model_key, model in models_dict.items():
            model.eval()
            with torch.no_grad():
                pred = torch.argmax(model(input_tensor), dim=1).item()
            heatmap = compute_cam(model, model_key, input_tensor, method="gradcam++")
            result = deletion_faithfulness(model, model_key, input_tensor, heatmap, pred,
                                            n_steps=n_steps, patch_size=patch_size)
            rand_aucs = []
            for _ in range(n_random_orders):
                perm = rng.permutation(len(grid))
                order = [grid[k] for k in perm]
                rand_aucs.append(deletion_faithfulness(
                    model, model_key, input_tensor, heatmap, pred, n_steps=n_steps,
                    patch_size=patch_size, order_override=order)["deletion_auc"])
            rows.append({"sample_index": int(idx), "model": model_key,
                          "pred_class": class_names[pred], "deletion_auc": result["deletion_auc"],
                          "random_deletion_auc": float(np.mean(rand_aucs))})

    df = pd.DataFrame(rows)
    df["auc_gap_random_minus_cam"] = df["random_deletion_auc"] - df["deletion_auc"]
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "faithfulness_deletion_analysis.csv"), index=False)

    summ_rows = []
    for model_key, g in df.groupby("model"):
        gap = g["auc_gap_random_minus_cam"].to_numpy()
        try:
            p = float(wilcoxon(g["deletion_auc"], g["random_deletion_auc"], alternative="less").pvalue)                 if np.any(gap != 0) else float("nan")
        except ValueError:
            p = float("nan")
        summ_rows.append({
            "model": model_key,
            "mean_deletion_auc": g["deletion_auc"].mean(),
            "std_deletion_auc": g["deletion_auc"].std(),
            "mean_random_deletion_auc": g["random_deletion_auc"].mean(),
            "mean_gap_random_minus_cam": gap.mean(),
            "wilcoxon_p_cam_lower_than_random": p,
            "n_samples": len(g),
        })
    summary = pd.DataFrame(summ_rows)
    summary.to_csv(os.path.join(out_dir, "faithfulness_deletion_summary.csv"), index=False)
    return df, summary
