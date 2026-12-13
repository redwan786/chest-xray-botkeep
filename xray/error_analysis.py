"""
SECTION — SYSTEMATIC ERROR ANALYSIS (Stage 2, Phase 14)
===========================================================
Works only from a model's ACTUAL predictions on the actual test set (the
same y_true/y_pred/y_prob arrays chest_xray_detection.py already computed in
Stage 1's evaluation step) — nothing here is simulated or estimated.

No clinical explanations are fabricated: confusion-pair commentary is
limited to what the confusion matrix itself shows (which classes get mixed
up, how often), not a diagnosis of *why* in medical terms.
"""
import os

import numpy as np
import pandas as pd


def build_prediction_table(y_true, y_pred, y_prob, class_names, image_paths=None):
    """One row per test sample: true/predicted class, confidence, correctness."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    confidence = y_prob[np.arange(len(y_pred)), y_pred]

    rows = {
        "index": np.arange(len(y_true)),
        "true_class": [class_names[i] for i in y_true],
        "pred_class": [class_names[i] for i in y_pred],
        "confidence": confidence,
        "correct": y_true == y_pred,
    }
    if image_paths is not None:
        rows["image_path"] = list(image_paths)
    for i, cn in enumerate(class_names):
        rows[f"prob_{cn}"] = y_prob[:, i]
    return pd.DataFrame(rows)


def analyze_errors(pred_table: pd.DataFrame, class_names,
                    high_conf_threshold: float = 0.90, low_conf_threshold: float = 0.55):
    """Phase 14: false positives/negatives, high-confidence wrong predictions,
    low-confidence predictions, most-confused class pairs — all derived
    directly from pred_table (see build_prediction_table)."""
    wrong = pred_table[~pred_table["correct"]]

    fp_rows, fn_rows = [], []
    for cn in class_names:
        fp_rows.append({"class": cn, "false_positives": int(((pred_table["pred_class"] == cn) &
                                                               (pred_table["true_class"] != cn)).sum())})
        fn_rows.append({"class": cn, "false_negatives": int(((pred_table["true_class"] == cn) &
                                                               (pred_table["pred_class"] != cn)).sum())})
    false_positives_by_class = pd.DataFrame(fp_rows)
    false_negatives_by_class = pd.DataFrame(fn_rows)

    high_confidence_wrong = wrong[wrong["confidence"] >= high_conf_threshold] \
        .sort_values("confidence", ascending=False).reset_index(drop=True)
    low_confidence = pred_table[pred_table["confidence"] <= low_conf_threshold] \
        .sort_values("confidence").reset_index(drop=True)

    confused = wrong.groupby(["true_class", "pred_class"]).size().reset_index(name="count")
    confused = confused.sort_values("count", ascending=False).reset_index(drop=True)

    return {
        "false_positives_by_class": false_positives_by_class,
        "false_negatives_by_class": false_negatives_by_class,
        "high_confidence_wrong": high_confidence_wrong,
        "low_confidence": low_confidence,
        "confused_pairs": confused,
        "n_total": len(pred_table),
        "n_wrong": int((~pred_table["correct"]).sum()),
    }


def save_error_analysis(model_name: str, analysis: dict, out_dir: str):
    safe = model_name.lower().replace(" ", "_")
    model_dir = os.path.join(out_dir, safe)
    os.makedirs(model_dir, exist_ok=True)
    for key in ("false_positives_by_class", "false_negatives_by_class",
                "high_confidence_wrong", "low_confidence", "confused_pairs"):
        analysis[key].to_csv(os.path.join(model_dir, f"{key}.csv"), index=False)

    with open(os.path.join(model_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"Error analysis for: {model_name}\n")
        f.write(f"Total test samples : {analysis['n_total']}\n")
        f.write(f"Misclassified      : {analysis['n_wrong']} "
                f"({analysis['n_wrong'] / max(analysis['n_total'], 1) * 100:.2f}%)\n\n")
        f.write("Most-confused class pairs (true -> predicted):\n")
        for _, row in analysis["confused_pairs"].head(10).iterrows():
            f.write(f"  {row['true_class']:<16} -> {row['pred_class']:<16} : {row['count']}\n")
    return model_dir
