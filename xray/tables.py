"""
SECTION — PUBLICATION-READY TABLES (Stage 3/17)
====================================================
Every table here is built by READING already-saved result files (Stage 1/2
CSVs) — nothing is computed fresh, nothing is invented. A table whose source
file doesn't exist yet is skipped with a printed note, not filled with zeros.

Each table is saved as CSV (always), Markdown (always), LaTeX (always — pure
pandas, no extra dependency), and Excel (only if `openpyxl` is installed;
skipped with a message otherwise — never a hard crash for an optional format).
"""
import os

import pandas as pd

from xray.models import MODEL_REGISTRY


def _read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def _md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_Not available._\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, out_dir: str, name: str, title: str = ""):
    """Writes <name>.csv / .md / .tex always, .xlsx if openpyxl is available."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)

    if df is None or df.empty:
        with open(base + ".md", "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n_Not available — source data not found._\n")
        print(f"  {name}: not available (source data missing)")
        return

    df.to_csv(base + ".csv", index=False)
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n" + _md_table(df))
    try:
        with open(base + ".tex", "w", encoding="utf-8") as f:
            f.write(df.to_latex(index=False, escape=True))
    except Exception as e:
        print(f"  {name}: LaTeX export skipped ({e})")
    try:
        df.to_excel(base + ".xlsx", index=False)
    except ImportError:
        print(f"  {name}: Excel export skipped (`pip install openpyxl` to enable)")
    excel_note = "/Excel" if os.path.exists(base + ".xlsx") else ""
    print(f"  {name}: saved (CSV/MD/LaTeX{excel_note})")


# ============================================================
# Table builders — each reads real files under results_dir
# ============================================================
def build_table1_dataset_distribution(results_dir):
    return _read_csv(os.path.join(results_dir, "dataset", "class_distribution.csv"))


def build_table2_architecture_characteristics(results_dir):
    cls = _read_csv(os.path.join(results_dir, "tables", "classification_results.csv"))
    if cls is None:
        return None
    name_col = "Model" if "Model" in cls.columns else cls.columns[0]
    rows = []
    for _, r in cls.iterrows():
        name = r[name_col]
        if name not in MODEL_REGISTRY:
            continue
        rows.append({
            "Model": name,
            "Family": MODEL_REGISTRY[name]["family"],
            "Is Transformer": MODEL_REGISTRY[name]["is_transformer"],
            "Parameters (total)": r.get("n_params"),
            "Parameters (trainable)": r.get("n_trainable_params"),
            "Inference Time (ms)": r.get("inference_time_ms"),
        })
    return pd.DataFrame(rows)


def build_table3_classification_performance(results_dir):
    cls = _read_csv(os.path.join(results_dir, "tables", "classification_results.csv"))
    if cls is None:
        return None
    name_col = "Model" if "Model" in cls.columns else cls.columns[0]
    cols = [c for c in [name_col, "accuracy", "macro_f1", "weighted_f1", "balanced_accuracy",
                         "mcc", "macro_precision", "macro_recall"] if c in cls.columns]
    return cls[cols] if cols else cls


def build_table4_per_class_sensitivity_specificity(results_dir, class_names=None):
    cls = _read_csv(os.path.join(results_dir, "tables", "classification_results.csv"))
    if cls is None:
        return None
    name_col = "Model" if "Model" in cls.columns else cls.columns[0]
    sens_cols = [c for c in cls.columns if c.startswith("sensitivity_")]
    spec_cols = [c for c in cls.columns if c.startswith("specificity_")]
    cols = [name_col] + sens_cols + spec_cols
    return cls[cols] if len(cols) > 1 else None


def build_table5_roc_pr_auc(results_dir):
    cls = _read_csv(os.path.join(results_dir, "tables", "classification_results.csv"))
    if cls is None:
        return None
    name_col = "Model" if "Model" in cls.columns else cls.columns[0]
    roc_cols = [c for c in cls.columns if c.startswith("roc_auc_") or c == "macro_roc_auc"]
    pr_cols = [c for c in cls.columns if c.startswith("pr_auc_") or c == "macro_pr_auc"]
    cols = [name_col] + roc_cols + pr_cols
    return cls[cols] if len(cols) > 1 else None


def build_table6_calibration(results_dir):
    cls = _read_csv(os.path.join(results_dir, "tables", "classification_results.csv"))
    if cls is None or "ece" not in cls.columns:
        return None
    name_col = "Model" if "Model" in cls.columns else cls.columns[0]
    return cls[[name_col, "ece", "brier_score"]]


def build_table7_statistical_comparisons(results_dir):
    """Reshapes xray.metrics' McNemar/paired-bootstrap output into the
    Model A / Model B / Metric / Difference / 95% CI / p-value / Adjusted
    p-value / Significant? format Stage 6 asks for. DeLong rows (a different
    schema — per-class AUC, not a single metric difference) are kept
    separate rather than forced into the same columns."""
    stats = _read_csv(os.path.join(results_dir, "statistics", "statistical_comparisons.csv"))
    if stats is None:
        return None
    if "bootstrap_diff" not in stats.columns:
        return None
    rows = []
    for _, r in stats.iterrows():
        if pd.isna(r.get("bootstrap_diff")):
            continue
        alpha = 0.05
        p_adj = r.get("mcnemar_p_holm_corrected")
        significant = "N/A — no correction available" if pd.isna(p_adj) else ("Yes" if p_adj < alpha else "No")
        rows.append({
            "Model A": r["model_a"], "Model B": r["model_b"], "Metric": "Macro-F1",
            "Difference (A-B)": r["bootstrap_diff"],
            "95% CI Lower": r["bootstrap_ci_lower"], "95% CI Upper": r["bootstrap_ci_upper"],
            "p-value (bootstrap)": r["bootstrap_p_raw"],
            "p-value (McNemar)": r.get("mcnemar_p_raw"),
            "Adjusted p-value (Holm)": p_adj,
            "Significant? (alpha=0.05)": significant,
        })
    return pd.DataFrame(rows)


def build_table8_ensemble_performance(results_dir):
    cls = _read_csv(os.path.join(results_dir, "tables", "classification_results.csv"))
    if cls is None:
        return None
    name_col = "Model" if "Model" in cls.columns else cls.columns[0]
    return cls[cls[name_col].astype(str).str.contains("Ensemble", case=False, na=False)]


def build_table9_ablation_study(results_dir):
    """Concatenates whichever ablation result files exist (A/B/C/D) into one
    table with a 'study' column identifying which ablation each row is from."""
    frames = []
    a = _read_csv(os.path.join(results_dir, "ablation", "full_vs_roi_results.csv"))
    if a is not None:
        a = a.copy(); a["study"] = "A: Full X-ray vs Lung-ROI"
        frames.append(a)
    b = _read_csv(os.path.join(results_dir, "ablation", "imbalance_ablation_results.csv"))
    if b is not None:
        b = b.copy(); b["study"] = "B: Imbalance-handling strategy"
        frames.append(b)
    c = _read_csv(os.path.join(results_dir, "ablation", "gradcam_method_ablation_summary.csv"))
    if c is not None:
        c = c.copy(); c["study"] = "C: Grad-CAM vs Grad-CAM++"
        frames.append(c)
    d = _read_csv(os.path.join(results_dir, "ablation", "architecture_family_comparison.csv"))
    if d is not None:
        d = d.copy(); d["study"] = "D: Architecture family"
        frames.append(d)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True, sort=False)


def build_table10_computational_efficiency(results_dir):
    cls = _read_csv(os.path.join(results_dir, "tables", "classification_results.csv"))
    if cls is None or "inference_time_ms" not in cls.columns:
        return None
    name_col = "Model" if "Model" in cls.columns else cls.columns[0]
    cols = [c for c in [name_col, "inference_time_ms", "n_params", "n_trainable_params"]
            if c in cls.columns]
    return cls[cols]


def build_table11_error_analysis(results_dir):
    ea_dir = os.path.join(results_dir, "error_analysis")
    if not os.path.isdir(ea_dir):
        return None
    rows = []
    for model_name in sorted(os.listdir(ea_dir)):
        model_dir = os.path.join(ea_dir, model_name)
        if not os.path.isdir(model_dir):
            continue
        confused = _read_csv(os.path.join(model_dir, "confused_pairs.csv"))
        hcw = _read_csv(os.path.join(model_dir, "high_confidence_wrong.csv"))
        top_pair = ""
        if confused is not None and not confused.empty:
            r0 = confused.iloc[0]
            top_pair = f"{r0['true_class']} -> {r0['pred_class']} ({r0['count']})"
        rows.append({
            "model": model_name,
            "n_high_confidence_wrong": len(hcw) if hcw is not None else None,
            "top_confused_pair": top_pair,
        })
    return pd.DataFrame(rows) if rows else None


def generate_all_tables(results_dir: str, class_names=None):
    out_dir = os.path.join(results_dir, "tables", "publication")
    builders = [
        ("table1_dataset_distribution", "Table 1: Dataset Class Distribution", build_table1_dataset_distribution(results_dir)),
        ("table2_architecture_characteristics", "Table 2: Model Architecture Characteristics", build_table2_architecture_characteristics(results_dir)),
        ("table3_classification_performance", "Table 3: Classification Performance", build_table3_classification_performance(results_dir)),
        ("table4_per_class_sensitivity_specificity", "Table 4: Per-Class Sensitivity/Specificity", build_table4_per_class_sensitivity_specificity(results_dir, class_names)),
        ("table5_roc_pr_auc", "Table 5: ROC-AUC / PR-AUC", build_table5_roc_pr_auc(results_dir)),
        ("table6_calibration", "Table 6: Calibration (ECE / Brier)", build_table6_calibration(results_dir)),
        ("table7_statistical_comparisons", "Table 7: Statistical Comparisons", build_table7_statistical_comparisons(results_dir)),
        ("table8_ensemble_performance", "Table 8: Ensemble Performance", build_table8_ensemble_performance(results_dir)),
        ("table9_ablation_study", "Table 9: Ablation Study", build_table9_ablation_study(results_dir)),
        ("table10_computational_efficiency", "Table 10: Computational Efficiency", build_table10_computational_efficiency(results_dir)),
        ("table11_error_analysis", "Table 11: Error Analysis Summary", build_table11_error_analysis(results_dir)),
    ]
    for name, title, df in builders:
        save_table(df, out_dir, name, title)
    return out_dir
