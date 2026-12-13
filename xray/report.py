"""
SECTION — AUTOMATED CONSOLIDATED RESEARCH REPORT (Stage 2/15, Phase 16/20)
==============================================================================
Builds report content ONCE, as a list of (key, title, markdown_body)
sections, purely by READING the CSV/JSON/text files chest_xray_detection.py,
stage2_pipeline.py, run_full_experiment.py, and predict.py already wrote to
disk — never computing, estimating, or inventing a metric. A section whose
source file is missing prints "Not available — run <script>" instead of a
number or a zero.

From that one section list we render three kinds of output:
  - generate_report()        -> results/reports/research_report.md  (everything, one file)
  - generate_split_reports()  -> results/reports/{executive_summary,technical_report,
                                  experiment_report,clinical_interpretation,
                                  limitations,final_results}.md (Stage 15's required split)
  - generate_html_report()    -> results/reports/research_report.html (same content, styled)
"""
import datetime
import json
import os
import re

import pandas as pd

DISCLAIMER = (
    "**AI-ASSISTED / RESEARCH USE ONLY.** This report and every prediction it "
    "describes are research outputs from a student thesis project. Nothing "
    "here is a certified medical device, an autonomous diagnosis, or a "
    "substitute for radiologist/physician assessment."
)


def _read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_text(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _md_table(df: pd.DataFrame, float_cols=None, max_rows=None) -> str:
    if df is None or df.empty:
        return "_Not available._\n"
    d = df.copy()
    if max_rows:
        d = d.head(max_rows)
    if float_cols:
        for c in float_cols:
            if c in d.columns:
                d[c] = d[c].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    cols = list(d.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _missing(script: str) -> str:
    return f"_Not available — run `{script}` first._\n"


# ============================================================
# Section builders
# ============================================================
def _build_sections(results_dir: str):
    cfg = _read_json(os.path.join(results_dir, "config.json"))
    classification = _read_csv(os.path.join(results_dir, "tables", "classification_results.csv"))
    if classification is None:
        classification = _read_csv(os.path.join(results_dir, "model_comparison.csv"))
    stats = _read_csv(os.path.join(results_dir, "statistics", "statistical_comparisons.csv"))
    class_dist = _read_csv(os.path.join(results_dir, "dataset", "class_distribution.csv"))
    dataset_summary_txt = _read_text(os.path.join(results_dir, "dataset", "dataset_audit_summary.txt"))
    activation_summary = _read_csv(os.path.join(results_dir, "explainability", "quantitative_activation_summary.csv"))
    faithfulness_summary = _read_csv(os.path.join(results_dir, "explainability", "faithfulness_deletion_summary.csv"))
    calibration_json = _read_json(os.path.join(results_dir, "calibration", "temperature_scaling.json"))
    robustness = _read_csv(os.path.join(results_dir, "robustness", "robustness_analysis.csv"))
    env_txt = _read_text(os.path.join(results_dir, "environment.txt"))

    ablation_full_roi = _read_csv(os.path.join(results_dir, "ablation", "full_vs_roi_results.csv"))
    ablation_imbalance = _read_csv(os.path.join(results_dir, "ablation", "imbalance_ablation_results.csv"))
    ablation_gradcam = _read_csv(os.path.join(results_dir, "ablation", "gradcam_method_ablation_summary.csv"))
    ablation_family = _read_csv(os.path.join(results_dir, "ablation", "architecture_family_comparison.csv"))

    error_summaries = []
    ea_dir = os.path.join(results_dir, "error_analysis")
    if os.path.isdir(ea_dir):
        for name in sorted(os.listdir(ea_dir)):
            summary_path = os.path.join(ea_dir, name, "summary.txt")
            if os.path.exists(summary_path):
                error_summaries.append((name, _read_text(summary_path)))

    sections = []

    def add(key, title, body):
        sections.append((key, title, body))

    # 1. Executive summary
    if cfg:
        sel = cfg.get("final_model_selection", {})
        body = (
            f"- Dataset: {cfg.get('n_train', '?')} train / {cfg.get('n_val', '?')} val / "
            f"{cfg.get('n_test', '?')} test images across {len(cfg.get('class_names', []))} classes "
            f"({', '.join(cfg.get('class_names', []))}).\n"
            f"- Models trained: {', '.join(cfg.get('models', []))}.\n"
            f"- Primary selection metric: **{cfg.get('selection_metric', 'macro_f1')}**.\n"
            f"- Best individual model: **{sel.get('best_individual_model', '?')}**; "
            f"best ensemble: **{sel.get('best_ensemble', '?')}**; "
            f"best efficient model: **{sel.get('best_efficient_model', '?')}** "
            f"(median inference time threshold {sel.get('median_inference_time_ms', float('nan')):.2f} ms).\n"
        )
    else:
        body = _missing("chest_xray_detection.py")
    add("executive_summary", "Executive Summary", body)

    # 2. Dataset
    body = ""
    if dataset_summary_txt:
        body += "```\n" + dataset_summary_txt.strip() + "\n```\n"
    else:
        body += _missing("chest_xray_detection.py")
    if class_dist is not None:
        body += "\n**Class distribution by split:**\n\n" + _md_table(class_dist)
    add("dataset", "Dataset", body)

    # 3. Preprocessing
    add("preprocessing", "Data Preprocessing",
        "Standard preprocessing (Stage 1): resize 256x256, random-resized crop to 224, "
        "horizontal flip, rotation (+/-15 deg), color jitter, random grayscale, random "
        "histogram equalization, ImageNet normalization for training; resize 224 + "
        "ImageNet normalization only for validation/test (see xray/data.py). No "
        "transformation was applied that alters chest X-ray appearance beyond these "
        "standard, literature-common augmentations (Phase 3).\n")

    # 4. Segmentation methodology
    add("segmentation_methodology", "Lung Segmentation Methodology",
        "Inference-only anatomical segmentation via a pretrained PSPNet "
        "(`torchxrayvision.baseline_models.chestx_det.PSPNet`), trained on the "
        "independent, radiologist-annotated ChestX-Det dataset (Lian et al., 2021, "
        "IEEE TMI) — never fine-tuned, and never trained on this project's 4 disease "
        "labels. Full provenance/license/citation is documented in `xray/segmentation.py`. "
        "Because no ground-truth lung masks exist for this project's dataset, Dice/IoU/"
        "precision/recall against this data are **not computed and not reported** — this "
        "section covers qualitative, inference-only segmentation only. See "
        "`results/segmentation/` for example figures and `segmentation_cache/metadata.csv` "
        "for the per-image cache (Stage 9).\n")

    # 5. Classification methodology / architectures
    add("classification_methodology", "Classification Methodology & Architectures",
        "7 architectures with partial fine-tuning (last block/stage + classifier head "
        "trainable, ImageNet-pretrained otherwise): ResNet50, EfficientNet-B0, "
        "DenseNet121, ViT-B/16, ConvNeXt-Tiny, Swin-Tiny, EfficientNetV2-S. "
        "WeightedRandomSampler + class-weighted cross-entropy loss for class imbalance. "
        "See `xray/models.py` for the full registry, and Table 2 "
        "(`results/tables/publication/table2_architecture_characteristics`) for measured "
        "parameter counts and inference time.\n")

    # 6. Training protocol
    if cfg:
        body = (
            f"- Seed: {cfg.get('seed')}; image size: {cfg.get('image_size')}; "
            f"batch size: {cfg.get('batch_size')}; max epochs: {cfg.get('epochs')}; "
            f"patience: {cfg.get('patience')}; LR: {cfg.get('learning_rate')}; "
            f"weight decay: {cfg.get('weight_decay')}.\n"
            f"- Training duration (all models): {cfg.get('training_duration_sec', float('nan')):.1f} s.\n"
        )
        per_model_time = cfg.get("training_time_sec_per_model")
        if per_model_time:
            body += "\n**Per-model training time (s):**\n\n" + _md_table(
                pd.DataFrame([{"model": k, "seconds": v} for k, v in per_model_time.items()]))
        failures = cfg.get("failures")
        if failures:
            body += f"\n**Training/evaluation failures ({len(failures)}):** see " \
                    f"`results/training_failures.json` — Stage 26 failure-safety log.\n"
    else:
        body = _missing("chest_xray_detection.py")
    add("training_protocol", "Training Protocol", body)

    # 7. Classification results
    body = ("Primary selection metric is **Macro-F1**, not accuracy. Full one-vs-rest "
            "ROC-AUC/PR-AUC, calibration (ECE/Brier), and 95% bootstrap CIs per model are in "
            "`results/tables/classification_results.csv`.\n\n")
    if classification is not None:
        name_cols = {"Model", "model"}
        cols = [c for c in ["Model", "model", "accuracy", "macro_f1", "balanced_accuracy",
                             "mcc", "macro_roc_auc", "macro_pr_auc", "ece", "brier_score",
                             "inference_time_ms"] if c in classification.columns]
        has_metric_col = any(c not in name_cols for c in cols)
        if has_metric_col:
            body += _md_table(classification[cols], float_cols=[c for c in cols if c not in name_cols])
        else:
            body += _md_table(classification)
    else:
        body += _missing("chest_xray_detection.py")
    add("classification_results", "Classification Results", body)

    # 8. Ensemble results
    if classification is not None:
        name_col = "Model" if "Model" in classification.columns else classification.columns[0]
        ens = classification[classification[name_col].astype(str).str.contains("Ensemble", case=False, na=False)]
        body = _md_table(ens)
        if classification is not None and not ens.empty and "macro_f1" in classification.columns:
            best_ens_f1 = ens["macro_f1"].max()
            best_individual_f1 = classification[~classification[name_col].str.contains(
                "Ensemble", case=False, na=False)]["macro_f1"].max()
            verdict = "IMPROVES on" if best_ens_f1 > best_individual_f1 else "does NOT improve on"
            body += (f"\nBest ensemble Macro-F1 ({best_ens_f1:.4f}) {verdict} the best individual "
                     f"model's Macro-F1 ({best_individual_f1:.4f}) on the test set. Statistical "
                     f"significance of this difference (if any) is in the Statistical Significance "
                     f"section below — a numeric edge alone is not treated as a validated claim.\n")
    else:
        body = _missing("chest_xray_detection.py")
    add("ensemble_results", "Ensemble Results", body)

    # 9. Explainability
    body = ("Grad-CAM++ is the primary explainability method (Grad-CAM kept only for "
            "comparison). 'Activation extent' reports where the model's attention "
            "concentrates — it is NOT a measurement of infected lung area or clinical "
            "severity unless noted otherwise. See `results/explainability/` for panels.\n\n")
    if activation_summary is not None:
        body += "**Quantitative activation / lung-region analysis:**\n\n" + _md_table(
            activation_summary, float_cols=["mean_activation_pct", "median_activation_pct",
                                             "mean_lung_region_ratio"])
    else:
        body += _missing("stage2_pipeline.py or run_full_experiment.py --explain")
    if faithfulness_summary is not None:
        body += ("\n**Deletion-based faithfulness (Stage 12):** lower deletion-AUC means removing "
                  "the Grad-CAM++-highlighted region drops the predicted-class probability faster — "
                  "i.e. the explanation is more faithful to that model's own decision (not a lesion-"
                  "localization accuracy claim).\n\n" + _md_table(
                      faithfulness_summary, float_cols=["mean_deletion_auc", "std_deletion_auc"]))
    add("explainability", "Explainability — Grad-CAM++ & Lung-Region Activation", body)

    # 10. Calibration
    body = ""
    if classification is not None and "ece" in classification.columns:
        cols = [c for c in ["Model", "model", "ece", "brier_score"] if c in classification.columns]
        body += "**Before calibration (T=1, plain softmax), per model:**\n\n" + _md_table(
            classification[cols], float_cols=["ece", "brier_score"])
    else:
        body += _missing("chest_xray_detection.py")
    if calibration_json:
        body += (f"\n**Temperature scaling (fit on validation logits only, evaluated on the "
                  f"untouched test set):**\n\n- Model: {calibration_json.get('model')}\n"
                  f"- Fitted temperature: {calibration_json.get('temperature'):.4f}\n"
                  f"- ECE before -> after: {calibration_json.get('ece_before'):.4f} -> "
                  f"{calibration_json.get('ece_after'):.4f}\n"
                  f"- Brier before -> after: {calibration_json.get('brier_before'):.4f} -> "
                  f"{calibration_json.get('brier_after'):.4f}\n")
    else:
        body += "\n" + _missing("run_full_experiment.py --evaluate (temperature scaling)")
    add("calibration", "Calibration / Reliability", body)

    # 11. Statistical significance
    if stats is not None:
        cols = [c for c in ["model_a", "model_b", "macro_f1_a", "macro_f1_b",
                             "mcnemar_p_raw", "mcnemar_p_holm_corrected",
                             "bootstrap_diff", "bootstrap_p_raw",
                             "test_type", "class", "delong_p_raw"] if c in stats.columns]
        body = _md_table(stats[cols] if cols else stats, max_rows=30)
        if len(stats) > 30:
            body += (f"\n_...and {len(stats) - 30} more rows in "
                      f"`results/statistics/statistical_comparisons.csv`._\n")
        body += ("\nSee `results/tables/publication/table7_statistical_comparisons` for the "
                  "same data reshaped into Model A / Model B / Metric / Difference / 95% CI / "
                  "p-value / Adjusted p-value / Significant? form.\n")
    else:
        body = _missing("chest_xray_detection.py")
    add("statistical_significance", "Statistical Significance", body)

    # 12. Ablation studies
    body = ""
    if ablation_full_roi is not None:
        body += "**A. Full X-ray vs. Lung-ROI:**\n\n" + _md_table(ablation_full_roi, float_cols=[
            "accuracy", "macro_f1", "balanced_accuracy", "mcc",
            "macro_roc_auc", "macro_pr_auc", "macro_f1_ci_lower", "macro_f1_ci_upper"])
    else:
        body += "**A. Full X-ray vs. Lung-ROI:** " + _missing("run_full_experiment.py --ablation")
    if ablation_imbalance is not None:
        body += "\n**B. Imbalance-handling strategy:**\n\n" + _md_table(
            ablation_imbalance, float_cols=["accuracy", "macro_f1", "balanced_accuracy"])
    if ablation_gradcam is not None:
        body += "\n**C. Grad-CAM vs. Grad-CAM++ (mean activation extent):**\n\n" + _md_table(ablation_gradcam)
    if ablation_family is not None:
        body += "\n**D. Architecture family (conventional CNN / modern CNN / transformer):**\n\n" \
            + _md_table(ablation_family)
    add("ablation", "Ablation Studies", body)

    # 13. Error analysis
    if error_summaries:
        body = "".join(f"### {name}\n```\n{text.strip()}\n```\n" for name, text in error_summaries)
    else:
        body = _missing("stage2_pipeline.py or run_full_experiment.py --explain")
    add("error_analysis", "Error Analysis", body)

    # 14. Robustness (optional)
    if robustness is not None:
        add("robustness", "Robustness Analysis",
            "Performance under mild, medically plausible perturbations (brightness/contrast "
            "shift, sensor noise, JPEG compression) vs. the same clean test images "
            "(config.ROBUSTNESS_ENABLED):\n\n" + _md_table(
                robustness, float_cols=["accuracy", "macro_f1", "balanced_accuracy", "macro_f1_delta"]))

    # 15. Computational efficiency
    if classification is not None and "inference_time_ms" in classification.columns:
        name_col = "Model" if "Model" in classification.columns else "model"
        cols = [c for c in [name_col, "inference_time_ms", "n_params", "n_trainable_params"]
                if c in classification.columns]
        body = _md_table(classification[cols], float_cols=["inference_time_ms"])
    else:
        body = _missing("chest_xray_detection.py")
    add("computational_efficiency", "Computational Efficiency", body)

    # 16. Clinical interpretation
    add("clinical_interpretation", "Clinical Interpretation",
        "None of the outputs in this report (predictions, activation extent, lung "
        "segmentation) constitute a clinical finding. No specific radiological findings "
        "(e.g. pleural effusion, consolidation, cavitation, cardiomegaly) are claimed "
        "anywhere in this framework — the models classify into the 4 trained categories "
        "only. Every prediction should be reviewed by a qualified radiologist/physician "
        "before any clinical use is even considered. See `predict.py`'s AI-assisted report "
        "output for the per-prediction disclaimer shown alongside every inference.\n\n"
        + DISCLAIMER + "\n")

    # 17. Limitations
    lims = [
        "No ground-truth lung segmentation masks exist for this dataset — segmentation "
        "quality is qualitative/inference-only, not validated with Dice/IoU on this data.",
        "No lesion or disease-severity ground truth exists — 'activation extent' is model "
        "attention, not a measured clinical quantity.",
        "Patient-level train/val/test leakage cannot be reliably verified — no explicit "
        "patient-ID metadata exists; see `results/dataset/dataset_audit_summary.txt`.",
        "The validation split is small relative to train/test in the original dataset "
        "layout, making early-stopping/checkpoint/ensemble-weight decisions higher-variance "
        "than the test-set numbers alone suggest.",
        "The Lung-ROI, imbalance-strategy, and Grad-CAM-method ablations, by design "
        "(Phase 15), cover a small subset of architectures/samples, not the full matrix.",
        "Deletion-based faithfulness and robustness analyses are optional, sample-limited "
        "diagnostics, not exhaustive certifications of explanation quality or model safety.",
    ]
    add("limitations", "Limitations", "\n".join(f"- {l}" for l in lims) + "\n")

    # 18. Reproducibility
    add("reproducibility", "Reproducibility",
        ("```\n" + env_txt.strip() + "\n```\n") if env_txt else _missing("chest_xray_detection.py"))

    # 19. Final conclusions
    if cfg:
        sel = cfg.get("final_model_selection", {})
        body = (
            f"Per the decision framework in Phase 21 (Macro-F1 primary; balanced accuracy, "
            f"sensitivity/specificity, ROC-AUC/PR-AUC, calibration, and inference efficiency "
            f"secondary): **best individual model = {sel.get('best_individual_model', '?')}**, "
            f"**best ensemble = {sel.get('best_ensemble', '?')}**, "
            f"**best efficient model = {sel.get('best_efficient_model', '?')}**. "
            f"These are read directly from `results/config.json`, produced by the actual "
            f"run — see Executive Summary and Classification Results above. The single "
            f"authoritative copy of every result table is under `results/final/`.\n"
        )
    else:
        body = _missing("chest_xray_detection.py")
    add("final_conclusions", "Final Conclusions", body)

    return sections


def _render_markdown(sections, title, intro):
    lines = [f"# {title}\n", intro + "\n", DISCLAIMER + "\n"]
    for _, sec_title, body in sections:
        lines.append(f"\n## {sec_title}\n")
        lines.append(body)
    return "\n".join(lines)


def generate_report(results_dir: str = "results", out_path: str = None) -> str:
    """Everything, in one file (backward-compatible with Stage 2)."""
    out_path = out_path or os.path.join(results_dir, "reports", "research_report.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sections = _build_sections(results_dir)
    intro = (f"_Generated {datetime.datetime.now().isoformat(timespec='seconds')} from files "
             f"under `{results_dir}/`. Every number below is read directly from those files; "
             f"nothing is invented._")
    text = _render_markdown(sections, "Chest X-Ray Disease Detection — Consolidated Research Report", intro)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return out_path


# Stage 15's required split — which sections go in which file.
_SPLIT_GROUPS = {
    "executive_summary": (["executive_summary", "final_conclusions"],
                           "Executive Summary"),
    "technical_report": (["dataset", "preprocessing", "segmentation_methodology",
                           "classification_methodology", "training_protocol"],
                          "Technical Report"),
    "experiment_report": (["classification_results", "ensemble_results", "explainability",
                            "calibration", "statistical_significance", "ablation",
                            "error_analysis", "robustness", "computational_efficiency"],
                           "Experiment Report"),
    "clinical_interpretation": (["clinical_interpretation"], "Clinical Interpretation"),
    "limitations": (["limitations"], "Limitations"),
    "final_results": (["final_conclusions", "reproducibility"], "Final Results"),
}


def generate_split_reports(results_dir: str = "results", out_dir: str = None) -> dict:
    out_dir = out_dir or os.path.join(results_dir, "reports")
    os.makedirs(out_dir, exist_ok=True)
    sections = _build_sections(results_dir)
    by_key = {key: (title, body) for key, title, body in sections}

    written = {}
    for fname, (keys, title) in _SPLIT_GROUPS.items():
        path = os.path.join(out_dir, f"{fname}.md")
        picked = [(k, *by_key[k]) for k in keys if k in by_key]
        intro = f"_Part of the consolidated research report — see `research_report.md` for everything together._"
        text = _render_markdown(picked, title, intro)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        written[fname] = path
    return written


def _markdown_to_html_fragment(md_text: str) -> str:
    """Minimal, dependency-free Markdown->HTML for the patterns this module
    actually generates (headings, **bold**, `code`, pipe tables, fenced code
    blocks, bullet lists) — not a general-purpose parser."""
    import html as _html

    lines = md_text.split("\n")
    out, i, in_code, in_table = [], 0, False, False
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            if not in_code:
                out.append("<pre><code>")
                in_code = True
            else:
                out.append("</code></pre>")
                in_code = False
            i += 1
            continue
        if in_code:
            out.append(_html.escape(line))
            i += 1
            continue
        if line.startswith("### "):
            out.append(f"<h4>{_html.escape(line[4:])}</h4>")
        elif line.startswith("## "):
            out.append(f"<h3>{_html.escape(line[3:])}</h3>")
        elif line.startswith("# "):
            out.append(f"<h2>{_html.escape(line[2:])}</h2>")
        elif line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r"-+", c) for c in cells):
                i += 1
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                out.append("<table><thead><tr>" +
                            "".join(f"<th>{_html.escape(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in cells) + "</tr>")
        else:
            if in_table:
                out.append("</tbody></table>")
                in_table = False
            stripped = line.strip()
            if stripped.startswith("- "):
                out.append(f"<li>{_html.escape(stripped[2:])}</li>")
            elif stripped:
                escaped = _html.escape(stripped)
                escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
                escaped = re.sub(r"`(.+?)`", r"<code>\1</code>", escaped)
                out.append(f"<p>{escaped}</p>")
        i += 1
    if in_table:
        out.append("</tbody></table>")
    if in_code:
        out.append("</code></pre>")
    return "\n".join(out)


_HTML_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8">
<title>{title}</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; max-width: 960px;
        margin: 2rem auto; padding: 0 1rem; color: #1f2328; line-height: 1.6; }}
h2 {{ border-bottom: 2px solid #d0d7de; padding-bottom: 0.3rem; margin-top: 2.5rem; }}
h3 {{ margin-top: 1.5rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.85rem; overflow-x: auto; display: block; }}
th, td {{ border: 1px solid #d0d7de; padding: 0.4rem 0.6rem; text-align: left; }}
th {{ background: #f6f8fa; }}
code {{ background: #f6f8fa; padding: 0.1rem 0.3rem; border-radius: 3px; }}
pre {{ background: #f6f8fa; padding: 1rem; overflow-x: auto; border-radius: 6px; }}
.disclaimer {{ background: #fff8c5; border: 1px solid #d4a72c; padding: 0.75rem 1rem;
               border-radius: 6px; margin: 1rem 0; }}
</style></head>
<body>
<h1>{title}</h1>
<p><em>{intro}</em></p>
<div class="disclaimer">{disclaimer}</div>
{body}
</body></html>
"""


def generate_html_report(results_dir: str = "results", out_path: str = None) -> str:
    out_path = out_path or os.path.join(results_dir, "reports", "research_report.html")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sections = _build_sections(results_dir)

    body_html = []
    for _, title, body in sections:
        body_html.append(f"<h2>{title}</h2>")
        body_html.append(_markdown_to_html_fragment(body))

    intro = (f"Generated {datetime.datetime.now().isoformat(timespec='seconds')} from files "
             f"under {results_dir}/. Every number is read directly from those files; nothing is invented.")
    html = _HTML_TEMPLATE.format(
        title="Chest X-Ray Disease Detection — Research Report",
        intro=intro, disclaimer=_markdown_to_html_fragment(DISCLAIMER),
        body="\n".join(body_html),
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path
