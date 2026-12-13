"""
SECTION — RESULT MANAGEMENT & REPRODUCIBILITY (Phase 18/19)
==============================================================
Organized result-folder layout plus config.json / environment.txt snapshots.

Backward-compatibility note: predict.py and HuggingfaceDeploy/app.py read
results/ensemble_weights.csv, results/model_comparison.csv, and write
results/medical_report.csv at the flat top-level path. Those stay exactly
where they were. Everything new (per-model figures, calibration, statistics,
per-category tables) goes under the nested Phase-19 folders below.
"""
import datetime
import json
import os
import platform
import sys

import pandas as pd
import torch

STAGE1_SUBDIRS = [
    "dataset",
    "classification",
    "ensembles",
    "explainability",
    "calibration",
    "statistics",
    "figures",
    "tables",
]
# Populated by stage2_pipeline.py (segmentation examples, the Full-vs-ROI
# ablation, error analysis, and the final consolidated report). Created here
# too so chest_xray_detection.py alone still leaves a complete, browsable
# results/ tree even before Stage 2 has been run.
STAGE2_SUBDIRS = ["segmentation", "ablation", "error_analysis", "reports", "robustness"]
_ALL_SUBDIRS = STAGE1_SUBDIRS + STAGE2_SUBDIRS


def make_results_dirs(base: str = "results"):
    for sub in _ALL_SUBDIRS:
        os.makedirs(os.path.join(base, sub), exist_ok=True)
        # Clean up the pre-Stage-2 "not implemented yet" marker if an earlier
        # Stage 1 run left one behind — these folders are real now.
        stale_marker = os.path.join(base, sub, "NOT_YET_IMPLEMENTED.txt")
        if os.path.exists(stale_marker):
            os.remove(stale_marker)
    return {sub: os.path.join(base, sub) for sub in _ALL_SUBDIRS}


def _collect_environment_info() -> dict:
    info = {
        "timestamp": datetime.datetime.now().isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "pytorch_version": torch.__version__,
    }
    try:
        import psutil
        info["ram_gb_total"] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
        info["cpu_count_logical"] = psutil.cpu_count(logical=True)
    except ImportError:
        info["ram_gb_total"] = "not available (pip install psutil for this field)"
        info["cpu_count_logical"] = os.cpu_count()

    for pkg in ("torchvision", "timm", "torchxrayvision", "sklearn", "cv2", "pandas", "numpy"):
        try:
            mod = __import__(pkg)
            info[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            info[f"{pkg}_version"] = "not installed"

    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def save_environment_txt(path: str):
    info = _collect_environment_info()
    label_map = {
        "timestamp": "Timestamp", "python_version": "Python", "platform": "Platform",
        "cpu": "CPU", "cpu_count_logical": "CPU cores (logical)", "ram_gb_total": "RAM (GB)",
        "pytorch_version": "PyTorch", "torchvision_version": "torchvision",
        "timm_version": "timm", "torchxrayvision_version": "torchxrayvision",
        "sklearn_version": "scikit-learn", "cv2_version": "opencv", "pandas_version": "pandas",
        "numpy_version": "numpy", "cuda_available": "CUDA available", "cuda_version": "CUDA version",
        "gpu_name": "GPU", "gpu_memory_gb": "GPU memory (GB)",
    }
    lines = [f"{label_map.get(k, k):<20}: {v}" for k, v in info.items() if k in label_map]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_experiment_manifest(config_dict: dict, results_dir: str, path: str = None) -> dict:
    """Stage 19 — one JSON tying environment + configuration + whatever
    checkpoints/result files actually exist on disk into a single
    reproducibility record. Existence is checked, never assumed."""
    path = path or os.path.join(results_dir, "experiment_manifest.json")
    models_dir = config_dict.get("models_dir", "models")

    checkpoints = []
    if os.path.isdir(models_dir):
        for root, _, files in os.walk(models_dir):
            for fname in files:
                if fname.endswith(".pth"):
                    fpath = os.path.join(root, fname)
                    checkpoints.append({
                        "path": fpath,
                        "size_mb": round(os.path.getsize(fpath) / (1024 ** 2), 2),
                    })

    result_files = []
    if os.path.isdir(results_dir):
        for root, _, files in os.walk(results_dir):
            for fname in files:
                if fname.endswith((".csv", ".json")):
                    result_files.append(os.path.relpath(os.path.join(root, fname), results_dir))

    manifest = {
        "environment": _collect_environment_info(),
        "configuration": config_dict,
        "checkpoints": checkpoints,
        "result_files": sorted(result_files),
    }

    def _default(o):
        try:
            return str(o)
        except Exception:
            return repr(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=_default)
    return manifest


def save_config_json(config_dict: dict, path: str):
    def _default(o):
        try:
            return str(o)
        except Exception:
            return repr(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, default=_default)


def save_split_provenance(base_path: str, splits: dict, class_names: list, audit_summary: dict,
                         out_dir: str = None, extra: dict = None) -> dict:
    """Persist a compact provenance record for the exact dataset split used in the run.

    This is intentionally strict about train/val leakage and explicit about any
    remaining test-side duplicates so the final manuscript can state exactly what
    was and was not used for primary evaluation.
    """
    out_dir = out_dir or os.path.join(base_path, "results", "dataset")
    os.makedirs(out_dir, exist_ok=True)

    risk_counts = int(audit_summary.get("cross_split_overlap_count", 0) or 0)
    duplicate_count = int(audit_summary.get("n_near_duplicate_images", 0) or 0)
    if risk_counts > 0:
        publication_state = "BLOCKED_FOR_PRIMARY_RESULTS"
        recommendation = "Resolve train/val patient or filename leakage before any primary-model claims."
    elif duplicate_count > 0:
        publication_state = "ALLOWED_WITH_TEST_ONLY_DUPLICATE_DISCLOSURE"
        recommendation = (
            "The split is safe for training, but exact/near duplicates remain in the test set and "
            "must be disclosed explicitly in the manuscript and reported as a secondary analysis."
        )
    else:
        publication_state = "READY_FOR_PRIMARY_RESULTS"
        recommendation = "No train/val leakage or duplicate contamination detected in the audited split."

    provenance = {
        "base_path": base_path,
        "dataset_splits": {k: v for k, v in splits.items()},
        "class_names": class_names,
        "audit_summary": audit_summary,
        "publication_status": publication_state,
        "recommendation": recommendation,
        "train_val_overlap_count": risk_counts,
        "near_duplicate_count": duplicate_count,
    }
    if extra:
        provenance.update(extra)

    path = os.path.join(out_dir, "split_provenance.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, default=str)
    return provenance


def save_classification_results_csv(all_results: dict, out_path: str):
    """all_results[name] = {'metrics': {...}, 'macro_f1_ci': (mean, lo, hi),
    'inference_time': float, 'n_params': int, 'n_trainable_params': int}"""
    rows = []
    for name, r in all_results.items():
        row = {"Model": name}
        row.update(r["metrics"])
        if "macro_f1_ci" in r:
            mean, lo, hi = r["macro_f1_ci"]
            row["macro_f1_ci_lower"] = lo
            row["macro_f1_ci_upper"] = hi
        for k in ("inference_time_ms", "n_params", "n_trainable_params", "ece", "brier_score"):
            if k in r:
                row[k] = r[k]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def save_statistical_comparisons_csv(comparisons: list, out_path: str):
    """comparisons: list of dicts, each describing one pairwise test result."""
    df = pd.DataFrame(comparisons)
    df.to_csv(out_path, index=False)
    return df


# ============================================================
# Final results registry (Stage 20) — one authoritative copy of every
# result table, so no two parts of the project can show conflicting numbers.
# Every file here is a COPY of an existing source file (never recomputed),
# so "authoritative" means "the single place to look," not "a second
# source of truth that could drift from the first."
# ============================================================
_FINAL_REGISTRY_SOURCES = {
    "model_comparison.csv": "model_comparison.csv",
    "statistical_comparison.csv": os.path.join("statistics", "statistical_comparisons.csv"),
    "calibration.csv": os.path.join("tables", "publication", "table6_calibration.csv"),
    "segmentation.csv": os.path.join("segmentation_cache", "metadata.csv"),
    "ensemble.csv": "ensemble_weights.csv",
    "error_analysis.csv": os.path.join("tables", "publication", "table11_error_analysis.csv"),
    "ablation.csv": os.path.join("tables", "publication", "table9_ablation_study.csv"),
}


def build_final_registry(results_dir: str = "results", segmentation_cache_dir: str = None) -> dict:
    """Copies whichever of the above source files actually exist into
    results/final/, plus one multi-sheet Excel workbook combining all of
    them. Missing sources are skipped and reported, not fabricated."""
    import shutil

    final_dir = os.path.join(results_dir, "final")
    os.makedirs(final_dir, exist_ok=True)

    copied, missing = {}, []
    for dest_name, rel_src in _FINAL_REGISTRY_SOURCES.items():
        if dest_name == "segmentation.csv" and segmentation_cache_dir:
            src_path = os.path.join(segmentation_cache_dir, "metadata.csv")
        else:
            src_path = os.path.join(results_dir, rel_src)
        if os.path.exists(src_path):
            dst_path = os.path.join(final_dir, dest_name)
            shutil.copyfile(src_path, dst_path)
            copied[dest_name] = dst_path
        else:
            missing.append(dest_name)

    workbook_path = os.path.join(final_dir, "model_comparison.xlsx")
    try:
        with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
            for dest_name, dst_path in copied.items():
                try:
                    df = pd.read_csv(dst_path)
                    sheet = dest_name.replace(".csv", "")[:31]  # Excel sheet-name limit
                    df.to_excel(writer, sheet_name=sheet, index=False)
                except Exception:
                    continue
    except ImportError:
        workbook_path = None
        print("  Final registry: Excel workbook skipped (`pip install openpyxl` to enable)")

    manifest = os.path.join(results_dir, "experiment_manifest.json")
    if os.path.exists(manifest):
        shutil.copyfile(manifest, os.path.join(final_dir, "experiment_manifest.json"))
        copied["experiment_manifest.json"] = os.path.join(final_dir, "experiment_manifest.json")

    with open(os.path.join(final_dir, "REGISTRY_MANIFEST.txt"), "w", encoding="utf-8") as f:
        f.write("Final results registry — authoritative copies (never recomputed here).\n\n")
        f.write("Present:\n")
        for name in copied:
            f.write(f"  - {name}\n")
        if missing:
            f.write("\nNot available (source not generated yet):\n")
            for name in missing:
                f.write(f"  - {name}\n")

    print(f"  Final registry: {len(copied)} file(s) present, {len(missing)} not available -> {final_dir}")
    return {"final_dir": final_dir, "copied": copied, "missing": missing, "workbook": workbook_path}
