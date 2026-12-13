"""
SECTION — FULL X-RAY vs LUNG-ROI ABLATION (Stage 2, Phase 3/15)
====================================================================
A fair, compact ablation: same architecture(s), same training protocol
(seed, epochs, optimizer, scheduler, early stopping, class-imbalance
handling) as Stage 1 — the ONLY thing that differs between the two arms is
whether the classifier sees the full X-ray or a lung-ROI crop produced by
the Stage 2 segmentation model (xray.segmentation).

Kept intentionally small (Phase 15: "do not run unnecessary combinations
that create a huge experiment matrix") — by default this ablates only the
best-performing individual model from Stage 1's own results (or ResNet50 if
no prior results exist), not all 7 architectures. Pass more `model_keys` to
`run_full_vs_roi_ablation` if you want a broader comparison.

The "Full X-ray" arm REUSES the already-trained Stage 1 checkpoint whenever
one exists (models/best_<key>.pth) instead of retraining — same weights,
same everything, so it's not just "fair," it's literally the same model.
The "Lung-ROI" arm is always trained fresh, since no such checkpoint exists yet.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from xray import config
from xray import segmentation as lung_seg
from xray.data import build_imbalance_handling, load_datasets
from xray.gradcam import calculate_activation_extent, compute_cam
from xray.metrics import bootstrap_ci, compute_full_metrics
from xray.models import build_model, checkpoint_path
from xray.train import predict_dataset, train_model

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def pick_default_ablation_model(results_csv_candidates=None) -> str:
    """Best individual model by Macro-F1 from a prior Stage 1 run, or
    ResNet50 if no results are available yet (never fabricated — falls back
    to a fixed, documented default rather than guessing a number)."""
    candidates = results_csv_candidates or [
        os.path.join(config.RESULTS_DIR, "tables", "classification_results.csv"),
        os.path.join(config.RESULTS_DIR, "model_comparison.csv"),
    ]
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
            score_col = "macro_f1" if "macro_f1" in df.columns else (
                "Macro_F1" if "Macro_F1" in df.columns else None)
            name_col = "Model" if "Model" in df.columns else df.columns[0]
            if score_col is None:
                continue
            individual = df[~df[name_col].astype(str).str.contains("Ensemble", case=False, na=False)]
            if individual.empty:
                continue
            best = individual.loc[individual[score_col].idxmax(), name_col]
            if best in config.ALL_MODEL_KEYS:
                return best
        except Exception:
            continue
    return "ResNet50"


def precompute_lung_roi_dataset(source_splits: dict, target_root: str, class_names, force: bool = False):
    """Mirrors source_splits' class-folder structure under target_root,
    replacing each image with its lung-ROI bounding-box crop. Segmentation
    failures fall back to the ORIGINAL image for that one file (logged, never
    dropped) so both arms train/evaluate on the identical sample count."""
    if not lung_seg.is_available():
        raise RuntimeError(
            "torchxrayvision is not installed — install it (`pip install torchxrayvision`) "
            "before running the Lung-ROI ablation. This is an optional Stage 2 dependency; "
            "Stage 1 does not require it."
        )

    fallback_log = []
    n_processed, n_skipped_existing = 0, 0
    for split_name, split_path in source_splits.items():
        for cls in class_names:
            src_dir = os.path.join(split_path, cls)
            if not os.path.isdir(src_dir):
                continue
            dst_dir = os.path.join(target_root, split_name, cls)
            os.makedirs(dst_dir, exist_ok=True)
            for fname in os.listdir(src_dir):
                if not fname.lower().endswith(IMG_EXTENSIONS):
                    continue
                dst_path = os.path.join(dst_dir, fname)
                if os.path.exists(dst_path) and not force:
                    n_skipped_existing += 1
                    continue
                src_path = os.path.join(src_dir, fname)
                img_np = np.array(Image.open(src_path).convert("RGB"))
                seg = lung_seg.segment_lungs(img_np, working_shape=img_np.shape[:2])
                if seg["success"] and seg["bbox"] is not None:
                    roi = lung_seg.lung_roi_crop(img_np, seg["bbox"])
                else:
                    roi = img_np
                    fallback_log.append({"split": split_name, "class": cls, "file": fname,
                                          "reason": seg.get("error") or "no lung region detected"})
                Image.fromarray(roi).save(dst_path)
                n_processed += 1

    if fallback_log:
        pd.DataFrame(fallback_log).to_csv(os.path.join(target_root, "roi_fallback_log.csv"), index=False)
    print(f"  Lung-ROI precompute: {n_processed} images processed, {n_skipped_existing} already cached, "
          f"{len(fallback_log)} fell back to the full image (see roi_fallback_log.csv).")
    return fallback_log


def run_full_vs_roi_ablation(model_keys, device=None, roi_base_path=None, max_epochs=None):
    device = device or config.DEVICE
    roi_base_path = roi_base_path or (config.BASE_PATH.rstrip("\\/") + "_lung_roi")

    full_train, full_val, full_test = load_datasets(config.TRAIN_PATH, config.VAL_PATH, config.TEST_PATH)
    class_names = full_train.classes

    print(f"Precomputing Lung-ROI dataset copy at: {roi_base_path}")
    print("(cached — only re-processes images that don't already have an ROI crop)")
    precompute_lung_roi_dataset(
        {"train": config.TRAIN_PATH, "val": config.VAL_PATH, "test": config.TEST_PATH},
        roi_base_path, class_names,
    )
    roi_train, roi_val, roi_test = load_datasets(
        os.path.join(roi_base_path, "train"), os.path.join(roi_base_path, "val"),
        os.path.join(roi_base_path, "test"),
    )

    pin = device.type == "cuda"
    results_rows = []
    per_condition_predictions = {}

    datasets_by_condition = {
        "Full X-ray": (full_train, full_val, full_test, config.MODELS_DIR),
        "Lung-ROI": (roi_train, roi_val, roi_test, os.path.join(config.MODELS_DIR, "lung_roi")),
    }

    for key in model_keys:
        for condition, (train_d, val_d, test_d, ckpt_dir) in datasets_by_condition.items():
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, f"best_{key.lower()}.pth") if condition == "Lung-ROI" \
                else checkpoint_path(key, ckpt_dir)
            reused_stage1_checkpoint = False

            if condition == "Full X-ray" and os.path.exists(ckpt_path):
                print(f"  [{key} | {condition}] reusing Stage 1 checkpoint -> {ckpt_path}")
                model = build_model(key, len(class_names), pretrained=False)
                model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
                model = model.to(device)
                reused_stage1_checkpoint = True
            else:
                print(f"  [{key} | {condition}] training fresh -> {ckpt_path}")
                config.set_seed()  # identical seed for both arms
                sampler, class_weights, _ = build_imbalance_handling(train_d, device)
                criterion = nn.CrossEntropyLoss(weight=class_weights)
                train_loader = DataLoader(train_d, batch_size=config.BATCH_SIZE, sampler=sampler,
                                           num_workers=config.NUM_WORKERS, pin_memory=pin)
                val_loader = DataLoader(val_d, batch_size=config.BATCH_SIZE, shuffle=False,
                                         num_workers=config.NUM_WORKERS, pin_memory=pin)
                model = build_model(key, len(class_names))
                model, _ = train_model(model, f"{key}_{condition.replace(' ', '')}", train_loader, val_loader,
                                        criterion, ckpt_path, device, epochs=max_epochs or config.EPOCHS)

            test_loader = DataLoader(test_d, batch_size=config.BATCH_SIZE, shuffle=False,
                                      num_workers=config.NUM_WORKERS, pin_memory=pin)
            y_true, y_pred, y_prob = predict_dataset(model, test_loader, device)
            metrics = compute_full_metrics(y_true, y_pred, y_prob, class_names)
            mean_f1, lo, hi = bootstrap_ci(y_true, y_pred, n_iterations=config.N_BOOTSTRAP, ci=config.CI_LEVEL)

            results_rows.append({
                "model": key, "condition": condition,
                "reused_stage1_checkpoint": reused_stage1_checkpoint,
                "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"], "mcc": metrics["mcc"],
                "macro_roc_auc": metrics["macro_roc_auc"], "macro_pr_auc": metrics["macro_pr_auc"],
                "macro_f1_ci_lower": lo, "macro_f1_ci_upper": hi,
            })
            per_condition_predictions[(key, condition)] = {
                "labels": y_true, "predictions": y_pred, "probabilities": y_prob,
            }

    return pd.DataFrame(results_rows), per_condition_predictions, class_names


# ============================================================
# Ablation B — imbalance-handling strategy (Stage 10)
# baseline (no reweighting) vs class-weighted loss only vs
# sampler + class-weighted loss (Stage 1's default combination).
# ============================================================
def run_imbalance_ablation(model_key=None, device=None, max_epochs=None):
    device = device or config.DEVICE
    model_key = model_key or pick_default_ablation_model()

    train_data, val_data, test_data = load_datasets(config.TRAIN_PATH, config.VAL_PATH, config.TEST_PATH)
    class_names = train_data.classes
    counts_arr = np.bincount(train_data.targets)
    class_weights_balanced = torch.FloatTensor(
        (1.0 / counts_arr) / (1.0 / counts_arr).sum()
    ).to(device)

    pin = device.type == "cuda"
    ckpt_dir = os.path.join(config.MODELS_DIR, "ablation_imbalance")
    os.makedirs(ckpt_dir, exist_ok=True)

    results_rows = []
    for strategy_name in config.ABLATION_IMBALANCE_STRATEGIES:
        print(f"  [{model_key} | imbalance={strategy_name}] training...")
        config.set_seed()

        if strategy_name == "sampler_and_weighted":
            sampler, class_weights, _ = build_imbalance_handling(train_data, device)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        elif strategy_name == "class_weighted":
            sampler, criterion = None, nn.CrossEntropyLoss(weight=class_weights_balanced)
        else:  # "baseline" — no reweighting at all
            sampler, criterion = None, nn.CrossEntropyLoss()

        if sampler is not None:
            train_loader = DataLoader(train_data, batch_size=config.BATCH_SIZE, sampler=sampler,
                                       num_workers=config.NUM_WORKERS, pin_memory=pin)
        else:
            train_loader = DataLoader(train_data, batch_size=config.BATCH_SIZE, shuffle=True,
                                       num_workers=config.NUM_WORKERS, pin_memory=pin)
        val_loader = DataLoader(val_data, batch_size=config.BATCH_SIZE, shuffle=False,
                                 num_workers=config.NUM_WORKERS, pin_memory=pin)
        test_loader = DataLoader(test_data, batch_size=config.BATCH_SIZE, shuffle=False,
                                  num_workers=config.NUM_WORKERS, pin_memory=pin)

        model = build_model(model_key, len(class_names))
        ckpt_path = os.path.join(ckpt_dir, f"best_{model_key.lower()}_{strategy_name}.pth")
        model, _ = train_model(model, f"{model_key}_{strategy_name}", train_loader, val_loader,
                                criterion, ckpt_path, device, epochs=max_epochs or config.EPOCHS)

        y_true, y_pred, y_prob = predict_dataset(model, test_loader, device)
        metrics = compute_full_metrics(y_true, y_pred, y_prob, class_names)
        mean_f1, lo, hi = bootstrap_ci(y_true, y_pred, n_iterations=config.N_BOOTSTRAP, ci=config.CI_LEVEL)

        results_rows.append({
            "model": model_key, "imbalance_strategy": strategy_name,
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1_ci_lower": lo, "macro_f1_ci_upper": hi,
        })

    return pd.DataFrame(results_rows)


# ============================================================
# Ablation C — Grad-CAM vs Grad-CAM++ (Stage 10)
# Quantitative comparison of activation extent between the two CAM methods,
# same models/images, so the difference is attributable to the method alone.
# ============================================================
def run_gradcam_method_ablation(models_dict, test_dataset, class_names, device, n_samples=50, seed=42):
    from PIL import Image

    rng = np.random.RandomState(seed)
    n = min(n_samples, len(test_dataset))
    indices = rng.choice(len(test_dataset), n, replace=False)

    rows = []
    for idx in indices:
        img_tensor, _ = test_dataset[idx]
        raw_path = test_dataset.imgs[idx][0]
        raw_img_np = np.array(
            Image.open(raw_path).convert("RGB").resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
        ) / 255.0
        input_tensor = img_tensor.unsqueeze(0).to(device)

        for model_key, model in models_dict.items():
            hm_plain = compute_cam(model, model_key, input_tensor, method="gradcam")
            hm_pp = compute_cam(model, model_key, input_tensor, method="gradcam++")
            act_plain = calculate_activation_extent(hm_plain, raw_img_np)
            act_pp = calculate_activation_extent(hm_pp, raw_img_np)
            rows.append({
                "sample_index": int(idx), "model": model_key,
                "gradcam_activation_pct": act_plain["activation_pct"],
                "gradcampp_activation_pct": act_pp["activation_pct"],
            })

    df = pd.DataFrame(rows)
    summary = df.groupby("model")[["gradcam_activation_pct", "gradcampp_activation_pct"]] \
        .agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(c).strip("_") for c in summary.columns.to_flat_index()]
    return df, summary


# ============================================================
# Ablation D — architecture family comparison (Stage 10)
# Pure analysis of ALREADY-trained Stage 1 results (no new training) —
# groups the 7 architectures into conventional CNN / modern CNN / transformer.
# ============================================================
ARCHITECTURE_FAMILY = {
    "ResNet50": "Conventional CNN",
    "DenseNet": "Conventional CNN",
    "EfficientNet": "Modern CNN",
    "ConvNeXt": "Modern CNN",
    "EfficientNetV2": "Modern CNN",
    "ViT": "Transformer",
    "Swin": "Transformer",
}


def analyze_architecture_family(classification_results: pd.DataFrame,
                                 name_col: str = "Model", score_col: str = "macro_f1") -> pd.DataFrame:
    df = classification_results.copy()
    df = df[df[name_col].isin(ARCHITECTURE_FAMILY.keys())]
    if df.empty or score_col not in df.columns:
        return pd.DataFrame(columns=["family", "n_models", f"mean_{score_col}", f"std_{score_col}"])
    df["family"] = df[name_col].map(ARCHITECTURE_FAMILY)
    summary = df.groupby("family")[score_col].agg(["mean", "std", "count"]).reset_index()
    summary.columns = ["family", f"mean_{score_col}", f"std_{score_col}", "n_models"]
    return summary[["family", "n_models", f"mean_{score_col}", f"std_{score_col}"]]
