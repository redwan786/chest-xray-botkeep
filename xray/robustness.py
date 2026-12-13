"""
SECTION — ROBUSTNESS ANALYSIS (Stage 3/14)
==============================================
Evaluates how much performance degrades under MILD, medically plausible
imaging variation — brightness/contrast shifts, sensor noise, JPEG
compression artefacts — the kind of variation that plausibly occurs between
different X-ray machines/exposure settings. Deliberately excludes anything
that would make a chest X-ray look unrealistic (Phase 3's caution): no
geometric warping, no color-space transforms, no extreme noise/blur.

Optional experiment (config.ROBUSTNESS_ENABLED) — off by default because it
means re-running inference on a perturbed copy of the test set. Compares
baseline vs. perturbed performance on the SAME model/checkpoint; never
retrains anything.
"""
import io
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance

from xray.metrics import compute_full_metrics


def apply_perturbation(pil_image: Image.Image, spec: dict) -> Image.Image:
    kind = spec["type"]
    if kind == "brightness":
        return ImageEnhance.Brightness(pil_image).enhance(spec["factor"])
    if kind == "contrast":
        return ImageEnhance.Contrast(pil_image).enhance(spec["factor"])
    if kind == "noise":
        arr = np.array(pil_image).astype(np.float32)
        noise = np.random.RandomState(0).normal(0, spec["sigma"], arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    if kind == "jpeg":
        buf = io.BytesIO()
        pil_image.save(buf, format="JPEG", quality=spec["quality"])
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(f"Unknown perturbation type: {kind}")


@torch.no_grad()
def _predict_with_perturbation(model, image_paths, labels, transform, spec, device):
    model.eval()
    all_pred, all_prob = [], []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        if spec is not None:
            img = apply_perturbation(img, spec)
        tensor = transform(img).unsqueeze(0).to(device)
        probs = torch.softmax(model(tensor), dim=1)[0]
        all_pred.append(int(torch.argmax(probs).item()))
        all_prob.append(probs.cpu().numpy())
    return np.array(labels), np.array(all_pred), np.array(all_prob)


def run_robustness_analysis(model, model_key, test_dataset, class_names, transform, device,
                             perturbations: dict, n_samples: int = 200, seed: int = 42):
    """Evaluates `model` on a random sample of test_dataset, once clean and
    once per perturbation in `perturbations` ({name: spec}), reporting the
    primary metric (macro-F1) before/after and the delta. Uses the same
    fixed sample across all conditions for a fair, paired comparison."""
    rng = np.random.RandomState(seed)
    n = min(n_samples, len(test_dataset))
    indices = rng.choice(len(test_dataset), n, replace=False)
    image_paths = [test_dataset.imgs[i][0] for i in indices]
    labels = [test_dataset.imgs[i][1] for i in indices]

    rows = []
    y_true, y_pred, y_prob = _predict_with_perturbation(model, image_paths, labels, transform, None, device)
    baseline_metrics = compute_full_metrics(y_true, y_pred, y_prob, class_names)
    rows.append({"model": model_key, "condition": "baseline",
                 "accuracy": baseline_metrics["accuracy"], "macro_f1": baseline_metrics["macro_f1"],
                 "balanced_accuracy": baseline_metrics["balanced_accuracy"], "macro_f1_delta": 0.0})

    for name, spec in perturbations.items():
        y_true_p, y_pred_p, y_prob_p = _predict_with_perturbation(
            model, image_paths, labels, transform, spec, device)
        m = compute_full_metrics(y_true_p, y_pred_p, y_prob_p, class_names)
        rows.append({"model": model_key, "condition": name,
                     "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "balanced_accuracy": m["balanced_accuracy"],
                     "macro_f1_delta": m["macro_f1"] - baseline_metrics["macro_f1"]})

    return pd.DataFrame(rows)


def save_robustness_results(df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "robustness_analysis.csv")
    df.to_csv(path, index=False)
    return path
