"""
SECTION — EXPLAINABILITY: GRAD-CAM++ (Phase 11) + ACTIVATION-EXTENT ANALYSIS (Phase 12/13)
=============================================================================================
Grad-CAM++ is now the PRIMARY explainability method; plain Grad-CAM is kept
only for the side-by-side comparison figure (config.GRADCAM_COMPARE_WITH_PLAIN),
never as the headline claim (Phase 11).

Terminology discipline (Phase 12/13): this repo has no lesion annotations and,
in Stage 1, no validated lung segmentation model either (that's Stage 2). So
none of the functions below may claim "% of lung infected" or "severity" in
the clinical sense. Everything is reported as:
    - "activation extent" (how much of a reference region the CAM lit up)
    - clearly marked whether that reference region is a real lung
      segmentation (used_lung_segmentation=True, once Stage 2 lands) or the
      old crude non-black-pixel foreground heuristic
      (used_lung_segmentation=False, today).
This keeps lung segmentation, disease-lesion localization, and model
explanation as three explicitly distinct things, per the spec.
"""
import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.ndimage import binary_fill_holes

from xray.models import get_gradcam_target_layers, get_reshape_transform

_METHODS = {"gradcam++": GradCAMPlusPlus, "gradcam": GradCAM}


def compute_cam(model, model_key: str, image_tensor, method: str = "gradcam++"):
    """Returns a (224, 224) float heatmap in [0, 1] for one image tensor
    (shape (1, 3, H, W), already on the model's device)."""
    if method not in _METHODS:
        raise ValueError(f"Unknown CAM method '{method}'. Use one of {list(_METHODS)}")

    model.eval()
    target_layers = get_gradcam_target_layers(model_key, model)
    reshape_transform = get_reshape_transform(model_key)

    with torch.no_grad():
        logits = model(image_tensor)
    pred_class = int(logits.argmax(dim=1).item())

    cam_cls = _METHODS[method]
    cam = cam_cls(model=model, target_layers=target_layers, reshape_transform=reshape_transform)
    grayscale_cam = cam(
        input_tensor=image_tensor,
        targets=[ClassifierOutputTarget(pred_class)],
    )
    return np.asarray(grayscale_cam[0], dtype=np.float32)


def compute_cam_comparison(model, model_key: str, image_tensor, raw_img_np):
    """Phase 11, item 3: original / Grad-CAM / Grad-CAM++ / overlay for the
    comparison figure. raw_img_np must be a float [0,1] HxWx3 array."""
    gradcam_heatmap = compute_cam(model, model_key, image_tensor, method="gradcam")
    gradcampp_heatmap = compute_cam(model, model_key, image_tensor, method="gradcam++")

    gradcam_overlay = show_cam_on_image(raw_img_np.astype(np.float32), gradcam_heatmap, use_rgb=True)
    gradcampp_overlay = show_cam_on_image(raw_img_np.astype(np.float32), gradcampp_heatmap, use_rgb=True)

    return {
        "gradcam_heatmap": gradcam_heatmap,
        "gradcam_overlay": gradcam_overlay,
        "gradcampp_heatmap": gradcampp_heatmap,
        "gradcampp_overlay": gradcampp_overlay,
    }


# ============================================================
# Activation-extent analysis (Phase 12/13 — NOT "infection severity")
# ============================================================
def _foreground_heuristic_mask(raw_img_np, threshold: float = 0.05) -> np.ndarray:
    """The original pipeline's non-black-pixel approximation, kept ONLY as a
    documented fallback foreground estimate when no real lung segmentation is
    available (Phase 4 fallback instruction). This is deliberately NOT called
    a lung mask anywhere in its output."""
    return (raw_img_np[:, :, 0] > threshold).astype(np.uint8)


def calculate_activation_extent(heatmap, raw_img_np, lung_mask=None, cam_threshold: float = 0.60):
    """Quantify how much of a reference region the CAM highlights.

    Parameters
    ----------
    heatmap : (H, W) float array in [0, 1], the Grad-CAM++ output.
    raw_img_np : (H, W, 3) float array in [0, 1], the input image.
    lung_mask : optional (H, W) binary array from a REAL segmentation model
        (Stage 2). When None, we fall back to the crude foreground heuristic
        and flag used_lung_segmentation=False in the result.
    cam_threshold : activation threshold applied after a light Gaussian blur,
        matching the original pipeline's method (blur -> threshold -> fill
        holes -> largest connected component -> bounding box), preserved
        because it's a reasonable, already-validated way to turn a heatmap
        into a discrete "highlighted region" for reporting purposes.

    Returns a dict with activation_pct (over the reference region), a
    qualitative activation_level (Low/Medium/High — explicitly not a clinical
    severity label), the binary activation mask, its bounding box, and
    (when lung_mask is given) the fraction of activation that falls inside
    vs. outside that region.
    """
    used_lung_segmentation = lung_mask is not None
    reference_mask = lung_mask if used_lung_segmentation else _foreground_heuristic_mask(raw_img_np)

    hm = cv2.GaussianBlur(heatmap.astype(np.float32), (5, 5), 0)
    activation_mask = (hm > cam_threshold).astype(np.uint8)
    activation_mask = binary_fill_holes(activation_mask).astype(np.uint8)

    reference_area = int(np.sum(reference_mask))
    activated_area = int(np.sum(activation_mask))
    activation_pct = (activated_area / max(reference_area, 1)) * 100.0

    if activation_pct < 10:
        level = "Low"
    elif activation_pct < 30:
        level = "Medium"
    else:
        level = "High"

    bbox = None
    if activated_area > 0:
        num_labels, labels_im, stats_, _ = cv2.connectedComponentsWithStats(activation_mask, 8)
        if num_labels > 1:
            largest = 1 + int(np.argmax(stats_[1:, cv2.CC_STAT_AREA]))
            largest_mask = (labels_im == largest).astype(np.uint8)
            contours, _ = cv2.findContours(largest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                bbox = cv2.boundingRect(contours[0])

    result = {
        "activation_pct": float(activation_pct),
        "activation_level": level,
        "activation_mask": activation_mask,
        "bbox": bbox,
        "used_lung_segmentation": used_lung_segmentation,
    }

    if used_lung_segmentation:
        inside = int(np.sum(activation_mask & reference_mask.astype(np.uint8)))
        outside = activated_area - inside
        result["activation_inside_lung_region"] = inside
        result["activation_outside_lung_region"] = outside
        result["lung_region_activation_ratio"] = (
            inside / activated_area if activated_area > 0 else None
        )

    return result
