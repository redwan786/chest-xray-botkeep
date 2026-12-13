"""
SECTION — LUNG SEGMENTATION (Stage 2, Phase 4)
==================================================
Replaces the Stage 1 non-black-pixel foreground heuristic with a real,
pretrained anatomical segmentation model, used strictly for INFERENCE — it
is never fine-tuned, and the four disease class labels (Normal/COVID-19/
Pneumonia/Tuberculosis) are never used as segmentation targets anywhere in
this file or elsewhere in the codebase.

--------------------------------------------------------------------------
MODEL PROVENANCE (verified before implementation, per the Stage 2 brief)
--------------------------------------------------------------------------
Library      : torchxrayvision (`pip install torchxrayvision`)
Model        : xrv.baseline_models.chestx_det.PSPNet()
Architecture : PSPNet (pyramid scene parsing network)
Weights      : auto-downloaded on first use from
               https://github.com/mlmed/torchxrayvision/releases/download/v1/pspnet_chestxray_best_model_4.pth
               cached at ~/.torchxrayvision/ (same file every run -> reproducible)
Training data: ChestX-Det dataset (NOT this project's dataset, NOT our 4
               disease labels) — radiologist-annotated organ boundaries.
               Lian, S. et al. (2021), "A Structure-Aware Relation Network
               for Thoracic Diseases Detection and Segmentation," IEEE
               Transactions on Medical Imaging. arXiv:2104.10326.
Library cite : Cohen, J.P. et al. (2022), "TorchXRayVision: A library of
               chest X-ray datasets and models," MIDL. arXiv:2111.00595.
License      : Apache License 2.0 (torchxrayvision repository, covering the
               released code and model weights).
Output       : 14 anatomical structures at 512x512:
               ['Left Clavicle','Right Clavicle','Left Scapula','Right Scapula',
                'Left Lung','Right Lung','Left Hilus Pulmonis','Right Hilus Pulmonis',
                'Heart','Aorta','Facies Diaphragmatica','Mediastinum','Weasand','Spine']
               Indices 4/5 = Left/Right Lung — the only channels this module uses.
Input contract (verified against the library's forward() implementation and
its official scripts/segmentation.ipynb example): a single-channel array
normalized to the [-1024, 1024] range via `xrv.datasets.normalize(img, 255)`,
center-cropped and resized to 512x512 via `XRayCenterCrop()` + `XRayResizer(512)`.
The model's own forward() then repeats to 3 channels, rescales to [0, 1], and
applies ImageNet mean/std internally — callers do not need to replicate that.

This is INFERENCE-ONLY anatomical segmentation, evaluated qualitatively (no
ground-truth lung masks exist for this project's dataset). See
`SEGMENTATION_DISCLAIMER` below — every place this module's output reaches a
report must carry it. Do not compute or report Dice/IoU/precision/recall
against this project's data; there is no ground truth to compare against.
"""
import os

import numpy as np

_MODEL = None
_IMPORT_ERROR = None

LUNG_TARGET_NAMES = ("Left Lung", "Right Lung")

SEGMENTATION_DISCLAIMER = (
    "Lung boundaries were produced by a pretrained anatomical segmentation "
    "model (torchxrayvision chestx_det PSPNet, trained on the independent "
    "ChestX-Det dataset) applied at inference time only. No ground-truth "
    "lung masks exist for this project's dataset, so Dice/IoU/precision/"
    "recall against this data cannot be computed and are not reported. "
    "This is qualitative, inference-only anatomical segmentation, not a "
    "validated measurement."
)


def is_available() -> bool:
    """True if torchxrayvision is importable. Segmentation is optional —
    everything upstream (classification, Grad-CAM++, ensembles) must keep
    working when it isn't installed (Phase 4's mandated fallback)."""
    global _IMPORT_ERROR
    try:
        import torchxrayvision  # noqa: F401
        return True
    except ImportError as e:
        _IMPORT_ERROR = str(e)
        return False


def _get_model():
    global _MODEL
    if _MODEL is None:
        import torchxrayvision as xrv
        import torch
        _MODEL = xrv.baseline_models.chestx_det.PSPNet()
        _MODEL.eval()
        # Run on the GPU when available (CPU inference saturated every core and starved training).
        if torch.cuda.is_available():
            _MODEL = _MODEL.to("cuda")
    return _MODEL


def _to_single_channel_normalized(image_np: np.ndarray) -> np.ndarray:
    """image_np: HxW or HxWx3 uint8 array (e.g. np.array(PIL.Image)).
    Returns a single-channel float array normalized to [-1024, 1024], matching
    the library's own documented preprocessing (xrv.datasets.normalize then
    collapse to one channel), immediately before XRayCenterCrop/XRayResizer."""
    import torchxrayvision as xrv

    img = xrv.datasets.normalize(image_np.astype(np.float32), 255)
    if img.ndim == 3:
        img = img.mean(2)
    return img[None, ...]  # (1, H, W)


def segment_lungs(image_np: np.ndarray, working_shape=(224, 224)) -> dict:
    """Run the pretrained PSPNet on one image and return lung masks.

    Parameters
    ----------
    image_np : HxW or HxWx3 uint8 array, ANY resolution (e.g. the raw image
        before our classifier's own resize/normalize pipeline).
    working_shape : (height, width) the mask is resized back to
        (nearest-neighbor, to preserve binary edges). Pass the exact shape of
        `image_np` itself when you need the bbox to align with that array for
        cropping (e.g. the ablation's dataset precompute step uses the
        source image's native, non-square resolution); the (224, 224) default
        matches Stage 1's Grad-CAM raw_img_np convention.

    Returns a dict: {success, error, left_lung_mask, right_lung_mask,
    lung_mask (left OR right), bbox (x, y, w, h) of the combined lung mask in
    working_shape coordinates}, or success=False + error message if the model
    isn't installed or inference failed for this image.
    """
    if not is_available():
        return {"success": False, "error": _IMPORT_ERROR or "torchxrayvision not installed"}

    try:
        import torch
        import torchxrayvision as xrv
        import torchvision

        model = _get_model()
        img = _to_single_channel_normalized(image_np)
        transform = torchvision.transforms.Compose([
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(512),
        ])
        img = transform(img)
        tensor = torch.from_numpy(img).unsqueeze(0).float()  # (1, 1, 512, 512)
        tensor = tensor.to(next(model.parameters()).device)

        with torch.no_grad():
            output = model(tensor)
            probs = torch.sigmoid(output)[0].cpu().numpy()  # (14, 512, 512)

        left_idx = list(model.targets).index("Left Lung")
        right_idx = list(model.targets).index("Right Lung")
        left_mask_512 = (probs[left_idx] > 0.5)
        right_mask_512 = (probs[right_idx] > 0.5)

        left_mask = _resize_mask(left_mask_512, working_shape)
        right_mask = _resize_mask(right_mask_512, working_shape)
        lung_mask = left_mask | right_mask

        bbox = _mask_bbox(lung_mask)
        return {
            "success": True, "error": None,
            "left_lung_mask": left_mask, "right_lung_mask": right_mask,
            "lung_mask": lung_mask, "bbox": bbox,
        }
    except Exception as e:  # pragma: no cover - defensive, never silently fabricate a mask
        return {"success": False, "error": f"{type(e).__name__}: {e}"}


def _resize_mask(mask_bool: np.ndarray, shape_hw) -> np.ndarray:
    from PIL import Image
    h, w = shape_hw
    img = Image.fromarray((mask_bool.astype(np.uint8)) * 255)
    img = img.resize((w, h), Image.NEAREST)  # PIL takes (width, height)
    return np.array(img) > 0


def _mask_bbox(mask_bool: np.ndarray, pad_frac: float = 0.03):
    """Bounding box (x, y, w, h) around the True region, with a small margin
    so the crop doesn't clip lung apex/base — None if the mask is empty."""
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    h, w = mask_bool.shape
    pad = int(round(pad_frac * max(h, w)))
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad, w - 1)
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad, h - 1)
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def lung_roi_crop(image_np: np.ndarray, bbox) -> np.ndarray:
    """Bounding-box crop to the lung region (realistic pixel statistics
    preserved — no blacking-out — per Phase 3's caution against transforms
    that make the X-ray look unrealistic). Used as the classifier INPUT for
    the Lung-ROI ablation arm. Returns image_np unchanged if bbox is None."""
    if bbox is None:
        return image_np
    x, y, w, h = bbox
    return image_np[y:y + h, x:x + w]


def _cache_key(image_path: str, working_shape) -> str:
    import hashlib

    # Include working_shape so two callers requesting different mask
    # resolutions for the same image never collide on (and silently return)
    # a mask cached at the wrong size.
    payload = f"{os.path.abspath(image_path)}|{working_shape[0]}x{working_shape[1]}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def segment_with_cache(image_path: str, cache_dir: str, working_shape=(224, 224)) -> dict:
    """Same contract as segment_lungs(), but backed by an on-disk cache keyed
    on the image's absolute path (Stage 9) — the PSPNet forward pass runs at
    most once per unique image across an entire pipeline run (predict.py,
    stage2_pipeline.py, run_full_experiment.py all funnel through this),
    instead of once per (image, model) pair.

    Cache layout:
        <cache_dir>/masks/<key>.png        binary lung mask (uint8, 0/255)
        <cache_dir>/roi_images/<key>.png    lung-ROI bounding-box crop
        <cache_dir>/metadata.csv            one row per cached image
    """
    import csv

    from PIL import Image

    masks_dir = os.path.join(cache_dir, "masks")
    roi_dir = os.path.join(cache_dir, "roi_images")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(roi_dir, exist_ok=True)
    metadata_path = os.path.join(cache_dir, "metadata.csv")

    key = _cache_key(image_path, working_shape)
    mask_path = os.path.join(masks_dir, f"{key}.png")
    roi_path = os.path.join(roi_dir, f"{key}.png")

    if os.path.exists(mask_path):
        mask = np.array(Image.open(mask_path)) > 0
        roi = np.array(Image.open(roi_path)) if os.path.exists(roi_path) else None
        bbox = _mask_bbox(mask)
        return {"success": True, "error": None, "lung_mask": mask, "bbox": bbox,
                "roi": roi, "cached": True}

    image_np = np.array(Image.open(image_path).convert("RGB").resize(
        (working_shape[1], working_shape[0])))
    result = segment_lungs(image_np, working_shape=working_shape)

    status = "ok" if result["success"] else "segmentation_failed"
    mask_area = None
    roi = None
    if result["success"]:
        mask = result["lung_mask"]
        Image.fromarray((mask.astype(np.uint8)) * 255).save(mask_path)
        mask_area = int(mask.sum())
        if result["bbox"] is not None:
            roi = lung_roi_crop(image_np, result["bbox"])
            Image.fromarray(roi).save(roi_path)

    row = {
        "image_path": os.path.abspath(image_path), "cache_key": key,
        "mask_path": mask_path if result["success"] else "",
        "roi_path": roi_path if (result["success"] and roi is not None) else "",
        "status": status, "error": result.get("error") or "",
        "mask_area_px": mask_area if mask_area is not None else "",
        "image_width": working_shape[1], "image_height": working_shape[0],
    }
    file_exists = os.path.exists(metadata_path)
    with open(metadata_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    result["roi"] = roi
    result["cached"] = False
    return result


def lung_masked_overlay(image_np: np.ndarray, mask_bool: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Visualization only (Phase 4's "masked/ROI image" deliverable) — dims
    everything outside the lung mask so a human can see what was segmented.
    NOT used as classifier input (that would create the unrealistic,
    high-contrast-boundary appearance Phase 3 warns against)."""
    out = image_np.astype(np.float32).copy()
    if out.ndim == 2:
        out = np.stack([out] * 3, axis=-1)
    outside = ~mask_bool
    out[outside] = out[outside] * alpha
    return np.clip(out, 0, 255 if out.max() > 1.5 else 1.0)
