"""
SECTION — DATA TRANSFORMS, LOADING, CLASS IMBALANCE, DATASET AUDIT
=====================================================================
Phase 2 (dataset audit) + Phase 3 (preprocessing) + the original class-imbalance
handling (WeightedRandomSampler + class-weighted loss), preserved as-is.
"""
import hashlib
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import WeightedRandomSampler
from torchvision import datasets, transforms

from xray.config import IMAGENET_MEAN, IMAGENET_STD

# ============================================================
# Transforms — unchanged from the original pipeline.
# Note (Phase 3): this is "standard preprocessing". We deliberately do NOT
# assume the heavier augmentation below is better for chest X-rays without
# an ablation to back that up (see Stage 2 Ablation A once a lung-ROI
# preprocessing variant exists to compare against).
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomGrayscale(p=0.1),
    transforms.RandomEqualize(p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def load_datasets(train_path: str, val_path: str, test_path: str):
    train_data = datasets.ImageFolder(train_path, transform=train_transform)
    val_data = datasets.ImageFolder(val_path, transform=val_test_transform)
    test_data = datasets.ImageFolder(test_path, transform=val_test_transform)
    return train_data, val_data, test_data


def build_imbalance_handling(train_data, device):
    """WeightedRandomSampler + class-weighted CrossEntropyLoss, exactly as
    in the original pipeline: both address class imbalance from complementary
    angles (sampling frequency vs. loss penalty) and using both together is
    the existing, validated choice — kept rather than "simplified" away."""
    targets = train_data.targets
    class_counts = Counter(targets)

    sample_weights = torch.DoubleTensor([1.0 / class_counts[t] for t in targets])
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    counts_arr = np.bincount(targets)
    class_weights = 1.0 / counts_arr
    class_weights = class_weights / class_weights.sum()
    class_weights = torch.FloatTensor(class_weights).to(device)

    return sampler, class_weights, class_counts


# ============================================================
# Phase 2 — Automatic dataset audit
# ============================================================
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
# Best-effort heuristic for the Kermany/Mooney pneumonia+normal filename
# convention ("person12_bacteria_45.jpeg", "person12_virus_45.jpeg"). This is
# NOT a general patient-ID field — it only matches filenames following that
# specific convention, and other classes (e.g. COVID-19/TB, likely sourced
# from different public datasets) will simply not match. Reported as a
# heuristic, partial signal only — never as a definitive leakage guarantee.
_PERSON_ID_RE = re.compile(r"(person\d+)", re.IGNORECASE)


def _average_hash(path: str, hash_size: int = 8):
    """Lightweight perceptual hash (no extra dependency): downsize to a
    hash_size x hash_size grayscale thumbnail, threshold against the mean.
    Two images with the same hash are near-duplicates (or exact duplicates);
    this is a coarse, fast screen — not a rigorous duplicate-detection method."""
    with Image.open(path) as img:
        img = img.convert("L").resize((hash_size, hash_size), Image.LANCZOS)
        pixels = np.asarray(img, dtype=np.float32)
    avg = pixels.mean()
    bits = (pixels > avg).flatten()
    return "".join("1" if b else "0" for b in bits)


def _iter_images(split_path: str, class_names):
    for cls in class_names:
        cls_dir = os.path.join(split_path, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(IMG_EXTENSIONS):
                yield cls, os.path.join(cls_dir, fname), fname


def audit_dataset(splits: dict, class_names, out_dir: str, hash_duplicates: bool = True):
    """splits: {'train': path, 'val': path, 'test': path}.

    Writes CSVs under out_dir and returns a summary dict. Never modifies any
    of the data itself (Phase 2: "Never modify the test set based on test
    performance" — this audit runs before training and only reports).
    """
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    corrupted = []
    hashes = defaultdict(list)  # hash -> [(split, class, path)]
    person_ids_by_split = defaultdict(set)

    for split_name, split_path in splits.items():
        for cls, fpath, fname in _iter_images(split_path, class_names):
            try:
                with Image.open(fpath) as im:
                    im.verify()
                with Image.open(fpath) as im:
                    w, h = im.size
                    mode = im.mode
            except (UnidentifiedImageError, OSError, ValueError) as e:
                corrupted.append({"split": split_name, "class": cls, "path": fpath, "error": str(e)})
                continue

            rows.append({
                "split": split_name, "class": cls, "path": fpath,
                "width": w, "height": h, "mode": mode,
            })

            m = _PERSON_ID_RE.search(fname)
            if m:
                person_ids_by_split[split_name].add(m.group(1).lower())

            if hash_duplicates:
                try:
                    h_ = _average_hash(fpath)
                    hashes[h_].append((split_name, cls, fpath))
                except Exception:
                    pass

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "image_inventory.csv"), index=False)

    corrupted_df = pd.DataFrame(corrupted)
    corrupted_df.to_csv(os.path.join(out_dir, "corrupted_images.csv"), index=False)

    # class distribution per split
    dist = (
        df.groupby(["split", "class"]).size().reset_index(name="count")
        if not df.empty else pd.DataFrame(columns=["split", "class", "count"])
    )
    dist.to_csv(os.path.join(out_dir, "class_distribution.csv"), index=False)

    # image dimension stats
    dim_stats = (
        df.groupby("split")[["width", "height"]].describe()
        if not df.empty else pd.DataFrame()
    )
    dim_stats.to_csv(os.path.join(out_dir, "image_dimension_stats.csv"))

    # near-duplicates: any hash bucket with >1 image
    dup_rows = []
    for h_, entries in hashes.items():
        if len(entries) > 1:
            for split_name, cls, fpath in entries:
                dup_rows.append({"hash": h_, "split": split_name, "class": cls, "path": fpath})
    dup_df = pd.DataFrame(dup_rows)
    dup_df.to_csv(os.path.join(out_dir, "near_duplicate_groups.csv"), index=False)

    # patient-level leakage: heuristic filename-based overlap across splits,
    # explicitly reported as partial/heuristic (see _PERSON_ID_RE docstring above)
    overlap_report = {}
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            overlap = person_ids_by_split[a] & person_ids_by_split[b]
            overlap_report[f"{a}_vs_{b}_overlap_count"] = len(overlap)

    coverage = {
        split: len(ids) for split, ids in person_ids_by_split.items()
    }

    summary = {
        "n_images_ok": len(df),
        "n_corrupted": len(corrupted_df),
        "n_near_duplicate_images": len(dup_df),
        "patient_id_heuristic_matches_per_split": coverage,
        "patient_id_heuristic_cross_split_overlap": overlap_report,
        "patient_level_leakage_verification": (
            "NOT reliably performable: no explicit patient-ID metadata exists "
            "in this dataset. The 'person_id_heuristic' fields above only "
            "cover filenames following the person<N>_... convention (part of "
            "the pneumonia/normal subset) and are reported as a partial, "
            "best-effort signal only — not a substitute for real patient IDs."
        ),
    }

    with open(os.path.join(out_dir, "dataset_audit_summary.txt"), "w", encoding="utf-8") as f:
        f.write("DATASET AUDIT SUMMARY\n")
        f.write("=" * 60 + "\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    return summary, dist
