"""Source-only (shortcut) baseline.

Predicts the class from file METADATA ONLY — image width/height, aspect ratio,
file format, colour mode, file size, bytes-per-pixel. No pixel content is used.
If this scores far above chance (e.g. TB images are all 512x512 PNG), the
dataset carries a source/format shortcut and image-model scores must be
interpreted with that in mind.

Trained on train, tuned on val, reported on test (same splits as the CNNs).
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _metadata_row(path):
    with Image.open(path) as im:
        w, h = im.size
        mode = im.mode
        fmt = im.format or ""
    size = os.path.getsize(path)
    return {
        "width": w, "height": h, "aspect": w / h, "n_pixels": w * h,
        "file_bytes": size, "bytes_per_pixel": size / (w * h),
        "ext_" + os.path.splitext(path)[1].lower().lstrip("."): 1,
        "mode_" + mode: 1, "fmt_" + fmt: 1,
    }


def build_metadata_table(split_dir):
    rows = []
    for cls in sorted(os.listdir(split_dir)):
        cdir = os.path.join(split_dir, cls)
        if not os.path.isdir(cdir):
            continue
        for f in sorted(os.listdir(cdir)):
            if f.lower().endswith(IMG_EXT):
                r = _metadata_row(os.path.join(cdir, f))
                r["label"] = cls
                rows.append(r)
    return pd.DataFrame(rows)


def run_source_baseline(train_dir, val_dir, test_dir, out_dir, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    tr, va, te = (build_metadata_table(d) for d in (train_dir, val_dir, test_dir))
    feats = sorted(set(tr.columns) | set(va.columns) | set(te.columns))
    feats = [c for c in feats if c != "label"]
    tr, va, te = (d.reindex(columns=feats + ["label"]).fillna({c: 0 for c in feats}) for d in (tr, va, te))
    classes = sorted(tr["label"].unique())

    best = None
    for n_est in (100, 300):
        for leaf in (1, 5):
            clf = RandomForestClassifier(n_estimators=n_est, min_samples_leaf=leaf,
                                         class_weight="balanced", random_state=seed, n_jobs=-1)
            clf.fit(tr[feats], tr["label"])
            f1 = f1_score(va["label"], clf.predict(va[feats]), average="macro")
            if best is None or f1 > best[0]:
                best = (f1, clf, {"n_estimators": n_est, "min_samples_leaf": leaf})
    _, clf, params = best

    pred = clf.predict(te[feats])
    result = {
        "model": "SourceOnly_RandomForest(metadata)",
        "hyperparameters_chosen_on_val": params,
        "val_macro_f1": float(best[0]),
        "test_accuracy": float(accuracy_score(te["label"], pred)),
        "test_macro_f1": float(f1_score(te["label"], pred, average="macro")),
        "majority_class_accuracy": float((te["label"] == te["label"].value_counts().idxmax()).mean()),
        "classes": classes,
        "confusion_matrix": confusion_matrix(te["label"], pred, labels=classes).tolist(),
        "per_class": classification_report(te["label"], pred, labels=classes, output_dict=True, zero_division=0),
        "feature_importance": dict(sorted(zip(feats, map(float, clf.feature_importances_)),
                                          key=lambda kv: -kv[1])[:10]),
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
    }
    with open(os.path.join(out_dir, "source_only_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
