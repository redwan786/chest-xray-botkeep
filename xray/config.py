"""
SECTION â€” CONFIGURATION & REPRODUCIBILITY
==========================================
Central place for paths, hyperparameters, and the fixed random seed.
Changing an experiment setting should mean editing this one file, not hunting
through chest_xray_detection.py / predict.py / HuggingfaceDeploy/app.py separately.
"""
import os
import random

# Headless plotting: matplotlib's default Tk backend can crash the whole process at exit on Windows
# ("Tcl_AsyncDelete: async handler deleted by the wrong thread", exit code 0x80000003). Seen once in 5 seeds.
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
SEED = int(os.environ.get("THESIS_SEED", "42"))


def set_seed(seed: int = SEED, deterministic_cudnn: bool = False) -> None:
    """Seed every RNG we touch.

    deterministic_cudnn=True trades training speed for bit-for-bit
    reproducibility (cudnn.benchmark disabled). Left False by default because
    on a 4GB laptop GPU the speed cost is significant and the seed already
    gives run-to-run consistency for data shuffling / weight init / augmentation;
    only enable it if you need literal determinism for a reproducibility check.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


# ------------------------------------------------------------------
# Paths — default is the dataset directory stored inside the project folder.
# You can override this at runtime with THESIS_DATASET_DIR if you want to
# point elsewhere on your machine. Structure expected:
# BASE_PATH/{train,val,test}/<class>/*.jpg
# ------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.environ.get("THESIS_DATASET_DIR")
if DATASET_DIR:
    BASE_PATH = os.path.abspath(DATASET_DIR)
else:
    BASE_PATH = os.path.join(PROJECT_ROOT, "Dataset-20260925T063742Z-1-001", "Dataset")

TRAIN_PATH = os.path.join(BASE_PATH, "train")
VAL_PATH = os.path.join(BASE_PATH, "val")
TEST_PATH = os.path.join(BASE_PATH, "test")

MODELS_DIR = os.environ.get("THESIS_MODELS_DIR", "models")
RESULTS_DIR = os.environ.get("THESIS_RESULTS_DIR", "results")

# ------------------------------------------------------------------
# Device / hardware
# ------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Stage 24: training all 7 architectures on CPU takes many hours and usually
# means CUDA silently failed to initialize rather than a deliberate choice.
# chest_xray_detection.py refuses to proceed on CPU unless this is explicitly
# overridden (env var ALLOW_CPU_TRAINING=1) â€” "fail gracefully with a useful
# message" rather than quietly starting a doomed multi-hour CPU run.
REQUIRE_CUDA_FOR_FULL_TRAINING = True
# Mixed precision meaningfully reduces VRAM + wall-clock cost on small GPUs
# (Phase 6/23: configurable batch size, AMP, grad accumulation for constrained GPUs).
USE_AMP = torch.cuda.is_available()
# Increase this instead of BATCH_SIZE if you hit CUDA OOM â€” keeps the
# effective batch size (BATCH_SIZE * GRAD_ACCUM_STEPS) constant across models.
GRAD_ACCUM_STEPS = 1

# ------------------------------------------------------------------
# Image / training hyperparameters (unchanged from the original pipeline
# unless noted â€” kept identical so existing checkpoints/behaviour are preserved)
# ------------------------------------------------------------------
IMAGE_SIZE = int(os.environ.get("THESIS_IMAGE_SIZE", "224"))   # CNNs only; ViT/Swin are fixed at 224
# --- tunable training options (defaults == the original protocol; changed only via env vars by tune_search.py) ---
LABEL_SMOOTHING = float(os.environ.get("THESIS_LABEL_SMOOTHING", "0.0"))
LR_SCHEDULE = os.environ.get("THESIS_SCHEDULER", "plateau")        # plateau | cosine
IMBALANCE_MODE = os.environ.get("THESIS_IMBALANCE", "both")        # both | sampler | loss
BATCH_SIZE = int(os.environ.get("THESIS_BATCH_SIZE", "8"))         # tuned for 4GB VRAM (RTX 3050 Ti); lower if you hit OOM
EPOCHS = int(os.environ.get("THESIS_EPOCHS", "20"))
PATIENCE = int(os.environ.get("THESIS_PATIENCE", "5"))
MIN_DELTA = 0.002
LEARNING_RATE = float(os.environ.get("THESIS_LR", "1e-4"))
WEIGHT_DECAY = float(os.environ.get("THESIS_WD", "1e-4"))
NUM_WORKERS = int(os.environ.get("THESIS_NUM_WORKERS", "0"))        # keep 0 on Windows â€” DataLoader workers crash otherwise
SHOW_PLOTS = False

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Named (not hidden) so reproducibility snapshots (config.json,
# experiment_manifest.json) record the actual choice, even though xray/train.py
# currently only implements this one optimizer/scheduler pair â€” there is
# nothing else to branch on yet, so this is documentation-of-record rather
# than a functioning multi-optimizer switch.
OPTIMIZER = "Adam"
SCHEDULER = "ReduceLROnPlateau(mode='max', patience=2, factor=0.5)"

# ------------------------------------------------------------------
# Model-selection / evaluation protocol
# ------------------------------------------------------------------
# Phase 6: primary model-selection metric is MACRO-F1, not accuracy or
# weighted-F1. This changes what "best model" / early stopping / checkpoint
# saving / ensemble weights optimize for, compared to the original script.
SELECTION_METRIC = "macro_f1"
N_BOOTSTRAP = 1000
CI_LEVEL = 95
ECE_BINS = 10

# ------------------------------------------------------------------
# Which architectures to train. Keys are the canonical model identifiers used
# throughout the codebase (checkpoint filenames, CSV rows, plot legends).
# The first four preserve the original thesis baselines; the last three are
# the "modern architectures" addition (Phase 5).
# ------------------------------------------------------------------
BASELINE_MODEL_KEYS = ["ResNet50", "EfficientNet", "DenseNet", "ViT"]
MODERN_MODEL_KEYS = ["ConvNeXt", "Swin", "EfficientNetV2"]
ALL_MODEL_KEYS = BASELINE_MODEL_KEYS + MODERN_MODEL_KEYS

# Grad-CAM++ is the primary explainability method (Phase 11); plain Grad-CAM
# is kept only for the side-by-side comparison figure, never as the primary claim.
GRADCAM_COMPARE_WITH_PLAIN = True

# ------------------------------------------------------------------
# Stage 3+ additions â€” segmentation cache, calibration, ablation, robustness,
# reporting. All optional/off-by-default where running them is expensive;
# run_full_experiment.py reads these instead of hardcoding its own copies.
# ------------------------------------------------------------------
SEGMENTATION_CACHE_DIR = os.path.join(RESULTS_DIR, "..", "segmentation_cache")
SEGMENTATION_CACHE_DIR = os.path.normpath(
    os.environ.get("THESIS_SEG_CACHE_DIR") or SEGMENTATION_CACHE_DIR
)

# Temperature scaling (Phase 7) â€” fit on validation logits only, applied to
# (and only evaluated on) the untouched test set. Off by default because it
# requires re-running every model once to collect logits.
CALIBRATE_TEMPERATURE = True

# Ablation B/D sample counts and toggles (Stage 10) â€” kept small deliberately
# (Phase 15: "do not run unnecessary combinations").
ABLATION_IMBALANCE_STRATEGIES = ["baseline", "class_weighted", "sampler_and_weighted"]

# Robustness perturbations (Phase 14) â€” realistic, mild, medically plausible
# only. Off by default (it's an optional experiment per the brief).
ROBUSTNESS_ENABLED = True
ROBUSTNESS_PERTURBATIONS = {
    "brightness_up": {"type": "brightness", "factor": 1.15},
    "brightness_down": {"type": "brightness", "factor": 0.85},
    "contrast_up": {"type": "contrast", "factor": 1.15},
    "contrast_down": {"type": "contrast", "factor": 0.85},
    "gaussian_noise_mild": {"type": "noise", "sigma": 5.0},
    "jpeg_compression": {"type": "jpeg", "quality": 60},
}
ROBUSTNESS_N_SAMPLES = 200

# Deletion/insertion faithfulness (Phase 12) â€” how many top-activated
# patches to progressively remove; kept coarse to stay computationally light.
FAITHFULNESS_N_STEPS = 10
FAITHFULNESS_N_SAMPLES = 50
