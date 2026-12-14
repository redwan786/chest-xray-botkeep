import os
import sys

# Limit OpenMP/BLAS threads so PyTorch doesn't thrash on shared CPU containers (Botkeep/Pterodactyl)
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

# =============================================================================
# SERVER ROLE  -  the ONLY block that differs between the two Botkeep servers
#
#   FULL-MODEL server    (all 7, with ViT, no segmentation):  SEG_SERVER = False   EXCLUDE_MODELS = ""
#   SEGMENTATION server  (no ViT, with segmentation):         SEG_SERVER = True    EXCLUDE_MODELS = "ViT"
#
# SEG_SERVER_URL  (full-model server only)    = link of the segmentation server.
# MAIN_SERVER_URL (segmentation server only)  = link of the full-model server (the one WITH ViT).
# Each value can also be set from Botkeep's Environment tab (same names).
# =============================================================================
SEG_SERVER = True
EXCLUDE_MODELS = "ResNet50,EfficientNet,DenseNet,ViT,ConvNeXt,Swin"
SEG_SERVER_URL = ""
MAIN_SERVER_URL = ""
# -----------------------------------------------------------------------------
if os.environ.get("SEG_SERVER", "").strip() in ("0", "1"):
    SEG_SERVER = os.environ["SEG_SERVER"].strip() == "1"
EXCLUDE_MODELS = os.environ.get("EXCLUDE_MODELS", EXCLUDE_MODELS)
SEG_SERVER_URL = os.environ.get("SEG_SERVER_URL", SEG_SERVER_URL).strip()
MAIN_SERVER_URL = os.environ.get("MAIN_SERVER_URL", MAIN_SERVER_URL).strip()
_EXCLUDED = [x.strip().lower() for x in EXCLUDE_MODELS.split(",") if x.strip()]


def _is_excluded(key):
    """True if this registry key (e.g. "ViT") is switched off on this server."""
    return str(key).lower() in _EXCLUDED


# ---- Botkeep bootstrap -------------------------------------------------------
# The panel's own "pip install" runs out of temp space while downloading torch
# (196 MB). So we install the packages ourselves, into ./pylibs, with the temp
# folder pointed at our own storage (./tmp). Runs only when packages are missing.
import subprocess, shutil, importlib, importlib.util
_BASE = os.path.dirname(os.path.abspath(__file__))
_LIBS = os.path.join(_BASE, "pylibs")
_TMP = os.path.join(_BASE, "tmp")
os.makedirs(_LIBS, exist_ok=True)
os.makedirs(_TMP, exist_ok=True)
if _LIBS not in sys.path:
    sys.path.insert(0, _LIBS)

def _bootstrap_packages():
    needed = ["torch", "torchvision", "timm", "gradio", "pytorch_grad_cam",
              "cv2", "sklearn", "scipy", "pandas", "matplotlib", "PIL", "numpy"]
    importlib.invalidate_caches()
    missing = [m for m in needed if importlib.util.find_spec(m) is None]
    if not missing:
        return
    print("Missing packages:", missing, "- installing into", _LIBS, flush=True)
    env = dict(os.environ, TMPDIR=_TMP, TEMP=_TMP, TMP=_TMP,
               PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--upgrade",
           "--target", _LIBS, "-r", os.path.join(_BASE, "requirements-app.txt")]
    r = subprocess.run(cmd, env=env)
    shutil.rmtree(_TMP, ignore_errors=True)
    os.makedirs(_TMP, exist_ok=True)
    if r.returncode != 0:
        print("PIP INSTALL FAILED, exit code", r.returncode, flush=True)
        sys.exit(1)
    importlib.invalidate_caches()
    print("Packages installed.", flush=True)

_bootstrap_packages()

# ---- Botkeep: lung-segmentation packages (segmentation server only) -----------
# torch / numpy / scipy / pandas / pillow are ALREADY in ./pylibs, so we install
# ONLY the missing extras and use --no-deps. Without --no-deps pip would
# download torch (196 MB) again and fill the disk.
_SEG_PKGS = [  # (import name, pip spec)
    ("torchxrayvision", "torchxrayvision==1.5.5"),
    ("skimage", "scikit-image"),
    ("imageio", "imageio"),
    ("tifffile", "tifffile"),
    ("lazy_loader", "lazy-loader"),
    ("networkx", "networkx"),
    ("packaging", "packaging"),
    ("tqdm", "tqdm"),
    ("requests", "requests"),
    ("urllib3", "urllib3"),
    ("idna", "idna"),
    ("charset_normalizer", "charset-normalizer"),
    ("certifi", "certifi"),
]


def _bootstrap_segmentation():
    if not SEG_SERVER:
        return
    importlib.invalidate_caches()
    missing = [spec for mod, spec in _SEG_PKGS if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print("Segmentation packages missing:", missing, "- installing into", _LIBS, flush=True)
    env = dict(os.environ, TMPDIR=_TMP, TEMP=_TMP, TMP=_TMP,
               PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps",
           "--target", _LIBS] + missing
    r = subprocess.run(cmd, env=env)
    shutil.rmtree(_TMP, ignore_errors=True)
    os.makedirs(_TMP, exist_ok=True)
    importlib.invalidate_caches()
    if r.returncode != 0:
        # do NOT exit: the classifiers still work, only the segmentation panel is off
        print("SEGMENTATION PACKAGE INSTALL FAILED, exit code", r.returncode,
              "- the Lung Segmentation panel will be unavailable", flush=True)
    else:
        print("Segmentation packages installed.", flush=True)


_bootstrap_segmentation()

# ---- Botkeep: the PSPNet lung model (273 MB) must exist in memory ONCE ---------
# * Weights go to ./models/_txrv (our own storage) and are deleted after loading.
# * The class is wrapped so every PSPNet() call returns the SAME instance, no
#   matter how xray/segmentation.py creates it. This must be installed BEFORE
#   `from xray import segmentation` below.
_PSP_FILE = "pspnet_chestxray_best_model_4.pth"
_PSP_URL = "https://github.com/mlmed/torchxrayvision/releases/download/v1/" + _PSP_FILE
_PSP_MIN_BYTES = 200_000_000          # real file is ~273 MB; anything smaller is broken
_SEG_CACHE = os.path.join(_BASE, "models", "_txrv")


def _ensure_psp_weights():
    import urllib.request
    os.makedirs(_SEG_CACHE, exist_ok=True)
    path = os.path.join(_SEG_CACHE, _PSP_FILE)
    if os.path.exists(path):
        if os.path.getsize(path) >= _PSP_MIN_BYTES:
            return True
        os.remove(path)               # partial / corrupt leftover
    tmp = path + ".part"
    try:
        print("  downloading", _PSP_URL, flush=True)
        urllib.request.urlretrieve(_PSP_URL, tmp)
        if os.path.getsize(tmp) < _PSP_MIN_BYTES:
            raise IOError("downloaded file is too small (%d bytes)" % os.path.getsize(tmp))
        os.replace(tmp, path)
        print("  downloaded", os.path.getsize(path), "bytes", flush=True)
        return True
    except Exception as e:
        print("  PSPNet weights download failed:", e, flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        return False


def _install_psp_cache():
    if not SEG_SERVER:
        return
    try:
        import torchxrayvision.baseline_models.chestx_det as _cx
    except Exception as e:
        print("  segmentation: cannot import torchxrayvision:", e, flush=True)
        return
    _cls = _cx.PSPNet
    if getattr(_cls, "_botkeep_cached", False):
        return
    # NOTE: the class itself must stay the same object (PSPNet.__init__ calls
    # super(PSPNet, self) by its module-level name), so we patch __new__/__init__
    # on it instead of replacing it.
    _orig_init = _cls.__init__
    _holder = {}

    def _new(cls, *args, **kwargs):
        if "obj" not in _holder:
            _holder["obj"] = object.__new__(cls)
        return _holder["obj"]

    def _init(self, *args, **kwargs):
        if self.__dict__.get("_botkeep_ready"):
            return                       # later PSPNet() calls: reuse the loaded model
        if not args:
            kwargs.setdefault("cache_dir", _SEG_CACHE)
        _ensure_psp_weights()
        _orig_init(self, *args, **kwargs)
        self._botkeep_ready = True

    _cls.__new__ = staticmethod(_new)
    _cls.__init__ = _init
    _cls._botkeep_cached = True


def _warmup_segmentation():
    """Load PSPNet once at start-up, BEFORE the classifiers (lowest RAM peak),
    so a problem shows in the console now and not in the middle of a demo."""
    if not SEG_SERVER:
        return
    print("Loading lung segmentation model (PSPNet)...", flush=True)
    import gc
    try:
        import torchxrayvision.baseline_models.chestx_det as _cx
        _cx.PSPNet()
        print("  loaded PSPNet (lung segmentation)", flush=True)
    except Exception as e:
        print("  FAIL lung segmentation:", e, flush=True)
    finally:
        gc.collect()
        _p = os.path.join(_SEG_CACHE, _PSP_FILE)
        if os.environ.get("KEEP_MODELS", "") != "1" and os.path.exists(_p):
            try:
                os.remove(_p)
            except OSError:
                pass


_install_psp_cache()
# -----------------------------------------------------------------------------


import numpy as np
import torch
try:
    torch.set_num_threads(min(2, os.cpu_count() or 2))
    torch.set_num_interop_threads(1)
except Exception:
    pass
import gradio as gr
if hasattr(gr, "set_static_paths"):
    try:
        gr.set_static_paths(paths=[os.path.join(_BASE, "assets"), "assets"])
    except Exception as _se:
        print(f"  static paths note: {_se}", flush=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import threading
_PLOT_LOCK = threading.Lock()
from matplotlib import font_manager as _fm

def _register_matplotlib_fonts():
    fonts_dir = os.path.join(_BASE, "assets", "fonts")
    if not os.path.isdir(fonts_dir):
        return
    loaded_sans = False
    loaded_mono = False
    for fname in sorted(os.listdir(fonts_dir)):
        if not fname.lower().endswith(".ttf"):
            continue
        fpath = os.path.join(fonts_dir, fname)
        try:
            _fm.fontManager.addfont(fpath)
            if fname.startswith("AnthropicSans"):
                loaded_sans = True
            elif fname.startswith("AnthropicMono"):
                loaded_mono = True
        except Exception as e:
            print(f"  font load skipped ({fname}): {e}", flush=True)
    if loaded_sans:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["AnthropicSans", "DejaVu Sans", "sans-serif"]
    if loaded_mono:
        plt.rcParams["font.monospace"] = ["AnthropicMono", "DejaVu Sans Mono", "monospace"]
    plt.rcParams["axes.unicode_minus"] = False

_register_matplotlib_fonts()
import pandas as pd

from PIL import Image
from torchvision import transforms

# Reuse the same model registry / Grad-CAM++ implementation as
# chest_xray_detection.py and predict.py (Phase 0 audit: this file used to
# hand-roll its own copy of both, which silently drifted out of sync).
#
# On a deployed HF Space, xray/ is copied to sit NEXT TO app.py (see
# DEPLOY_GUIDE.md), and Python already puts the script's own directory on
# sys.path — so the plain import below just works there. When running this
# file in place inside the full repo (xray/ one level up, in HuggingfaceDeploy/'s
# parent), fall back to adding that parent directory.
try:
    from xray.config import IMAGENET_MEAN, IMAGENET_STD
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from xray.config import IMAGENET_MEAN, IMAGENET_STD
from xray.gradcam import (calculate_activation_extent, compute_cam,
                          compute_cam_comparison)
from xray.models import MODEL_REGISTRY, build_model, checkpoint_path
from xray import segmentation as lung_seg
from pytorch_grad_cam.utils.image import show_cam_on_image

# ---- Botkeep: grad-cam 1.5.7 made `targets` a required positional argument ----
import pytorch_grad_cam.base_cam as _bc
_orig_cam_call = _bc.BaseCAM.__call__
def _cam_call(self, input_tensor, targets=None, aug_smooth=False, eigen_smooth=False):
    return _orig_cam_call(self, input_tensor, targets, aug_smooth, eigen_smooth)
_bc.BaseCAM.__call__ = _cam_call

# ── CONFIG ──────────────────────────────────────────────────
CLASS_NAMES = ['COVID-19', 'NORMAL', 'PNEUMONIA', 'TUBERCULOSIS']
NUM_CLASSES = len(CLASS_NAMES)
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_DIR  = "models"
RESULTS_DIR = "results"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

CLASS_COLORS = {
    'COVID-19':    '#dc2626',
    'NORMAL':      '#059669',
    'PNEUMONIA':   '#0284c7',
    'TUBERCULOSIS':'#d97706',
}


def _load_macro_f1_table():
    """Reads results/model_comparison.csv (written by chest_xray_detection.py)
    instead of a hardcoded snapshot, so this page can't silently go stale
    after retraining (Phase 0 audit finding)."""
    path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    col = "Macro_F1" if "Macro_F1" in df.columns else "Accuracy"
    return dict(zip(df["Model"], df[col]))


def _load_ensemble_weights(model_keys):
    path = os.path.join(RESULTS_DIR, "ensemble_weights.csv")
    if not os.path.exists(path):
        return {k: 1.0 / len(model_keys) for k in model_keys}
    df = pd.read_csv(path)
    wdict = dict(zip(df["model"], df["weight"]))
    total = sum(wdict.get(k, 0.0) for k in model_keys) or 1.0
    return {k: wdict.get(k, 0.0) / total for k in model_keys}


MODEL_SCORE = _load_macro_f1_table()  # {model_or_ensemble_name: macro-F1 or accuracy}

# ---- Botkeep: checkpoints are too big for disk/ZIP limits, so fetch them on start ----
# model_url.txt (or env MODEL_BASE_URL) holds a link into a public Hugging Face repo,
# e.g. https://huggingface.co/<user>/<repo>/resolve/main/best_convnext.pth
# The folder part of that link is used for ALL checkpoints (best_resnet50.pth, ...).
def _model_base_url():
    url = os.environ.get("MODEL_BASE_URL", "").strip() or os.environ.get("MODEL_URL", "").strip()
    if not url and os.path.exists("model_url.txt"):
        url = open("model_url.txt", encoding="utf-8").read().strip()
    if not url or "PASTE" in url:
        return ""
    if url.lower().endswith(".pth"):
        url = url.rsplit("/", 1)[0]
    return url.rstrip("/")

def _download_checkpoint(path):
    """Download one checkpoint next to MODELS_DIR. Returns True if the file now exists."""
    import urllib.request
    base = _model_base_url()
    if not base:
        print("  NO MODEL URL: put the download link in model_url.txt", flush=True)
        return False
    url = base + "/" + os.path.basename(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    try:
        print("  downloading", url, flush=True)
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
        print("  downloaded", os.path.getsize(path), "bytes", flush=True)
        return True
    except Exception as e:
        print("  download failed:", e, flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        return False

_warmup_segmentation()
print("Loading models...")
LOADED_MODELS = {}
# ACTIVE_MODELS (optional env, comma-separated registry keys) limits which models load.
# Default: ALL models in the registry.
_env_active = os.environ.get("ACTIVE_MODELS", "").strip()
_ACTIVE = [k.strip() for k in _env_active.split(",") if k.strip()] or list(MODEL_REGISTRY)
_KEEP_FILES = os.environ.get("KEEP_MODELS", "") == "1"   # keep downloaded .pth on disk
import gc
for mkey in MODEL_REGISTRY:
    if mkey not in _ACTIVE:
        continue
    if _is_excluded(mkey):
        print(f"  {mkey}: switched off on this server (EXCLUDE_MODELS)", flush=True)
        continue
    path = checkpoint_path(mkey, MODELS_DIR)
    downloaded = False
    if not os.path.exists(path):
        print(f"  {mkey}: not on disk, fetching", flush=True)
        downloaded = _download_checkpoint(path)
        if not downloaded:
            print(f"  SKIP {mkey} (no checkpoint)", flush=True)
            continue
    try:
        m = build_model(mkey, NUM_CLASSES, pretrained=False)
        _sd = torch.load(path, map_location=DEVICE, weights_only=False)
        m.load_state_dict(_sd)
        del _sd
        m.to(DEVICE).eval()
        LOADED_MODELS[mkey] = m
        print(f"  loaded {mkey}", flush=True)
    except Exception as e:
        print(f"  FAIL {mkey}: {e}", flush=True)
    finally:
        # only delete files THIS script downloaded (never your own local checkpoints)
        if downloaded and not _KEEP_FILES and os.path.exists(path):
            os.remove(path)
        gc.collect()
print(f"Ready: {len(LOADED_MODELS)} model(s) on {DEVICE}")
if LOADED_MODELS:
    try:
        _dummy = torch.zeros(1, 3, 224, 224, device=DEVICE)
        with torch.inference_mode():
            for _mk, _mm in LOADED_MODELS.items():
                _mm(_dummy)
        del _dummy
        print("Model warmup complete.", flush=True)
    except Exception as _we:
        print(f"Model warmup note: {_we}", flush=True)

ENSEMBLE_WEIGHTS = _load_ensemble_weights(list(LOADED_MODELS.keys())) if LOADED_MODELS else {}

# ── INFERENCE ────────────────────────────────────────────────
def predict_single(model, inp):
    with torch.inference_mode():
        probs = torch.softmax(model(inp), 1)[0].cpu().numpy()
    return int(np.argmax(probs)), probs

_SEG_LOCK = threading.Lock()
_SEG_CACHE_MEM = {}
_SEG_CACHE_MAX = 6


def _img_cache_key(img_u8_224: np.ndarray) -> str:
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(img_u8_224).tobytes()).hexdigest()


def _run_pspnet_full(raw_u8: np.ndarray, working_shape=(224, 224)) -> dict:
    """Run the already-loaded pretrained PSPNet once per unique image (cached in RAM)
    and return BOTH binary lung masks/bbox AND anatomical organ-coherence metrics
    used by Stage 2 Chest X-Ray validation."""
    if not lung_seg.is_available():
        return {"success": False, "error": "torchxrayvision is not installed on this deployment", "anatomy": None}

    key = f"{_img_cache_key(raw_u8)}|{working_shape[0]}x{working_shape[1]}"
    with _SEG_LOCK:
        cached = _SEG_CACHE_MEM.get(key)
        if cached is not None:
            return cached

    try:
        import torchxrayvision as xrv
        import torchvision

        model = lung_seg._get_model()
        img = lung_seg._to_single_channel_normalized(raw_u8)
        seg_tf = torchvision.transforms.Compose([
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(512),
        ])
        img_512 = seg_tf(img)
        tensor = torch.from_numpy(img_512).unsqueeze(0).float()
        tensor = tensor.to(next(model.parameters()).device)

        with torch.inference_mode():
            output = model(tensor)
            probs = torch.sigmoid(output)[0].cpu().numpy()  # (14, 512, 512)

        targets = list(model.targets)
        left_idx = targets.index("Left Lung")
        right_idx = targets.index("Right Lung")
        left_p = probs[left_idx]
        right_p = probs[right_idx]
        left_m512 = left_p > 0.5
        right_m512 = right_p > 0.5
        comb_m512 = left_m512 | right_m512

        left_frac = float(left_m512.mean())
        right_frac = float(right_m512.mean())
        lung_frac = float(comb_m512.mean())
        lung_peak = float(max(left_p.max(), right_p.max()))

        conf_vals = []
        if left_m512.any():
            conf_vals.append(left_p[left_m512])
        if right_m512.any():
            conf_vals.append(right_p[right_m512])
        lung_conf_mean = float(np.concatenate(conf_vals).mean()) if conf_vals else 0.0

        def _centroid(mask_bool):
            ys, xs = np.where(mask_bool)
            if len(xs) == 0:
                return 0.5, 0.5
            h5, w5 = mask_bool.shape
            return float(xs.mean() / w5), float(ys.mean() / h5)

        left_cx, _ = _centroid(left_m512)
        right_cx, _ = _centroid(right_m512)
        lung_cx, lung_cy = _centroid(comb_m512)
        bilateral_sep = abs(left_cx - right_cx) if (left_m512.any() and right_m512.any()) else 0.0

        min_lung_px = min(int(left_m512.sum()), int(right_m512.sum()))
        overlap_ratio = float((left_m512 & right_m512).sum() / min_lung_px) if min_lung_px > 0 else 0.0

        support_names = (
            "Heart", "Spine", "Mediastinum",
            "Left Clavicle", "Right Clavicle", "Aorta", "Facies Diaphragmatica",
        )
        support_count = 0
        spine_present = False
        heart_present = False
        for sname in support_names:
            if sname not in targets:
                continue
            sp = probs[targets.index(sname)]
            sm = sp > 0.5
            s_area = float(sm.mean())
            s_peak = float(sp.max())
            if s_area >= 0.005 and s_peak >= 0.65:
                support_count += 1
                if sname == "Spine" and s_area >= 0.012:
                    spine_present = True
                if sname in ("Heart", "Mediastinum") and s_area >= 0.012:
                    heart_present = True

        left_mask = lung_seg._resize_mask(left_m512, working_shape)
        right_mask = lung_seg._resize_mask(right_m512, working_shape)
        lung_mask = left_mask | right_mask
        bbox = lung_seg._mask_bbox(lung_mask)

        result = {
            "success": True,
            "error": None,
            "left_lung_mask": left_mask,
            "right_lung_mask": right_mask,
            "lung_mask": lung_mask,
            "bbox": bbox,
            "anatomy": {
                "left_frac": left_frac,
                "right_frac": right_frac,
                "lung_frac": lung_frac,
                "lung_conf_mean": lung_conf_mean,
                "lung_peak": lung_peak,
                "left_cx": left_cx,
                "right_cx": right_cx,
                "lung_cx": lung_cx,
                "lung_cy": lung_cy,
                "bilateral_sep": bilateral_sep,
                "overlap_ratio": overlap_ratio,
                "support_count": support_count,
                "spine_present": spine_present,
                "heart_present": heart_present,
            },
        }
    except Exception as e:
        print(f"PSPNet full inference err: {e}", flush=True)
        return {"success": False, "error": f"{type(e).__name__}: {e}", "anatomy": None}

    with _SEG_LOCK:
        if len(_SEG_CACHE_MEM) >= _SEG_CACHE_MAX:
            _SEG_CACHE_MEM.pop(next(iter(_SEG_CACHE_MEM)))
        _SEG_CACHE_MEM[key] = result
    return result


def _stage1_photometric_check(img_rgb: Image.Image):
    """Stage 1 (<5ms): Reject selfies, color photos, UI screenshots, white documents,
    blank frames, and extreme aspect ratios while allowing real X-rays (including
    phone-captured X-rays with uniform warm/cool lightbox tint or a minor desk border)."""
    w, h = img_rgb.size
    if min(w, h) < 64:
        return False, "Image resolution is too low to be a diagnostic chest X-ray."
    aspect = max(w / max(h, 1), h / max(w, 1))
    if aspect > 2.8:
        return False, "Image aspect ratio does not match a standard chest radiograph."

    arr = np.asarray(img_rgb.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    # Evaluate color diversity on the central 75% so a small colored desk/wall border around a photographed film is tolerated
    c = arr[28:196, 28:196, :]
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    raw_diff = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    raw_mean = float(raw_diff.mean())

    rf, gf, bf = r.ravel(), g.ravel(), b.ravel()
    def _pcorr(a, b_):
        sa, sb = float(a.std()), float(b_.std())
        if sa < 1e-4 or sb < 1e-4:
            return 1.0
        return float(np.corrcoef(a, b_)[0, 1])
    min_corr = min(_pcorr(rf, gf), _pcorr(gf, bf), _pcorr(rf, bf))

    # Remove single global lighting tint (gray-world white balance)
    rm, gm, bm = max(float(r.mean()), 0.05), max(float(g.mean()), 0.05), max(float(b.mean()), 0.05)
    m_all = (rm + gm + bm) / 3.0
    r_wb = np.clip(r * (m_all / rm), 0.0, 1.0)
    g_wb = np.clip(g * (m_all / gm), 0.0, 1.0)
    b_wb = np.clip(b * (m_all / bm), 0.0, 1.0)
    wb_diff = np.maximum(np.maximum(r_wb, g_wb), b_wb) - np.minimum(np.minimum(r_wb, g_wb), b_wb)
    wb_mean = float(wb_diff.mean())
    wb_p90 = float(np.percentile(wb_diff, 90))

    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    c_lum = 0.299 * r + 0.587 * g + 0.114 * b
    lum_std = float(lum.std())
    c_lum_std = float(c_lum.std())
    bright_frac = float((lum > 0.90).mean())
    dark_frac = float((lum < 0.04).mean())

    if lum_std < 0.045 or c_lum_std < 0.035:
        return False, "Image appears blank or has insufficient radiographic contrast."
    if bright_frac > 0.58:
        return False, "Bright document, text page, or screenshot detected instead of a chest X-ray."
    if dark_frac > 0.85:
        return False, "Image is predominantly dark and lacks visible thoracic anatomy."
    if wb_mean > 0.020 or wb_p90 > 0.048 or (min_corr < 0.985 and raw_mean > 0.025):
        return False, "Color photograph or non-radiograph image detected (chest X-rays are monochromatic grayscale scans)."

    return True, ""


def _stage2_anatomy_check(anatomy: dict):
    """Stage 2: Verify thoracic chest X-ray anatomy from PSPNet's 14 organ probability maps.
    Catches B&W selfies, hand/limb/dental X-rays, brain MRIs, dark screenshots, and random grayscale images
    while preserving severe pathology chest X-rays (including unilateral white-out effusion)."""
    if not anatomy:
        return True, ""

    lung_frac = anatomy["lung_frac"]
    left_frac = anatomy["left_frac"]
    right_frac = anatomy["right_frac"]
    lung_conf = anatomy["lung_conf_mean"]
    lung_peak = anatomy["lung_peak"]
    lung_cx = anatomy["lung_cx"]
    lung_cy = anatomy["lung_cy"]
    bilateral_sep = anatomy["bilateral_sep"]
    overlap_ratio = anatomy["overlap_ratio"]
    support_count = anatomy["support_count"]
    spine_present = anatomy["spine_present"]

    if lung_frac < 0.06 or lung_frac > 0.72:
        return False, "No valid thoracic lung fields were detected in this image."
    if lung_peak < 0.72 or lung_conf < 0.62:
        return False, "Detected structures do not match chest X-ray lung anatomy with sufficient confidence."
    if not (0.15 <= lung_cx <= 0.85 and 0.15 <= lung_cy <= 0.85):
        return False, "Lung region framing does not match a frontal chest radiograph."

    bilateral_ok = (
        left_frac >= 0.015
        and right_frac >= 0.015
        and bilateral_sep >= 0.12
        and overlap_ratio <= 0.25
        and support_count >= 2
    )
    severe_unilateral_ok = (
        max(left_frac, right_frac) >= 0.08
        and lung_conf >= 0.72
        and spine_present
        and support_count >= 3
    )

    if not (bilateral_ok or severe_unilateral_ok):
        return False, "Anatomical chest structures (bilateral lungs, spine, and mediastinum) were not clearly identified."

    return True, ""


def _validate_chest_xray(img_rgb: Image.Image, raw_u8: np.ndarray = None):
    """2-Stage Chest X-Ray Gatekeeper:
    1) Instant photometric & structural screening (<5 ms).
    2) Pretrained PSPNet anatomical thoracic verification (cached for Grad-CAM++ & Lung Segmentation).
    Returns (is_valid, reason, stage_label, seg_dict_or_None)."""
    ok1, reason1 = _stage1_photometric_check(img_rgb)
    if not ok1:
        return False, reason1, "Stage 1 · Image Screening", None

    if not lung_seg.is_available():
        return True, "", "Stage 1 · Passed", None

    if raw_u8 is None:
        raw_u8 = np.array(img_rgb.resize((224, 224)), dtype=np.uint8)
    seg = _run_pspnet_full(raw_u8, working_shape=raw_u8.shape[:2])
    if seg.get("success") and seg.get("anatomy") is not None:
        ok2, reason2 = _stage2_anatomy_check(seg["anatomy"])
        if not ok2:
            return False, reason2, "Stage 2 · Anatomical Check", seg
    return True, "", "Verified Chest X-Ray", seg


def _build_invalid_xray_html(reason: str, stage: str = "Input Validation"):
    import html as _html
    return f"""
<div class="report-card invalid-xray-card" role="alert">
    <div class="invalid-badge">
        <span class="invalid-dot"></span> Valid Chest X-Ray Not Detected &middot; {_html.escape(stage)}
    </div>
    <div class="invalid-icon-wrap" aria-hidden="true">
        <svg viewBox="0 0 64 64" width="52" height="52" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="4" y="4" width="56" height="56" rx="16" fill="#fef2f2" stroke="#fca5a5" stroke-width="2"/>
            <path d="M32 18v16" stroke="#dc2626" stroke-width="3.4" stroke-linecap="round"/>
            <circle cx="32" cy="43" r="2.6" fill="#dc2626"/>
        </svg>
    </div>
    <div class="invalid-title">Please Upload a Frontal Chest X-Ray</div>
    <div class="invalid-reason">{_html.escape(reason)}</div>
    <div class="invalid-tips">
        <div class="invalid-tip-item"><strong>✓ Frontal View</strong><span>Standard PA or AP chest radiograph</span></div>
        <div class="invalid-tip-item"><strong>✓ Grayscale Scan</strong><span>Original X-ray export (JPG / PNG)</span></div>
        <div class="invalid-tip-item"><strong>✓ Clear Framing</strong><span>Full thoracic lung fields visible</span></div>
    </div>
    <div class="report-note">
        Disease classification and XAI heatmaps are automatically paused for non-radiograph
        uploads (such as selfies, color photos, documents, or non-chest scans) to prevent
        misleading diagnostic predictions.
    </div>
</div>
"""


def _build_invalid_panel_html(reason: str):
    import html as _html
    return f"""
<div class="invalid-panel-notice" role="status">
    <span class="invalid-panel-pill">⚠️ Skipped</span>
    <span class="invalid-panel-text">Upload a valid frontal chest X-ray to run this panel. ({_html.escape(reason)})</span>
</div>
"""


def get_gradcam(model, key, inp, raw_np, precomputed_seg=None):
    """Grad-CAM++ (primary explainability method) via the shared xray.gradcam
    module — reuses cached PSPNet lung segmentation when available so we never
    run PSPNet twice on the same image."""
    lung_mask = None
    if precomputed_seg and precomputed_seg.get("success"):
        lung_mask = precomputed_seg.get("lung_mask")
    elif lung_seg.is_available():
        try:
            seg = _run_pspnet_full((raw_np * 255).astype(np.uint8), working_shape=raw_np.shape[:2])
            if seg.get("success"):
                lung_mask = seg["lung_mask"]
        except Exception as e:
            print(f"Lung segmentation err ({key}): {e}")
    try:
        heatmap = compute_cam(model, key, inp, method="gradcam++")
        cam_img = show_cam_on_image(raw_np.astype(np.float32), heatmap, use_rgb=True)
        activation = calculate_activation_extent(heatmap, raw_np, lung_mask=lung_mask)
        return cam_img, activation, lung_mask
    except Exception as e:
        print(f"Grad-CAM++ err ({key}): {e}")
        return None, None, None


def _load_asset_data_uri(filename):
    """Load a thesis visual from ./assets as an inline data URI for reliable Gradio rendering."""
    import base64
    path = os.path.join(_BASE, "assets", filename)
    if not os.path.exists(path):
        return ""
    try:
        ext = os.path.splitext(filename)[1].lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
        with open(path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception:
        return ""


def _radiograph_svg(uid, extra_layers="", viewbox="0 0 220 220"):
    """Reusable crisp clinical chest-radiograph SVG illustration with unique gradient IDs."""
    return (
        f'<svg viewBox="{viewbox}" preserveAspectRatio="xMidYMid slice" '
        f'class="thesis-svg" xmlns="http://www.w3.org/2000/svg" role="img" aria-hidden="true">'
        f'<defs>'
        f'<radialGradient id="{uid}-bg" cx="50%" cy="48%" r="65%">'
        f'<stop offset="0%" stop-color="#1e2d3b"/>'
        f'<stop offset="65%" stop-color="#121b24"/>'
        f'<stop offset="100%" stop-color="#090e14"/>'
        f'</radialGradient>'
        f'<linearGradient id="{uid}-spine" x1="0%" y1="0%" x2="100%" y2="0%">'
        f'<stop offset="0%" stop-color="#475569" stop-opacity="0.35"/>'
        f'<stop offset="50%" stop-color="#94a3b8" stop-opacity="0.65"/>'
        f'<stop offset="100%" stop-color="#475569" stop-opacity="0.35"/>'
        f'</linearGradient>'
        f'<radialGradient id="{uid}-heart" cx="45%" cy="45%" r="55%">'
        f'<stop offset="0%" stop-color="#cbd5e1" stop-opacity="0.34"/>'
        f'<stop offset="100%" stop-color="#64748b" stop-opacity="0.06"/>'
        f'</radialGradient>'
        f'<radialGradient id="{uid}-cam1" cx="50%" cy="50%" r="50%">'
        f'<stop offset="0%" stop-color="#ef4444" stop-opacity="0.92"/>'
        f'<stop offset="38%" stop-color="#f97316" stop-opacity="0.72"/>'
        f'<stop offset="68%" stop-color="#eab308" stop-opacity="0.44"/>'
        f'<stop offset="88%" stop-color="#22d3ee" stop-opacity="0.22"/>'
        f'<stop offset="100%" stop-color="#1d4ed8" stop-opacity="0"/>'
        f'</radialGradient>'
        f'<radialGradient id="{uid}-cam2" cx="50%" cy="50%" r="50%">'
        f'<stop offset="0%" stop-color="#ef4444" stop-opacity="0.95"/>'
        f'<stop offset="36%" stop-color="#f59e0b" stop-opacity="0.74"/>'
        f'<stop offset="66%" stop-color="#facc15" stop-opacity="0.45"/>'
        f'<stop offset="86%" stop-color="#38bdf8" stop-opacity="0.24"/>'
        f'<stop offset="100%" stop-color="#1d4ed8" stop-opacity="0"/>'
        f'</radialGradient>'
        f'<radialGradient id="{uid}-cam-wide" cx="50%" cy="50%" r="50%">'
        f'<stop offset="0%" stop-color="#ef4444" stop-opacity="0.80"/>'
        f'<stop offset="45%" stop-color="#f97316" stop-opacity="0.58"/>'
        f'<stop offset="78%" stop-color="#eab308" stop-opacity="0.34"/>'
        f'<stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>'
        f'</radialGradient>'
        f'</defs>'
        f'<rect width="220" height="220" fill="url(#{uid}-bg)"/>'
        f'<ellipse cx="110" cy="122" rx="92" ry="86" fill="#cbd5e1" fill-opacity="0.06"/>'
        f'<text x="16" y="39" fill="#cbd5e1" fill-opacity="0.68" '
        f'font-family="AnthropicMono, monospace" font-size="11" font-weight="700">R</text>'
        f'<path d="M98 48 Q72 42 40 56" fill="none" stroke="#94a3b8" stroke-opacity="0.42" stroke-width="5" stroke-linecap="round"/>'
        f'<path d="M122 48 Q148 42 180 56" fill="none" stroke="#94a3b8" stroke-opacity="0.42" stroke-width="5" stroke-linecap="round"/>'
        f'<g fill="none" stroke="#94a3b8" stroke-opacity="0.28" stroke-width="5.5" stroke-linecap="round">'
        f'<path d="M98 62 Q68 62 42 74"/><path d="M122 62 Q152 62 178 74"/>'
        f'<path d="M98 79 Q64 80 38 94"/><path d="M122 79 Q156 80 182 94"/>'
        f'<path d="M98 96 Q62 98 37 113"/><path d="M122 96 Q158 98 183 113"/>'
        f'<path d="M98 113 Q62 116 38 131"/><path d="M122 113 Q158 116 182 131"/>'
        f'<path d="M98 130 Q65 134 42 148"/><path d="M122 130 Q155 134 178 148"/>'
        f'<path d="M98 147 Q69 151 47 164"/><path d="M122 147 Q151 151 173 164"/>'
        f'</g>'
        f'<path d="M97 52 C74 52 50 78 46 122 C44 146 46 164 52 170 C68 164 84 162 97 162 Z" fill="#070d14" fill-opacity="0.48"/>'
        f'<path d="M123 52 C146 52 170 78 174 122 C176 146 174 164 168 170 C152 164 136 162 123 162 Z" fill="#070d14" fill-opacity="0.48"/>'
        f'<rect x="100" y="18" width="20" height="184" rx="5" fill="url(#{uid}-spine)"/>'
        f'<ellipse cx="118" cy="134" rx="22" ry="30" transform="rotate(-10 118 134)" fill="url(#{uid}-heart)"/>'
        f'{extra_layers}'
        f'</svg>'
    )


_SVG_LUNG_SEG_LAYER = (
    '<path d="M97 50 C74 52 50 78 46 122 C44 146 46 164 52 170 C68 164 84 162 97 162 Z" '
    'fill="#10b981" fill-opacity="0.34" stroke="#34d399" stroke-width="2.6" stroke-linejoin="round"/>'
    '<path d="M123 50 C146 52 170 78 174 122 C176 146 174 164 168 170 C152 164 136 162 123 162 Z" '
    'fill="#10b981" fill-opacity="0.34" stroke="#34d399" stroke-width="2.6" stroke-linejoin="round"/>'
)

_SVG_LUNG_CONTOUR_LAYER = (
    '<path d="M97 50 C74 52 50 78 46 122 C44 146 46 164 52 170 C68 164 84 162 97 162 Z" '
    'fill="none" stroke="#4ade80" stroke-opacity="0.82" stroke-width="1.9" stroke-linejoin="round"/>'
    '<path d="M123 50 C146 52 170 78 174 122 C176 146 174 164 168 170 C152 164 136 162 123 162 Z" '
    'fill="none" stroke="#4ade80" stroke-opacity="0.82" stroke-width="1.9" stroke-linejoin="round"/>'
)


def _svg_campp_layer(uid):
    return (
        f'<ellipse cx="76" cy="122" rx="44" ry="48" fill="url(#{uid}-cam1)"/>'
        f'<ellipse cx="146" cy="108" rx="42" ry="44" fill="url(#{uid}-cam2)"/>'
        + _SVG_LUNG_CONTOUR_LAYER
        + '<rect x="46" y="64" width="128" height="106" rx="2" fill="none" stroke="#ef4444" stroke-width="2.6"/>'
    )


def _svg_cam_baseline_layer(uid):
    return (
        f'<ellipse cx="110" cy="116" rx="76" ry="62" fill="url(#{uid}-cam-wide)"/>'
        + _SVG_LUNG_CONTOUR_LAYER
        + '<rect x="34" y="54" width="152" height="122" rx="2" fill="none" stroke="#ef4444" stroke-width="2.4" stroke-dasharray="6 4"/>'
    )


def _build_welcome_report_html():
    svg_xray = _radiograph_svg("cxr1")
    svg_seg = _radiograph_svg("cxr2", _SVG_LUNG_SEG_LAYER)
    svg_cam = _radiograph_svg("cxr3", _svg_campp_layer("cxr3"))

    def _card(svg_markup, step, title, desc):
        return (
            '<div class="thesis-card">'
            f'<div class="thesis-media">{svg_markup}<span class="thesis-step">{step}</span></div>'
            f'<div class="thesis-card-title">{title}</div>'
            f'<div class="thesis-card-desc">{desc}</div>'
            '</div>'
        )

    cards_html = "".join([
        _card(svg_xray, "01", "Chest X-Ray Input", "Standardized frontal radiograph"),
        _card(svg_seg,  "02", "Lung Segmentation", "Anatomical PSPNet lung boundary"),
        _card(svg_cam,  "03", "Grad-CAM++ XAI",    "Key diagnostic region heatmap"),
    ])

    return f"""
<div class="report-card empty-report">
    <div class="empty-badge">
        <span class="pulse-dot"></span> Clinical AI Diagnostic System Ready
    </div>
    <div class="empty-title">Upload a Chest X-Ray to Begin Screening</div>
    <div class="empty-sub">
        Your radiograph is processed automatically to predict <b>COVID-19</b>, <b>Normal</b>,
        <b>Pneumonia</b>, or <b>Tuberculosis</b> and generate a structured diagnostic report.
    </div>
    <div class="thesis-gallery">
        {cards_html}
    </div>
    <div class="empty-hint">
        Want to inspect Grad-CAM++ heatmaps, lung segmentation, or model charts?
        Click <b>🔬 Technical Details (How It Works)</b> on the left panel.
    </div>
</div>
"""


def _build_gradcam_preview_html():
    p1 = _radiograph_svg("gcam1")
    p2 = _radiograph_svg("gcam2", _svg_campp_layer("gcam2"))
    return f"""
<div class="svg-preview-shell">
    <div class="svg-preview-hdr">
        <span class="svg-preview-pill">Illustrative SVG Preview</span>
        <span class="svg-preview-sub">Upload a chest X-Ray for live Grad-CAM++ localization</span>
    </div>
    <div class="svg-preview-grid cols-2">
        <div class="svg-panel-card">
            <div class="svg-panel-media">{p1}<span class="svg-tag-bl">Original X-Ray</span></div>
            <div class="svg-panel-cap">Standardized 224&times;224 frontal radiograph input</div>
        </div>
        <div class="svg-panel-card">
            <div class="svg-panel-media">{p2}<span class="svg-tag-bl accent">Grad-CAM++ &middot; XAI</span></div>
            <div class="svg-panel-cap">Class-discriminative heatmap, lung contour &amp; peak bounding box</div>
        </div>
    </div>
</div>
"""


def _build_cmp_preview_html():
    p1 = _radiograph_svg("cmp1")
    p2 = _radiograph_svg("cmp2", _svg_cam_baseline_layer("cmp2"))
    p3 = _radiograph_svg("cmp3", _svg_campp_layer("cmp3"))
    return f"""
<div class="svg-preview-shell">
    <div class="svg-preview-hdr">
        <span class="svg-preview-pill">Illustrative SVG Preview</span>
        <span class="svg-preview-sub">Upload an X-Ray and click <b>Grad-CAM vs ++</b> to compare live heatmaps</span>
    </div>
    <div class="svg-preview-grid cols-3">
        <div class="svg-panel-card">
            <div class="svg-panel-media">{p1}<span class="svg-tag-bl">Original X-Ray</span></div>
            <div class="svg-panel-cap">Input chest radiograph</div>
        </div>
        <div class="svg-panel-card">
            <div class="svg-panel-media">{p2}<span class="svg-tag-bl">Grad-CAM (Baseline)</span></div>
            <div class="svg-panel-cap">Broader spatial attention map</div>
        </div>
        <div class="svg-panel-card">
            <div class="svg-panel-media">{p3}<span class="svg-tag-bl accent">Grad-CAM++ (Primary)</span></div>
            <div class="svg-panel-cap">Sharper multi-region focus &amp; bbox</div>
        </div>
    </div>
</div>
"""


def _build_seg_preview_html():
    p1 = _radiograph_svg("seg1")
    p2 = _radiograph_svg(
        "seg2",
        '<rect width="220" height="220" fill="#030712" fill-opacity="0.34"/>' + _SVG_LUNG_SEG_LAYER,
    )
    # Zoomed Lung-ROI crop viewBox focusing strictly on the segmented lung fields
    p3 = _radiograph_svg("seg3", _SVG_LUNG_CONTOUR_LAYER, viewbox="36 42 148 138")
    return f"""
<div class="svg-preview-shell">
    <div class="svg-preview-hdr">
        <span class="svg-preview-pill">Illustrative SVG Preview</span>
        <span class="svg-preview-sub">Upload an X-Ray and click <b>Lung Segmentation</b> for live PSPNet boundaries</span>
    </div>
    <div class="svg-preview-grid cols-3">
        <div class="svg-panel-card">
            <div class="svg-panel-media">{p1}<span class="svg-tag-bl">Original X-Ray</span></div>
            <div class="svg-panel-cap">Full-frame chest radiograph</div>
        </div>
        <div class="svg-panel-card">
            <div class="svg-panel-media">{p2}<span class="svg-tag-bl accent">Predicted Lung Mask</span></div>
            <div class="svg-panel-cap">Pretrained PSPNet anatomical contour</div>
        </div>
        <div class="svg-panel-card">
            <div class="svg-panel-media">{p3}<span class="svg-tag-bl">Lung-ROI Crop</span></div>
            <div class="svg-panel-cap">Tightly cropped thoracic lung region</div>
        </div>
    </div>
</div>
"""


def _build_prob_preview_html():
    bars = "".join(
        f'<div class="viz-bar-row">'
        f'<div class="viz-bar-label"><span class="prob-dot" style="background:{CLASS_COLORS[cn]}"></span>{cn}</div>'
        f'<div class="viz-bar-track"><div class="viz-bar-fill viz-skel-bar" style="width:{w}%;background:{CLASS_COLORS[cn]}"></div></div>'
        f'<div class="viz-bar-val viz-muted-val">--%</div>'
        f'</div>'
        for cn, w in (("COVID-19", 68), ("NORMAL", 22), ("PNEUMONIA", 34), ("TUBERCULOSIS", 16))
    )
    donut_svg = (
        '<svg viewBox="0 0 128 128" class="viz-donut-svg" aria-label="Probability Preview">'
        '<circle cx="64" cy="64" r="44" fill="none" stroke="var(--panel)" stroke-width="18" />'
        '<circle cx="64" cy="64" r="44" fill="none" stroke="var(--acc)" stroke-opacity="0.38" '
        'stroke-width="18" stroke-dasharray="140 136" stroke-linecap="round" transform="rotate(-90 64 64)" />'
        '<text x="64" y="61" text-anchor="middle" class="viz-donut-pct">--%</text>'
        '<text x="64" y="75" text-anchor="middle" class="viz-donut-lbl">AWAITING X-RAY</text>'
        '</svg>'
    )
    legend = "".join(
        f'<div class="viz-leg-item"><span class="prob-dot" style="background:{CLASS_COLORS[cn]}"></span>'
        f'<span class="viz-leg-name">{cn}</span><span class="viz-leg-val">--%</span></div>'
        for cn in CLASS_NAMES
    )
    return f"""
<div class="svg-preview-shell">
    <div class="svg-preview-hdr">
        <span class="svg-preview-pill">SVG Preview</span>
        <span class="svg-preview-sub">Upload an X-Ray to compute live 4-class probabilities</span>
    </div>
    <div class="viz-grid-2">
        <div class="viz-card">
            <div class="viz-title">Class Probabilities &mdash; Bar Chart</div>
            <div class="viz-bars">{bars}</div>
        </div>
        <div class="viz-card">
            <div class="viz-title">Class Probabilities &mdash; Distribution</div>
            <div class="viz-donut-wrap">
                {donut_svg}
                <div class="viz-legend">{legend}</div>
            </div>
        </div>
    </div>
</div>
"""


def _build_breakdown_preview_html():
    cards = "".join(
        f'<div class="viz-sc-row">'
        f'<div class="viz-sc-bg" style="width:{w}%;background:{CLASS_COLORS[cn]}"></div>'
        f'<span class="viz-sc-name">{cn}</span>'
        f'<span class="viz-sc-val viz-muted-val">--%</span>'
        f'</div>'
        for cn, w in (("COVID-19", 55), ("NORMAL", 28), ("PNEUMONIA", 36), ("TUBERCULOSIS", 20))
    )
    radar_svg = (
        '<svg viewBox="0 0 240 184" class="viz-radar-svg" aria-label="Radar Preview">'
        '<polygon points="120,76.5 135.5,92 120,107.5 104.5,92" fill="none" stroke="var(--bdr)" stroke-width="1"/>'
        '<polygon points="120,61 151,92 120,123 89,92" fill="none" stroke="var(--bdr)" stroke-width="1"/>'
        '<polygon points="120,45.5 166.5,92 120,138.5 73.5,92" fill="none" stroke="var(--bdr)" stroke-width="1"/>'
        '<polygon points="120,30 182,92 120,154 58,92" fill="none" stroke="var(--bdr)" stroke-width="1"/>'
        '<line x1="120" y1="30" x2="120" y2="154" stroke="var(--bdr)" stroke-width="1"/>'
        '<line x1="58" y1="92" x2="182" y2="92" stroke="var(--bdr)" stroke-width="1"/>'
        '<polygon points="120,48 152,92 120,124 94,92" fill="var(--acc)" fill-opacity="0.16" '
        'stroke="var(--acc)" stroke-width="1.8" stroke-dasharray="4 3"/>'
        '<text x="120" y="19" text-anchor="middle" class="viz-radar-lbl">COVID-19</text>'
        '<text x="191" y="95.5" text-anchor="start" class="viz-radar-lbl">NORMAL</text>'
        '<text x="120" y="172" text-anchor="middle" class="viz-radar-lbl">PNEUMONIA</text>'
        '<text x="49" y="95.5" text-anchor="end" class="viz-radar-lbl">TB</text>'
        '</svg>'
    )
    return f"""
<div class="svg-preview-shell">
    <div class="svg-preview-hdr">
        <span class="svg-preview-pill">SVG Preview</span>
        <span class="svg-preview-sub">Upload an X-Ray to view live score cards &amp; radar profile</span>
    </div>
    <div class="viz-grid-2">
        <div class="viz-card">
            <div class="viz-title">Model Breakdown &mdash; Score Cards</div>
            <div class="viz-sc-list">{cards}</div>
        </div>
        <div class="viz-card">
            <div class="viz-title">Model Breakdown &mdash; Radar</div>
            <div class="viz-radar-wrap">{radar_svg}</div>
        </div>
    </div>
</div>
"""


_WELCOME_REPORT_HTML = _build_welcome_report_html()
_EMPTY_GRADCAM_HTML = _build_gradcam_preview_html()
_EMPTY_CMP_HTML = _build_cmp_preview_html()
_EMPTY_SEG_HTML = _build_seg_preview_html()
_EMPTY_PROB_HTML = _build_prob_preview_html()
_EMPTY_BREAKDOWN_HTML = _build_breakdown_preview_html()


def _pil_to_data_uri(img_rgb, max_side=280):
    """Fast (<2ms) inline JPEG data URI for displaying the uploaded original X-ray inside ready cards."""
    import base64, io as _io
    try:
        im = img_rgb.copy()
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = _io.BytesIO()
        im.save(buf, format="JPEG", quality=84, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""


def _loading_card_html(title, subtitle, compact=False):
    """Crisp clinical scanning/loading animation shown while uploading, predicting, or generating XAI."""
    import html as _html
    cls = "cxr-loader-card is-compact" if compact else "cxr-loader-card"
    return f"""
<div class="{cls}" role="status" aria-live="polite">
    <div class="cxr-loader-ring" aria-hidden="true">
        <span class="cxr-ring-outer"></span>
        <span class="cxr-ring-inner"></span>
        <span class="cxr-ring-dot"></span>
    </div>
    <div class="cxr-loader-title">{_html.escape(title)}</div>
    <div class="cxr-loader-sub">{_html.escape(subtitle)}</div>
    <div class="cxr-loader-bar" aria-hidden="true"><span></span></div>
</div>
"""


def _build_gradcam_ready_html(img_uri, pred="", conf=0.0):
    """Shows the uploaded original X-ray in Grad-CAM++ XAI panel before the heatmap toggle is enabled."""
    import html as _html
    badge = f"Original X-Ray &middot; {_html.escape(pred)} {conf*100:.1f}%" if pred else "Original X-Ray"
    orig_media = (
        f'<img src="{img_uri}" alt="Uploaded Chest X-Ray" class="ready-xray-img" />'
        if img_uri else _radiograph_svg("gcamr1")
    )
    return f"""
<div class="svg-preview-shell">
    <div class="svg-preview-hdr">
        <span class="svg-preview-pill ready-pill">Original X-Ray Loaded</span>
        <span class="svg-preview-sub">Check <b>🔥 Show Grad-CAM++ heatmap (XAI)</b> on the left panel to generate live overlay</span>
    </div>
    <div class="svg-preview-grid cols-2">
        <div class="svg-panel-card">
            <div class="svg-panel-media">{orig_media}<span class="svg-tag-bl accent">{badge}</span></div>
            <div class="svg-panel-cap">Uploaded frontal chest radiograph</div>
        </div>
        <div class="svg-panel-card ready-await-card">
            <div class="ready-await-inner">
                <div class="ready-await-icon" aria-hidden="true">🔥</div>
                <div class="ready-await-title">Grad-CAM++ Heatmap Ready</div>
                <div class="ready-await-desc">Toggle <b>Show Grad-CAM++ heatmap (XAI)</b> to compute saliency map, lung contour &amp; peak activation box.</div>
            </div>
        </div>
    </div>
</div>
"""


def _build_cmp_ready_html(img_uri, pred="", conf=0.0):
    """Shows the uploaded original X-ray in Grad-CAM vs Grad-CAM++ section until the user clicks Compare."""
    import html as _html
    badge = f"Original X-Ray &middot; {_html.escape(pred)} {conf*100:.1f}%" if pred else "Original X-Ray"
    orig_media = (
        f'<img src="{img_uri}" alt="Uploaded Chest X-Ray" class="ready-xray-img" />'
        if img_uri else _radiograph_svg("cmpr1")
    )
    return f"""
<div class="svg-preview-shell">
    <div class="svg-preview-hdr">
        <span class="svg-preview-pill ready-pill">Original X-Ray Loaded</span>
        <span class="svg-preview-sub">Click <b>🔬 Grad-CAM vs ++</b> on the left panel to compare live heatmaps</span>
    </div>
    <div class="svg-preview-grid cols-3">
        <div class="svg-panel-card">
            <div class="svg-panel-media">{orig_media}<span class="svg-tag-bl accent">{badge}</span></div>
            <div class="svg-panel-cap">Uploaded chest radiograph</div>
        </div>
        <div class="svg-panel-card ready-await-card">
            <div class="ready-await-inner">
                <div class="ready-await-icon" aria-hidden="true">🎯</div>
                <div class="ready-await-title">Grad-CAM (Baseline)</div>
                <div class="ready-await-desc">Click <b>Grad-CAM vs ++</b> to compute baseline spatial attention.</div>
            </div>
        </div>
        <div class="svg-panel-card ready-await-card">
            <div class="ready-await-inner">
                <div class="ready-await-icon" aria-hidden="true">🔬</div>
                <div class="ready-await-title">Grad-CAM++ (Primary)</div>
                <div class="ready-await-desc">Side-by-side sharper multi-region localization &amp; extent metrics.</div>
            </div>
        </div>
    </div>
</div>
"""


def _build_seg_ready_html(img_uri):
    """Shows the uploaded original X-ray in Lung Segmentation section until the user clicks Lung Segmentation."""
    orig_media = (
        f'<img src="{img_uri}" alt="Uploaded Chest X-Ray" class="ready-xray-img" />'
        if img_uri else _radiograph_svg("segr1")
    )
    return f"""
<div class="svg-preview-shell">
    <div class="svg-preview-hdr">
        <span class="svg-preview-pill ready-pill">Original X-Ray Loaded</span>
        <span class="svg-preview-sub">Click <b>🫁 Lung Segmentation</b> on the left panel to run pretrained PSPNet</span>
    </div>
    <div class="svg-preview-grid cols-3">
        <div class="svg-panel-card">
            <div class="svg-panel-media">{orig_media}<span class="svg-tag-bl accent">Original X-Ray</span></div>
            <div class="svg-panel-cap">Uploaded chest radiograph</div>
        </div>
        <div class="svg-panel-card ready-await-card">
            <div class="ready-await-inner">
                <div class="ready-await-icon" aria-hidden="true">🫁</div>
                <div class="ready-await-title">Predicted Lung Mask</div>
                <div class="ready-await-desc">Click <b>Lung Segmentation</b> to infer anatomical lung boundaries.</div>
            </div>
        </div>
        <div class="svg-panel-card ready-await-card">
            <div class="ready-await-inner">
                <div class="ready-await-icon" aria-hidden="true">✂️</div>
                <div class="ready-await-title">Lung-ROI Crop</div>
                <div class="ready-await-desc">Automatic thoracic lung region bounding-box crop.</div>
            </div>
        </div>
    </div>
</div>
"""

_CLASS_SUMMARY = {
    "NORMAL": (
        "No radiographic patterns associated with COVID-19, Pneumonia, or Tuberculosis "
        "were detected by the AI model."
    ),
    "COVID-19": (
        "Radiographic patterns consistent with COVID-19 were detected. "
        "Please consult a qualified physician for clinical confirmation."
    ),
    "PNEUMONIA": (
        "Radiographic patterns consistent with Pneumonia were detected. "
        "Please consult a qualified physician for clinical confirmation."
    ),
    "TUBERCULOSIS": (
        "Radiographic patterns consistent with Tuberculosis were detected. "
        "Please consult a qualified physician for clinical confirmation."
    ),
}


def _html_prob(probs, model_name):
    """Instant (<1ms) inline HTML/SVG Bar + Donut chart — zero Matplotlib overhead, native Light/Dark support."""
    import math, html as _html
    display_name = _DISPLAY_NAME.get(model_name, model_name)
    probs = np.asarray(probs, dtype=float)
    best_idx = int(np.argmax(probs))

    bars_html = []
    for i, (cn, p) in enumerate(zip(CLASS_NAMES, probs)):
        pct = float(p) * 100.0
        col = CLASS_COLORS.get(cn, '#059669')
        is_best = (i == best_idx)
        bars_html.append(
            f'<div class="viz-bar-row {"is-best" if is_best else ""}">'
            f'<div class="viz-bar-label"><span class="prob-dot" style="background:{col}"></span>{_html.escape(cn)}</div>'
            f'<div class="viz-bar-track"><div class="viz-bar-fill" style="width:{max(pct, 0.8):.2f}%;background:{col}"></div></div>'
            f'<div class="viz-bar-val">{pct:.1f}%</div>'
            f'</div>'
        )

    r = 44.0
    circ = 2.0 * math.pi * r
    offset = 0.0
    segs = []
    legend_rows = []
    for i, (cn, p) in enumerate(zip(CLASS_NAMES, probs)):
        val = max(float(p), 0.0)
        col = CLASS_COLORS.get(cn, '#059669')
        seg_len = val * circ
        if seg_len > 0.25:
            segs.append(
                f'<circle cx="64" cy="64" r="{r:.1f}" fill="none" stroke="{col}" '
                f'stroke-width="18" stroke-dasharray="{seg_len:.2f} {circ:.2f}" '
                f'stroke-dashoffset="{-offset:.2f}" />'
            )
        offset += seg_len
        legend_rows.append(
            f'<div class="viz-leg-item {"is-best" if i == best_idx else ""}">'
            f'<span class="prob-dot" style="background:{col}"></span>'
            f'<span class="viz-leg-name">{_html.escape(cn)}</span>'
            f'<span class="viz-leg-val">{val*100:.1f}%</span>'
            f'</div>'
        )

    best_name = CLASS_NAMES[best_idx]
    best_pct = float(probs[best_idx]) * 100.0

    donut_svg = (
        '<svg viewBox="0 0 128 128" class="viz-donut-svg" aria-label="Probability Distribution">'
        '<circle cx="64" cy="64" r="44" fill="none" stroke="var(--panel)" stroke-width="18" />'
        f'<g transform="rotate(-90 64 64)">{"".join(segs)}</g>'
        f'<text x="64" y="61" text-anchor="middle" class="viz-donut-pct">{best_pct:.1f}%</text>'
        f'<text x="64" y="75" text-anchor="middle" class="viz-donut-lbl">{_html.escape(best_name)}</text>'
        '</svg>'
    )

    return f"""
    <div class="viz-grid-2">
        <div class="viz-card">
            <div class="viz-title">{_html.escape(display_name)} &mdash; Bar Chart</div>
            <div class="viz-bars">{"".join(bars_html)}</div>
        </div>
        <div class="viz-card">
            <div class="viz-title">{_html.escape(display_name)} &mdash; Distribution</div>
            <div class="viz-donut-wrap">
                {donut_svg}
                <div class="viz-legend">{"".join(legend_rows)}</div>
            </div>
        </div>
    </div>
    """


def _html_breakdown(per_model, single=False):
    """Instant (<1ms) inline HTML/SVG Score Cards + Radar chart (or Ensemble table)."""
    import math, html as _html
    if not per_model:
        return _EMPTY_BREAKDOWN_HTML

    if single:
        mkey = list(per_model.keys())[0]
        mname = _DISPLAY_NAME.get(mkey, mkey)
        probs = np.asarray(per_model[mkey], dtype=float)
        best_idx = int(np.argmax(probs))

        cards = []
        for i, (cn, p) in enumerate(zip(CLASS_NAMES, probs)):
            pct = float(p) * 100.0
            col = CLASS_COLORS.get(cn, '#059669')
            cards.append(
                f'<div class="viz-sc-row {"is-best" if i == best_idx else ""}">'
                f'<div class="viz-sc-bg" style="width:{max(pct, 2.0):.2f}%;background:{col}"></div>'
                f'<span class="viz-sc-name">{_html.escape(cn)}</span>'
                f'<span class="viz-sc-val">{pct:.1f}%</span>'
                f'</div>'
            )

        cx, cy, max_r = 120.0, 92.0, 62.0
        n = len(CLASS_NAMES)
        angles = [(-math.pi / 2.0) + (2.0 * math.pi * i / n) for i in range(n)]

        rings = []
        for frac in (0.25, 0.5, 0.75, 1.0):
            pts = " ".join(f"{cx + max_r*frac*math.cos(a):.1f},{cy + max_r*frac*math.sin(a):.1f}" for a in angles)
            rings.append(f'<polygon points="{pts}" fill="none" stroke="var(--bdr)" stroke-width="1" />')

        axes_svg = []
        labels_svg = []
        for a, cn in zip(angles, CLASS_NAMES):
            x2 = cx + max_r * math.cos(a)
            y2 = cy + max_r * math.sin(a)
            axes_svg.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="var(--bdr)" stroke-width="1" />')
            lx = cx + (max_r + 16) * math.cos(a)
            ly = cy + (max_r + 14) * math.sin(a)
            anchor = "middle"
            if math.cos(a) > 0.35:
                anchor = "start"; lx = cx + (max_r + 9) * math.cos(a)
            elif math.cos(a) < -0.35:
                anchor = "end"; lx = cx + (max_r + 9) * math.cos(a)
            labels_svg.append(f'<text x="{lx:.1f}" y="{ly + 3.5:.1f}" text-anchor="{anchor}" class="viz-radar-lbl">{_html.escape(cn)}</text>')

        poly_pts = " ".join(
            f"{cx + max_r*max(float(p), 0.04)*math.cos(a):.1f},{cy + max_r*max(float(p), 0.04)*math.sin(a):.1f}"
            for a, p in zip(angles, probs)
        )
        dots = "".join(
            f'<circle cx="{cx + max_r*max(float(p), 0.04)*math.cos(a):.1f}" '
            f'cy="{cy + max_r*max(float(p), 0.04)*math.sin(a):.1f}" r="3.5" fill="var(--acc)" />'
            for a, p in zip(angles, probs)
        )

        radar_svg = (
            '<svg viewBox="0 0 240 184" class="viz-radar-svg" aria-label="Class Radar Chart">'
            f'{"".join(rings)}{"".join(axes_svg)}'
            f'<polygon points="{poly_pts}" fill="var(--acc)" fill-opacity="0.22" stroke="var(--acc)" stroke-width="2.2" />'
            f'{dots}{"".join(labels_svg)}'
            '</svg>'
        )

        return f"""
        <div class="viz-grid-2">
            <div class="viz-card">
                <div class="viz-title">{_html.escape(mname)} &mdash; Score Cards</div>
                <div class="viz-sc-list">{"".join(cards)}</div>
            </div>
            <div class="viz-card">
                <div class="viz-title">{_html.escape(mname)} &mdash; Radar</div>
                <div class="viz-radar-wrap">{radar_svg}</div>
            </div>
        </div>
        """

    head = "".join(f"<th>{_html.escape(c)}</th>" for c in CLASS_NAMES)
    body_rows = []
    for mk, mp in per_model.items():
        mp = np.asarray(mp, dtype=float)
        best_j = int(np.argmax(mp))
        cells = []
        for j, p in enumerate(mp):
            pct = float(p) * 100.0
            cls = "viz-hm-best" if j == best_j else ""
            cells.append(f'<td class="{cls}">{pct:.1f}%</td>')
        body_rows.append(f'<tr><td class="viz-hm-model">{_html.escape(_DISPLAY_NAME.get(mk, mk))}</td>{"".join(cells)}</tr>')
    return f"""
    <div class="viz-card" style="overflow-x:auto;">
        <div class="viz-title">Ensemble &mdash; Per-Model Probability Breakdown</div>
        <table class="mtable"><thead><tr><th>Model</th>{head}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>
    </div>
    """


def _controls_state(locked=False, busy=""):
    """Return consistent interactive updates for (run_btn, cmp_btn, seg_btn, enable_cam)."""
    run_lbl = "⏳  Analyzing X-Ray..." if (locked and busy == "analyze") else "🔍  Analyze X-Ray"
    cmp_lbl = "⏳  Comparing CAM..." if (locked and busy == "compare") else "🔬  Grad-CAM vs ++"
    seg_base = "🫁  Lung Segmentation ↗" if _SEG_LINK_ON else "🫁  Lung Segmentation"
    seg_lbl = "⏳  Segmenting Lungs..." if (locked and busy == "seg") else seg_base
    return (
        gr.update(interactive=not locked, value=run_lbl),
        gr.update(interactive=not locked, value=cmp_lbl),
        gr.update(interactive=not locked, value=seg_lbl),
        gr.update(interactive=not locked),
    )


def run_inference(image, model_choice=None, enable_cam=False):
    """Generator: immediately locks buttons & shows clinical loading animation, then yields live results + original X-ray ready panels."""
    model_choice = model_choice or _DEFAULT_MODEL_CHOICE
    unlocked = _controls_state(locked=False)

    if image is None:
        with _PLOT_LOCK:
            plt.close("all")
        yield (
            gr.update(visible=True, open=False),                # gradcam_section
            gr.update(value=None, visible=False),               # gradcam_out
            gr.update(value=_EMPTY_GRADCAM_HTML, visible=True), # gradcam_preview (SVG)
            _EMPTY_PROB_HTML,                                   # prob_out (SVG)
            _WELCOME_REPORT_HTML,                               # result_out (SVG)
            _EMPTY_BREAKDOWN_HTML,                              # breakdown_out (SVG)
            gr.update(value=None, visible=False),               # cmp_out
            gr.update(value=_EMPTY_CMP_HTML, visible=True),     # cmp_preview (SVG)
            gr.update(value=None, visible=False),               # seg_out
            gr.update(value=_EMPTY_SEG_HTML, visible=True),     # seg_preview (SVG)
            *unlocked,
        )
        return

    # Step 1: Immediate loading state — disable buttons & show smooth clinical scanning cards
    locked = _controls_state(locked=True, busy="analyze")
    gcam_sec_loading = gr.update(visible=True, open=True) if enable_cam else gr.update(visible=True, open=False)
    gcam_prev_loading = (
        gr.update(value=_loading_card_html("Generating Grad-CAM++ Heatmap...", "Computing class-discriminative saliency map & lung overlap", compact=True), visible=True)
        if enable_cam else gr.update()
    )
    yield (
        gcam_sec_loading,
        gr.update(value=None, visible=False),
        gcam_prev_loading,
        _loading_card_html("Computing Class Probabilities...", "Evaluating 4-class softmax distribution", compact=True),
        _loading_card_html("Analyzing Chest X-Ray...", "Validating radiograph anatomy & running EfficientNetV2-S screening"),
        _loading_card_html("Building Model Breakdown...", "Preparing score cards & radar profile", compact=True),
        gr.update(value=None, visible=False),
        gr.update(),
        gr.update(value=None, visible=False),
        gr.update(),
        *locked,
    )

    try:
        with _PLOT_LOCK:
            plt.close("all")

        img_rgb = image.convert("RGB")
        raw_u8  = np.array(img_rgb.resize((224, 224)), dtype=np.uint8)

        # 2-Stage Chest X-Ray Gatekeeper: block selfies, color photos, documents & non-chest images
        is_valid_cxr, invalid_reason, invalid_stage, cached_seg = _validate_chest_xray(img_rgb, raw_u8=raw_u8)
        if not is_valid_cxr:
            inv_report = _build_invalid_xray_html(invalid_reason, invalid_stage)
            inv_panel = _build_invalid_panel_html(invalid_reason)
            yield (
                gr.update(visible=True, open=False),
                gr.update(value=None, visible=False),
                gr.update(value=inv_panel, visible=True),
                inv_panel,
                inv_report,
                inv_panel,
                gr.update(value=None, visible=False),
                gr.update(value=inv_panel, visible=True),
                gr.update(value=None, visible=False),
                gr.update(value=inv_panel, visible=True),
                *unlocked,
            )
            return

        img_uri = _pil_to_data_uri(img_rgb, max_side=280)
        raw_np  = raw_u8 / 255.0
        inp     = transform(img_rgb).unsqueeze(0).to(DEVICE)
        use_ens = (model_choice == "Weighted Ensemble")

        cam_img = activation = lung_mask = None

        if model_choice == "no-model":
            msg = "No model is available yet. Train or restore the checkpoint files to enable inference."
            yield (
                gr.update(visible=True, open=False),
                gr.update(value=None, visible=False),
                gr.update(value=_build_gradcam_ready_html(img_uri), visible=True),
                _EMPTY_PROB_HTML,
                f'<div class="report-card">{msg}</div>',
                _EMPTY_BREAKDOWN_HTML,
                gr.update(value=None, visible=False),
                gr.update(value=_build_cmp_ready_html(img_uri), visible=True),
                gr.update(value=None, visible=False),
                gr.update(value=_build_seg_ready_html(img_uri), visible=True),
                *unlocked,
            )
            return

        if use_ens:
            all_w, per = [], {}
            for mn, mdl in LOADED_MODELS.items():
                _, pr = predict_single(mdl, inp)
                all_w.append(pr * ENSEMBLE_WEIGHTS.get(mn, 1.0 / len(LOADED_MODELS)))
                per[mn] = pr
            avg = np.sum(all_w, 0); avg /= avg.sum()
            pred_c, conf = int(np.argmax(avg)), float(np.max(avg))
            used = "Weighted Ensemble"
        else:
            mdl = LOADED_MODELS.get(model_choice)
            if mdl is None:
                yield (
                    gr.update(visible=True, open=False),
                    gr.update(value=None, visible=False),
                    gr.update(value=_build_gradcam_ready_html(img_uri), visible=True),
                    _EMPTY_PROB_HTML,
                    f'<div class="report-card">{model_choice} not loaded.</div>',
                    _EMPTY_BREAKDOWN_HTML,
                    gr.update(value=None, visible=False),
                    gr.update(value=_build_cmp_ready_html(img_uri), visible=True),
                    gr.update(value=None, visible=False),
                    gr.update(value=_build_seg_ready_html(img_uri), visible=True),
                    *unlocked,
                )
                return
            pred_c, avg = predict_single(mdl, inp)
            conf = float(avg[pred_c])
            per  = {model_choice: avg}
            used = model_choice
            if enable_cam:
                cam_img, activation, lung_mask = get_gradcam(mdl, model_choice, inp, raw_np, precomputed_seg=cached_seg)

        pred = CLASS_NAMES[pred_c]

        if not enable_cam:
            gsec_upd = gr.update(visible=True, open=False)
            gf_upd   = gr.update(value=None, visible=False)
            gp_upd   = gr.update(value=_build_gradcam_ready_html(img_uri, pred, conf), visible=True)
        elif use_ens:
            with _PLOT_LOCK:
                bf_fig = _blank_fig("Grad-CAM++ needs a SINGLE model — not the Ensemble.\nPick a single model to see a heatmap.")
            gsec_upd = gr.update(visible=True, open=True)
            gf_upd   = gr.update(value=bf_fig, visible=True)
            gp_upd   = gr.update(visible=False)
        else:
            with _PLOT_LOCK:
                gc_fig = _fig_gradcam(raw_np, cam_img, pred, conf, used, activation, lung_mask)
            gsec_upd = gr.update(visible=True, open=True)
            gf_upd   = gr.update(value=gc_fig, visible=True)
            gp_upd   = gr.update(visible=False)

        pf = _html_prob(avg, used)
        bf = _html_breakdown(per, single=(not use_ens))
        md = _build_md(pred, conf, avg, used, activation, per if use_ens else None)

        yield (
            gsec_upd, gf_upd, gp_upd,
            pf, md, bf,
            gr.update(value=None, visible=False),
            gr.update(value=_build_cmp_ready_html(img_uri, pred, conf), visible=True),
            gr.update(value=None, visible=False),
            gr.update(value=_build_seg_ready_html(img_uri), visible=True),
            *unlocked,
        )
    except Exception as exc:
        import html as _html
        print(f"Inference error: {exc}", flush=True)
        err_html = (
            '<div class="report-card"><div class="report-note">'
            f'Analysis failed ({_html.escape(type(exc).__name__)}: {_html.escape(str(exc))}). '
            'Please try uploading a valid JPG/PNG chest X-ray image.'
            '</div></div>'
        )
        yield (
            gr.update(visible=True, open=False),
            gr.update(value=None, visible=False),
            gr.update(value=_EMPTY_GRADCAM_HTML, visible=True),
            _EMPTY_PROB_HTML,
            err_html,
            _EMPTY_BREAKDOWN_HTML,
            gr.update(value=None, visible=False),
            gr.update(value=_EMPTY_CMP_HTML, visible=True),
            gr.update(value=None, visible=False),
            gr.update(value=_EMPTY_SEG_HTML, visible=True),
            *unlocked,
        )

# ── FIGURE HELPERS (White + Medical Green Clinical Palette) ──
BG   = "#ffffff"; CARD = "#f4faf7"; PANEL = "#d6eae1"
WHT  = "#0f2922"; MUT  = "#4b6b62"; ACC   = "#047857"

def _dk(fig, axs):
    fig.patch.set_facecolor(BG)
    for ax in axs:
        ax.set_facecolor(CARD)
        ax.tick_params(colors=WHT, labelsize=9)
        for s in ax.spines.values(): s.set_edgecolor(PANEL)

def _fig_gradcam(raw, cam_img, pred, conf, model_name, activation=None, lung_mask=None):
    display_name = _DISPLAY_NAME.get(model_name, model_name)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), dpi=90)
    _dk(fig, axes)

    axes[0].imshow(raw)
    axes[0].axis("off")
    axes[0].set_title("Original X-Ray", color=WHT, fontsize=11, fontweight='bold', pad=8)
    pc = CLASS_COLORS.get(pred, ACC)
    axes[0].text(0.5, 0.03, f"► {pred}  {conf*100:.1f}%",
                 transform=axes[0].transAxes, ha='center', fontsize=10,
                 fontweight='bold', color='white',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor=pc, alpha=0.88))

    if cam_img is not None and activation is not None:
        axes[1].imshow(cam_img)
        if lung_mask is not None:
            # Stage 22: overlay the real predicted lung boundary (green
            # contour) on the same panel, rather than a fake/heuristic region.
            axes[1].contour(lung_mask, colors="lime", linewidths=1.2)
        bbox = activation.get("bbox")
        if bbox is not None:
            x, y, w, h = bbox
            axes[1].add_patch(patches.Rectangle((x, y), w, h, linewidth=2,
                                                edgecolor='red', facecolor='none'))
        lvl = activation["activation_level"]
        sc = '#22c55e' if lvl == 'Low' else ('#f59e0b' if lvl == 'Medium' else '#ef4444')
        axes[1].set_title(
            f"Grad-CAM++  ·  {display_name}\nActivation extent: {activation['activation_pct']:.1f}%  [{lvl}]",
            color=WHT, fontsize=9.5, fontweight='bold', pad=10)
        axes[1].text(0.03, 0.96, lvl, transform=axes[1].transAxes,
                     fontsize=9, fontweight='bold', color='white', va='top',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor=sc, alpha=0.9))
    else:
        axes[1].imshow(raw)
        axes[1].set_title("Grad-CAM++ unavailable", color=MUT, fontsize=10)
    axes[1].axis("off")

    fig.suptitle("XAI — Grad-CAM++ Explainability Analysis",
                 y=0.975, color=ACC, fontsize=11.5, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    return fig

def _fig_prob(probs, model_name):
    display_name = _DISPLAY_NAME.get(model_name, model_name)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=90)
    _dk(fig, axes)

    ax = axes[0]
    colors = [CLASS_COLORS[c] for c in CLASS_NAMES]
    bars   = ax.barh(CLASS_NAMES, probs*100, color=colors,
                     edgecolor=BG, linewidth=1.2, height=0.55)
    ax.set_xlim(0, 120)
    ax.set_xlabel("Probability (%)", color=MUT, fontsize=9)
    ax.set_title(f"{display_name} — Bar Chart", color=WHT, fontsize=10, fontweight='bold', pad=10)
    best = int(np.argmax(probs))
    bars[best].set_edgecolor('#0f2922'); bars[best].set_linewidth(2)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_width()+1.5, bar.get_y()+bar.get_height()/2,
                f"{p*100:.1f}%", va='center', color=WHT, fontsize=9,
                fontweight='bold' if p==max(probs) else 'normal')

    ax2 = axes[1]
    ax2.set_facecolor(CARD)
    wedges, _, autotexts = ax2.pie(
        probs, labels=None, colors=colors,
        autopct=lambda p: f'{p:.1f}%' if p >= 5 else '',
        pctdistance=0.72,
        startangle=90, counterclock=False,
        wedgeprops=dict(width=0.52, edgecolor=BG, linewidth=2),
        textprops=dict(color=WHT, fontsize=8.5, fontweight='bold')
    )
    for at in autotexts:
        at.set_color('#ffffff')
        at.set_fontsize(8.5)
    leg_labels = [f"{c}  ({p*100:.1f}%)" for c, p in zip(CLASS_NAMES, probs)]
    leg = ax2.legend(
        wedges, leg_labels, loc="center left", bbox_to_anchor=(0.98, 0.5),
        frameon=False, fontsize=8.5, labelcolor=WHT
    )
    ax2.set_title(f"{display_name} — Distribution", color=WHT, fontsize=10, fontweight='bold', pad=10)

    plt.tight_layout(pad=1.6)
    return fig

def _fig_breakdown(per_model, single=False):
    if not per_model:
        return None

    if single:
        mkey = list(per_model.keys())[0]
        mname = _DISPLAY_NAME.get(mkey, mkey)
        probs = per_model[mkey]

        fig = plt.figure(figsize=(11, 4.5), dpi=90)
        fig.patch.set_facecolor(BG)

        ax_left = fig.add_subplot(1, 2, 1)
        ax_left.set_facecolor(CARD)
        ax_left.set_xlim(0, 1)
        ax_left.set_ylim(-0.5, len(CLASS_NAMES) - 0.5)
        ax_left.axis("off")
        ax_left.set_title(f"{mname} — Score Cards", color=WHT,
                          fontsize=10, fontweight='bold', pad=10)

        for i, (cn, p) in enumerate(zip(CLASS_NAMES, probs)):
            y = len(CLASS_NAMES) - 1 - i
            c = CLASS_COLORS[cn]
            ax_left.barh(y, 1.0, height=0.65, left=0, color='#e6f4ee', align='center', zorder=1)
            ax_left.barh(y, max(p, 0.02), height=0.65, left=0, color=c,
                         alpha=0.82, align='center', zorder=2)
            ax_left.text(0.02, y, cn, va='center', color=WHT,
                         fontsize=9, fontweight='bold', zorder=3,
                         bbox=dict(boxstyle='round,pad=0.22', facecolor='#ffffff', edgecolor='none', alpha=0.88))
            ax_left.text(0.98, y, f"{p*100:.1f}%", va='center',
                         ha='right', color=WHT, fontsize=9,
                         fontweight='bold' if p == max(probs) else 'normal', zorder=3,
                         bbox=dict(boxstyle='round,pad=0.22', facecolor='#ffffff', edgecolor='none', alpha=0.88))

        ax_right = fig.add_subplot(1, 2, 2, polar=True)
        ax_right.set_facecolor(CARD)
        angles = np.linspace(0, 2*np.pi, len(CLASS_NAMES), endpoint=False).tolist()
        angles += angles[:1]
        vals = (probs * 100).tolist() + [(probs * 100).tolist()[0]]

        ax_right.plot(angles, vals, color=ACC, linewidth=2, zorder=3)
        ax_right.fill(angles, vals, color=ACC, alpha=0.25, zorder=2)
        ax_right.set_xticks(angles[:-1])
        ax_right.set_xticklabels(CLASS_NAMES, color=WHT, fontsize=8.5)
        ax_right.set_yticklabels([])
        ax_right.tick_params(colors=WHT)
        ax_right.spines['polar'].set_color(PANEL)
        ax_right.grid(color=PANEL, linewidth=0.8)
        ax_right.set_title(f"{mname} — Radar", color=WHT,
                           fontsize=10, fontweight='bold', pad=15)

        plt.tight_layout(pad=1.5)
        return fig

    model_names = list(per_model.keys())
    data = np.array([per_model[m] * 100 for m in model_names])

    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=90)
    _dk(fig, [ax])

    im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=100)

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, color=WHT, fontsize=10, fontweight='bold')
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, color=WHT, fontsize=10, fontweight='bold')

    ax.set_xticks(np.arange(-0.5, len(CLASS_NAMES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(model_names), 1), minor=True)
    ax.grid(which='minor', color='#ffffff', linewidth=1.5)
    ax.tick_params(which='minor', bottom=False, left=False)

    for i in range(len(model_names)):
        for j in range(len(CLASS_NAMES)):
            v = data[i, j]
            is_best = v == data[i].max()
            ax.text(
                j, i, f"{v:.1f}%",
                ha='center', va='center',
                fontsize=10.5 if is_best else 9.8,
                fontweight='heavy' if is_best else 'bold',
                color='#111827',
                bbox=dict(
                    boxstyle='round,pad=0.28',
                    facecolor='#ffffff',
                    edgecolor='#111827' if is_best else '#d0d7de',
                    linewidth=1.4 if is_best else 0.8,
                    alpha=0.94
                ),
                zorder=5
            )

    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label('Probability (%)', color=WHT, fontsize=10, fontweight='bold')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=WHT)
    cbar.ax.yaxis.set_tick_params(color=WHT)
    cbar.outline.set_edgecolor(PANEL)

    ax.set_title(
        "Ensemble — Per-Model Probability Breakdown",
        color=WHT, fontsize=12, fontweight='bold', pad=12
    )
    plt.tight_layout(pad=1.5)
    return fig

def _blank_fig(label="Upload an image and click  Analyze X-Ray"):
    """Dark placeholder figure — replaces Gradio's broken-image icon."""
    fig, ax = plt.subplots(figsize=(10, 4), dpi=90)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    ax.axis('off')
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.5, 0.56, "🫁", transform=ax.transAxes,
            ha='center', va='center', fontsize=30, alpha=0.35)
    ax.text(0.5, 0.38, label, transform=ax.transAxes,
            ha='center', va='center', color=MUT,
            fontsize=10.5, fontstyle='italic', alpha=0.85)
    plt.tight_layout(pad=0.5)
    return fig

def _build_md(pred, conf, probs, model_name, activation=None, per_model=None):
    import html as _html

    def esc(x):
        return _html.escape(str(x))

    def pct(x):
        return f"{float(x) * 100:.2f}%"

    if activation is None:
        act_color = '#8b949e'
        act_display = "—"
    else:
        lvl = activation["activation_level"]
        act_color = {'Low': '#22c55e', 'Medium': '#f59e0b', 'High': '#ef4444'}.get(lvl, '#8b949e')
        act_display = f"{activation['activation_pct']:.1f}% ({esc(lvl)})"
        ratio = activation.get("lung_region_activation_ratio")
        if ratio is not None:
            act_display += f" · {ratio * 100:.0f}% inside predicted lung region"
    score = MODEL_SCORE.get(model_name)
    score_display = f"{score * 100:.1f}%" if score is not None else "—"

    rows = []
    for cn, p in zip(CLASS_NAMES, probs):
        is_best = (cn == pred)
        color = CLASS_COLORS.get(cn, '#059669')
        rows.append(f'''
        <div class="prob-row {'best' if is_best else ''}">
            <div class="prob-name">
                <span class="prob-dot" style="background:{color}"></span>
                <span>{esc(cn)}</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill" style="width:{max(float(p)*100, 1):.2f}%; background:{color}"></div>
            </div>
            <div class="prob-value">{pct(p)}</div>
        </div>''')

    per_rows = ""
    if per_model:
        body = []
        for mk, mp in per_model.items():
            pc = CLASS_NAMES[int(np.argmax(mp))]
            cf = float(np.max(mp))
            mscore = MODEL_SCORE.get(mk)
            mscore_display = f"{mscore * 100:.1f}%" if mscore is not None else "—"
            body.append(f'''
            <tr>
                <td>{esc(mk)}</td>
                <td>{mscore_display}</td>
                <td>{esc(pc)}</td>
                <td>{cf*100:.1f}%</td>
            </tr>''')
        per_rows = f'''
        <div class="report-section">
            <h3>Per-Model Breakdown</h3>
            <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;">
            <table class="report-table" style="min-width:380px;">
                <thead><tr><th>Model</th><th>Macro-F1</th><th>Prediction</th><th>Confidence</th></tr></thead>
                <tbody>{''.join(body)}</tbody>
            </table>
            </div>
        </div>'''

    conf_tier = (
        "High confidence" if conf >= 0.85 else
        ("Moderate confidence" if conf >= 0.60 else "Low confidence — review carefully")
    )
    summary_text = _CLASS_SUMMARY.get(pred, "")
    act_box = (
        f'<div class="metric-box"><span>Grad-CAM++ Activation Extent</span>'
        f'<strong><i style="background:{act_color}"></i>{act_display}</strong></div>'
        if activation is not None else ""
    )

    return f'''
    <div class="report-card">
        <div class="report-title">
            <span class="status-dot" style="background:{CLASS_COLORS.get(pred, '#059669')}"></span>
            Prediction: <strong>{esc(pred)}</strong>
        </div>
        <div class="report-summary">{esc(summary_text)}</div>

        <div class="metric-grid">
            <div class="metric-box">
                <span>Confidence</span>
                <strong>{conf*100:.2f}%<small style="color:var(--mut);font-size:0.78rem;">{esc(conf_tier)}</small></strong>
            </div>
            <div class="metric-box">
                <span>Model</span>
                <strong style="flex-direction:column;align-items:flex-start;gap:0.05rem;line-height:1.3;">{esc(_DISPLAY_NAME.get(model_name, model_name))}<small style="color:var(--mut);font-size:0.78rem;">Macro-F1: {score_display}</small></strong>
            </div>
            {act_box}
        </div>

        <div class="report-section">
            <h3>Class Probabilities</h3>
            <div class="prob-list">
                {''.join(rows)}
            </div>
        </div>

        {per_rows}

        <div class="report-note">
            AI-assisted research output only — not a certified medical device and not an
            autonomous diagnosis. Always consult a qualified radiologist or physician for
            medical evaluation.
        </div>
    </div>
    '''


# ── ANTHROPIC WEB FONTS (@font-face via cached static URLs — zero CSS bloat) ──
def _build_font_face_css():
    fonts_dir = os.path.join(_BASE, "assets", "fonts")
    if not os.path.isdir(fonts_dir):
        return ""
    specs = [
        ("AnthropicSans",  "AnthropicSans-Romans.woff2",   "normal", "300 800"),
        ("AnthropicSans",  "AnthropicSans-Italics.woff2",  "italic", "300 800"),
        ("AnthropicSerif", "AnthropicSerif-Romans.woff2",  "normal", "300 800"),
        ("AnthropicSerif", "AnthropicSerif-Italics.woff2", "italic", "300 800"),
        ("AnthropicMono",  "AnthropicMono.woff2",          "normal", "300 800"),
    ]
    blocks = []
    for family, fname, style, weight in specs:
        fpath = os.path.join(fonts_dir, fname)
        if not os.path.exists(fpath):
            continue
        rel = f"assets/fonts/{fname}"
        blocks.append(
            f"@font-face {{\n"
            f"    font-family: '{family}';\n"
            f"    src: url('gradio_api/file={rel}') format('woff2'),\n"
            f"         url('file={rel}') format('woff2');\n"
            f"    font-weight: {weight};\n"
            f"    font-style: {style};\n"
            f"    font-display: swap;\n"
            f"}}"
        )
    return "\n".join(blocks) + ("\n" if blocks else "")


_FONT_FACE_CSS = _build_font_face_css()

# ── CSS ──────────────────────────────────────────────────────
CSS = _FONT_FACE_CSS + """
/* Google Fonts are deliberately avoided here to keep the app compatible with
   Gradio's CSS-injection pipeline, which rejects @import rules. */

/* ══════════════════════════════════════════════
   WHITE + MEDICAL GREEN (DEFAULT CLINICAL THEME)
   ══════════════════════════════════════════════ */
:root,
html:not(.theme-dark),
body:not(.theme-dark),
body.dark:not(.theme-dark),
gradio-app:not(.theme-dark) {
    --bg:             #f2f9f6;
    --card:           #ffffff;
    --panel:          #e6f4ee;
    --panel-soft:     #f5fbf8;
    --wht:            #0f2922;
    --mut:            #4b6b62;
    --acc:            #059669;
    --acc-dark:       #047857;
    --bdr:            #c4dfd3;
    --bdr-strong:     #8ac9b0;

    /* Button tokens (switch cleanly between Light & Dark) */
    --btn-details-bg:     #edf9f3;
    --btn-details-hover:  #dcf4e8;
    --btn-details-text:   #047857;
    --btn-details-bdr:    #10b981;
    --btn-tool-bg:        #e6f6ef;
    --btn-tool-hover:     #059669;
    --btn-tool-text:      #065f46;
    --btn-tool-hover-txt: #ffffff;
    --btn-tool-bdr:       #6ee7b7;
    --btn-shadow:         0 2px 6px rgba(4, 120, 87, 0.10);
    --card-shadow:        0 6px 22px rgba(4, 120, 87, 0.06);

    --font:      'AnthropicSans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    --font-mono: 'AnthropicMono', ui-monospace, SFMono-Regular, monospace !important;

    --body-background-fill:        var(--bg)    !important;
    --background-fill-primary:     var(--bg)    !important;
    --background-fill-secondary:   var(--card)  !important;
    --border-color-primary:        var(--bdr)   !important;
    --color-accent:                var(--acc)   !important;
    --block-background-fill:       var(--card)  !important;
    --block-border-color:          var(--bdr)   !important;
    --block-label-background-fill: var(--panel) !important;
    --block-label-text-color:      var(--acc-dark) !important;
    --block-title-text-color:      var(--wht)   !important;
    --input-background-fill:       #f8fcfa      !important;
    --input-border-color:          var(--bdr)   !important;
    --body-text-color:             var(--wht)   !important;
    --body-text-color-subdued:     var(--mut)   !important;
    --table-even-background-fill:  #f4faf7      !important;
    --table-odd-background-fill:   #ffffff      !important;
    --panel-background-fill:       var(--card)  !important;
    --panel-border-color:          var(--bdr)   !important;
    --prose-text-color:            #1b3b32      !important;
    --prose-header-text-color:     var(--wht)   !important;
    --code-background-fill:        var(--panel) !important;
    --section-header-text-color:   var(--wht)   !important;

    --button-primary-background-fill:       linear-gradient(135deg,#047857,#059669) !important;
    --button-primary-background-fill-hover: linear-gradient(135deg,#059669,#10b981) !important;
    --button-primary-text-color:            #ffffff  !important;
    --button-secondary-background-fill:     var(--btn-tool-bg) !important;
    --button-secondary-background-fill-hover: var(--btn-details-hover) !important;
    --button-secondary-text-color:          var(--btn-tool-text) !important;
    --button-secondary-border-color:        var(--btn-tool-bdr) !important;

    --tab-item-background-fill:          transparent  !important;
    --tab-item-selected-background-fill: var(--panel) !important;
    --tab-item-selected-border-color:    var(--acc)   !important;
    --tab-item-text-color:               var(--mut)   !important;
    --tab-item-selected-text-color:      var(--wht)   !important;
    color-scheme: light;
}
body.dark:not(.theme-dark) .prose b,
body.dark:not(.theme-dark) .prose strong,
html:not(.theme-dark) .report-card b,
html:not(.theme-dark) .report-card strong {
    color: #0f2922 !important;
}
html:not(.theme-dark) .app-sub,
html:not(.theme-dark) .app-sub span {
    color: #047857 !important;
}

/* ══════════════════════════════════════════════
   OPTIONAL MEDICAL DARK MODE (toggleable)
   ══════════════════════════════════════════════ */
html.theme-dark,
body.theme-dark,
gradio-app.theme-dark {
    --bg:             #071411;
    --card:           #0d1f1b;
    --panel:          #142e27;
    --panel-soft:     #122923;
    --wht:            #e6f4ef;
    --mut:            #8ab0a4;
    --acc:            #10b981;
    --acc-dark:       #34d399;
    --bdr:            #1f4339;
    --bdr-strong:     #2d6a58;

    --btn-details-bg:     #112d25;
    --btn-details-hover:  #173d32;
    --btn-details-text:   #6ee7b7;
    --btn-details-bdr:    #10b981;
    --btn-tool-bg:        #13342b;
    --btn-tool-hover:     #059669;
    --btn-tool-text:      #d1fae5;
    --btn-tool-hover-txt: #ffffff;
    --btn-tool-bdr:       #266855;
    --btn-shadow:         0 2px 8px rgba(0, 0, 0, 0.30);
    --card-shadow:        0 8px 26px rgba(0, 0, 0, 0.28);

    --body-background-fill:        #071411 !important;
    --background-fill-primary:     #071411 !important;
    --background-fill-secondary:   #0d1f1b !important;
    --border-color-primary:        #1f4339 !important;
    --color-accent:                #10b981 !important;
    --block-background-fill:       #0d1f1b !important;
    --block-border-color:          #1f4339 !important;
    --block-label-background-fill: #142e27 !important;
    --block-label-text-color:      #8ab0a4 !important;
    --block-title-text-color:      #e6f4ef !important;
    --input-background-fill:       #142e27 !important;
    --input-border-color:          #1f4339 !important;
    --body-text-color:             #e6f4ef !important;
    --body-text-color-subdued:     #8ab0a4 !important;
    --table-even-background-fill:  #0d1f1b !important;
    --table-odd-background-fill:   #071411 !important;
    --panel-background-fill:       #0d1f1b !important;
    --panel-border-color:          #1f4339 !important;
    --prose-text-color:            #cbe4db !important;
    --prose-header-text-color:     #e6f4ef !important;
    --code-background-fill:        #142e27 !important;
    --section-header-text-color:   #e6f4ef !important;

    --button-primary-background-fill:       linear-gradient(135deg,#059669,#10b981) !important;
    --button-primary-background-fill-hover: linear-gradient(135deg,#10b981,#34d399) !important;
    --button-secondary-background-fill:     #13342b !important;
    --button-secondary-background-fill-hover: #1a473a !important;
    --button-secondary-text-color:          #d1fae5 !important;
    --button-secondary-border-color:        #266855 !important;
    --tab-item-selected-background-fill:    #142e27 !important;
    --tab-item-selected-border-color:       #10b981 !important;
    --tab-item-text-color:                  #8ab0a4 !important;
    --tab-item-selected-text-color:         #e6f4ef !important;
}

html.theme-dark,
html.theme-dark body,
html.theme-dark gradio-app,
html.theme-dark .gradio-container,
html.theme-dark .gradio-container > .main,
html.theme-dark .gradio-container > .app {
    background: #071411 !important;
    color: #e6f4ef !important;
}

/* ══════════════════════
   SHARED BASE
   ══════════════════════ */
body, html, gradio-app, .gradio-container,
.gradio-container button, .gradio-container input, .gradio-container select,
.gradio-container textarea, .gradio-container label, .gradio-container p,
.gradio-container h1, .gradio-container h2, .gradio-container h3, .gradio-container h4,
.gradio-container .prose, .gradio-container .markdown {
    font-family: 'AnthropicSans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

body, gradio-app, .gradio-container, .main {
    background: var(--bg) !important;
    color: var(--wht) !important;
}

.gradio-container {
    padding: 0.65rem 0.95rem !important;
    max-width: 1440px !important;
    margin: 0 auto !important;
}
.gradio-container > .main > .wrap,
.gradio-container > .app,
.gradio-container .app {
    padding: 0 !important;
    max-width: 100% !important;
    width: 100% !important;
}

/* Strip Gradio wrapper padding/border around HEADER_HTML so Header matches card width 1:1 */
.header-host,
.header-host.block,
.header-host > div:not(#pull-lamp-switch):not(.app-header),
.header-host .html-container,
.header-host .prose {
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    width: 100% !important;
    max-width: 100% !important;
}

/* ── Left Panel Enclosing Card (matches right Diagnostic Report card) ── */
.left-panel {
    background: var(--card) !important;
    border: 1px solid var(--bdr) !important;
    border-radius: 14px !important;
    padding: 0.8rem !important;
    box-shadow: var(--card-shadow) !important;
    gap: 0.6rem !important;
}

/* ── Upload Area: Uniform Clean Surface (Light & Dark) with Complete 4-Sided Border ── */
.xray-upload-box {
    background: var(--panel-soft) !important;
    border: 1.5px dashed var(--bdr-strong) !important;
    border-radius: 12px !important;
    padding: 0.25rem !important;
    overflow: hidden !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.xray-upload-box:hover {
    border-color: var(--acc) !important;
    box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.14) !important;
}
.xray-upload-box [data-testid="image"],
.xray-upload-box .upload-container,
.xray-upload-box .image-container,
.xray-upload-box .image-frame,
.xray-upload-box .wrap,
.xray-upload-box .center,
.xray-upload-box .upload-button,
.xray-upload-box button.upload-button,
.xray-upload-box .source-selection,
.xray-upload-box .source-selection button {
    border: none !important;
    background: transparent !important;
    background-color: transparent !important;
    box-shadow: none !important;
}
.xray-upload-box .source-selection {
    border-top: 1px solid var(--bdr) !important;
    padding-top: 0.35rem !important;
    margin-top: 0.2rem !important;
}
.xray-upload-box .upload-button,
.xray-upload-box .wrap {
    color: var(--wht) !important;
}
html.theme-dark .xray-upload-box,
gradio-app.theme-dark .xray-upload-box {
    background: #132a24 !important;
    border-color: #2f705c !important;
}
html.theme-dark .xray-upload-box .wrap,
html.theme-dark .xray-upload-box .upload-button,
html.theme-dark .xray-upload-box .image-container,
html.theme-dark .xray-upload-box .source-selection,
gradio-app.theme-dark .xray-upload-box .wrap,
gradio-app.theme-dark .xray-upload-box .upload-button {
    background: transparent !important;
    background-color: transparent !important;
    color: #d7f3e8 !important;
}
html.theme-dark .xray-upload-box svg,
gradio-app.theme-dark .xray-upload-box svg {
    color: #34d399 !important;
}
.xray-upload-box > label,
.xray-upload-box .label-wrap,
.xray-upload-box [data-testid="block-label"] {
    border-radius: 8px !important;
    border: 1px solid var(--bdr) !important;
    background: var(--panel) !important;
    color: var(--acc-dark) !important;
    font-weight: 700 !important;
    font-size: 0.74rem !important;
}

/* Plot area */
.gr-plot, .plot-container { background: transparent !important; }

/* Tabs */
.tabs > .tab-nav {
    background: var(--bg) !important;
    border-bottom: 1px solid var(--bdr) !important;
}

/* Markdown code */
.prose code {
    background: var(--panel) !important;
    color: var(--acc-dark) !important;
    font-family: 'AnthropicMono', monospace !important;
    padding: 0.1em 0.35em !important;
    border-radius: 4px !important;
}

/* FIX: Dropdown cursor */
.gr-dropdown,
.gr-dropdown *,
[data-testid="dropdown"],
[data-testid="dropdown"] * {
    cursor: pointer !important;
}
.gr-dropdown input,
.gr-dropdown textarea,
.gr-dropdown [contenteditable="true"],
.choices__input,
input[aria-autocomplete],
input[role="combobox"] {
    cursor: pointer !important;
    caret-color: transparent !important;
    user-select: none !important;
}
.locked-dropdown,
.locked-dropdown * {
    cursor: default !important;
    pointer-events: none !important;
}
.locked-dropdown svg {
    display: none !important;
}

/* ── Compact Responsive Grid Medical Hero Header ── */
.app-header {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    grid-template-rows: auto auto;
    grid-template-areas:
        "emblem title tags"
        "emblem sub   tags";
    align-items: center;
    column-gap: 0.72rem;
    row-gap: 0.12rem;
    padding: 0.72rem 5.15rem 0.72rem 1.05rem !important;
    background: linear-gradient(135deg, #ffffff 0%, #edf9f3 55%, #ffffff 100%);
    border: 1px solid var(--bdr);
    border-left: 4px solid #059669;
    border-radius: 14px;
    margin: 0 0 0.15rem 0;
    position: relative;
    box-shadow: var(--card-shadow);
    width: 100%;
}
html.theme-dark .app-header,
body.theme-dark .app-header,
gradio-app.theme-dark .app-header {
    background: linear-gradient(135deg, #0d1f1b 0%, #112d25 55%, #0d1f1b 100%) !important;
    border-color: #1f4339 !important;
    border-left-color: #10b981 !important;
}
.med-emblem {
    grid-area: emblem;
    width: 38px;
    height: 38px;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 6px rgba(5, 150, 105, 0.18));
}
.app-header .app-title,
.app-title {
    grid-area: title;
    font-family: 'AnthropicSerif', Georgia, serif !important;
    font-size: 1.42rem;
    font-weight: 700;
    color: var(--wht) !important;
    letter-spacing: -0.015em;
    line-height: 1.15;
    text-align: left;
}
.app-header .app-sub,
.app-header .app-sub span,
.app-sub {
    grid-area: sub;
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.66rem;
    color: var(--acc-dark) !important;
    opacity: 1 !important;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    font-weight: 700;
    text-align: left;
}
.ecg-inline {
    width: 36px;
    height: 12px;
    vertical-align: middle;
    flex-shrink: 0;
}
.tag-row {
    grid-area: tags;
    display: flex;
    align-items: center;
    gap: 0.35rem;
    flex-wrap: wrap;
}
.tag {
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.64rem;
    font-weight: 700;
    white-space: nowrap;
}
.t-c { background:#fef2f2; color:#b91c1c; border:1px solid #fca5a5; }
.t-n { background:#ecfdf5; color:#047857; border:1px solid #6ee7b7; }
.t-p { background:#eff6ff; color:#1d4ed8; border:1px solid #93c5fd; }
.t-t { background:#fffbeb; color:#b45309; border:1px solid #fcd34d; }
.t-a { background:#ecfdf5; color:#047857; border:1px solid #6ee7b7; }

html.theme-dark .t-c, gradio-app.theme-dark .t-c { background:#3b161a !important; color:#fca5a5 !important; border-color:#ef4444 !important; }
html.theme-dark .t-n, gradio-app.theme-dark .t-n { background:#0d3326 !important; color:#6ee7b7 !important; border-color:#10b981 !important; }
html.theme-dark .t-p, gradio-app.theme-dark .t-p { background:#11263d !important; color:#93c5fd !important; border-color:#38bdf8 !important; }
html.theme-dark .t-t, gradio-app.theme-dark .t-t { background:#3a2711 !important; color:#fcd34d !important; border-color:#f59e0b !important; }
html.theme-dark .t-a, gradio-app.theme-dark .t-a { background:#0d3326 !important; color:#6ee7b7 !important; border-color:#10b981 !important; }

.best-note {
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.68rem; color: var(--acc-dark);
    font-weight: 700;
    margin: 0.1rem 0 0.3rem;
    display: flex; align-items: center; gap: 0.4rem;
}
.active-dot {
    width: 7px; height: 7px; border-radius: 999px;
    background: var(--acc); display: inline-block;
    box-shadow: 0 0 0 2.5px rgba(16, 185, 129, 0.25);
}

/* ── Interactive Hanging Pull-Cord Lamp Theme Switch (Strict Hitbox + Real ON/OFF Bulb Effect) ── */
html body #pull-lamp-switch.pull-lamp-wrap {
    position: fixed !important;
    top: 0 !important;
    right: 20px !important;
    left: auto !important;
    z-index: 9999 !important;
    width: 36px !important;
    min-width: 36px !important;
    max-width: 36px !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    pointer-events: none !important;
    user-select: none !important;
    -webkit-user-select: none !important;
    transform-origin: top center !important;
    transition: transform 0.55s cubic-bezier(0.22, 1.4, 0.36, 1) !important;
}
html body #pull-lamp-switch.pull-lamp-wrap.is-dragging {
    transition: none !important;
}
@keyframes lampSway {
    0%, 100% { transform: rotate(0deg); }
    30%      { transform: rotate(1.1deg); }
    70%      { transform: rotate(-1.1deg); }
}
html body #pull-lamp-switch.pull-lamp-wrap:not(.is-dragging):not(.is-snapping) {
    animation: lampSway 5.5s ease-in-out infinite;
}
/* Only the actual cord + bulb hit zone receives clicks/drags — never the header area! */
.pull-lamp-hit {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    padding: 0 7px 6px !important;
    pointer-events: auto !important;
    cursor: grab !important;
    touch-action: none !important;
    position: relative !important;
}
#pull-lamp-switch.is-dragging .pull-lamp-hit {
    cursor: grabbing !important;
}
.pull-lamp-cap {
    width: 12px;
    height: 5px;
    border-radius: 0 0 4px 4px;
    background: #047857;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
}
html.theme-dark .pull-lamp-cap {
    background: #2f705c;
}
.pull-lamp-cord {
    width: 2.5px;
    height: var(--cord-len, 36px);
    background: linear-gradient(180deg, #64748b 0%, #cbd5e1 65%, #94a3b8 100%);
    border-radius: 2px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.22);
    transition: height 0.45s cubic-bezier(0.34, 1.56, 0.64, 1);
}
#pull-lamp-switch.is-dragging .pull-lamp-cord {
    transition: none !important;
}
html.theme-dark .pull-lamp-cord {
    background: linear-gradient(180deg, #64748b 0%, #94a3b8 70%, #64748b 100%);
}
.pull-lamp-socket {
    width: 9px;
    height: 5px;
    border-radius: 2px 2px 1px 1px;
    background: #475569;
    margin-top: -1px;
    z-index: 2;
}
html.theme-dark .pull-lamp-socket {
    background: #64748b;
}

/* Warm downward light-beam aura (VISIBLE when Light/ON, OFF when Dark/OFF) */
.pull-lamp-glow {
    position: absolute;
    bottom: -14px;
    left: 50%;
    transform: translateX(-50%);
    width: 58px;
    height: 58px;
    border-radius: 50%;
    pointer-events: none;
    background: radial-gradient(circle, rgba(250, 204, 21, 0.38) 0%, rgba(253, 224, 71, 0.16) 44%, rgba(253, 224, 71, 0) 72%);
    opacity: 1;
    transition: opacity 0.3s ease, transform 0.3s ease;
    z-index: 0;
}
html.theme-dark .pull-lamp-glow {
    opacity: 0 !important;
    transform: translateX(-50%) scale(0.55);
}

/* Teardrop Bulb: Light Mode = BRIGHTLY LIT ON; Dark Mode = UNLIT SMOKED GLASS OFF */
.pull-lamp-bulb {
    width: 18px;
    height: 22px;
    margin-top: -1px;
    border-radius: 44% 44% 50% 50% / 58% 58% 42% 42%;
    position: relative;
    z-index: 2;
    transition: background 0.28s ease, box-shadow 0.28s ease, transform 0.2s ease, border-color 0.28s ease;
    /* LIGHT MODE -> LAMP ON */
    background: radial-gradient(circle at 46% 42%, #ffffff 0%, #fef08a 34%, #facc15 68%, #d97706 100%);
    border: 1.2px solid #d97706;
    box-shadow:
        0 0 10px 3px rgba(250, 204, 21, 0.85),
        0 0 24px 8px rgba(245, 158, 11, 0.42),
        inset 0 -2px 4px rgba(217, 119, 6, 0.45);
}
/* Glass specular highlight */
.pull-lamp-bulb::before {
    content: "";
    position: absolute;
    top: 4px;
    left: 4px;
    width: 4px;
    height: 7px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.88);
    transform: rotate(-18deg);
    transition: opacity 0.25s ease;
}
/* Tiny filament loop inside bulb */
.pull-lamp-bulb::after {
    content: "";
    position: absolute;
    top: 6px;
    left: 50%;
    transform: translateX(-50%);
    width: 5px;
    height: 7px;
    border: 1.3px solid rgba(255, 255, 255, 0.95);
    border-top: none;
    border-radius: 0 0 4px 4px;
    transition: border-color 0.25s ease, opacity 0.25s ease;
}

/* DARK MODE -> LAMP OFF (unlit dark smoked glass bulb, zero yellow glow) */
html.theme-dark .pull-lamp-bulb {
    background: radial-gradient(circle at 38% 34%, #475569 0%, #273444 48%, #111827 100%) !important;
    border: 1.2px solid #64748b !important;
    box-shadow:
        0 2px 6px rgba(0, 0, 0, 0.65),
        inset 0 1px 2px rgba(226, 232, 240, 0.22) !important;
}
html.theme-dark .pull-lamp-bulb::before {
    background: rgba(203, 213, 225, 0.35);
}
html.theme-dark .pull-lamp-bulb::after {
    border-color: rgba(148, 163, 184, 0.45);
}

/* Hover feedback */
.pull-lamp-hit:hover .pull-lamp-bulb {
    transform: scale(1.09);
}
html.theme-dark .pull-lamp-hit:hover .pull-lamp-bulb {
    border-color: #94a3b8 !important;
    box-shadow:
        0 0 10px 2px rgba(148, 163, 184, 0.28),
        0 2px 6px rgba(0, 0, 0, 0.65) !important;
}

/* Primed feedback (pulled past threshold — about to click ON or OFF!) */
#pull-lamp-switch.is-primed .pull-lamp-bulb {
    transform: scale(1.16);
    opacity: 0.78;
}
html.theme-dark #pull-lamp-switch.is-primed .pull-lamp-bulb {
    opacity: 1 !important;
    background: radial-gradient(circle at 46% 42%, #fef9c3 0%, #fbbf24 50%, #92400e 100%) !important;
    border-color: #fbbf24 !important;
    box-shadow: 0 0 14px 4px rgba(251, 191, 36, 0.65) !important;
}

.pull-lamp-tip {
    margin-top: 2px;
    padding: 0.12rem 0.42rem;
    border-radius: 6px;
    background: var(--card);
    color: var(--acc-dark);
    border: 1px solid var(--bdr);
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.56rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    white-space: nowrap;
    opacity: 0;
    transform: translateY(-3px);
    transition: opacity 0.18s ease, transform 0.18s ease;
    pointer-events: none;
    box-shadow: var(--btn-shadow);
}
.pull-lamp-hit:hover + .pull-lamp-tip,
#pull-lamp-switch.is-dragging .pull-lamp-tip {
    opacity: 1;
    transform: translateY(0);
}

/* ── Clinical Loading Animation, Upload Overlay & Disabled Control States ── */
.xray-upload-box {
    position: relative !important;
}
.xray-upload-box.is-uploading::after {
    content: "⏳  Uploading Chest X-Ray...";
    position: absolute;
    inset: 0;
    z-index: 40;
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(242, 249, 246, 0.88);
    backdrop-filter: blur(3px);
    color: var(--acc-dark);
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.4px;
    border-radius: 10px;
}
html.theme-dark .xray-upload-box.is-uploading::after {
    background: rgba(7, 20, 17, 0.88);
    color: #6ee7b7;
}
body.is-busy-upload .primary-run-btn,
body.is-busy-upload .tool-btn,
body.is-busy-upload .xai-toggle-box {
    pointer-events: none !important;
    opacity: 0.58 !important;
}

/* Clear disabled visual state for buttons & checkbox while model is running */
.gradio-container button:disabled,
.gradio-container button[disabled],
.primary-run-btn button:disabled,
.tool-btn button:disabled,
.xai-toggle-box input[type="checkbox"]:disabled {
    opacity: 0.56 !important;
    cursor: not-allowed !important;
    filter: saturate(0.65) !important;
    transform: none !important;
    box-shadow: none !important;
}
.xai-toggle-box:has(input:disabled) {
    opacity: 0.62 !important;
    cursor: not-allowed !important;
}
.xai-toggle-box:has(input:disabled) label {
    cursor: not-allowed !important;
}

/* Clinical Scanning Loader Card */
.cxr-loader-card {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 2.3rem 1.2rem;
    border-radius: 12px;
    background: var(--bg);
    border: 1px solid var(--bdr);
    gap: 0.55rem;
}
.cxr-loader-card.is-compact {
    padding: 1.45rem 1rem;
    gap: 0.4rem;
}
.cxr-loader-ring {
    position: relative;
    width: 52px;
    height: 52px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.15rem;
}
.cxr-loader-card.is-compact .cxr-loader-ring {
    width: 40px;
    height: 40px;
}
.cxr-ring-outer,
.cxr-ring-inner {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    border: 3px solid transparent;
}
.cxr-ring-outer {
    border-top-color: var(--acc);
    border-right-color: var(--bdr-strong);
    animation: cxrSpin 0.9s linear infinite;
}
.cxr-ring-inner {
    inset: 7px;
    border-bottom-color: var(--acc-dark);
    border-left-color: var(--bdr);
    animation: cxrSpinRev 1.35s linear infinite;
}
.cxr-ring-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--acc);
    box-shadow: 0 0 10px rgba(16, 185, 129, 0.7);
    animation: cxrPulse 1.2s ease-in-out infinite;
}
.cxr-loader-title {
    font-family: 'AnthropicSerif', Georgia, serif !important;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--wht) !important;
}
.cxr-loader-card.is-compact .cxr-loader-title {
    font-size: 0.94rem;
}
.cxr-loader-sub {
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.72rem;
    color: var(--mut) !important;
    max-width: 420px;
}
.cxr-loader-bar {
    width: min(240px, 82%);
    height: 5px;
    border-radius: 999px;
    background: var(--panel);
    overflow: hidden;
    margin-top: 0.2rem;
    border: 1px solid var(--bdr);
}
.cxr-loader-bar span {
    display: block;
    width: 42%;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--acc-dark), var(--acc), #34d399);
    animation: cxrSweep 1.25s ease-in-out infinite;
}
@keyframes cxrSpin {
    to { transform: rotate(360deg); }
}
@keyframes cxrSpinRev {
    to { transform: rotate(-360deg); }
}
@keyframes cxrPulse {
    0%, 100% { transform: scale(0.85); opacity: 0.65; }
    50%      { transform: scale(1.2); opacity: 1; }
}
@keyframes cxrSweep {
    0%   { transform: translateX(-110%); }
    100% { transform: translateX(260%); }
}

/* Uploaded Original X-Ray Ready Cards inside Grad-CAM++ / Compare / Lung Seg */
.svg-preview-pill.ready-pill {
    background: #ecfdf5;
    color: #047857 !important;
    border-color: #6ee7b7;
}
html.theme-dark .svg-preview-pill.ready-pill {
    background: #0d3326 !important;
    color: #6ee7b7 !important;
    border-color: #10b981 !important;
}
.gradio-container .svg-panel-media img.ready-xray-img {
    width: 100% !important;
    height: 100% !important;
    max-height: 100% !important;
    object-fit: cover !important;
    display: block !important;
}
.ready-await-card {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: var(--panel-soft) !important;
    border: 1.5px dashed var(--bdr-strong) !important;
    min-height: 195px;
}
.ready-await-inner {
    text-align: center;
    padding: 0.85rem 0.65rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.35rem;
}
.ready-await-icon {
    font-size: 1.45rem;
    line-height: 1;
}
.ready-await-title {
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--acc-dark) !important;
}
.ready-await-desc {
    font-size: 0.73rem;
    color: var(--mut) !important;
    line-height: 1.42;
}
.ready-await-desc b {
    color: var(--wht) !important;
}

/* ── Invalid Non-X-Ray Warning Card & Compact Panel Notice ── */
.invalid-xray-card {
    text-align: center;
    padding: 1.35rem 1rem 1.15rem !important;
    border: 1.5px solid #fca5a5 !important;
    border-radius: 12px !important;
    background: linear-gradient(180deg, #fffafa 0%, var(--card) 55%) !important;
}
html.theme-dark .invalid-xray-card,
gradio-app.theme-dark .invalid-xray-card {
    border-color: #7f1d1d !important;
    background: linear-gradient(180deg, #1f1114 0%, var(--card) 55%) !important;
}
.invalid-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.22rem 0.78rem;
    border-radius: 999px;
    background: #fef2f2;
    color: #b91c1c !important;
    border: 1px solid #fca5a5;
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.4px;
    margin-bottom: 0.75rem;
}
html.theme-dark .invalid-badge,
gradio-app.theme-dark .invalid-badge {
    background: #3b161a !important;
    color: #fca5a5 !important;
    border-color: #ef4444 !important;
}
.invalid-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: #dc2626;
    display: inline-block;
    box-shadow: 0 0 0 2.5px rgba(220, 38, 38, 0.25);
}
.invalid-icon-wrap {
    display: flex;
    justify-content: center;
    margin-bottom: 0.55rem;
}
.invalid-title {
    font-family: 'AnthropicSerif', Georgia, serif !important;
    font-size: 1.24rem;
    font-weight: 700;
    color: var(--wht) !important;
    margin-bottom: 0.35rem;
}
.invalid-reason {
    font-size: 0.88rem;
    color: #b91c1c !important;
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-radius: 10px;
    padding: 0.55rem 0.85rem;
    max-width: 560px;
    margin: 0 auto 0.9rem;
    line-height: 1.48;
    font-weight: 600;
}
html.theme-dark .invalid-reason,
gradio-app.theme-dark .invalid-reason {
    color: #fecaca !important;
    background: #2c1216 !important;
    border-color: #7f1d1d !important;
}
.invalid-tips {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.55rem;
    max-width: 580px;
    margin: 0 auto 0.85rem;
    text-align: left;
}
.invalid-tip-item {
    background: var(--bg);
    border: 1px solid var(--bdr);
    border-radius: 10px;
    padding: 0.55rem 0.68rem;
    display: flex;
    flex-direction: column;
    gap: 0.14rem;
}
.invalid-tip-item strong {
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.72rem;
    color: var(--acc-dark) !important;
}
.invalid-tip-item span {
    font-size: 0.73rem;
    color: var(--mut) !important;
    line-height: 1.35;
}
@media (max-width: 640px) {
    .invalid-tips {
        grid-template-columns: 1fr !important;
    }
}
.invalid-panel-notice {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.55rem;
    padding: 0.75rem 0.9rem;
    border-radius: 10px;
    background: var(--bg);
    border: 1px dashed #fca5a5;
}
html.theme-dark .invalid-panel-notice {
    border-color: #7f1d1d;
}
.invalid-panel-pill {
    padding: 0.14rem 0.52rem;
    border-radius: 999px;
    background: #fef2f2;
    color: #b91c1c !important;
    border: 1px solid #fca5a5;
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.66rem;
    font-weight: 700;
    white-space: nowrap;
}
html.theme-dark .invalid-panel-pill {
    background: #3b161a;
    color: #fca5a5 !important;
    border-color: #ef4444;
}
.invalid-panel-text {
    font-size: 0.8rem;
    color: var(--mut) !important;
    line-height: 1.4;
}

/* Smooth highlight pulse when jumping to a technical section */
.result-section {
    scroll-margin-top: 18px !important;
}
@keyframes secFocusRing {
    0%   { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); border-color: var(--acc); }
    65%  { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0.14); border-color: var(--acc); }
    100% { box-shadow: var(--card-shadow); }
}
.result-section.section-focus-pulse {
    animation: secFocusRing 1.15s ease-out !important;
}

/* ── Polished Primary & Secondary Action Buttons ── */
.primary-run-btn,
.primary-run-btn button {
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    min-height: 44px !important;
    box-shadow: 0 4px 12px rgba(4, 120, 87, 0.25) !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
}
.primary-run-btn:hover,
.primary-run-btn button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(4, 120, 87, 0.32) !important;
}

/* Pure client-side Technical Details toggle (0ms instant, zero server queue wait) */
html:not(.tech-open) .tech-panel,
body:not(.tech-open) .tech-panel {
    display: none !important;
}
.details-host,
.details-host.block,
.details-host > div,
.details-host .html-container,
.details-host .prose {
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    width: 100% !important;
}
#details-toggle-btn,
.details-toggle-btn,
.details-toggle-btn button,
button.details-toggle-btn {
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.4rem !important;
    cursor: pointer !important;
    background: var(--btn-details-bg) !important;
    color: var(--btn-details-text) !important;
    border: 1.5px solid var(--btn-details-bdr) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.84rem !important;
    min-height: 42px !important;
    padding: 0.45rem 0.75rem !important;
    box-shadow: var(--btn-shadow) !important;
    transition: background 0.15s, transform 0.12s, box-shadow 0.15s !important;
}
#details-toggle-btn:hover,
.details-toggle-btn:hover,
.details-toggle-btn button:hover,
button.details-toggle-btn:hover {
    background: var(--btn-details-hover) !important;
    transform: translateY(-1px) !important;
}
#details-toggle-btn:active {
    transform: translateY(0) !important;
}

/* ── Pre-Upload Clinical SVG Previews for Technical Panels ── */
.svg-preview-shell {
    padding: 0.25rem 0.1rem 0.2rem;
}
.svg-preview-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.65rem;
    padding: 0.42rem 0.68rem;
    border-radius: 9px;
    background: var(--bg);
    border: 1px dashed var(--bdr-strong);
}
.svg-preview-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    background: var(--panel);
    color: var(--acc-dark) !important;
    border: 1px solid var(--btn-tool-bdr);
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.svg-preview-sub {
    font-size: 0.77rem;
    color: var(--mut) !important;
}
.svg-preview-sub b {
    color: var(--wht) !important;
}
.svg-preview-grid {
    display: grid;
    gap: 0.72rem;
}
.svg-preview-grid.cols-2 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    max-width: 580px;
    margin: 0 auto;
}
.svg-preview-grid.cols-3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
}
.svg-panel-card {
    background: var(--bg);
    border: 1px solid var(--bdr);
    border-radius: 11px;
    padding: 0.48rem;
}
.svg-panel-media {
    position: relative;
    border-radius: 8px;
    overflow: hidden;
    background: #090e14;
    aspect-ratio: 1 / 1;
    max-height: 225px;
    margin: 0 auto 0.42rem;
    border: 1px solid var(--bdr);
}
.gradio-container .svg-panel-media svg.thesis-svg {
    width: 100% !important;
    height: 100% !important;
    display: block !important;
}
.svg-tag-bl {
    position: absolute;
    left: 6px;
    bottom: 6px;
    padding: 0.14rem 0.48rem;
    border-radius: 6px;
    background: rgba(15, 23, 42, 0.84);
    color: #e2e8f0 !important;
    border: 1px solid rgba(148, 163, 184, 0.35);
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.61rem;
    font-weight: 700;
}
.svg-tag-bl.accent {
    background: rgba(4, 120, 87, 0.92);
    color: #ffffff !important;
    border-color: rgba(110, 231, 183, 0.55);
}
.svg-panel-cap {
    font-size: 0.73rem;
    color: var(--mut) !important;
    text-align: center;
    line-height: 1.35;
}
.viz-skel-bar {
    opacity: 0.42;
}
.viz-muted-val {
    color: var(--mut) !important;
}
@media (max-width: 680px) {
    .svg-preview-grid.cols-2,
    .svg-preview-grid.cols-3 {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        scroll-snap-type: x mandatory !important;
        -webkit-overflow-scrolling: touch !important;
        gap: 0.55rem !important;
        padding-bottom: 0.3rem !important;
    }
    .svg-preview-grid .svg-panel-card {
        flex: 0 0 68% !important;
        min-width: 165px !important;
        max-width: 225px !important;
        scroll-snap-align: start !important;
    }
}

/* Instant Native SVG/HTML Diagnostic Charts (Probabilities & Model Breakdown) */
.viz-empty {
    text-align: center;
    padding: 1.4rem 0.8rem;
    color: var(--mut) !important;
    font-style: italic;
    font-size: 0.86rem;
}
.viz-grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
    padding: 0.25rem 0.1rem;
}
.viz-card {
    background: var(--bg);
    border: 1px solid var(--bdr);
    border-radius: 12px;
    padding: 0.8rem 0.9rem;
}
.viz-title {
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--acc-dark) !important;
    margin-bottom: 0.7rem;
    letter-spacing: 0.3px;
}
.viz-bars {
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
}
.viz-bar-row {
    display: grid;
    grid-template-columns: 112px 1fr 48px;
    align-items: center;
    gap: 0.5rem;
}
.viz-bar-label {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--wht) !important;
}
.viz-bar-track {
    height: 12px;
    background: var(--panel);
    border: 1px solid var(--bdr);
    border-radius: 999px;
    overflow: hidden;
}
.viz-bar-fill {
    height: 100%;
    border-radius: 999px;
}
.viz-bar-val {
    text-align: right;
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--wht) !important;
}
.viz-bar-row.is-best .viz-bar-track {
    border-color: var(--acc);
}
.viz-donut-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 1rem;
    flex-wrap: wrap;
}
.viz-donut-svg {
    width: 126px !important;
    height: 126px !important;
    flex-shrink: 0;
}
.viz-donut-pct {
    fill: var(--wht);
    font-family: 'AnthropicMono', monospace !important;
    font-size: 16px;
    font-weight: 700;
}
.viz-donut-lbl {
    fill: var(--mut);
    font-family: 'AnthropicSans', sans-serif !important;
    font-size: 8.5px;
    font-weight: 700;
}
.viz-legend {
    display: flex;
    flex-direction: column;
    gap: 0.36rem;
    min-width: 135px;
}
.viz-leg-item {
    display: flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.75rem;
}
.viz-leg-name {
    color: var(--wht) !important;
    font-family: 'AnthropicMono', monospace !important;
    font-weight: 600;
    flex: 1;
}
.viz-leg-val {
    color: var(--mut) !important;
    font-family: 'AnthropicMono', monospace !important;
    font-weight: 700;
}
.viz-leg-item.is-best .viz-leg-val {
    color: var(--acc-dark) !important;
}
.viz-sc-list {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
}
.viz-sc-row {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.45rem 0.65rem;
    border-radius: 9px;
    background: var(--panel);
    border: 1px solid var(--bdr);
    overflow: hidden;
}
.viz-sc-row.is-best {
    border-color: var(--acc);
}
.viz-sc-bg {
    position: absolute;
    left: 0; top: 0; bottom: 0;
    opacity: 0.24;
    pointer-events: none;
}
.viz-sc-name, .viz-sc-val {
    position: relative;
    z-index: 1;
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--wht) !important;
}
.viz-radar-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
}
.viz-radar-svg {
    width: 100% !important;
    max-width: 245px !important;
    height: auto !important;
}
.viz-radar-lbl {
    fill: var(--wht);
    font-family: 'AnthropicMono', monospace !important;
    font-size: 8.5px;
    font-weight: 700;
}
.viz-hm-model { font-weight: 700; }
.viz-hm-best { color: var(--acc-dark) !important; font-weight: 800; background: var(--panel) !important; }
@media (max-width: 720px) {
    .viz-grid-2 { grid-template-columns: 1fr !important; }
    .viz-bar-row { grid-template-columns: 98px 1fr 44px !important; }
}

/* ── Technical Controls Panel (Card + Model Pill + Toggle + Real Tactile Tool Buttons) ── */
.tech-controls-box {
    background: var(--panel-soft) !important;
    border: 1px solid var(--bdr) !important;
    border-radius: 12px !important;
    padding: 0.7rem !important;
    margin-top: 0.15rem !important;
    gap: 0.55rem !important;
}

.active-model-card {
    background: var(--card);
    border: 1px solid var(--bdr);
    border-radius: 10px;
    padding: 0.55rem 0.72rem;
}
.active-model-top {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.25rem;
}
.active-model-label {
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 1.4px;
    color: var(--acc-dark);
}
.active-model-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    flex-wrap: wrap;
}
.active-model-name {
    font-weight: 700;
    font-size: 0.9rem;
    color: var(--wht) !important;
}
.model-score-pill {
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.68rem;
    font-weight: 700;
    color: var(--acc-dark);
    background: var(--panel);
    border: 1px solid var(--btn-tool-bdr);
    border-radius: 999px;
    padding: 0.14rem 0.55rem;
}

/* Styled Checkbox Row for Grad-CAM++ Toggle */
.xai-toggle-box {
    background: var(--card) !important;
    border: 1.5px solid var(--bdr) !important;
    border-radius: 10px !important;
    padding: 0.45rem 0.68rem !important;
    transition: border-color 0.18s, background 0.18s !important;
}
.xai-toggle-box:hover {
    border-color: var(--acc) !important;
    background: var(--panel) !important;
}
.xai-toggle-box label {
    cursor: pointer !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    color: var(--wht) !important;
    gap: 0.5rem !important;
}
.xai-toggle-box input[type="checkbox"] {
    accent-color: var(--acc) !important;
    width: 16px !important;
    height: 16px !important;
    cursor: pointer !important;
}

/* Tactile Tool Buttons (Grad-CAM vs ++, Lung Segmentation) */
.tool-btn-row {
    gap: 0.5rem !important;
}
.tool-btn,
.tool-btn button,
button.tool-btn {
    background: var(--btn-tool-bg) !important;
    color: var(--btn-tool-text) !important;
    border: 1.5px solid var(--btn-tool-bdr) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    min-height: 40px !important;
    padding: 0.4rem 0.55rem !important;
    box-shadow: var(--btn-shadow) !important;
    transition: background 0.18s, color 0.18s, border-color 0.18s, transform 0.15s !important;
}
.tool-btn:hover,
.tool-btn button:hover,
button.tool-btn:hover {
    background: var(--btn-tool-hover) !important;
    color: var(--btn-tool-hover-txt) !important;
    border-color: var(--btn-tool-hover) !important;
    transform: translateY(-1px) !important;
}

.tech-banner {
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.72rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--acc-dark);
    font-weight: 700;
    margin: 0.15rem 0 0.25rem;
}

/* Metrics table */
.mtable { width:100%; border-collapse:collapse; font-family:'AnthropicMono',monospace !important; font-size:0.8rem; }
.mtable th { background:var(--panel); color:var(--acc-dark); padding:0.55rem 0.85rem; text-align:left; border:1px solid var(--bdr); }
.mtable td { padding:0.48rem 0.85rem; border:1px solid var(--bdr); color:var(--wht); }
.mtable tr:nth-child(even) td { background:var(--bg); }
.mtable tr:nth-child(odd)  td { background:var(--card); }
.mtable .best td { color:#047857 !important; font-weight:700; background:#ecfdf5 !important; }
html.theme-dark .mtable .best td, gradio-app.theme-dark .mtable .best td { color:#34d399 !important; background:#0d3326 !important; }

/* Clean HTML report */
.report-card { background:var(--card); color:var(--wht); font-family:'AnthropicSans',sans-serif !important; padding:0.85rem 0.35rem; }
.report-title { display:flex; align-items:center; gap:0.65rem; font-size:1.38rem; font-weight:700; margin-bottom:0.85rem; color:var(--wht); }
.status-dot { width:18px; height:18px; border-radius:999px; display:inline-block; box-shadow:0 0 12px currentColor; }
.metric-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:0.7rem; margin-bottom:1.15rem; }
.metric-box { background:var(--bg); border:1px solid var(--bdr); border-radius:12px; padding:0.75rem 0.9rem; }
.metric-box span { display:block; color:var(--mut); font-size:0.74rem; margin-bottom:0.3rem; text-transform:uppercase; letter-spacing:0.08em; font-weight:600; }
.metric-box strong { display:flex; align-items:center; gap:0.4rem; color:var(--wht); font-size:0.96rem; }
.metric-box small { color:var(--mut); font-size:0.8rem; }
.metric-box i { width:12px; height:12px; border-radius:999px; display:inline-block; }
.report-section { border-top:1px solid var(--bdr); padding-top:0.85rem; margin-top:0.85rem; }
.report-section h3 { margin:0 0 0.75rem; font-size:1rem; color:var(--wht); }
.prob-list { display:flex; flex-direction:column; gap:0.55rem; }
.prob-row { display:grid; grid-template-columns:145px 1fr 78px; align-items:center; gap:0.7rem; background:var(--bg); border:1px solid var(--bdr); border-radius:10px; padding:0.55rem 0.75rem; }
.prob-row.best { border-color:var(--acc); box-shadow:inset 4px 0 0 var(--acc); background:#edf9f3; }
html.theme-dark .prob-row.best, gradio-app.theme-dark .prob-row.best { background:#0f2b23 !important; }
.prob-name { display:flex; align-items:center; gap:0.45rem; font-family:'AnthropicMono',monospace !important; font-size:0.8rem; color:var(--wht); font-weight:600; }
.prob-dot { width:9px; height:9px; border-radius:999px; display:inline-block; }
.prob-track { height:13px; background:var(--panel); border:1px solid var(--bdr); border-radius:999px; overflow:hidden; }
.prob-fill { height:100%; border-radius:999px; }
.prob-value { text-align:right; font-weight:700; color:var(--wht); }
.report-table { width:100%; border-collapse:collapse; overflow:hidden; border-radius:12px; }
.report-table th, .report-table td { padding:0.6rem 0.75rem; border:1px solid var(--bdr); color:var(--wht); }
.report-table th { background:var(--panel); color:var(--acc-dark); text-align:left; }
.report-note {
    margin-top:1.1rem; padding:0.75rem 0.9rem;
    border-top:none; border-left:3px solid var(--acc);
    background:var(--bg); border-radius:0 10px 10px 0;
    color:var(--mut) !important; font-style:italic; font-size:0.82rem; line-height:1.5;
}
.report-summary {
    color: var(--wht) !important; font-size: 0.9rem; line-height: 1.5;
    margin: -0.2rem 0 0.95rem; padding: 0.65rem 0.85rem;
    background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 10px;
}
html.theme-dark .report-summary, gradio-app.theme-dark .report-summary {
    background: #0f2b23 !important; border-color: #1f5c4a !important;
}

/* ── Compact Screen-Fitting Welcome Card + Real Thesis Visual Gallery ── */
.empty-report {
    text-align: center;
    padding: 0.65rem 0.65rem 0.6rem !important;
}
.empty-badge {
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0;
    border-radius: 999px; padding: 0.2rem 0.72rem;
    font-family: 'AnthropicMono', monospace !important; font-size: 0.68rem; font-weight: 700;
    margin-bottom: 0.45rem;
}
html.theme-dark .empty-badge, gradio-app.theme-dark .empty-badge {
    background: #0d3326 !important; color: #6ee7b7 !important; border-color: #1f5c4a !important;
}
.pulse-dot {
    width: 7px; height: 7px; border-radius: 999px;
    background: #059669; display: inline-block;
    box-shadow: 0 0 0 2.5px rgba(5, 150, 105, 0.25);
}
.empty-title {
    font-family: 'AnthropicSerif', Georgia, serif !important;
    font-size: 1.28rem;
    font-weight: 700;
    color: var(--wht) !important;
    margin-bottom: 0.3rem;
}
.empty-sub {
    color: var(--mut) !important;
    font-size: 0.86rem;
    max-width: 560px;
    margin: 0 auto 0.75rem;
    line-height: 1.5;
}
.report-card b,
.report-card strong,
.empty-sub b,
.empty-sub strong,
.empty-hint b,
.empty-hint strong,
.prose .report-card b,
.prose .report-card strong {
    color: var(--wht) !important;
    font-weight: 700 !important;
}
.empty-hint b,
.empty-hint strong {
    color: var(--acc-dark) !important;
}

.thesis-gallery {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.65rem;
    max-width: 570px;
    margin: 0 auto 0.72rem;
    text-align: left;
}
.thesis-card {
    background: var(--bg);
    border: 1px solid var(--bdr);
    border-radius: 10px;
    padding: 0.48rem;
    transition: transform 0.2s, border-color 0.2s, box-shadow 0.2s;
}
.thesis-card:hover {
    transform: translateY(-2px);
    border-color: var(--acc);
    box-shadow: 0 6px 16px rgba(5, 150, 105, 0.12);
}
.thesis-media {
    position: relative;
    border-radius: 7px;
    overflow: hidden;
    background: #0f172a;
    aspect-ratio: 1 / 1;
    max-height: 155px;
    margin: 0 auto 0.4rem;
    border: 1px solid var(--bdr);
}
.gradio-container .thesis-media img.thesis-thumb,
.gradio-container .thesis-media svg.thesis-svg,
.gradio-container .thesis-media svg.thesis-fallback-svg,
.thesis-thumb, .thesis-svg, .thesis-fallback-svg {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover !important;
    display: block !important;
}
.thesis-step {
    position: absolute;
    top: 5px; left: 5px;
    background: rgba(4, 120, 87, 0.92);
    color: #ffffff;
    font-family: 'AnthropicMono', monospace !important;
    font-size: 0.62rem;
    font-weight: 700;
    padding: 0.12rem 0.38rem;
    border-radius: 5px;
}
.thesis-card-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--wht) !important;
    margin-bottom: 0.12rem;
    line-height: 1.25;
}
.thesis-card-desc {
    font-size: 0.71rem;
    color: var(--mut) !important;
    line-height: 1.32;
}

.empty-hint {
    display: inline-block; color: var(--acc-dark); font-size: 0.77rem;
    background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 9px;
    padding: 0.42rem 0.85rem; line-height: 1.45;
}
html.theme-dark .empty-hint, gradio-app.theme-dark .empty-hint {
    background: #0d3326 !important; color: #a7f3d0 !important; border-color: #1f5c4a !important;
}

/* Selected model status panel (multi-model mode) */
.model-status {
    margin:0.3rem 0 0.65rem;
    padding:0.75rem 0.85rem;
    border:1px solid var(--bdr);
    background:var(--card);
    border-radius:12px;
    font-family:'AnthropicMono',monospace !important;
    font-size:0.8rem;
    line-height:1.65;
}
.model-status .best-line { color:#047857; font-weight:800; font-size:0.84rem; margin-bottom:0.2rem; }
.model-status .selected-line {
    color:#0f2922 !important; font-weight:800; font-size:0.82rem;
    background:#ecfdf5; border:1px solid #6ee7b7;
    border-radius:8px; padding:0.3rem 0.45rem; margin:0.2rem 0;
}
.model-status .note-line { color:var(--mut) !important; font-size:0.74rem; line-height:1.55; }
html.theme-dark .model-status .best-line, gradio-app.theme-dark .model-status .best-line { color:#34d399 !important; }
html.theme-dark .model-status .selected-line, gradio-app.theme-dark .model-status .selected-line { color:#e6f4ef !important; background:#0d3326 !important; border-color:#10b981 !important; }

/* ── Clean Lightbox Frame for Live Matplotlib Diagnostic Plots ── */
.gr-plot img,
.plot-container img,
[data-testid="plot"] img {
    display: block !important;
    margin: 0 auto !important;
    border-radius: 10px !important;
}
.gr-plot canvas,
.plot-container canvas {
    display: block !important;
}

/* ── Fix: metric-box strong — always stack vertically, no ugly wrap ── */
.metric-box strong {
    flex-direction: column !important;
    align-items: flex-start !important;
    gap: 0.05rem !important;
    line-height: 1.3 !important;
    word-break: break-word !important;
    font-size: 0.94rem !important;
}
.metric-box strong small {
    color: var(--mut) !important;
    font-size: 0.76rem !important;
    font-weight: 400 !important;
}

/* ── Fix: report-table always scrollable ── */
.report-section div[style*="overflow-x"] {
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
}
.report-table {
    min-width: 380px !important;
}

/* Result sections */
.results-column { gap:0.7rem !important; }
.result-section {
    border:1px solid var(--bdr) !important;
    border-radius:14px !important;
    overflow:hidden !important;
    background:var(--card) !important;
    box-shadow:var(--card-shadow) !important;
    margin-bottom:0.55rem !important;
}
.result-section > div:first-child,
.result-section summary,
.result-section .label-wrap {
    background:var(--panel) !important;
    color:var(--wht) !important;
    font-weight:800 !important;
}
html.theme-dark .result-section, gradio-app.theme-dark .result-section {
    background:#0d1f1b !important;
    border-color:#1f4339 !important;
}

/* ══════════════════════════════════════════════
   RESPONSIVE LAYOUT & MOBILE-FIRST POLISH
   ══════════════════════════════════════════════ */
*, *::before, *::after {
    box-sizing: border-box !important;
}
html, body {
    max-width: 100% !important;
    overflow-x: clip !important;
    -webkit-text-size-adjust: 100% !important;
}
gradio-app,
.gradio-container,
.main,
.contain {
    max-width: 100% !important;
    width: 100% !important;
}
.gradio-container {
    overflow-x: clip !important;
    padding-left: max(0.9rem, env(safe-area-inset-left)) !important;
    padding-right: max(0.9rem, env(safe-area-inset-right)) !important;
    padding-bottom: max(1rem, env(safe-area-inset-bottom)) !important;
}

/* Main 2-column layout row */
.main-layout-row {
    gap: 0.85rem !important;
    align-items: flex-start !important;
}

/* Tool buttons row: always clean 2-column grid on desktop & normal mobile */
.tool-btn-row {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 0.5rem !important;
}
.tool-btn-row > * {
    min-width: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
}

/* Keep plots & media strictly within container bounds */
.gr-plot,
.plot-container,
.gradio-container canvas,
.gradio-container svg,
.gradio-container img {
    max-width: 100% !important;
    height: auto !important;
}
.gradio-container .xray-upload-box [data-testid="image"],
.gradio-container .xray-upload-box .image-container,
.gradio-container .xray-upload-box .image-frame,
.gradio-container .xray-upload-box .wrap {
    height: 100% !important;
    max-height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    overflow: hidden !important;
}
.gradio-container .xray-upload-box img {
    max-width: 100% !important;
    max-height: calc(100% - 28px) !important;
    width: auto !important;
    height: auto !important;
    object-fit: contain !important;
    margin: auto !important;
    display: block !important;
}
.gr-plot,
.plot-container {
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
}

button, .gr-button {
    min-height: 40px !important;
    touch-action: manipulation !important;
}
[role="tablist"],
.tabs > .tab-nav,
.tab-nav {
    overflow-x: auto !important;
    flex-wrap: nowrap !important;
    white-space: nowrap !important;
    -webkit-overflow-scrolling: touch !important;
    scrollbar-width: thin !important;
}
[role="tab"],
.tab-nav button {
    flex: 0 0 auto !important;
}

/* ── Desktop Full-Screen Balanced Fit (≥961px) ── */
@media (min-width: 961px) {
    .gradio-container {
        max-width: 100% !important;
        width: 100% !important;
        padding: 0.65rem 1.05rem 0.75rem !important;
    }
    .main-layout-row {
        display: grid !important;
        grid-template-columns: minmax(330px, 35%) minmax(0, 1fr) !important;
        align-items: start !important;
        gap: 0.85rem !important;
    }
    .main-layout-row > .left-panel {
        display: flex !important;
        flex-direction: column !important;
        height: auto !important;
        min-height: 0 !important;
        align-self: start !important;
        gap: 0.58rem !important;
    }
    .main-layout-row > .results-column {
        display: flex !important;
        flex-direction: column !important;
        min-height: calc(100vh - 108px) !important;
    }
    /* Simple mode: upload box + Analyze + Technical Details fit cleanly above the fold */
    .left-panel .xray-upload-box {
        flex: 0 0 auto !important;
        height: 325px !important;
        min-height: 325px !important;
        max-height: 325px !important;
        display: flex !important;
        flex-direction: column !important;
    }
    /* Technical Details open: compact upload box so ALL technical controls fit with zero gap */
    html.tech-open .left-panel .xray-upload-box {
        height: 195px !important;
        min-height: 195px !important;
        max-height: 195px !important;
    }
    .results-column > .result-section:first-child {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
        margin-bottom: 0 !important;
    }
    html.tech-open .results-column > .result-section:first-child {
        flex: 0 0 auto !important;
        margin-bottom: 0.55rem !important;
    }
    .empty-report {
        padding: 1.05rem 1.15rem 1rem !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        min-height: calc(100vh - 185px) !important;
    }
    .empty-title {
        font-size: 1.38rem !important;
        margin-bottom: 0.35rem !important;
    }
    .empty-sub {
        font-size: 0.89rem !important;
        max-width: 600px !important;
        margin-bottom: 1rem !important;
    }
    .thesis-gallery {
        max-width: 100% !important;
        width: 100% !important;
        gap: 0.9rem !important;
        margin: 0 auto 1rem !important;
    }
    .thesis-card {
        padding: 0.6rem !important;
        border-radius: 12px !important;
    }
    .thesis-media {
        max-height: 235px !important;
        margin-bottom: 0.5rem !important;
    }
    .thesis-card-title {
        font-size: 0.88rem !important;
    }
    .thesis-card-desc {
        font-size: 0.76rem !important;
    }
    .empty-hint {
        font-size: 0.82rem !important;
        padding: 0.5rem 1rem !important;
        align-self: center !important;
    }
}

/* ── Tablet & Narrow Desktop (≤960px) ── */
@media (max-width: 960px) {
    .gradio-container {
        padding: 0.55rem max(0.6rem, env(safe-area-inset-right)) max(1rem, env(safe-area-inset-bottom)) max(0.6rem, env(safe-area-inset-left)) !important;
        max-width: 100% !important;
        width: 100% !important;
    }
    /* Remove Gradio's default outer mobile gutters so cards fill the screen cleanly */
    .gradio-container > .main,
    .gradio-container > .main > .wrap,
    .gradio-container .app,
    .gradio-container .contain {
        padding: 0 !important;
        margin: 0 !important;
        max-width: 100% !important;
        width: 100% !important;
        gap: 0.6rem !important;
    }

    /* Stack ONLY the main two-column layout */
    .main-layout-row {
        flex-direction: column !important;
        flex-wrap: nowrap !important;
        align-items: stretch !important;
        gap: 0.65rem !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    .main-layout-row > .left-panel,
    .main-layout-row > .results-column,
    .main-layout-row > div {
        width: 100% !important;
        max-width: 100% !important;
        flex: 0 0 auto !important;
        min-width: 0 !important;
    }

    /* Clean 3-row Grid Header with dedicated right margin for hanging pull-cord */
    .app-header {
        grid-template-columns: auto minmax(0, 1fr) !important;
        grid-template-rows: auto auto auto !important;
        grid-template-areas:
            "emblem title"
            "sub    sub"
            "tags   tags" !important;
        align-items: center !important;
        column-gap: 0.55rem !important;
        row-gap: 0.42rem !important;
        padding: 0.7rem 2.7rem 0.7rem 0.8rem !important;
        border-radius: 12px !important;
        margin: 0 !important;
    }
    .med-emblem { width: 34px !important; height: 34px !important; }
    .app-title {
        font-size: clamp(1.06rem, 4.4vw, 1.38rem) !important;
        line-height: 1.18 !important;
    }
    .app-sub {
        font-size: 0.62rem !important;
        letter-spacing: 0.9px !important;
        line-height: 1.35 !important;
        padding-top: 0.1rem !important;
        border-top: 1px solid var(--bdr) !important;
        width: 100% !important;
        justify-content: space-between !important;
    }
    .ecg-inline { width: 30px !important; height: 11px !important; }
    html body #pull-lamp-switch.pull-lamp-wrap {
        right: 12px !important;
        --cord-len: 34px;
    }
    .tag-row {
        display: flex !important;
        flex-wrap: nowrap !important;
        justify-content: space-between !important;
        gap: 0.3rem !important;
        width: 100% !important;
    }
    .tag {
        flex: 1 1 auto !important;
        text-align: center !important;
        font-size: 0.6rem !important;
        padding: 0.18rem 0.35rem !important;
    }

    /* Left panel & controls */
    .left-panel {
        padding: 0.7rem !important;
        gap: 0.55rem !important;
        border-radius: 12px !important;
    }
    .xray-upload-box {
        height: 185px !important;
        min-height: 185px !important;
    }
    .primary-run-btn, .primary-run-btn button,
    .details-toggle-btn, .details-toggle-btn button,
    .tool-btn, .tool-btn button {
        min-height: 44px !important;
    }
    .xai-toggle-box {
        min-height: 44px !important;
        display: flex !important;
        align-items: center !important;
    }

    /* Results & accordions */
    .results-column { width: 100% !important; gap: 0.6rem !important; }
    .result-section { width: 100% !important; margin: 0 0 0.5rem !important; border-radius: 12px !important; }
    .result-section > div:first-child,
    .result-section summary,
    .result-section .label-wrap {
        min-height: 42px !important;
    }
    .result-section .gr-plot,
    .result-section .plot-container {
        min-height: 0 !important;
    }

    /* Report card */
    .report-card { padding: 0.65rem 0.25rem !important; font-size: 0.86rem !important; }
    .report-title { font-size: 1.18rem !important; margin-bottom: 0.7rem !important; }
    .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 0.5rem !important; }
    .metric-grid > .metric-box:nth-child(3) { grid-column: 1 / -1 !important; }
    .metric-box { padding: 0.6rem 0.72rem !important; }
    .metric-box strong { font-size: 0.88rem !important; }
    .prob-row {
        grid-template-columns: 120px 1fr 68px !important;
        gap: 0.5rem !important;
        padding: 0.52rem 0.65rem !important;
    }
    .prob-name { font-size: 0.76rem !important; }

    /* 2-column metrics table fits natively on mobile */
    .mtable {
        width: 100% !important;
        min-width: 0 !important;
        font-size: 0.76rem !important;
    }
    .mtable th, .mtable td { padding: 0.42rem 0.6rem !important; }

    .thesis-gallery {
        max-width: 100% !important;
        gap: 0.55rem !important;
    }
    .gr-dropdown, .gr-dropdown * { font-size: 0.9rem !important; }
    .gradio-container .prose,
    .gradio-container .markdown { font-size: 0.86rem !important; }
}

/* ── Mobile Portrait (≤580px) ── */
@media (max-width: 580px) {
    .gradio-container {
        padding: 0.45rem max(0.5rem, env(safe-area-inset-right)) max(1rem, env(safe-area-inset-bottom)) max(0.5rem, env(safe-area-inset-left)) !important;
    }

    /* Edge-to-edge sleek mobile header */
    .app-header {
        padding: 0.62rem 2.45rem 0.62rem 0.7rem !important;
        column-gap: 0.48rem !important;
        row-gap: 0.36rem !important;
    }
    .med-emblem { width: 30px !important; height: 30px !important; }
    .app-title { font-size: clamp(0.98rem, 4.3vw, 1.18rem) !important; }
    .app-sub {
        font-size: 0.56rem !important;
        letter-spacing: 0.65px !important;
        padding-top: 0.25rem !important;
    }
    .ecg-inline { width: 24px !important; height: 9px !important; }
    html body #pull-lamp-switch.pull-lamp-wrap {
        right: 8px !important;
        --cord-len: 30px;
    }
    .tag-row { gap: 0.24rem !important; }
    .tag {
        font-size: 0.53rem !important;
        padding: 0.16rem 0.22rem !important;
        letter-spacing: 0 !important;
    }

    /* Compact upload area so Header + Upload + Analyze + Details + Report peek fit cleanly */
    .left-panel { padding: 0.6rem !important; gap: 0.48rem !important; }
    .xray-upload-box {
        height: 172px !important;
        min-height: 172px !important;
    }
    .primary-run-btn, .primary-run-btn button { font-size: 0.9rem !important; }
    .details-toggle-btn, .details-toggle-btn button { font-size: 0.8rem !important; }
    .tool-btn, .tool-btn button {
        font-size: 0.75rem !important;
        padding: 0.35rem 0.4rem !important;
        white-space: nowrap !important;
    }
    .xai-toggle-box label { font-size: 0.79rem !important; }

    /* Swipeable horizontal snap carousel for 3 thesis preview cards */
    .empty-report { padding: 0.45rem 0.15rem 0.4rem !important; }
    .empty-badge { font-size: 0.62rem !important; padding: 0.18rem 0.6rem !important; }
    .empty-title { font-size: 1.06rem !important; }
    .empty-sub { font-size: 0.78rem !important; margin-bottom: 0.55rem !important; }
    .thesis-gallery {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        scroll-snap-type: x mandatory !important;
        -webkit-overflow-scrolling: touch !important;
        gap: 0.55rem !important;
        padding: 0.1rem 0.1rem 0.4rem !important;
        margin: 0 0 0.55rem !important;
        max-width: 100% !important;
        scrollbar-width: thin !important;
    }
    .thesis-card {
        flex: 0 0 62% !important;
        min-width: 150px !important;
        max-width: 205px !important;
        scroll-snap-align: start !important;
        padding: 0.42rem !important;
    }
    .thesis-media {
        max-height: 140px !important;
        margin-bottom: 0.32rem !important;
    }
    .thesis-card-title { font-size: 0.78rem !important; }
    .thesis-card-desc { font-size: 0.68rem !important; }
    .empty-hint {
        display: block !important;
        font-size: 0.73rem !important;
        padding: 0.42rem 0.6rem !important;
    }

    /* Native-app style 2-line probability rows */
    .prob-row {
        grid-template-columns: 1fr auto !important;
        grid-template-areas:
            "name val"
            "bar  bar" !important;
        gap: 0.3rem 0.5rem !important;
        padding: 0.52rem 0.65rem !important;
    }
    .prob-name  { grid-area: name !important; font-size: 0.76rem !important; }
    .prob-value { grid-area: val !important; text-align: right !important; font-size: 0.84rem !important; }
    .prob-track { grid-area: bar !important; height: 10px !important; width: 100% !important; }

    /* Report typography & compact spacing */
    .report-title { font-size: 1.05rem !important; gap: 0.5rem !important; }
    .status-dot { width: 15px !important; height: 15px !important; }
    .report-summary { font-size: 0.82rem !important; padding: 0.55rem 0.72rem !important; margin-bottom: 0.75rem !important; }
    .metric-box span { font-size: 0.68rem !important; }
    .metric-box strong { font-size: 0.86rem !important; }
    .metric-box strong small { font-size: 0.7rem !important; }
    .report-note { font-size: 0.76rem !important; padding: 0.6rem 0.75rem !important; }
    .active-model-name { font-size: 0.84rem !important; }
    .model-score-pill { font-size: 0.64rem !important; }
    .best-note { font-size: 0.62rem !important; }
}

/* ── Ultra-Small Phones (≤350px) ── */
@media (max-width: 350px) {
    .tool-btn-row { grid-template-columns: 1fr !important; }
    .metric-grid  { grid-template-columns: 1fr !important; }
    .tag-row      { flex-wrap: wrap !important; }
    .app-title    { font-size: 0.92rem !important; }
}

footer { display: none !important; }
"""
# ── HTML (built dynamically from whatever's actually loaded/measured — no
#    hardcoded numbers that go stale after retraining) ───────────────────
_DISPLAY_NAME = {
    "ResNet50": "ResNet50", "EfficientNet": "EfficientNet-B0", "DenseNet": "DenseNet121",
    "ViT": "ViT-B/16", "ConvNeXt": "ConvNeXt-Tiny", "Swin": "Swin-Tiny",
    "EfficientNetV2": "EfficientNetV2-S",
}
_ENSEMBLE_CSV_NAME = "Weighted Average Ensemble"  # row name chest_xray_detection.py writes

HEADER_HTML = """
<div id="pull-lamp-switch" class="pull-lamp-wrap">
    <div id="pull-lamp-hit" class="pull-lamp-hit" role="button" tabindex="0" aria-label="Pull cord to switch Light or Dark theme" title="Pull bulb down (or click) to switch Light / Dark">
        <div class="pull-lamp-cap"></div>
        <div class="pull-lamp-cord" id="pull-lamp-cord"></div>
        <div class="pull-lamp-socket"></div>
        <div class="pull-lamp-glow" aria-hidden="true"></div>
        <div class="pull-lamp-bulb" id="pull-lamp-bulb"></div>
    </div>
    <div class="pull-lamp-tip" id="pull-lamp-tip">Dark</div>
</div>
<div class="app-header">
    <svg class="med-emblem" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect x="2" y="2" width="60" height="60" rx="16" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="2"/>
        <path d="M32 14v18" stroke="#047857" stroke-width="3" stroke-linecap="round"/>
        <path d="M32 23c-3 0-6 2-8 5-5 7-7 16-6 21 0.5 2.5 2.5 3.5 5 3 4-0.8 7-3.5 7-7.5V28"
              fill="#10b981" fill-opacity="0.22" stroke="#047857" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M32 23c3 0 6 2 8 5 5 7 7 16 6 21-0.5 2.5-2.5 3.5-5 3-4-0.8-7-3.5-7-7.5V28"
              fill="#10b981" fill-opacity="0.22" stroke="#047857" stroke-width="2.5" stroke-linejoin="round"/>
        <circle cx="49" cy="15" r="8" fill="#059669"/>
        <path d="M49 11.5v7M45.5 15h7" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round"/>
    </svg>
    <div class="app-title">Chest X-Ray Disease Detection</div>
    <div class="app-sub">
        <span>AI-Assisted Clinical Screening &middot; Deep Learning</span>
        <svg class="ecg-inline" viewBox="0 0 42 14" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
            <path d="M1 7 H11 L15 2 L20 12 L25 4 L29 7 H41" stroke="#10b981" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    </div>
    <div class="tag-row">
        <span class="tag t-c">COVID-19</span>
        <span class="tag t-n">NORMAL</span>
        <span class="tag t-p">PNEUMONIA</span>
        <span class="tag t-t">TUBERCULOSIS</span>
    </div>
</div>
"""

MODEL_LABEL_HTML = f"""
<div class="best-note">
    <span class="active-dot"></span> {"ACTIVE MODEL" if len(LOADED_MODELS) == 1 else "SELECT MODEL"}
</div>
"""


def _active_model_badge_html(model_key):
    base = _DISPLAY_NAME.get(model_key, model_key)
    score = MODEL_SCORE.get(model_key)
    score_pill = f'<span class="model-score-pill">{score * 100:.1f}% Macro-F1</span>' if score is not None else ""
    return f"""
    <div class="active-model-card">
        <div class="active-model-top">
            <span class="active-dot"></span>
            <span class="active-model-label">ACTIVE MODEL</span>
        </div>
        <div class="active-model-row">
            <span class="active-model-name">{base}</span>
            {score_pill}
        </div>
    </div>
    """


def _metrics_table_rows():
    if not MODEL_SCORE:
        return None
    rows = []
    for key in LOADED_MODELS:
        score = MODEL_SCORE.get(key)
        rows.append((_DISPLAY_NAME.get(key, key), score))
    ens_score = MODEL_SCORE.get(_ENSEMBLE_CSV_NAME)
    if ens_score is not None and not _EXCLUDED:
        rows.append(("★ Weighted Ensemble", ens_score))
    rows.sort(key=lambda r: (r[1] if r[1] is not None else -1), reverse=True)
    return rows


def _metrics_html():
    rows = _metrics_table_rows()
    if not rows:
        return ('<div style="opacity:0.7;font-style:italic;">'
                'Run chest_xray_detection.py to populate this table from '
                'results/model_comparison.csv (Macro-F1).</div>')
    body = "".join(
        f'<tr class="{"best" if i == 0 else ""}"><td>{name}</td>'
        f'<td>{f"{score * 100:.2f}%" if score is not None else "—"}</td></tr>'
        for i, (name, score) in enumerate(rows)
    )
    return f'''
    <div style="overflow-x:auto;">
    <table class="mtable">
    <tr><th>Model</th><th>Macro-F1</th></tr>
    {body}
    </table>
    </div>
    '''


METRICS_HTML = _metrics_html()

# ── GRADIO UI ────────────────────────────────────────────────
def _model_display_label(key):
    base = _DISPLAY_NAME.get(key, key)
    score = MODEL_SCORE.get(key)
    return f"{base} — {score * 100:.1f}%" if score is not None else base


MODEL_DISPLAY = {
    key: _model_display_label(key) if key in LOADED_MODELS else _DISPLAY_NAME.get(key, key)
    for key in MODEL_REGISTRY if not _is_excluded(key)
}
if len(MODEL_DISPLAY) >= 2:
    ens_score = MODEL_SCORE.get(_ENSEMBLE_CSV_NAME)
    if _EXCLUDED:
        # fewer models than the thesis ensemble, so the CSV ensemble score does NOT apply
        label = f"Weighted Ensemble ({len(LOADED_MODELS)} models)"
    elif ens_score is not None:
        label = f"Weighted Ensemble — {ens_score * 100:.1f}%"
    else:
        label = "Weighted Ensemble"
    MODEL_DISPLAY = {"Weighted Ensemble": label, **MODEL_DISPLAY}
MODEL_CHOICES = [(label, key) for key, label in MODEL_DISPLAY.items()]
_DEFAULT_MODEL_CHOICE = "Weighted Ensemble" if "Weighted Ensemble" in MODEL_DISPLAY else (
    next(iter(MODEL_DISPLAY), "no-model"))
if not MODEL_CHOICES:
    MODEL_CHOICES = [("No models loaded", "no-model")]
    _DEFAULT_MODEL_CHOICE = "no-model"


def model_status_html(model_key):
    if model_key == "no-model":
        return """
        <div class="model-status">
            <div class="best-line">★ Best: run the pipeline to populate this</div>
            <div class="selected-line">Selected: No models loaded</div>
            <div class="note-line">No checkpoints are currently available in the local models folder. Train or restore the model weights to enable inference.</div>
        </div>
        """

    selected_label = MODEL_DISPLAY.get(model_key, model_key)
    if len(LOADED_MODELS) == 1:
        note = (f"This app runs exclusively with {selected_label} (top-performing single "
                f"architecture by Macro-F1), paired with Grad-CAM++ explainability and "
                f"pretrained lung segmentation.")
    else:
        trained_list = ", ".join(_DISPLAY_NAME.get(k, k) for k in LOADED_MODELS)
        note = (f"Weighted Ensemble combines every loaded base model ({trained_list}) using "
                f"validation-derived weights — it is not itself a trained architecture.")
    best_row = max(_metrics_table_rows() or [], key=lambda r: (r[1] if r[1] is not None else -1),
                   default=None)
    best_line = (f"★ Best (Macro-F1): {best_row[0]} — {best_row[1] * 100:.1f}%"
                 if best_row and best_row[1] is not None else "★ Best: run the pipeline to populate this")
    return f"""
    <div class="model-status">
        <div class="best-line">{best_line}</div>
        <div class="selected-line">Selected: {selected_label}</div>
        <div class="note-line">{note}</div>
    </div>
    """

medical_theme = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.slate,
    font=["AnthropicSans", "sans-serif"],
    font_mono=["AnthropicMono", "monospace"],
).set(
    body_background_fill="#f4faf7",
    body_background_fill_dark="#f4faf7",
    body_text_color="#0f2922",
    body_text_color_subdued="#4b6b62",
    background_fill_primary="#f4faf7",
    background_fill_secondary="#ffffff",
    border_color_primary="#cde4d9",
    block_background_fill="#ffffff",
    block_border_color="#cde4d9",
    block_label_background_fill="#e8f5ef",
    block_label_text_color="#047857",
    block_title_text_color="#0f2922",
    input_background_fill="#f8fcfa",
    input_border_color="#cde4d9",
    button_primary_background_fill="linear-gradient(135deg,#047857,#059669)",
    button_primary_background_fill_hover="linear-gradient(135deg,#059669,#10b981)",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_text_color="#0f2922",
    table_even_background_fill="#f4faf7",
    table_odd_background_fill="#ffffff",
)

# ── JS ────────────────────────────────────────────────────────
INIT_JS = """
() => {
    /* ── Viewport meta fix ── */
    let meta = document.querySelector('meta[name="viewport"]');
    if (!meta) {
        meta = document.createElement('meta');
        meta.name = 'viewport';
        document.head.appendChild(meta);
    }
    meta.setAttribute('content',
        'width=device-width, initial-scale=1.0, minimum-scale=1.0, maximum-scale=5.0, user-scalable=yes'
    );

    /* ── Theme applier (White + Medical Green default; strips Gradio OS .dark in Light Mode) ── */
    const applyTheme = (isDark) => {
        const root = document.documentElement;
        root.style.colorScheme = isDark ? 'dark' : 'light';
        root.classList.toggle('theme-dark', isDark);
        document.body.classList.toggle('theme-dark', isDark);
        root.classList.toggle('dark', isDark);
        document.body.classList.toggle('dark', isDark);
        const app = document.querySelector('gradio-app');
        if (app) {
            app.classList.toggle('theme-dark', isDark);
            app.classList.toggle('dark', isDark);
        }
        const tip = document.getElementById('pull-lamp-tip');
        if (tip) tip.textContent = isDark ? 'Turn ON' : 'Turn OFF';
        try { localStorage.setItem('cxr-theme-medical', isDark ? 'dark' : 'light'); } catch (_) {}
    };

    /* ── Technical Details applier (0ms pure client-side toggle — never waits for server!) ── */
    const applyTech = (isOpen) => {
        document.documentElement.classList.toggle('tech-open', isOpen);
        document.body.classList.toggle('tech-open', isOpen);
        const app = document.querySelector('gradio-app');
        if (app) app.classList.toggle('tech-open', isOpen);
        const btn = document.getElementById('details-toggle-btn');
        if (btn) {
            btn.textContent = isOpen
                ? '✕  Hide Technical Details'
                : '🔬  Technical Details (How It Works)';
            btn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
        }
    };

    /* ── Interactive Hanging Pull-Cord Physics (Drag down OR Tap/Click) ── */
    const snapPullCord = (shouldToggle) => {
        const lamp = document.getElementById('pull-lamp-switch');
        const cord = document.getElementById('pull-lamp-cord');
        if (!lamp || !cord) {
            if (shouldToggle) applyTheme(!document.documentElement.classList.contains('theme-dark'));
            return;
        }
        const baseLen = window.innerWidth <= 580 ? 30 : (window.innerWidth <= 960 ? 34 : 36);
        lamp.classList.remove('is-dragging', 'is-primed');
        lamp.classList.add('is-snapping');
        cord.style.height = (baseLen + 22) + 'px';
        lamp.style.transform = 'rotate(0deg)';
        if (shouldToggle) {
            applyTheme(!document.documentElement.classList.contains('theme-dark'));
        }
        setTimeout(() => {
            cord.style.height = baseLen + 'px';
        }, 75);
        setTimeout(() => {
            lamp.classList.remove('is-snapping');
            cord.style.removeProperty('height');
            lamp.style.removeProperty('transform');
        }, 520);
    };

    if (!window.__cxrEventsBound) {
        window.__cxrEventsBound = true;
        let dragState = null;

        document.addEventListener('pointerdown', (e) => {
            const hit = e.target && e.target.closest ? e.target.closest('#pull-lamp-hit') : null;
            if (!hit) return;
            const lamp = document.getElementById('pull-lamp-switch');
            if (!lamp) return;
            e.preventDefault();
            const baseLen = window.innerWidth <= 580 ? 30 : (window.innerWidth <= 960 ? 34 : 36);
            dragState = {
                pointerId: e.pointerId,
                startX: e.clientX,
                startY: e.clientY,
                baseLen,
                pulled: 0,
                primed: false,
            };
            lamp.classList.add('is-dragging');
            try { lamp.setPointerCapture(e.pointerId); } catch (_) {}
        });

        document.addEventListener('pointermove', (e) => {
            if (!dragState || e.pointerId !== dragState.pointerId) return;
            const lamp = document.getElementById('pull-lamp-switch');
            const cord = document.getElementById('pull-lamp-cord');
            if (!lamp || !cord) return;
            const dy = Math.max(0, e.clientY - dragState.startY);
            const dx = e.clientX - dragState.startX;
            /* Elastic resistance so pulling feels physical */
            const stretch = Math.min(46, dy * 0.78);
            const tilt = Math.max(-14, Math.min(14, -dx * 0.22));
            dragState.pulled = stretch;
            cord.style.height = (dragState.baseLen + stretch) + 'px';
            lamp.style.transform = `rotate(${tilt.toFixed(1)}deg)`;
            const nowPrimed = stretch >= 18;
            if (nowPrimed !== dragState.primed) {
                dragState.primed = nowPrimed;
                lamp.classList.toggle('is-primed', nowPrimed);
                if (nowPrimed && navigator.vibrate) {
                    try { navigator.vibrate(12); } catch (_) {}
                }
            }
        });

        const endPull = (e) => {
            if (!dragState || e.pointerId !== dragState.pointerId) return;
            const wasQuickTap = dragState.pulled < 7;
            const wasPulledEnough = dragState.primed;
            dragState = null;
            if (wasQuickTap || wasPulledEnough) {
                snapPullCord(true);
            } else {
                snapPullCord(false);
            }
        };
        document.addEventListener('pointerup', endPull);
        document.addEventListener('pointercancel', endPull);

        /* Keyboard accessibility (Enter / Space) + Technical Details click */
        document.addEventListener('keydown', (e) => {
            if (e.target && e.target.id === 'pull-lamp-hit' && (e.key === 'Enter' || e.key === ' ')) {
                e.preventDefault();
                snapPullCord(true);
            }
        });

        /* Exact ID-based smooth scroll to any section (never mis-matches text inside Welcome cards!) */
        window.__cxrScrollTo = (sectionId) => {
            if (sectionId === 'sec-gradcam' || sectionId === 'sec-cam-compare' || sectionId === 'sec-lung-seg') {
                applyTech(true);
            }
            const attempt = (triesLeft) => {
                const target = document.getElementById(sectionId);
                if (!target) {
                    if (triesLeft > 0) setTimeout(() => attempt(triesLeft - 1), 120);
                    return;
                }
                const rect = target.getBoundingClientRect();
                const topY = Math.max(0, window.scrollY + rect.top - 16);
                window.scrollTo({ top: topY, behavior: 'smooth' });
                target.classList.remove('section-focus-pulse');
                void target.offsetWidth;
                target.classList.add('section-focus-pulse');
                setTimeout(() => target.classList.remove('section-focus-pulse'), 1250);
            };
            requestAnimationFrame(() => setTimeout(() => attempt(4), 60));
        };

        /* Instant 0ms client-side upload feedback while file transfers to server */
        let uploadSafetyTimer = null;
        window.__cxrClearUploadBusy = () => {
            if (uploadSafetyTimer) {
                clearTimeout(uploadSafetyTimer);
                uploadSafetyTimer = null;
            }
            document.body.classList.remove('is-busy-upload');
            document.querySelectorAll('.xray-upload-box.is-uploading').forEach((box) => {
                box.classList.remove('is-uploading');
            });
        };
        const markUploading = () => {
            const box = document.querySelector('.xray-upload-box');
            if (box) box.classList.add('is-uploading');
            document.body.classList.add('is-busy-upload');
            if (uploadSafetyTimer) clearTimeout(uploadSafetyTimer);
            uploadSafetyTimer = setTimeout(() => window.__cxrClearUploadBusy(), 12000);
        };

        document.addEventListener('change', (e) => {
            const t = e.target;
            if (t && t.tagName === 'INPUT' && t.type === 'file' && t.files && t.files.length > 0) {
                if (t.closest && t.closest('.xray-upload-box')) {
                    markUploading();
                }
            }
            if (t && t.tagName === 'INPUT' && t.type === 'checkbox' && t.checked) {
                if (t.closest && t.closest('#chk-gradcam')) {
                    window.__cxrScrollTo('sec-gradcam');
                }
            }
        }, true);

        document.addEventListener('drop', (e) => {
            if (e.target && e.target.closest && e.target.closest('.xray-upload-box')) {
                if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                    markUploading();
                }
            }
        }, true);

        document.addEventListener('click', (e) => {
            const detBtn = e.target && e.target.closest ? e.target.closest('#details-toggle-btn') : null;
            if (detBtn) {
                e.preventDefault();
                applyTech(!document.documentElement.classList.contains('tech-open'));
                return;
            }
            const cmpBtn = e.target && e.target.closest ? e.target.closest('#btn-cam-compare') : null;
            if (cmpBtn && !cmpBtn.disabled) {
                window.__cxrScrollTo('sec-cam-compare');
                return;
            }
            const segBtn = e.target && e.target.closest ? e.target.closest('#btn-lung-seg') : null;
            if (segBtn && !segBtn.disabled) {
                const txt = (segBtn.textContent || '');
                if (!txt.includes('↗')) {
                    window.__cxrScrollTo('sec-lung-seg');
                }
            }
        });
    }

    const savedDark = (() => {
        try { return localStorage.getItem('cxr-theme-medical') === 'dark'; } catch (_) { return false; }
    })();
    applyTheme(savedDark);
    applyTech(document.documentElement.classList.contains('tech-open'));
    /* Re-assert theme once after Gradio finishes booting (in case Gradio adds body.dark) */
    setTimeout(() => applyTheme((() => {
        try { return localStorage.getItem('cxr-theme-medical') === 'dark'; } catch (_) { return false; }
    })()), 350);
    setTimeout(() => applyTheme((() => {
        try { return localStorage.getItem('cxr-theme-medical') === 'dark'; } catch (_) { return false; }
    })()), 1100);
}
"""

# ── EXTRA XAI PANELS — ported from predict.py's `camcompare` and `seg` ──
# Added ON TOP of the original app.py. run_inference() is not touched, so the
# normal Analyze flow behaves exactly as before.
import html as _html


def _seg_link_ok(url):
    return (url.lower().startswith(("http://", "https://"))
            and "PASTE" not in url and " " not in url)


# On the MAIN server the lung model is not installed (memory); the panel links
# to the segmentation server instead.
_SEG_LINK_ON = (not SEG_SERVER) and (not lung_seg.is_available()) and _seg_link_ok(SEG_SERVER_URL)
_SEG_LINK_MISSING = (not SEG_SERVER) and (not lung_seg.is_available()) and not _seg_link_ok(SEG_SERVER_URL)

if _SEG_LINK_ON:
    _SEG_PLACEHOLDER = ("Lung Segmentation runs on a separate server.\n"
                        "Use the link below this panel to open it.")
else:
    _SEG_PLACEHOLDER = ("Click  Lung Segmentation  to run the pretrained\n"
                        "lung-boundary model on the uploaded X-ray")

_SEG_LINK_HTML = ""
if _SEG_LINK_ON:
    _u = _html.escape(SEG_SERVER_URL, quote=True)
    _SEG_LINK_HTML = (
        '<div style="padding:14px 6px;text-align:center;">'
        '<div style="color:#8b949e;margin-bottom:12px;font-size:0.92rem;">'
        'Lung Segmentation runs on a separate server (it needs more memory than this one has). '
        'Open it and upload the same X-ray there.</div>'
        f'<a href="{_u}" target="_blank" rel="noopener noreferrer" '
        'style="display:inline-block;padding:10px 22px;border-radius:8px;background:#58a6ff;'
        'color:#0d1117;font-weight:600;text-decoration:none;">🫁 Open Lung Segmentation ↗</a>'
        f'<div style="margin-top:10px;font-size:0.78rem;color:#8b949e;word-break:break-all;">{_u}</div>'
        '</div>'
    )
elif _SEG_LINK_MISSING:
    _SEG_LINK_HTML = ('<div style="padding:10px 6px;color:#8b949e;font-size:0.9rem;">'
                      'The Lung Segmentation server link has not been set yet.</div>')

# On the SEGMENTATION server: a link back to the main server (all models).
_MAIN_LINK_ON = SEG_SERVER and _seg_link_ok(MAIN_SERVER_URL)
_MAIN_LINK_HTML = ""
if _MAIN_LINK_ON:
    _mu = _html.escape(MAIN_SERVER_URL, quote=True)
    _MAIN_LINK_HTML = (
        '<div style="padding:14px 6px;text-align:center;">'
        '<div style="color:#8b949e;margin-bottom:12px;font-size:0.92rem;">'
        'This server has the lung segmentation but not ViT (memory limit). '
        'All 7 models, including ViT, and the full ensemble are on the other app.</div>'
        f'<a href="{_mu}" target="_blank" rel="noopener noreferrer" '
        'style="display:inline-block;padding:10px 22px;border-radius:8px;background:#58a6ff;'
        'color:#0d1117;font-weight:600;text-decoration:none;">Open the full-model app (with ViT) ↗</a>'
        f'<div style="margin-top:10px;font-size:0.78rem;color:#8b949e;word-break:break-all;">{_mu}</div>'
        '</div>'
    )

_SEG_DISCLAIMER_MD = (
    "🫁 **Provenance** — lung boundaries come from a pretrained anatomical "
    "segmentation model (`torchxrayvision` chestx_det PSPNet, trained on the "
    "independent ChestX-Det dataset), applied at **inference time only**. No "
    "ground-truth lung masks exist for this project's dataset, so Dice/IoU "
    "against this data are not computable and are not reported. Qualitative, "
    "inference-only anatomical segmentation — not a validated measurement."
)


def _seg_for_image(raw_np):
    """Run (or reuse cached) pretrained PSPNet lung segmentation on one [0,1] HxWx3 array."""
    if not lung_seg.is_available():
        return {"success": False,
                "error": "torchxrayvision is not installed on this deployment"}
    try:
        return _run_pspnet_full((raw_np * 255).astype(np.uint8), working_shape=raw_np.shape[:2])
    except Exception as e:
        return {"success": False, "error": f"{type(e).__name__}: {e}"}


def _fig_cam_compare(raw_np, cmp_dict, act_pp, act_plain,
                     model_name, pred, conf, lung_mask=None):
    """Original | Grad-CAM | Grad-CAM++ — the same three-panel comparison
    predict.py's `camcompare` writes to disk, drawn in this app's dark theme."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), dpi=90)
    _dk(fig, axes)

    axes[0].imshow(raw_np)
    axes[0].set_title("Original X-Ray", color=WHT, fontsize=11,
                      fontweight='bold', pad=8)
    pc = CLASS_COLORS.get(pred, ACC)
    axes[0].text(0.5, 0.03, f"► {pred}  {conf * 100:.1f}%",
                 transform=axes[0].transAxes, ha='center', fontsize=10,
                 fontweight='bold', color='white',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor=pc, alpha=0.88))

    for idx, overlay, act, label in (
            (1, cmp_dict["gradcam_overlay"], act_plain, "Grad-CAM  (baseline)"),
            (2, cmp_dict["gradcampp_overlay"], act_pp, "Grad-CAM++  (primary)")):
        ax = axes[idx]
        ax.imshow(overlay)
        if lung_mask is not None:
            ax.contour(lung_mask, colors="lime", linewidths=1.2)
        if act is not None and act.get("bbox") is not None:
            x, y, w, h = act["bbox"]
            ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=2,
                                           edgecolor='red', facecolor='none'))
        if act is not None:
            lvl = act["activation_level"]
            sc = '#22c55e' if lvl == 'Low' else ('#f59e0b' if lvl == 'Medium' else '#ef4444')
            ax.set_title(f"{label}\nActivation extent: {act['activation_pct']:.1f}%  [{lvl}]",
                         color=WHT, fontsize=9, fontweight='bold', pad=8)
            ax.text(0.03, 0.96, lvl, transform=ax.transAxes, fontsize=9,
                    fontweight='bold', color='white', va='top',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=sc, alpha=0.9))
        else:
            ax.set_title(label, color=MUT, fontsize=9, pad=8)

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"Grad-CAM vs Grad-CAM++  ·  {model_name}",
                 y=0.975, color=ACC, fontsize=11.5, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    return fig


def run_cam_compare(image, model_choice):
    plt.close("all")
    """`camcompare <path>` equivalent: plain Grad-CAM next to Grad-CAM++ for
    the same image and model, with each method's activation extent."""
    if image is None:
        return _blank_fig("Upload a chest X-ray image first.")
    if model_choice == "Weighted Ensemble" or model_choice not in LOADED_MODELS:
        return _blank_fig("Grad-CAM comparison needs a SINGLE model — not the Ensemble.\n"
                          "Pick a single model in the dropdown, then click it again.")

    mdl = LOADED_MODELS[model_choice]
    img_rgb = image.convert("RGB")
    raw_np = np.array(img_rgb.resize((224, 224))) / 255.0
    inp = transform(img_rgb).unsqueeze(0).to(DEVICE)

    pred_c, probs = predict_single(mdl, inp)
    pred, conf = CLASS_NAMES[pred_c], float(probs[pred_c])

    seg = _seg_for_image(raw_np)
    lung_mask = seg["lung_mask"] if seg.get("success") else None

    try:
        cmp_dict = compute_cam_comparison(mdl, model_choice, inp, raw_np)
    except Exception as e:
        print(f"Grad-CAM comparison err ({model_choice}): {e}")
        return _blank_fig(f"Grad-CAM comparison failed for {model_choice}.\n"
                          f"{type(e).__name__}: {e}")

    act_pp = calculate_activation_extent(cmp_dict["gradcampp_heatmap"], raw_np,
                                         lung_mask=lung_mask)
    act_plain = calculate_activation_extent(cmp_dict["gradcam_heatmap"], raw_np,
                                            lung_mask=lung_mask)
    return _fig_cam_compare(raw_np, cmp_dict, act_pp, act_plain,
                            _DISPLAY_NAME.get(model_choice, model_choice),
                            pred, conf, lung_mask)


def _fig_seg(raw_np, seg):
    """Original -> predicted lung mask -> lung-ROI crop (predict.py's `seg`)."""
    img_u8 = (raw_np * 255).astype(np.uint8)
    mask = seg["lung_mask"]
    bbox = seg.get("bbox")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), dpi=90)
    _dk(fig, axes)

    axes[0].imshow(raw_np)
    axes[0].set_title("Original X-Ray", color=WHT, fontsize=11,
                      fontweight='bold', pad=8)

    dimmed = np.clip(lung_seg.lung_masked_overlay(img_u8, mask), 0, 255).astype(np.uint8)
    axes[1].imshow(dimmed)
    axes[1].contour(mask, colors="lime", linewidths=1.2)
    axes[1].set_title("Predicted lung mask\n"
                      f"{int(mask.sum())} px  ({float(mask.mean()) * 100:.1f}% of frame)",
                      color=WHT, fontsize=9, fontweight='bold', pad=8)

    roi = lung_seg.lung_roi_crop(img_u8, bbox) if bbox is not None else img_u8
    axes[2].imshow(roi)
    roi_title = (f"Lung-ROI crop\nbbox = {bbox}" if bbox is not None
                 else "Lung-ROI crop\n(no bbox — mask is empty)")
    axes[2].set_title(roi_title, color=WHT, fontsize=9, fontweight='bold', pad=8)

    for ax in axes:
        ax.axis("off")

    fig.suptitle("Lung Segmentation  ·  torchxrayvision chestx_det PSPNet (inference only)",
                 y=0.975, color=ACC, fontsize=11, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    return fig


def run_seg_panel(image):
    plt.close("all")
    """`seg <path>` equivalent: original -> mask -> ROI, nothing else."""
    if image is None:
        return _blank_fig("Upload a chest X-ray image first.")
    if not lung_seg.is_available():
        if _SEG_LINK_ON:
            return _blank_fig("Lung Segmentation runs on a separate server.\n"
                              "Use the link in this panel to open it.")
        return _blank_fig("Lung segmentation is not available:\n"
                          "torchxrayvision is not installed on this deployment.\n"
                          "Uncomment it in requirements.txt to enable this panel.")

    img_rgb = image.convert("RGB")
    raw_np = np.array(img_rgb.resize((224, 224))) / 255.0
    seg = _seg_for_image(raw_np)
    if not seg.get("success"):
        return _blank_fig(f"Segmentation failed for this image.\n{seg.get('error')}")
    mask = seg.get("lung_mask")
    if mask is None or int(mask.sum()) == 0:
        return _blank_fig("The segmentation model returned an empty lung mask\n"
                          "for this image — nothing to show.")
    return _fig_seg(raw_np, seg)


def _toggle_gradcam(on, image, model_choice=None):
    """Generator: locks controls + shows clinical loader inside Grad-CAM++ XAI, then renders live heatmap."""
    model_choice = model_choice or _DEFAULT_MODEL_CHOICE
    unlocked = _controls_state(locked=False)

    if not on:
        yield (
            gr.update(visible=True, open=False),
            gr.update(),
            gr.update(),
            gr.update(),
            *unlocked,
        )
        return

    if image is None:
        yield (
            gr.update(visible=True, open=True),
            gr.update(value=None, visible=False),
            gr.update(value=_EMPTY_GRADCAM_HTML, visible=True),
            gr.update(),
            *unlocked,
        )
        return

    locked = _controls_state(locked=True, busy="gradcam")
    yield (
        gr.update(visible=True, open=True),
        gr.update(value=None, visible=False),
        gr.update(
            value=_loading_card_html("Generating Grad-CAM++ Heatmap...", "Computing class-discriminative saliency map & lung boundary overlap"),
            visible=True,
        ),
        gr.update(),
        *locked,
    )

    try:
        with _PLOT_LOCK:
            plt.close("all")

        if model_choice == "Weighted Ensemble" or model_choice not in LOADED_MODELS:
            with _PLOT_LOCK:
                bf = _blank_fig("Grad-CAM++ needs a SINGLE model — not the Ensemble.\nPick a single model to see a heatmap.")
            yield (
                gr.update(visible=True, open=True),
                gr.update(value=bf, visible=True),
                gr.update(visible=False),
                gr.update(),
                *unlocked,
            )
            return

        img_rgb = image.convert("RGB")
        raw_u8 = np.array(img_rgb.resize((224, 224)), dtype=np.uint8)
        is_valid_cxr, invalid_reason, invalid_stage, cached_seg = _validate_chest_xray(img_rgb, raw_u8=raw_u8)
        if not is_valid_cxr:
            yield (
                gr.update(visible=True, open=True),
                gr.update(value=None, visible=False),
                gr.update(value=_build_invalid_panel_html(invalid_reason), visible=True),
                _build_invalid_xray_html(invalid_reason, invalid_stage),
                *unlocked,
            )
            return

        mdl = LOADED_MODELS[model_choice]
        raw_np = raw_u8 / 255.0
        inp = transform(img_rgb).unsqueeze(0).to(DEVICE)
        pred_c, avg = predict_single(mdl, inp)
        pred, conf = CLASS_NAMES[pred_c], float(avg[pred_c])
        cam_img, activation, lung_mask = get_gradcam(mdl, model_choice, inp, raw_np, precomputed_seg=cached_seg)
        with _PLOT_LOCK:
            gf = _fig_gradcam(raw_np, cam_img, pred, conf, model_choice, activation, lung_mask)
        md = _build_md(pred, conf, avg, model_choice, activation, None)
        yield (
            gr.update(visible=True, open=True),
            gr.update(value=gf, visible=True),
            gr.update(visible=False),
            md,
            *unlocked,
        )
    except Exception as exc:
        print(f"Grad-CAM++ toggle error: {exc}", flush=True)
        err_html = _loading_card_html("Grad-CAM++ Unavailable", f"{type(exc).__name__}: {exc}", compact=True)
        yield (
            gr.update(visible=True, open=True),
            gr.update(value=None, visible=False),
            gr.update(value=err_html, visible=True),
            gr.update(),
            *unlocked,
        )


def _run_cam_compare_and_open(image, model_choice=None):
    """Generator: opens Grad-CAM vs ++ section, locks controls + shows clinical loader, then renders comparison."""
    model_choice = model_choice or _DEFAULT_MODEL_CHOICE
    unlocked = _controls_state(locked=False)

    if image is None:
        yield (
            gr.update(value=None, visible=False),
            gr.update(value=_EMPTY_CMP_HTML, visible=True),
            gr.update(open=True),
            *unlocked,
        )
        return

    locked = _controls_state(locked=True, busy="compare")
    yield (
        gr.update(value=None, visible=False),
        gr.update(
            value=_loading_card_html("Comparing Grad-CAM vs Grad-CAM++...", "Computing baseline & primary saliency overlays side-by-side"),
            visible=True,
        ),
        gr.update(open=True),
        *locked,
    )

    try:
        img_rgb = image.convert("RGB")
        is_valid_cxr, invalid_reason, _, _ = _validate_chest_xray(img_rgb)
        if not is_valid_cxr:
            yield (
                gr.update(value=None, visible=False),
                gr.update(value=_build_invalid_panel_html(invalid_reason), visible=True),
                gr.update(open=True),
                *unlocked,
            )
            return

        with _PLOT_LOCK:
            fig = run_cam_compare(image, model_choice)
        yield (
            gr.update(value=fig, visible=True),
            gr.update(visible=False),
            gr.update(open=True),
            *unlocked,
        )
    except Exception as exc:
        print(f"Grad-CAM compare error: {exc}", flush=True)
        err_html = (
            '<div class="report-note">'
            f'Grad-CAM comparison failed ({type(exc).__name__}: {exc}).'
            '</div>'
        )
        yield (
            gr.update(value=None, visible=False),
            gr.update(value=err_html, visible=True),
            gr.update(open=True),
            *unlocked,
        )


def _run_seg_and_open(image):
    """Generator: opens Lung Segmentation section, locks controls + shows clinical loader, then renders PSPNet output."""
    unlocked = _controls_state(locked=False)

    if image is None:
        yield (
            gr.update(value=None, visible=False),
            gr.update(value=_EMPTY_SEG_HTML, visible=True),
            gr.update(open=True),
            *unlocked,
        )
        return

    locked = _controls_state(locked=True, busy="seg")
    yield (
        gr.update(value=None, visible=False),
        gr.update(
            value=_loading_card_html("Running Lung Segmentation...", "Inferring anatomical lung boundaries with pretrained PSPNet"),
            visible=True,
        ),
        gr.update(open=True),
        *locked,
    )

    try:
        img_rgb = image.convert("RGB")
        is_valid_cxr, invalid_reason, _, _ = _validate_chest_xray(img_rgb)
        if not is_valid_cxr:
            yield (
                gr.update(value=None, visible=False),
                gr.update(value=_build_invalid_panel_html(invalid_reason), visible=True),
                gr.update(open=True),
                *unlocked,
            )
            return

        with _PLOT_LOCK:
            fig = run_seg_panel(image)
        yield (
            gr.update(value=fig, visible=True),
            gr.update(visible=False),
            gr.update(open=True),
            *unlocked,
        )
    except Exception as exc:
        print(f"Lung segmentation error: {exc}", flush=True)
        err_html = (
            '<div class="report-note">'
            f'Lung segmentation failed ({type(exc).__name__}: {exc}).'
            '</div>'
        )
        yield (
            gr.update(value=None, visible=False),
            gr.update(value=err_html, visible=True),
            gr.update(open=True),
            *unlocked,
        )


_DETAILS_BTN_HTML = (
    '<button type="button" id="details-toggle-btn" aria-expanded="false">'
    '🔬  Technical Details (How It Works)'
    '</button>'
)

with gr.Blocks(title="Chest X-Ray Detection", fill_width=True) as demo:

    gr.HTML(HEADER_HTML, elem_classes=["header-host"])

    demo.load(fn=None, inputs=None, outputs=None, js=INIT_JS)

    with gr.Row(equal_height=False, elem_classes=["main-layout-row"]):

        # ── LEFT (Clean Patient/Clinician Upload + Instant Technical Details Toggle) ──
        with gr.Column(scale=1, min_width=0, elem_classes=["left-panel"]):
            image_input = gr.Image(
                type="pil",
                label="Upload Chest X-Ray",
                height=215,
                elem_classes=["xray-upload-box"],
            )
            run_btn = gr.Button(
                "🔍  Analyze X-Ray",
                variant="primary",
                size="lg",
                elem_id="btn-analyze",
                elem_classes=["primary-run-btn"],
            )
            gr.HTML(_DETAILS_BTN_HTML, elem_classes=["details-host"])

            _single_model_mode = len(MODEL_CHOICES) <= 1

            # Hidden via CSS until user clicks "Technical Details" (0ms instant toggle!)
            with gr.Column(elem_classes=["tech-controls-box", "tech-panel"]) as tech_controls:
                if _single_model_mode:
                    gr.HTML(_active_model_badge_html(_DEFAULT_MODEL_CHOICE))
                    # Use gr.State (not a hidden Dropdown) so Gradio ALWAYS sends model_choice reliably!
                    model_select = gr.State(_DEFAULT_MODEL_CHOICE)
                else:
                    gr.HTML(MODEL_LABEL_HTML)
                    model_status = gr.HTML(model_status_html(_DEFAULT_MODEL_CHOICE))
                    model_select = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value=_DEFAULT_MODEL_CHOICE,
                        show_label=False,
                        allow_custom_value=False,
                        filterable=False,
                        interactive=True,
                    )
                    model_select.change(
                        fn=model_status_html,
                        inputs=model_select,
                        outputs=model_status,
                    )

                enable_cam = gr.Checkbox(
                    label="🔥 Show Grad-CAM++ heatmap (XAI)",
                    value=False,
                    elem_id="chk-gradcam",
                    elem_classes=["xai-toggle-box"],
                )

                with gr.Row(elem_classes=["tool-btn-row"]):
                    cmp_btn = gr.Button(
                        "🔬  Grad-CAM vs ++",
                        size="sm",
                        elem_id="btn-cam-compare",
                        elem_classes=["tool-btn"],
                    )
                    if _SEG_LINK_ON:
                        seg_btn = gr.Button(
                            "🫁  Lung Segmentation ↗",
                            size="sm",
                            link=SEG_SERVER_URL,
                            link_target="_blank",
                            elem_id="btn-lung-seg",
                            elem_classes=["tool-btn"],
                        )
                    else:
                        seg_btn = gr.Button(
                            "🫁  Lung Segmentation",
                            size="sm",
                            elem_id="btn-lung-seg",
                            elem_classes=["tool-btn"],
                        )
                if _MAIN_LINK_ON:
                    gr.Button(
                        "🧠 All 7 models (with ViT) ↗",
                        size="sm",
                        link=MAIN_SERVER_URL,
                        link_target="_blank",
                        elem_classes=["tool-btn"],
                    )

        # ── RIGHT (Primary Report First; Technical Panels Instant-Toggled via CSS) ──
        with gr.Column(scale=2, min_width=0, elem_classes=["results-column"]):
            with gr.Accordion("📋 Diagnostic Report", open=True, elem_id="sec-report", elem_classes=["result-section"]):
                result_out = gr.HTML(_WELCOME_REPORT_HTML)

            with gr.Column(elem_classes=["tech-panel"]) as tech_results:
                gr.HTML('<div class="tech-banner">🔬 Technical Analysis &amp; Explainability (XAI)</div>')

                with gr.Accordion("🔥 Grad-CAM++ XAI", open=False, visible=True, elem_id="sec-gradcam", elem_classes=["result-section"]) as gradcam_section:
                    gradcam_preview = gr.HTML(_EMPTY_GRADCAM_HTML, visible=True)
                    gradcam_out = gr.Plot(value=None, show_label=False, visible=False)

                with gr.Accordion("🔬 Grad-CAM vs Grad-CAM++", open=False, elem_id="sec-cam-compare", elem_classes=["result-section"]) as cmp_section:
                    cmp_preview = gr.HTML(_EMPTY_CMP_HTML, visible=True)
                    cmp_out = gr.Plot(value=None, show_label=False, visible=False)

                with gr.Accordion("🫁 Lung Segmentation  (original → mask → ROI)", open=False, elem_id="sec-lung-seg", elem_classes=["result-section"]) as seg_section:
                    seg_preview = gr.HTML(_EMPTY_SEG_HTML, visible=True)
                    seg_out = gr.Plot(value=None, show_label=False, visible=False)
                    if _SEG_LINK_HTML:
                        gr.HTML(_SEG_LINK_HTML)
                    gr.Markdown(_SEG_DISCLAIMER_MD)
                    if _MAIN_LINK_HTML:
                        gr.HTML(_MAIN_LINK_HTML)

                with gr.Accordion("📊 Probabilities", open=True, elem_id="sec-prob", elem_classes=["result-section"]):
                    prob_out = gr.HTML(_EMPTY_PROB_HTML)

                with gr.Accordion("🤝 Model Breakdown", open=True, elem_id="sec-breakdown", elem_classes=["result-section"]):
                    breakdown_out = gr.HTML(_EMPTY_BREAKDOWN_HTML)

    with gr.Column(elem_classes=["tech-panel"]) as tech_metrics:
        with gr.Accordion("📈 Model Performance Metrics", open=False, elem_id="sec-metrics", elem_classes=["result-section"]):
            gr.HTML(METRICS_HTML)
            _loaded_names = " · ".join(_DISPLAY_NAME.get(k, k) for k in LOADED_MODELS) or "none loaded"
            if len(LOADED_MODELS) == 1:
                gr.Markdown(f"""
> **Active model** — {_loaded_names}
> **Primary metric** — Macro-F1 (not accuracy) — see chest_xray_detection.py
> **Evaluation** — 95% bootstrap CI, n=1000
> ⚠️ *AI-assisted research output only — not a certified medical device.*
                """)
            else:
                _excl_note = ("\n> **Not loaded on this server** — "
                              + ", ".join(_DISPLAY_NAME.get(k, k) for k in MODEL_REGISTRY if _is_excluded(k))
                              + " (memory limit). The table above shows the full-study results."
                              ) if _EXCLUDED else ""
                gr.Markdown(f"""
> **Models loaded** — {_loaded_names}{_excl_note}
> **Primary metric** — Macro-F1 (not accuracy) — see chest_xray_detection.py
> **Ensemble** — Weighted average (validation-set weights only, no test leakage)
> **Evaluation** — 95% bootstrap CI, n=1000
> ⚠️ *AI-assisted research output only — not a certified medical device.*
                """)

    # ── EVENT WIRING ────────────────────────────────────────────
    _control_outputs = [run_btn, cmp_btn, seg_btn, enable_cam]
    _inf_outputs = [
        gradcam_section, gradcam_out, gradcam_preview,
        prob_out, result_out, breakdown_out,
        cmp_out, cmp_preview,
        seg_out, seg_preview,
        *_control_outputs,
    ]

    # Auto-predict on image upload/change (shows clinical loader, locks controls, updates original X-ray previews)
    image_input.change(
        fn=run_inference,
        inputs=[image_input, model_select, enable_cam],
        outputs=_inf_outputs,
        show_progress="hidden",
    ).then(
        fn=None,
        inputs=None,
        outputs=None,
        js="() => { if (window.__cxrClearUploadBusy) window.__cxrClearUploadBusy(); }",
    )

    # Also support explicit Analyze X-Ray click
    run_btn.click(
        fn=run_inference,
        inputs=[image_input, model_select, enable_cam],
        outputs=_inf_outputs,
        show_progress="hidden",
    ).then(
        fn=None,
        inputs=None,
        outputs=None,
        js="() => { if (window.__cxrClearUploadBusy) window.__cxrClearUploadBusy(); }",
    )

    # Grad-CAM++ toggle: locks controls, opens section, computes live Grad-CAM++ & scrolls cleanly
    enable_cam.change(
        fn=_toggle_gradcam,
        inputs=[enable_cam, image_input, model_select],
        outputs=[gradcam_section, gradcam_out, gradcam_preview, result_out, *_control_outputs],
        show_progress="hidden",
    ).then(
        fn=None,
        inputs=None,
        outputs=None,
        js="() => { const cb = document.querySelector('#chk-gradcam input[type=checkbox]'); if (cb && cb.checked && window.__cxrScrollTo) window.__cxrScrollTo('sec-gradcam'); }",
    )

    cmp_btn.click(
        fn=_run_cam_compare_and_open,
        inputs=[image_input, model_select],
        outputs=[cmp_out, cmp_preview, cmp_section, *_control_outputs],
        show_progress="hidden",
    ).then(
        fn=None,
        inputs=None,
        outputs=None,
        js="() => { if (window.__cxrScrollTo) window.__cxrScrollTo('sec-cam-compare'); }",
    )

    if not _SEG_LINK_ON:   # on the main server the button is a plain link
        seg_btn.click(
            fn=_run_seg_and_open,
            inputs=[image_input],
            outputs=[seg_out, seg_preview, seg_section, *_control_outputs],
            show_progress="hidden",
        ).then(
            fn=None,
            inputs=None,
            outputs=None,
            js="() => { if (window.__cxrScrollTo) window.__cxrScrollTo('sec-lung-seg'); }",
        )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT") or os.environ.get("SERVER_PORT") or 32998),
        theme=medical_theme,
        css=CSS,
        allowed_paths=[os.path.join(_BASE, "assets")],
        show_error=True,
    )
