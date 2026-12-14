import os
import sys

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
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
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

ENSEMBLE_WEIGHTS = _load_ensemble_weights(list(LOADED_MODELS.keys())) if LOADED_MODELS else {}

# ── INFERENCE ────────────────────────────────────────────────
def predict_single(model, inp):
    with torch.no_grad():
        probs = torch.softmax(model(inp), 1)[0].cpu().numpy()
    return int(np.argmax(probs)), probs

def get_gradcam(model, key, inp, raw_np):
    """Grad-CAM++ (primary explainability method) via the shared xray.gradcam
    module — same target-layer/reshape logic as chest_xray_detection.py and
    predict.py, instead of a third hand-rolled copy. Also runs the real lung
    segmentation model (Stage 2/22) when installed on this Space, and always
    degrades gracefully to the Stage 1 foreground heuristic if it isn't."""
    lung_mask = None
    if lung_seg.is_available():
        try:
            seg = lung_seg.segment_lungs((raw_np * 255).astype(np.uint8), working_shape=raw_np.shape[:2])
            if seg["success"]:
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


def _build_welcome_report_html():
    img_xray = _load_asset_data_uri("thesis_xray_input.jpg")
    img_seg = _load_asset_data_uri("thesis_lung_seg.jpg")
    img_cam = _load_asset_data_uri("thesis_gradcam_xai.jpg")

    svg_xray = (
        '<svg viewBox="0 0 120 120" class="thesis-fallback-svg" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="120" height="120" rx="10" fill="#ecfdf5"/>'
        '<path d="M56 26v66M64 26v66M48 34c-14 6-22 24-22 46 0 8 6 12 14 10 8-2 12-8 14-14V34h-6z'
        'M72 34c14 6 22 24 22 46 0 8-6 12-14 10-8-2-12-8-14-14V34h6z" '
        'fill="none" stroke="#059669" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
    svg_seg = (
        '<svg viewBox="0 0 120 120" class="thesis-fallback-svg" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="120" height="120" rx="10" fill="#ecfdf5"/>'
        '<path d="M48 34c-14 6-22 24-22 46 0 8 6 12 14 10 8-2 12-8 14-14V34h-6z'
        'M72 34c14 6 22 24 22 46 0 8-6 12-14 10-8-2-12-8-14-14V34h6z" '
        'fill="#10b981" fill-opacity="0.28" stroke="#047857" stroke-width="3" stroke-dasharray="5 3"/>'
        '</svg>'
    )
    svg_cam = (
        '<svg viewBox="0 0 120 120" class="thesis-fallback-svg" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="120" height="120" rx="10" fill="#ecfdf5"/>'
        '<circle cx="42" cy="64" r="18" fill="#f59e0b" fill-opacity="0.45"/>'
        '<circle cx="78" cy="58" r="20" fill="#ef4444" fill-opacity="0.45"/>'
        '<rect x="24" y="34" width="72" height="58" rx="4" fill="none" stroke="#dc2626" stroke-width="2.5"/>'
        '</svg>'
    )

    def _card(uri, fallback_svg, step, title, desc):
        media = (
            f'<img src="{uri}" alt="{title}" class="thesis-thumb" />'
            if uri else fallback_svg
        )
        return (
            '<div class="thesis-card">'
            f'<div class="thesis-media">{media}<span class="thesis-step">{step}</span></div>'
            f'<div class="thesis-card-title">{title}</div>'
            f'<div class="thesis-card-desc">{desc}</div>'
            '</div>'
        )

    cards_html = "".join([
        _card(img_xray, svg_xray, "01", "Chest X-Ray Input", "Frontal radiograph standardized for clinical AI screening"),
        _card(img_seg,  svg_seg,  "02", "Lung Segmentation", "Anatomical lung boundary mapping via pretrained PSPNet"),
        _card(img_cam,  svg_cam,  "03", "Grad-CAM++ XAI",    "Visual localization of key regions driving AI prediction"),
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


_WELCOME_REPORT_HTML = _build_welcome_report_html()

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


def run_inference(image, model_choice, enable_cam=False):
    if image is None:
        return (
            _blank_fig("Grad-CAM++ heatmap will appear here"),
            _blank_fig("Class probability chart will appear here"),
            _WELCOME_REPORT_HTML,
            _blank_fig("Model breakdown will appear here"),
            _blank_fig("Click  Grad-CAM vs ++  to build the comparison panel"),
            _blank_fig(_SEG_PLACEHOLDER),
        )

    img_rgb = image.convert("RGB")
    raw_np  = np.array(img_rgb.resize((224,224))) / 255.0
    inp     = transform(img_rgb).unsqueeze(0).to(DEVICE)
    use_ens = (model_choice == "Weighted Ensemble")

    cam_img = activation = lung_mask = None

    if model_choice == "no-model":
        msg = "No model is available yet. Train or restore the checkpoint files to enable inference."
        return (
            _blank_fig(msg), None, f'<div class="report-card">{msg}</div>', None,
            _blank_fig("Click  Grad-CAM vs ++  to build the comparison panel"),
            _blank_fig(_SEG_PLACEHOLDER),
        )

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
            return (
                _blank_fig(f"{model_choice} not loaded."), None,
                f'<div class="report-card">{model_choice} not loaded.</div>', None,
                _blank_fig("Click  Grad-CAM vs ++  to build the comparison panel"),
                _blank_fig(_SEG_PLACEHOLDER),
            )
        pred_c, avg = predict_single(mdl, inp)
        conf = float(avg[pred_c])
        per  = {model_choice: avg}
        used = model_choice
        # Grad-CAM++ only computed for a single model, and only when toggled on
        if enable_cam:
            cam_img, activation, lung_mask = get_gradcam(mdl, model_choice, inp, raw_np)

    pred = CLASS_NAMES[pred_c]

    if not enable_cam:
        gf = _blank_fig("Grad-CAM++ is OFF\nEnable 'Show Grad-CAM++ heatmap (XAI)' to view the overlay.")
    elif use_ens:
        gf = _blank_fig("Grad-CAM++ needs a SINGLE model — not the Ensemble.\nPick a single model to see a heatmap.")
    else:
        gf = _fig_gradcam(raw_np, cam_img, pred, conf, used, activation, lung_mask)

    pf = _fig_prob(avg, used)
    bf = _fig_breakdown(per, single=(not use_ens))
    md = _build_md(pred, conf, avg, used, activation, per if use_ens else None)
    return (
        gf, pf, md, bf,
        _blank_fig("Click  Grad-CAM vs ++  to build the comparison panel"),
        _blank_fig(_SEG_PLACEHOLDER),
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


# ── CSS ──────────────────────────────────────────────────────
CSS = """
/* Google Fonts are deliberately avoided here to keep the app compatible with
   Gradio's CSS-injection pipeline, which rejects @import rules. */

/* ══════════════════════════════════════════════
   WHITE + MEDICAL GREEN (DEFAULT CLINICAL THEME)
   ══════════════════════════════════════════════ */
:root {
    --bg:       #f4faf7;
    --card:     #ffffff;
    --panel:    #e8f5ef;
    --wht:      #0f2922;
    --mut:      #4b6b62;
    --acc:      #059669;
    --acc-dark: #047857;
    --bdr:      #cde4d9;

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
    --button-secondary-background-fill:     #ffffff  !important;
    --button-secondary-text-color:          var(--wht) !important;
    --button-secondary-border-color:        var(--bdr) !important;

    --tab-item-background-fill:          transparent  !important;
    --tab-item-selected-background-fill: var(--panel) !important;
    --tab-item-selected-border-color:    var(--acc)   !important;
    --tab-item-text-color:               var(--mut)   !important;
    --tab-item-selected-text-color:      var(--wht)   !important;
}

/* ══════════════════════════════════════════════
   OPTIONAL MEDICAL DARK MODE (toggleable)
   ══════════════════════════════════════════════ */
html.theme-dark {
    --bg:       #071411;
    --card:     #0d1f1b;
    --panel:    #142e27;
    --wht:      #e6f4ef;
    --mut:      #8ab0a4;
    --acc:      #10b981;
    --acc-dark: #34d399;
    --bdr:      #1f4339;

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
    --button-secondary-background-fill:     #142e27 !important;
    --button-secondary-text-color:          #e6f4ef !important;
    --button-secondary-border-color:        #1f4339 !important;
    --tab-item-selected-background-fill:    #142e27 !important;
    --tab-item-selected-border-color:       #10b981 !important;
    --tab-item-text-color:                  #8ab0a4 !important;
    --tab-item-selected-text-color:         #e6f4ef !important;
}

html.theme-dark,
html.theme-dark body,
html.theme-dark gradio-app,
html.theme-dark .gradio-container,
html.theme-dark .main,
html.theme-dark .contain,
html.theme-dark .wrap,
html.theme-dark .gradio-container > div {
    background: #071411 !important;
    color: #e6f4ef !important;
}

/* ══════════════════════
   SHARED BASE
   ══════════════════════ */
body, html { font-family: 'DM Sans', sans-serif !important; }

body, gradio-app, .gradio-container, .main {
    background: var(--bg) !important;
    color: var(--wht) !important;
}

/* Upload area */
[data-testid="image"], .upload-container {
    background: var(--card) !important;
    border: 2px dashed #93ccb5 !important;
    border-radius: 14px !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
[data-testid="image"]:hover {
    border-color: var(--acc) !important;
    box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.12) !important;
}
html.theme-dark [data-testid="image"],
html.theme-dark .upload-container {
    border-color: #28594b !important;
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
    font-family: 'Space Mono', monospace !important;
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

/* ── Medical Hero Header ── */
.app-header {
    text-align: center;
    padding: 1.55rem 1.2rem 1.25rem;
    background: linear-gradient(135deg, #ffffff 0%, #edf9f3 55%, #ffffff 100%);
    border: 1px solid var(--bdr);
    border-top: 4px solid #059669;
    border-radius: 16px;
    margin-bottom: 1.05rem;
    position: relative;
    box-shadow: 0 8px 28px rgba(4, 120, 87, 0.07);
}
html.theme-dark .app-header {
    background: linear-gradient(135deg, #0d1f1b 0%, #102a23 55%, #0d1f1b 100%) !important;
    border-color: #1f4339 !important;
    border-top-color: #10b981 !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28) !important;
}
.header-brand-row {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.75rem;
    margin-bottom: 0.35rem;
}
.med-emblem {
    width: 44px;
    height: 44px;
    flex-shrink: 0;
    filter: drop-shadow(0 3px 8px rgba(5, 150, 105, 0.2));
}
.app-title {
    font-size: 1.95rem;
    font-weight: 800;
    color: var(--wht);
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.app-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: var(--acc-dark);
    letter-spacing: 2.6px;
    text-transform: uppercase;
    margin-bottom: 0.55rem;
    font-weight: 700;
}
.ecg-divider {
    display: flex;
    justify-content: center;
    margin: 0.2rem auto 0.65rem;
    opacity: 0.85;
}
.ecg-divider svg {
    width: 220px;
    height: 20px;
}
.tag-row {
    display: flex; justify-content: center;
    gap: 0.45rem; flex-wrap: wrap; margin-bottom: 0.2rem;
}
.tag {
    padding: 0.22rem 0.75rem; border-radius: 999px;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem; font-weight: 700;
}
.t-c { background:#fef2f2; color:#b91c1c; border:1px solid #fca5a5; }
.t-n { background:#ecfdf5; color:#047857; border:1px solid #6ee7b7; }
.t-p { background:#eff6ff; color:#1d4ed8; border:1px solid #93c5fd; }
.t-t { background:#fffbeb; color:#b45309; border:1px solid #fcd34d; }
.t-a { background:#ecfdf5; color:#047857; border:1px solid #6ee7b7; }

html.theme-dark .t-c { background:#3b161a !important; color:#fca5a5 !important; border-color:#ef4444 !important; }
html.theme-dark .t-n { background:#0d3326 !important; color:#6ee7b7 !important; border-color:#10b981 !important; }
html.theme-dark .t-p { background:#11263d !important; color:#93c5fd !important; border-color:#38bdf8 !important; }
html.theme-dark .t-t { background:#3a2711 !important; color:#fcd34d !important; border-color:#f59e0b !important; }
html.theme-dark .t-a { background:#0d3326 !important; color:#6ee7b7 !important; border-color:#10b981 !important; }

.best-note {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem; color: var(--acc-dark);
    font-weight: 700;
    margin: 0.2rem 0 0.4rem;
    display: flex; align-items: center; gap: 0.4rem;
}
.best-note .star {
    background: #ecfdf5; color: #047857;
    border: 1px solid #6ee7b7; border-radius: 6px;
    padding: 0.1rem 0.4rem; font-weight: 700;
}

#theme-toggle {
    position: absolute; right: 1rem; top: 1.15rem;
    background: var(--card); color: var(--wht);
    border: 1px solid var(--bdr); border-radius: 9px;
    padding: 0.35rem 0.75rem; cursor: pointer;
    font-family: 'Space Mono', monospace;
    font-size: 0.74rem; font-weight: 700;
    transition: border-color 0.2s, color 0.2s, background 0.2s;
    z-index: 100;
}
#theme-toggle:hover {
    border-color: var(--acc);
    color: var(--acc-dark);
    background: var(--panel);
}

/* Metrics table */
.mtable { width:100%; border-collapse:collapse; font-family:'Space Mono',monospace; font-size:0.8rem; }
.mtable th { background:var(--panel); color:var(--acc-dark); padding:0.55rem 0.85rem; text-align:left; border:1px solid var(--bdr); }
.mtable td { padding:0.48rem 0.85rem; border:1px solid var(--bdr); color:var(--wht); }
.mtable tr:nth-child(even) td { background:var(--bg); }
.mtable tr:nth-child(odd)  td { background:var(--card); }
.mtable .best td { color:#047857 !important; font-weight:700; background:#ecfdf5 !important; }
html.theme-dark .mtable .best td { color:#34d399 !important; background:#0d3326 !important; }

/* Clean HTML report */
.report-card { background:var(--card); color:var(--wht); font-family:'DM Sans',sans-serif; padding:1rem 0.35rem; }
.report-title { display:flex; align-items:center; gap:0.65rem; font-size:1.45rem; font-weight:700; margin-bottom:1rem; color:var(--wht); }
.status-dot { width:20px; height:20px; border-radius:999px; display:inline-block; box-shadow:0 0 12px currentColor; }
.metric-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:0.75rem; margin-bottom:1.35rem; }
.metric-box { background:var(--bg); border:1px solid var(--bdr); border-radius:12px; padding:0.85rem 1rem; }
.metric-box span { display:block; color:var(--mut); font-size:0.76rem; margin-bottom:0.35rem; text-transform:uppercase; letter-spacing:0.08em; font-weight:600; }
.metric-box strong { display:flex; align-items:center; gap:0.4rem; color:var(--wht); font-size:1rem; }
.metric-box small { color:var(--mut); font-size:0.82rem; }
.metric-box i { width:13px; height:13px; border-radius:999px; display:inline-block; }
.report-section { border-top:1px solid var(--bdr); padding-top:1rem; margin-top:1rem; }
.report-section h3 { margin:0 0 0.9rem; font-size:1.05rem; color:var(--wht); }
.prob-list { display:flex; flex-direction:column; gap:0.65rem; }
.prob-row { display:grid; grid-template-columns:150px 1fr 80px; align-items:center; gap:0.75rem; background:var(--bg); border:1px solid var(--bdr); border-radius:12px; padding:0.65rem 0.8rem; }
.prob-row.best { border-color:var(--acc); box-shadow:inset 4px 0 0 var(--acc); background:#edf9f3; }
html.theme-dark .prob-row.best { background:#0f2b23 !important; }
.prob-name { display:flex; align-items:center; gap:0.5rem; font-family:'Space Mono',monospace; font-size:0.82rem; color:var(--wht); font-weight:600; }
.prob-dot { width:10px; height:10px; border-radius:999px; display:inline-block; }
.prob-track { height:14px; background:var(--panel); border:1px solid var(--bdr); border-radius:999px; overflow:hidden; }
.prob-fill { height:100%; border-radius:999px; }
.prob-value { text-align:right; font-weight:700; color:var(--wht); }
.report-table { width:100%; border-collapse:collapse; overflow:hidden; border-radius:12px; }
.report-table th, .report-table td { padding:0.65rem 0.8rem; border:1px solid var(--bdr); color:var(--wht); }
.report-table th { background:var(--panel); color:var(--acc-dark); text-align:left; }
.report-note {
    margin-top:1.35rem; padding:0.85rem 1rem;
    border-top:none; border-left:3px solid var(--acc);
    background:var(--bg); border-radius:0 10px 10px 0;
    color:var(--mut); font-style:italic; font-size:0.85rem; line-height:1.55;
}
.report-summary {
    color: var(--wht); font-size: 0.94rem; line-height: 1.55;
    margin: -0.3rem 0 1.15rem; padding: 0.75rem 0.95rem;
    background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 10px;
}
html.theme-dark .report-summary {
    background: #0f2b23 !important; border-color: #1f5c4a !important;
}

/* ── Welcome Card + Real Thesis Visual Gallery ── */
.empty-report {
    text-align: center; padding: 1.35rem 1rem 1.2rem !important;
}
.empty-badge {
    display: inline-flex; align-items: center; gap: 0.45rem;
    background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0;
    border-radius: 999px; padding: 0.28rem 0.85rem;
    font-family: 'Space Mono', monospace; font-size: 0.72rem; font-weight: 700;
    margin-bottom: 0.75rem;
}
html.theme-dark .empty-badge {
    background: #0d3326 !important; color: #6ee7b7 !important; border-color: #1f5c4a !important;
}
.pulse-dot {
    width: 8px; height: 8px; border-radius: 999px;
    background: #059669; display: inline-block;
    box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.25);
}
.empty-title { font-size: 1.3rem; font-weight: 800; color: var(--wht); margin-bottom: 0.45rem; }
.empty-sub { color: var(--mut); font-size: 0.92rem; max-width: 540px; margin: 0 auto 1.15rem; line-height: 1.55; }

.thesis-gallery {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0 auto 1.15rem;
    text-align: left;
}
.thesis-card {
    background: var(--bg);
    border: 1px solid var(--bdr);
    border-radius: 12px;
    padding: 0.65rem;
    transition: transform 0.2s, border-color 0.2s, box-shadow 0.2s;
}
.thesis-card:hover {
    transform: translateY(-2px);
    border-color: var(--acc);
    box-shadow: 0 8px 20px rgba(5, 150, 105, 0.1);
}
.thesis-media {
    position: relative;
    border-radius: 8px;
    overflow: hidden;
    background: #0f172a;
    aspect-ratio: 1 / 1;
    margin-bottom: 0.55rem;
    border: 1px solid var(--bdr);
}
.gradio-container .thesis-media img.thesis-thumb,
.gradio-container .thesis-media svg.thesis-fallback-svg,
.thesis-thumb, .thesis-fallback-svg {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover !important;
    display: block !important;
}
.thesis-step {
    position: absolute;
    top: 7px; left: 7px;
    background: rgba(4, 120, 87, 0.92);
    color: #ffffff;
    font-family: 'Space Mono', monospace;
    font-size: 0.66rem;
    font-weight: 700;
    padding: 0.16rem 0.45rem;
    border-radius: 6px;
}
.thesis-card-title {
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--wht);
    margin-bottom: 0.18rem;
}
.thesis-card-desc {
    font-size: 0.76rem;
    color: var(--mut);
    line-height: 1.4;
}

.empty-hint {
    display: inline-block; color: var(--acc-dark); font-size: 0.82rem;
    background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 10px;
    padding: 0.55rem 1rem; line-height: 1.5;
}
html.theme-dark .empty-hint {
    background: #0d3326 !important; color: #a7f3d0 !important; border-color: #1f5c4a !important;
}

.details-toggle-btn button,
button.details-toggle-btn {
    border: 1.5px solid var(--acc) !important;
    color: var(--acc-dark) !important;
    background: #ffffff !important;
    font-weight: 700 !important;
}
.details-toggle-btn button:hover,
button.details-toggle-btn:hover {
    background: #ecfdf5 !important;
}
html.theme-dark .details-toggle-btn button,
html.theme-dark button.details-toggle-btn {
    background: transparent !important;
    color: #34d399 !important;
    border-color: #10b981 !important;
}
html.theme-dark .details-toggle-btn button:hover,
html.theme-dark button.details-toggle-btn:hover {
    background: rgba(16, 185, 129, 0.14) !important;
}
.tech-controls-box {
    margin-top: 0.45rem !important;
    padding-top: 0.75rem !important;
    border-top: 1px solid var(--bdr) !important;
}
.tech-banner {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--acc-dark);
    font-weight: 700;
    margin: 0.25rem 0 0.35rem;
}

/* Selected model status panel */
.model-status {
    margin:0.45rem 0 0.85rem;
    padding:0.95rem 1rem;
    border:1px solid var(--bdr);
    background:linear-gradient(180deg,var(--card),var(--bg));
    border-radius:14px;
    font-family:'Space Mono',monospace;
    font-size:0.86rem;
    line-height:1.8;
    box-shadow:0 6px 20px rgba(4, 120, 87, 0.06);
}
.model-status .best-line { color:#047857; font-weight:800; font-size:0.9rem; margin-bottom:0.25rem; }
.model-status .selected-line {
    color:#0f2922 !important; font-weight:800; font-size:0.9rem;
    background:#ecfdf5; border:1px solid #6ee7b7;
    border-radius:8px; padding:0.35rem 0.5rem; margin:0.25rem 0;
}
.model-status .note-line { color:var(--mut) !important; font-size:0.78rem; line-height:1.65; }
html.theme-dark .model-status .best-line { color:#34d399 !important; }
html.theme-dark .model-status .selected-line { color:#e6f4ef !important; background:#0d3326 !important; border-color:#10b981 !important; }

/* ── Fix 3: Hide empty/broken plot placeholder images ── */
.gr-plot img,
.plot-container img,
[data-testid="plot"] img,
.result-section .gr-plot img,
.result-section .plot-container img {
    display: none !important;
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
    font-size: 0.95rem !important;
}
.metric-box strong small {
    color: var(--mut) !important;
    font-size: 0.78rem !important;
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
.results-column { gap:0.85rem !important; }
.result-section {
    border:1px solid var(--bdr) !important;
    border-radius:14px !important;
    overflow:hidden !important;
    background:var(--card) !important;
    box-shadow:0 8px 26px rgba(4, 120, 87, 0.06) !important;
    margin-bottom:0.75rem !important;
}
.result-section > div:first-child,
.result-section summary,
.result-section .label-wrap {
    background:var(--panel) !important;
    color:var(--wht) !important;
    font-weight:800 !important;
}
html.theme-dark .result-section {
    background:#0d1f1b !important;
    border-color:#1f4339 !important;
    box-shadow:0 10px 28px rgba(0,0,0,0.28) !important;
}

/* ══════════════════════
   FULL-WIDTH CONSISTENCY — all blocks equal width on mobile
   ══════════════════════ */
*, *::before, *::after {
    box-sizing: border-box !important;
}
gradio-app,
gradio-app > div,
.gradio-container,
.gradio-container > *,
.main,
.contain,
.wrap {
    max-width: 100% !important;
    width: 100% !important;
    overflow-x: hidden !important;
}
.block, .form, .gr-block,
.gr-box, .gr-panel {
    width: 100% !important;
    max-width: 100% !important;
    margin-left: 0 !important;
    margin-right: 0 !important;
}

/* ══════════════════════
   MOBILE RESPONSIVE — COMPLETE
   ══════════════════════ */
html, body {
    max-width: 100vw !important;
    overflow-x: hidden !important;
}
.gradio-container {
    max-width: 100vw !important;
    overflow-x: hidden !important;
    box-sizing: border-box !important;
}
.gr-plot,
.plot-container,
.gradio-container canvas,
.gradio-container svg,
.gradio-container img {
    max-width: 100% !important;
    height: auto !important;
}
.gr-plot,
.plot-container {
    overflow-x: auto !important;
}
button, .gr-button {
    min-height: 44px !important;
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

/* ── Tablet (≤960px) ── */
@media (max-width: 960px) {
    .gradio-container { padding: 0.65rem !important; }
    .gradio-container .gradio-row,
    .gradio-container [class*="row"] {
        flex-direction: column !important;
        flex-wrap: wrap !important;
        align-items: stretch !important;
    }
    .gradio-container .gradio-row > *,
    .gradio-container [class*="row"] > * {
        width: 100% !important;
        max-width: 100% !important;
        flex: 0 0 100% !important;
        min-width: 0 !important;
    }
    .app-header {
        padding: 3rem 0.75rem 0.95rem !important;
        text-align: center !important;
    }
    .med-emblem { width: 34px !important; height: 34px !important; }
    .app-title {
        font-size: clamp(1.2rem, 5.2vw, 1.8rem) !important;
        text-align: center !important;
    }
    .app-sub {
        font-size: clamp(0.5rem, 2.3vw, 0.7rem) !important;
        letter-spacing: 1.6px !important;
    }
    .tag-row { justify-content: center !important; }
    .tag { font-size: 0.58rem !important; padding: 0.16rem 0.48rem !important; }

    #theme-toggle {
        top: 0.55rem !important;
        right: 0.55rem !important;
        padding: 0.3rem 0.6rem !important;
        font-size: 0.64rem !important;
    }
    .results-column { width: 100% !important; gap: 0.9rem !important; }
    .result-section { width: 100% !important; margin: 0 0 0.75rem !important; }
    .result-section .gr-plot,
    .result-section .plot-container { min-height: 200px !important; }

    .report-card { padding: 0.8rem !important; font-size: 0.86rem !important; }
    .report-title { font-size: 1.15rem !important; }
    .metric-grid { grid-template-columns: 1fr 1fr !important; gap: 0.5rem !important; }
    .metric-box { padding: 0.65rem 0.75rem !important; }
    .metric-box strong { font-size: 0.88rem !important; }
    .prob-row {
        grid-template-columns: 110px 1fr 65px !important;
        gap: 0.45rem !important;
        padding: 0.5rem !important;
    }
    .prob-name { font-size: 0.75rem !important; }
    .mtable { min-width: 520px !important; font-size: 0.68rem !important; }
    .mtable th, .mtable td { padding: 0.32rem 0.5rem !important; }
    [data-testid="image"], .upload-container { min-height: 200px !important; }
    .gr-dropdown, .gr-dropdown * { font-size: 0.9rem !important; }
    .gradio-container .prose,
    .gradio-container .markdown { font-size: 0.87rem !important; }
}

/* ── Mobile (≤580px) ── */
@media (max-width: 580px) {
    .gradio-container { padding: 0.45rem !important; }
    .app-header { padding-top: 3.3rem !important; }
    .header-brand-row { gap: 0.45rem !important; }
    .app-title { font-size: clamp(1.2rem, 6.8vw, 1.65rem) !important; }
    .app-sub { letter-spacing: 1.2px !important; }
    .thesis-gallery { grid-template-columns: 1fr !important; max-width: 300px; }
    .prob-row { grid-template-columns: 1fr !important; gap: 0.3rem !important; }
    .prob-value { text-align: left !important; }
    .prob-track { height: 12px !important; }
    .metric-grid { grid-template-columns: 1fr !important; }
    .report-title { font-size: 1rem !important; }
    .status-dot { width: 16px !important; height: 16px !important; }
    [data-testid="image"], .upload-container { min-height: 175px !important; }
    .result-section .gr-plot,
    .result-section .plot-container { min-height: 175px !important; }
    .best-note { font-size: 0.62rem !important; }
    .tag { font-size: 0.52rem !important; padding: 0.14rem 0.4rem !important; }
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
<div class="app-header">
    <button id="theme-toggle">🌙 Dark</button>
    <div class="header-brand-row">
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
    </div>
    <div class="app-sub">AI-Assisted Clinical Screening &middot; Deep Learning</div>
    <div class="ecg-divider" aria-hidden="true">
        <svg viewBox="0 0 220 20" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M0 10 H72 L80 10 L86 3 L93 17 L100 6 L106 10 H118 L124 10 L130 4 L137 16 L143 10 H220"
                  stroke="#10b981" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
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
    {"ACTIVE MODEL" if len(LOADED_MODELS) == 1 else "SELECT MODEL"}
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
    font=[gr.themes.GoogleFont("DM Sans"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Space Mono"), "monospace"],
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
    /* ── Viewport meta fix — enable proper zoom & device width ── */
    const fixViewport = () => {
        let meta = document.querySelector('meta[name="viewport"]');
        if (!meta) {
            meta = document.createElement('meta');
            meta.name = 'viewport';
            document.head.appendChild(meta);
        }
        meta.setAttribute('content',
            'width=device-width, initial-scale=1.0, minimum-scale=1.0, maximum-scale=5.0, user-scalable=yes'
        );
    };
    fixViewport();
    setTimeout(fixViewport, 500);

    /* ── Full-width consistency fix — force every block to equal width ── */
    const fixWidths = () => {
        const pad = window.innerWidth <= 520 ? '0.45rem' :
                    window.innerWidth <= 960 ? '0.65rem' : '1rem';

        /* Root container */
        const containers = document.querySelectorAll(
            '.gradio-container, gradio-app, .main, .contain, .wrap'
        );
        containers.forEach(el => {
            el.style.width     = '100%';
            el.style.maxWidth  = '100vw';
            el.style.boxSizing = 'border-box';
            el.style.overflowX = 'hidden';
            el.style.margin    = '0';
            if (window.innerWidth <= 960) {
                el.style.padding = '0';
            }
        });

        /* Outer padding wrapper */
        const outerPad = document.querySelector('.gradio-container');
        if (outerPad && window.innerWidth <= 960) {
            outerPad.style.padding = pad;
        }

        if (window.innerWidth > 960) return;

        /* Every direct child block should be full width */
        document.querySelectorAll(
            '.gradio-container .block, .gradio-container .form, ' +
            '.gradio-container .gr-block, .result-section, .left-panel'
        ).forEach(el => {
            el.style.width    = '100%';
            el.style.maxWidth = '100%';
            el.style.boxSizing = 'border-box';
        });

        /* Accordion panels */
        document.querySelectorAll('.result-section, [class*="accordion"]').forEach(el => {
            el.style.width    = '100%';
            el.style.maxWidth = '100%';
            el.style.margin   = '0 0 0.75rem 0';
            el.style.boxSizing = 'border-box';
        });
    };

    /* ── Theme toggle (defaults to White + Medical Green Light Mode) ── */
    const applyTheme = (isDark) => {
        document.documentElement.classList.toggle('theme-dark', isDark);
        document.body.classList.toggle('theme-dark', isDark);
        const app = document.querySelector('gradio-app');
        if (app) app.classList.toggle('theme-dark', isDark);
        const btn = document.getElementById('theme-toggle');
        if (btn) btn.textContent = isDark ? '☀️ Light' : '🌙 Dark';
        localStorage.setItem('cxr-theme-medical', isDark ? 'dark' : 'light');
    };

    const bindToggle = () => {
        const btn = document.getElementById('theme-toggle');
        if (!btn || btn.dataset.bound === 'true') return;
        btn.dataset.bound = 'true';
        applyTheme(localStorage.getItem('cxr-theme-medical') === 'dark');
        btn.addEventListener('click', () => {
            applyTheme(!document.documentElement.classList.contains('theme-dark'));
        });
    };

    /* ── Lock dropdown typing ── */
    const lockDropdownTyping = () => {
        const sel = [
            '.gr-dropdown input', '.gr-dropdown textarea',
            '.gr-dropdown [contenteditable="true"]', '.choices__input',
            'input[role="combobox"]', 'input[aria-autocomplete]'
        ];
        document.querySelectorAll(sel.join(',')).forEach((inp) => {
            inp.setAttribute('readonly', 'readonly');
            inp.setAttribute('autocomplete', 'off');
            inp.setAttribute('inputmode', 'none');
            inp.style.cursor = 'pointer';
            inp.style.caretColor = 'transparent';
            if (inp.dataset.lockedDropdown === 'true') return;
            inp.dataset.lockedDropdown = 'true';
            let last = inp.value;
            inp.addEventListener('focus',     () => { last = inp.value; }, true);
            inp.addEventListener('mousedown', () => { last = inp.value; }, true);
            const stop = (e) => {
                const ok = ['Tab','Enter','Escape','ArrowDown','ArrowUp','ArrowLeft','ArrowRight'];
                if (!ok.includes(e.key)) { e.preventDefault(); e.stopImmediatePropagation(); inp.value = last; }
            };
            inp.addEventListener('keydown',     stop,  true);
            inp.addEventListener('keyup',       () => { inp.value = last; }, true);
            inp.addEventListener('keypress',    stop,  true);
            inp.addEventListener('beforeinput', (e) => { e.preventDefault(); e.stopImmediatePropagation(); inp.value = last; }, true);
            inp.addEventListener('input',       (e) => { e.preventDefault(); e.stopImmediatePropagation(); inp.value = last; }, true);
            inp.addEventListener('paste',       (e) => { e.preventDefault(); e.stopImmediatePropagation(); inp.value = last; }, true);
            inp.addEventListener('drop',        (e) => { e.preventDefault(); e.stopImmediatePropagation(); inp.value = last; }, true);
        });
        document.querySelectorAll('.gr-dropdown,.gr-dropdown *,.choices,.choices *').forEach(el => {
            if (el.closest('.locked-dropdown')) return;
            el.style.cursor = 'pointer';
        });
    };

    /* ── Force column stacking on mobile ── */
    const stackColumns = () => {
        if (window.innerWidth > 960) {
            /* Reset inline styles on desktop so CSS layout takes over */
            document.querySelectorAll('.gradio-container .gradio-row').forEach(row => {
                row.style.removeProperty('flex-direction');
                row.style.removeProperty('flex-wrap');
                row.querySelectorAll(':scope > div').forEach(col => {
                    col.style.removeProperty('width');
                    col.style.removeProperty('max-width');
                    col.style.removeProperty('flex');
                    col.style.removeProperty('min-width');
                });
            });
            return;
        }
        document.querySelectorAll('.gradio-container .gradio-row').forEach(row => {
            row.style.flexDirection = 'column';
            row.style.flexWrap = 'wrap';
            row.querySelectorAll(':scope > div').forEach(col => {
                col.style.width    = '100%';
                col.style.maxWidth = '100%';
                col.style.flex     = '0 0 100%';
                col.style.minWidth = '0';
            });
        });
    };

    /* ── Observer to reapply on DOM changes ── */
    const startObserver = () => {
        if (window.__cxrObserverStarted) return;
        window.__cxrObserverStarted = true;
        const obs = new MutationObserver(() => {
            lockDropdownTyping();
            stackColumns();
        });
        obs.observe(document.body, { childList: true, subtree: true });
    };

    const runAll = () => {
        bindToggle();
        lockDropdownTyping();
        stackColumns();
        fixWidths();
        startObserver();
    };

    runAll();
    [300, 800, 1500, 3000].forEach(t => setTimeout(runAll, t));

    window.addEventListener('resize', () => { stackColumns(); fixWidths(); }, { passive: true });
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
    """Run the pretrained lung segmentation model on one [0,1] HxWx3 array.
    Returns segment_lungs()'s dict, or a failure dict when torchxrayvision is
    not installed on this deployment. Never fabricates a mask."""
    if not lung_seg.is_available():
        return {"success": False,
                "error": "torchxrayvision is not installed on this deployment"}
    try:
        return lung_seg.segment_lungs((raw_np * 255).astype(np.uint8),
                                      working_shape=raw_np.shape[:2])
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


def _toggle_details(is_open):
    new_state = not is_open
    label = "✕  Hide Technical Details" if new_state else "🔬  Technical Details (How It Works)"
    return (
        new_state,
        gr.update(value=label),
        gr.update(visible=new_state),
        gr.update(visible=new_state),
        gr.update(visible=new_state),
    )


def _toggle_gradcam(on, image, model_choice):
    if not on:
        return gr.update(visible=False), gr.update(), gr.update()
    if image is None:
        return (
            gr.update(visible=True),
            _blank_fig("Upload a chest X-ray image to generate Grad-CAM++ heatmap."),
            gr.update(),
        )
    if model_choice == "Weighted Ensemble" or model_choice not in LOADED_MODELS:
        return (
            gr.update(visible=True),
            _blank_fig("Grad-CAM++ needs a SINGLE model — not the Ensemble.\nPick a single model to see a heatmap."),
            gr.update(),
        )
    mdl = LOADED_MODELS[model_choice]
    img_rgb = image.convert("RGB")
    raw_np = np.array(img_rgb.resize((224, 224))) / 255.0
    inp = transform(img_rgb).unsqueeze(0).to(DEVICE)
    pred_c, avg = predict_single(mdl, inp)
    pred, conf = CLASS_NAMES[pred_c], float(avg[pred_c])
    cam_img, activation, lung_mask = get_gradcam(mdl, model_choice, inp, raw_np)
    gf = _fig_gradcam(raw_np, cam_img, pred, conf, model_choice, activation, lung_mask)
    md = _build_md(pred, conf, avg, model_choice, activation, None)
    return gr.update(visible=True), gf, md


def _run_cam_compare_and_open(image, model_choice):
    return run_cam_compare(image, model_choice), gr.update(open=True)


def _run_seg_and_open(image):
    return run_seg_panel(image), gr.update(open=True)


with gr.Blocks(title="Chest X-Ray Detection") as demo:

    gr.HTML(HEADER_HTML)

    demo.load(fn=None, inputs=None, outputs=None, js=INIT_JS)

    tech_open = gr.State(False)

    with gr.Row(equal_height=False):

        # ── LEFT (Simple Normal-User Controls + On-Demand Technical Details) ──
        with gr.Column(scale=1, min_width=0, elem_classes=["left-panel"]):
            image_input = gr.Image(type="pil", label="Upload Chest X-Ray", height=280)
            run_btn = gr.Button("🔍  Analyze X-Ray", variant="primary", size="lg")
            details_btn = gr.Button(
                "🔬  Technical Details (How It Works)",
                size="sm",
                elem_classes=["details-toggle-btn"],
            )

            _single_model_mode = len(MODEL_CHOICES) <= 1

            # Hidden by default — revealed when the user clicks "Technical Details"
            with gr.Column(visible=False, elem_classes=["tech-controls-box"]) as tech_controls:
                gr.HTML(MODEL_LABEL_HTML)
                if not _single_model_mode:
                    model_status = gr.HTML(model_status_html(_DEFAULT_MODEL_CHOICE))
                model_select = gr.Dropdown(
                    choices=MODEL_CHOICES,
                    value=_DEFAULT_MODEL_CHOICE,
                    show_label=False,
                    allow_custom_value=False,
                    filterable=False,
                    interactive=not _single_model_mode,
                    elem_classes=["locked-dropdown"] if _single_model_mode else [],
                )
                if not _single_model_mode:
                    model_select.change(
                        fn=model_status_html,
                        inputs=model_select,
                        outputs=model_status,
                    )

                enable_cam = gr.Checkbox(
                    label="🔥 Show Grad-CAM++ heatmap (XAI)",
                    value=False,
                )

                with gr.Row():
                    cmp_btn = gr.Button("🔬  Grad-CAM vs ++", size="sm")
                    if _SEG_LINK_ON:
                        seg_btn = gr.Button("🫁  Lung Segmentation ↗", size="sm", link=SEG_SERVER_URL, link_target="_blank")
                    else:
                        seg_btn = gr.Button("🫁  Lung Segmentation", size="sm")
                if _MAIN_LINK_ON:
                    gr.Button("🧠 All 7 models (with ViT) ↗", size="sm", link=MAIN_SERVER_URL, link_target="_blank")

        # ── RIGHT (Primary Report First; Technical Panels Hidden Until Requested) ──
        with gr.Column(scale=2, min_width=0, elem_classes=["results-column"]):
            with gr.Accordion("📋 Diagnostic Report", open=True, elem_classes=["result-section"]):
                result_out = gr.HTML(_WELCOME_REPORT_HTML)

            with gr.Column(visible=False) as tech_results:
                gr.HTML('<div class="tech-banner">🔬 Technical Analysis &amp; Explainability (XAI)</div>')

                with gr.Accordion("🔥 Grad-CAM++ XAI", open=True, visible=False, elem_classes=["result-section"]) as gradcam_section:
                    gradcam_out = gr.Plot(value=_blank_fig("Grad-CAM++ heatmap will appear here"), show_label=False)

                with gr.Accordion("🔬 Grad-CAM vs Grad-CAM++", open=False, elem_classes=["result-section"]) as cmp_section:
                    cmp_out = gr.Plot(value=_blank_fig("Click  Grad-CAM vs ++  to build the comparison panel"), show_label=False)

                with gr.Accordion("🫁 Lung Segmentation  (original → mask → ROI)", open=False, elem_classes=["result-section"]) as seg_section:
                    seg_out = gr.Plot(value=_blank_fig(_SEG_PLACEHOLDER), show_label=False)
                    if _SEG_LINK_HTML:
                        gr.HTML(_SEG_LINK_HTML)
                    gr.Markdown(_SEG_DISCLAIMER_MD)
                    if _MAIN_LINK_HTML:
                        gr.HTML(_MAIN_LINK_HTML)

                with gr.Accordion("📊 Probabilities", open=True, elem_classes=["result-section"]):
                    prob_out = gr.Plot(value=_blank_fig("Class probability chart will appear here"), show_label=False)

                with gr.Accordion("🤝 Model Breakdown", open=True, elem_classes=["result-section"]):
                    breakdown_out = gr.Plot(value=_blank_fig("Model breakdown will appear here"), show_label=False)

    with gr.Column(visible=False) as tech_metrics:
        with gr.Accordion("📈 Model Performance Metrics", open=False):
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
    # Toggle Technical Details on/off
    details_btn.click(
        fn=_toggle_details,
        inputs=[tech_open],
        outputs=[tech_open, details_btn, tech_controls, tech_results, tech_metrics],
    )

    # Auto-predict on image upload/change for seamless normal-user flow
    image_input.change(
        fn=run_inference,
        inputs=[image_input, model_select, enable_cam],
        outputs=[gradcam_out, prob_out, result_out, breakdown_out, cmp_out, seg_out],
    )

    # Also support explicit Analyze X-Ray click
    run_btn.click(
        fn=run_inference,
        inputs=[image_input, model_select, enable_cam],
        outputs=[gradcam_out, prob_out, result_out, breakdown_out, cmp_out, seg_out],
    )

    # Grad-CAM++ toggle: immediately show & compute if an image is already loaded
    enable_cam.change(
        fn=_toggle_gradcam,
        inputs=[enable_cam, image_input, model_select],
        outputs=[gradcam_section, gradcam_out, result_out],
    )

    cmp_btn.click(
        fn=_run_cam_compare_and_open,
        inputs=[image_input, model_select],
        outputs=[cmp_out, cmp_section],
    )

    if not _SEG_LINK_ON:   # on the main server the button is a plain link
        seg_btn.click(
            fn=_run_seg_and_open,
            inputs=[image_input],
            outputs=[seg_out, seg_section],
        )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT") or os.environ.get("SERVER_PORT") or 32998),
        theme=medical_theme,
        css=CSS,
        show_error=True,
    )
