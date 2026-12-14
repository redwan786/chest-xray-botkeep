# 🫁 Chest X-Ray Multi-Disease Detection

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316?logo=gradio&logoColor=white)
![Model](https://img.shields.io/badge/Active%20Model-EfficientNetV2--S%20(93.6%25%20Macro--F1)-22C55E)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-chest--xray--v3-58A6FF)](https://chest-xray-v3.redwan007.dpdns.org)

An end-to-end deep learning web application for **4-class Chest X-Ray classification** (**COVID-19**, **NORMAL**, **PNEUMONIA**, and **TUBERCULOSIS**), combining high-accuracy classification with **Grad-CAM++ explainability (XAI)** and **pretrained anatomical lung segmentation**.

Designed as a lightweight, production-ready deployment optimized for low-memory CPU servers (2 GB RAM), running exclusively with the top-performing single architecture (**EfficientNetV2-S**) alongside an inference-time **PSPNet** lung boundary segmentation model.

---

## ✨ Key Features

- **4-Class Multi-Disease Classification:** Classifies frontal chest radiographs into `COVID-19`, `NORMAL`, `PNEUMONIA`, and `TUBERCULOSIS` with full per-class probability breakdowns.
- **Top-Performing Single Backbone (`EfficientNetV2-S`):** Locked to the highest Macro-F1 single architecture (`93.58%` Macro-F1, `94.08%` Balanced Accuracy) to minimize RAM footprint and accelerate server startup.
- **Explainable AI (Grad-CAM++ & Comparison):**
  - On-demand **Grad-CAM++** heatmap overlay with automated bounding-box localization and activation extent quantification (`Low` / `Medium` / `High`).
  - Side-by-side **Grad-CAM (baseline) vs. Grad-CAM++ (primary)** visual comparison panel.
- **Anatomical Lung Segmentation:** Pretrained `torchxrayvision` (`chestx_det` PSPNet) pipeline generating original X-ray, green lung-boundary contour mask, and lung-ROI crop, with lung-region activation ratio tracking.
- **Dual-Mode User Experience (Simple & Technical):** Opens in a clean, patient-friendly diagnostic view that automatically predicts the condition and generates a clear report upon X-ray upload. Clicking **Technical Details (How It Works)** reveals on-demand Grad-CAM++ heatmaps, Grad-CAM comparison, lung segmentation, probability/radar charts, and model benchmark metrics — styled in a **White + Medical Green** clinical theme (with an optional dark mode toggle) and full mobile responsiveness.
- **Self-Bootstrapping Deployment:** Automatically installs CPU PyTorch and segmentation dependencies into a local `./pylibs` directory and streams model weights on startup to stay within strict container disk/memory limits.

---

## 📊 Model Performance Summary

All architectures were evaluated using **Macro-F1** as the primary selection metric with **95% bootstrap confidence intervals ($n = 1000$)** on the held-out test set.

| Model | Accuracy | Macro-F1 | Balanced Accuracy | 95% Bootstrap CI (Macro-F1) | Status on This Server |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetV2-S** | **92.09%** | **93.58%** | **94.08%** | **91.62% – 95.11%** | ✅ **Active** |
| ConvNeXt-Tiny | 92.35% | 91.48% | 93.39% | 88.59% – 93.98% | Excluded (memory optimization) |
| Swin-Tiny | 89.49% | 91.21% | 91.07% | 89.09% – 93.12% | Excluded (memory optimization) |
| ViT-B/16 | 89.62% | 88.14% | 90.76% | 84.95% – 91.04% | Excluded (memory optimization) |
| ResNet50 | 84.70% | 83.48% | 87.38% | 79.92% – 86.66% | Excluded (memory optimization) |
| DenseNet121 | 84.31% | 82.76% | 88.87% | 79.38% – 85.97% | Excluded (memory optimization) |
| EfficientNet-B0 | 83.14% | 82.36% | 86.56% | 78.52% – 85.67% | Excluded (memory optimization) |
| *Weighted Average Ensemble (7 models)* | *92.87%* | *92.59%* | *94.42%* | *90.07% – 94.74%* | *Offline / multi-model server* |

> **Why EfficientNetV2-S?** Among all 7 evaluated CNN and Vision Transformer architectures, `EfficientNetV2-S` achieved the highest **Macro-F1 (93.58%)** and strongest lower CI bound (`91.62%`), making it the ideal standalone model for fast, memory-efficient inference paired with lung segmentation.

---

## 🔬 Explainability & Lung Segmentation Provenance

- **Grad-CAM++ (Primary XAI):** Highlights class-discriminative regions contributing to the prediction, computes activation extent percentage, and overlays a red bounding box around the peak activation region.
- **Lung Segmentation (`PSPNet`):** Lung boundaries are inferred using the pretrained `torchxrayvision` `chestx_det` PSPNet model (trained on the independent ChestX-Det dataset) applied at **inference time only**. Because ground-truth lung masks are not available for the classification dataset, Dice/IoU segmentation scores are intentionally not reported; segmentation is provided strictly as a qualitative anatomical reference.

---

## 🗂️ Repository Structure

```text
chest-xray-botkeep/
├── app.py                     # Gradio web UI, inference pipeline & Botkeep bootstrap
├── assets/                    # Thesis clinical visual previews & bundled Anthropic fonts
│   ├── fonts/                 # Self-hosted AnthropicSans / Serif / Mono (WOFF2 + TTF)
│   └── samples/               # Bundled sample chest X-rays for 1-click live testing
├── requirements.txt           # Minimal panel placeholder (real deps install to ./pylibs)
├── requirements-app.txt       # Full CPU PyTorch, timm, Gradio, and Grad-CAM dependencies
├── model_url.txt              # Base remote checkpoint URL (optional; can use env vars)
├── results/
│   ├── model_comparison.csv   # Evaluation metrics table (Macro-F1, Accuracy, 95% CI)
│   └── ensemble_weights.csv   # Validation-derived weights for multi-model deployments
└── xray/
    ├── config.py              # Global hyperparameters, paths, and reproducibility seed
    ├── models.py              # Unified MODEL_REGISTRY & architecture builders
    ├── gradcam.py             # Grad-CAM / Grad-CAM++ computation & activation metrics
    ├── segmentation.py        # Pretrained PSPNet lung masking & ROI crop utilities
    ├── data.py                # Dataset loading & preprocessing transforms
    ├── train.py               # Training loop with AMP & ReduceLROnPlateau
    ├── metrics.py             # Macro-F1, Balanced Accuracy & bootstrap CI evaluation
    ├── calibration.py         # Post-hoc temperature scaling calibration
    ├── ensemble.py            # Weighted / average / voting ensemble utilities
    ├── explainability.py      # Faithfulness (deletion/insertion) XAI analysis
    ├── ablation.py            # Class imbalance & architecture ablation routines
    ├── robustness.py          # Perturbation robustness testing
    ├── error_analysis.py      # Misclassification & confusion analysis
    ├── plots.py               # Publication-ready visualization helpers
    ├── tables.py              # Structured LaTeX/CSV summary table generators
    ├── report.py              # Automated experiment reporting
    └── results_io.py          # Checkpoint & manifest serialization
```

---

## ⚙️ Configuration & Environment Variables

Server behavior can be customized directly via environment variables (or top-level defaults in `app.py`) without modifying core logic:

| Variable | Default in `app.py` | Description |
| :--- | :--- | :--- |
| `SEG_SERVER` | `1` (`True`) | Enables pretrained `PSPNet` lung segmentation at startup. Set to `0` to disable. |
| `EXCLUDE_MODELS` | `ResNet50,EfficientNet,DenseNet,ViT,ConvNeXt,Swin` | Comma-separated model keys to skip during loading. Leaves only `EfficientNetV2` active by default. |
| `ACTIVE_MODELS` | *(all non-excluded)* | Optional whitelist of model keys to load. |
| `MODEL_BASE_URL` | *(reads `model_url.txt`)* | Base URL hosting `.pth` checkpoints (e.g., `https://huggingface.co/<user>/<repo>/resolve/main`). |
| `KEEP_MODELS` | `0` | Set to `1` to retain downloaded `.pth` checkpoints on disk after loading into RAM. |
| `PORT` / `SERVER_PORT` | `32998` | Port on which the Gradio app binds (`0.0.0.0`). |

---

## 🚀 Deployment & Local Setup

### Local Installation

```bash
# 1. Clone the repository
git clone https://github.com/redwan786/chest-xray-botkeep.git
cd chest-xray-botkeep

# 2. (Optional) Configure checkpoint source via environment variable
export MODEL_BASE_URL="https://huggingface.co/<user>/<repo>/resolve/main"

# 3. Launch the application (auto-installs dependencies into ./pylibs on first run)
python app.py
```

### Pterodactyl / Botkeep Deployment

1. **Runtime:** Python `3.13` with start command `python app.py`.
2. **GitHub Sync Settings:**
   - Import mode: **`Merge files`** *(preserves `./pylibs` across restarts so dependencies are not reinstalled)*.
   - Enable **`Pull before Start / Restart`** for automatic updates on restart.
3. **Storage & Memory:** On first boot, packages install into `./pylibs` (~1.6 GB disk). Subsequent restarts reuse `./pylibs` and load only `EfficientNetV2-S` and `PSPNet` directly into memory.

---

## ⚠️ Medical Disclaimer

This application is an **AI-assisted academic research prototype** developed for educational and research purposes only. It is **not a certified medical device** and must **not** be used for autonomous clinical diagnosis or patient management. Grad-CAM++ activation maps reflect model attention rather than clinically validated lesion areas. Always consult a qualified radiologist or licensed physician for medical evaluation.
