"""
xray — research-grade chest X-ray disease detection framework.

This package factors out the logic that used to live directly inside
chest_xray_detection.py / predict.py / HuggingfaceDeploy/app.py so all three
entry points share one implementation instead of three hand-synced copies.

Stage 1 scope (see repo README for the full phased roadmap):
    config      - paths, hyperparameters, seeds, device
    data        - transforms, dataset loading, class-imbalance handling, dataset audit
    models      - model registry (7 architectures) + partial fine-tuning + Grad-CAM metadata
    train       - training loop, early stopping, validation
    metrics     - full evaluation-metric suite, bootstrap CI, calibration, significance tests
    gradcam     - Grad-CAM++ (with Grad-CAM kept for comparison) + activation-extent analysis
    ensemble    - simple/weighted/max-voting ensembling (weights fit on val data only)
    plots       - publication-quality figure generation
    results_io  - result-folder layout, CSV writers, reproducibility snapshot

Deferred to Stage 2 (not implemented yet, and NOT faked): lung segmentation module,
ablation-study automation, automated error analysis, full auto-generated research
report. Until Stage 2 lands, severity/activation-extent figures are explicitly
labelled as heuristic (see xray.gradcam) rather than validated lung segmentation.
"""

__version__ = "2.0.0-stage1"
