"""
SECTION — TEMPERATURE SCALING (Stage 3/7, Phase 7)
=======================================================
Post-hoc calibration (Guo et al., 2017): a single scalar temperature T is
fit by minimizing NLL on VALIDATION logits ONLY, then applied to the
UNTOUCHED test set to report before/after ECE and Brier score. T is never
fit, tuned, or selected using test labels — that would be calibrating on the
thing you're trying to measure.

xray/metrics.py already has ECE/Brier for the "before" (T=1, plain softmax)
numbers already computed during Stage 1 evaluation; this module adds the
"after" (T fit on val) comparison on top, per Stage 7's requirement.
"""
import numpy as np
import torch
import torch.nn as nn

from xray.metrics import expected_calibration_error, multiclass_brier_score


class _TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray,
                     max_iter: int = 50, lr: float = 0.01) -> float:
    """Fits T by minimizing cross-entropy on VALIDATION logits only."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    scaler = _TemperatureScaler()
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=lr, max_iter=max_iter)
    nll = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(scaler(logits_t), labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    # Guard against a pathological/negative fit collapsing softmax to a spike.
    return float(scaler.temperature.detach().clamp(min=0.05).item())


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    scaled = logits / max(temperature, 1e-3)
    scaled = scaled - scaled.max(axis=1, keepdims=True)  # numerical stability
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def calibration_report(logits_val, labels_val, logits_test, labels_test, class_names, n_bins=10):
    """Fits T on val logits; reports ECE/Brier BEFORE (T=1) vs AFTER on the
    untouched test set. Returns calibrated test probabilities too, in case
    the caller wants to re-derive predictions/other metrics from them."""
    num_classes = len(class_names)
    labels_test = np.asarray(labels_test)

    probs_before = apply_temperature(logits_test, 1.0)
    ece_before, _ = expected_calibration_error(labels_test, probs_before, n_bins=n_bins)
    brier_before = multiclass_brier_score(labels_test, probs_before, num_classes)

    temperature = fit_temperature(logits_val, labels_val)

    probs_after = apply_temperature(logits_test, temperature)
    ece_after, bin_stats_after = expected_calibration_error(labels_test, probs_after, n_bins=n_bins)
    brier_after = multiclass_brier_score(labels_test, probs_after, num_classes)

    return {
        "temperature": temperature,
        "ece_before": ece_before, "ece_after": ece_after,
        "brier_before": brier_before, "brier_after": brier_after,
        "probs_before": probs_before, "probs_after": probs_after,
        "bin_stats_after": bin_stats_after,
    }
