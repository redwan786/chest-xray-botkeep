"""
SECTION — ENSEMBLE METHODS (Phase 10)
========================================
Simple Average, Weighted Average, Max Voting — preserved from the original
pipeline. Weighted-average weights are fit from VALIDATION data only, never
the test set (this was already correct in the original script; kept that way).

CHANGE: weights are now derived from validation MACRO-F1 (config.SELECTION_METRIC)
rather than weighted-F1, consistent with Phase 6's primary-metric rule.
"""
import numpy as np
import torch

from xray.train import validate_model


def compute_validation_weights(models_dict, val_loader, criterion, device):
    """Macro-F1 on the validation set for each model, normalized to sum to 1.
    NEVER call this with the test loader — that would leak test information
    into ensemble weighting (Phase 10's hard requirement)."""
    val_scores = {}
    for name, model in models_dict.items():
        _, _, _, _, macro_f1 = validate_model(model, val_loader, criterion, device)
        val_scores[name] = macro_f1
        print(f"  {name} val Macro-F1: {macro_f1:.4f}")

    weights = np.array(list(val_scores.values()), dtype=float)
    weights = weights / weights.sum()
    return weights, val_scores


def _all_probs(images, models_dict):
    probs = []
    for model in models_dict.values():
        model.eval()
        with torch.no_grad():
            probs.append(torch.softmax(model(images), dim=1))
    return probs


def simple_average_predict(images, models_dict):
    probs = _all_probs(images, models_dict)
    ensemble_probs = torch.stack(probs).mean(dim=0)
    return torch.argmax(ensemble_probs, dim=1), ensemble_probs


def weighted_average_predict(images, models_dict, weights):
    probs = _all_probs(images, models_dict)
    weighted = sum(w * p for w, p in zip(weights, probs))
    return torch.argmax(weighted, dim=1), weighted


def max_voting_predict(images, models_dict):
    probs = _all_probs(images, models_dict)
    all_preds = [torch.argmax(p, dim=1) for p in probs]
    votes = torch.mode(torch.stack(all_preds), dim=0)[0]
    avg_prob = torch.stack(probs).mean(dim=0)
    return votes, avg_prob
