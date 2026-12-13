"""
SECTION — TRAINING PROTOCOL (Phase 6)
========================================
Fair, comparable protocol for every architecture: same optimizer family,
same scheduler, same early-stopping rule, same checkpointing rule.

CHANGE FROM THE ORIGINAL SCRIPT: early stopping and "best checkpoint" now key
off MACRO-F1 (config.SELECTION_METRIC), not weighted-F1. This is a deliberate,
disclosed behavioural change required by Phase 6 ("Primary model-selection
metric: MACRO-F1. Do NOT select the best model solely by accuracy [or,
implicitly, by a class-frequency-weighted metric that can hide minority-class
failure]."). Everything else about the loop (Adam over trainable params only,
ReduceLROnPlateau, F1-based patience) is preserved.
"""
import copy
import os
import random
import time

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import torch
import torch.optim as optim

from xray.config import (
    DEVICE, EPOCHS, GRAD_ACCUM_STEPS, LEARNING_RATE, MIN_DELTA, PATIENCE,
    LR_SCHEDULE, USE_AMP, WEIGHT_DECAY,
)


class EarlyStopping:
    def __init__(self, patience=PATIENCE, min_delta=MIN_DELTA):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif score < (self.best_score + self.min_delta):
            self.counter += 1
            print(f"  EarlyStopping Counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


# ---------------------------------------------------------------------------
# Periodic resume state (default: at most once per hour, at an epoch boundary).
# A restart/crash then loses at most ~1 hour of one model instead of the whole
# model. Written atomically (tmp file + os.replace) so a power loss mid-write
# can never corrupt the previous resume file. Disable resuming with
# THESIS_NO_RESUME=1; change the cadence with THESIS_RESUME_INTERVAL_SEC.
# ---------------------------------------------------------------------------
def _resume_interval_sec() -> float:
    try:
        return float(os.environ.get("THESIS_RESUME_INTERVAL_SEC", "3600"))
    except ValueError:
        return 3600.0


def _save_resume_state(path, **state):
    import numpy as np

    state["rng"] = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def _restore_rng(rng):
    import numpy as np

    try:
        torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in rng["cuda"]])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
    except Exception as e:  # RNG restore is best-effort; weights/optimizer state matter more
        print(f"  [resume] could not restore RNG state ({type(e).__name__}); continuing")


def _quick_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, macro_precision, macro_recall, macro_f1


@torch.no_grad()
def collect_logits(model, loader, device=DEVICE):
    """Raw (pre-softmax) outputs — needed for temperature scaling (Stage 7),
    which must fit on logits, not already-softmaxed probabilities."""
    import numpy as np

    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        all_logits.extend(outputs.cpu().numpy())
        all_labels.extend(labels.numpy())
    return np.array(all_logits), np.array(all_labels)


@torch.no_grad()
def predict_dataset(model, loader, device=DEVICE):
    """Run a trained model over a full DataLoader and collect (y_true,
    y_pred, y_prob) as numpy arrays. Shared by the Stage 2 ablation and error
    analysis pipelines so neither reimplements this loop separately."""
    import numpy as np

    model.eval()
    all_true, all_pred, all_prob = [], [], []
    for images, labels in loader:
        images = images.to(device)
        probs = torch.softmax(model(images), dim=1)
        all_pred.extend(torch.argmax(probs, dim=1).cpu().numpy())
        all_prob.extend(probs.cpu().numpy())
        all_true.extend(labels.numpy())
    return np.array(all_true), np.array(all_pred), np.array(all_prob)


@torch.no_grad()
def validate_model(model, loader, criterion, device=DEVICE):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    val_loss = running_loss / len(loader)
    acc, macro_precision, macro_recall, macro_f1 = _quick_metrics(all_labels, all_preds)
    return val_loss, acc, macro_precision, macro_recall, macro_f1


def train_model(model, model_name, train_loader, val_loader, criterion,
                 checkpoint_path, device=DEVICE, epochs=EPOCHS):
    model = model.to(device)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )
    if LR_SCHEDULE == "cosine":
        # tunable alternative (default stays ReduceLROnPlateau, the original protocol)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=LEARNING_RATE * 0.01)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=2, factor=0.5
        )
    early_stopping = EarlyStopping()
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    best_val_macro_f1 = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    history = {
        "train_loss": [], "val_loss": [],
        "val_acc": [], "val_macro_f1": [],
    }

    resume_path = checkpoint_path + ".resume.pt"
    start_epoch = 0
    last_save = time.time()
    if os.path.exists(resume_path) and not os.environ.get("THESIS_NO_RESUME"):
        try:
            st = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
            es = st["early_stopping"]
            early_stopping.counter, early_stopping.best_score = es["counter"], es["best_score"]
            early_stopping.early_stop = es["early_stop"]
            best_val_macro_f1, best_weights = st["best_val_macro_f1"], st["best_weights"]
            history, start_epoch = st["history"], st["epoch"]
            _restore_rng(st["rng"])
            print(f"  [resume] {model_name}: resuming from epoch {start_epoch + 1} "
                  f"(best Macro-F1 so far {best_val_macro_f1:.4f})")
        except Exception as e:
            print(f"  [resume] {model_name}: resume file unusable ({type(e).__name__}: {e}) - training from scratch")
            start_epoch = 0

    print(f"\n{'=' * 60}")
    print(f"  Model: {model_name}")
    print(f"  GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'N/A (CPU)'}")
    print(f"  CUDA: {device.type == 'cuda'}")
    if device.type == "cuda":
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB total, "
              f"{torch.cuda.memory_allocated(0) / (1024 ** 3):.2f} GB allocated")
    print(f"{'=' * 60}")

    for epoch in range(start_epoch, epochs):
        if early_stopping.early_stop:
            break
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            with torch.autocast(device_type=device.type, enabled=USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels) / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()

            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * GRAD_ACCUM_STEPS

        # Flush a trailing partial accumulation group (only matters when
        # GRAD_ACCUM_STEPS > 1 and len(train_loader) isn't a multiple of it —
        # with the default GRAD_ACCUM_STEPS=1 this is a no-op every epoch).
        if len(train_loader) % GRAD_ACCUM_STEPS != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        train_loss = running_loss / len(train_loader)

        val_loss, val_acc, val_prec, val_rec, val_macro_f1 = validate_model(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_macro_f1)

        print(
            f"  Epoch: {epoch + 1}/{epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Macro-F1: {val_macro_f1:.4f} | "
            f"Best Macro-F1: {max(best_val_macro_f1, val_macro_f1):.4f}"
        )

        if LR_SCHEDULE == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_macro_f1)

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, checkpoint_path)
            print(f"  Checkpoint: saved (val Macro-F1: {val_macro_f1:.4f}) -> {checkpoint_path}")

        early_stopping(val_macro_f1)
        if early_stopping.early_stop:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

        if time.time() - last_save >= _resume_interval_sec():
            _save_resume_state(
                resume_path, model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                early_stopping={"counter": early_stopping.counter, "best_score": early_stopping.best_score,
                                "early_stop": early_stopping.early_stop},
                best_val_macro_f1=best_val_macro_f1, best_weights=best_weights,
                history=history, epoch=epoch + 1,
            )
            last_save = time.time()
            print(f"  [resume] state saved after epoch {epoch + 1} -> {resume_path}")

    model.load_state_dict(best_weights)
    if os.path.exists(resume_path):
        os.remove(resume_path)  # model finished; the .done.json marker (caller) takes over
    print(f"\n  {model_name} complete. Best Macro-F1: {best_val_macro_f1:.4f}")
    return model, history
