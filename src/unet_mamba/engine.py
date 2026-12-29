from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

def _epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=True):
    training = optimizer is not None
    model.train(training)
    total_loss, sample_count = 0.0, 0
    metric_sums = {
        "dice": 0.0,
        "iou": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "specificity": 0.0,
    }
    start = time.perf_counter()
    context = torch.enable_grad if training else torch.no_grad
    with context():
        progress = tqdm(loader, desc="train" if training else "val", leave=False)
        for batch in progress:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            valid = batch["valid_mask"].to(device, non_blocking=True)
            loss_mask = batch.get("loss_mask", batch["valid_mask"]).to(
                device, non_blocking=True
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, masks, loss_mask)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += float(loss.item()) * images.size(0)
            with torch.no_grad():
                prediction = (torch.sigmoid(logits) >= 0.5).float() * valid
                target = masks * valid
                dims = tuple(range(1, target.ndim))
                tp = (prediction * target).sum(dims)
                fp = (prediction * (1.0 - target) * valid).sum(dims)
                fn = ((1.0 - prediction) * target * valid).sum(dims)
                tn = ((1.0 - prediction) * (1.0 - target) * valid).sum(dims)
                eps = 1e-7
                batch_metrics = {
                    "dice": (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps),
                    "iou": (tp + eps) / (tp + fp + fn + eps),
                    "precision": (tp + eps) / (tp + fp + eps),
                    "recall": (tp + eps) / (tp + fn + eps),
                    "specificity": (tn + eps) / (tn + fp + eps),
                }
                for name, values in batch_metrics.items():
                    metric_sums[name] += float(values.sum().item())
            sample_count += images.size(0)
            progress.set_postfix(
                loss=f"{total_loss / max(1, sample_count):.4f}",
                dice=f"{metric_sums['dice'] / max(1, sample_count):.4f}",
                iou=f"{metric_sums['iou'] / max(1, sample_count):.4f}",
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    duration = time.perf_counter() - start
    metrics = {
        name: value / max(1, sample_count) for name, value in metric_sums.items()
    }
    return total_loss / max(1, sample_count), metrics, duration


def train_model(model, loaders, criterion, optimizer, scheduler, device, config, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "epochs.csv"
    epochs = int(config["training"]["epochs"])
    patience = int(config["training"].get("early_stopping_patience", epochs))
    amp = bool(config["training"].get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    best_dice, stale = -np.inf, 0
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        metric_names = ["dice", "iou", "precision", "recall", "specificity"]
        fieldnames = ["epoch", "learning_rate", "train_loss"]
        fieldnames += [f"train_{name}" for name in metric_names]
        fieldnames += ["val_loss"] + [f"val_{name}" for name in metric_names]
        fieldnames += ["seconds"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            train_loss, train_metrics, seconds = _epoch(
                model, loaders["train"], criterion, device, optimizer, scaler, amp
            )
            val_loss, val_metrics, _ = _epoch(
                model, loaders["val"], criterion, device, amp=amp
            )
            val_dice = val_metrics["dice"]
            learning_rate = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "seconds": seconds,
            }
            row.update({f"train_{name}": train_metrics[name] for name in metric_names})
            row.update({f"val_{name}": val_metrics[name] for name in metric_names})
            writer.writerow(row)
            handle.flush()
            print(
                f"Epoch {epoch:03d}/{epochs} | LR {learning_rate:.2e} | "
                f"Train: loss={train_loss:.4f}, dice={train_metrics['dice']:.4f}, "
                f"iou={train_metrics['iou']:.4f}, precision={train_metrics['precision']:.4f}, "
                f"recall={train_metrics['recall']:.4f}, specificity={train_metrics['specificity']:.4f} | "
                f"Val: loss={val_loss:.4f}, dice={val_metrics['dice']:.4f}, "
                f"iou={val_metrics['iou']:.4f}, precision={val_metrics['precision']:.4f}, "
                f"recall={val_metrics['recall']:.4f}, specificity={val_metrics['specificity']:.4f} | "
                f"time={seconds:.1f}s"
            )
            if scheduler is not None:
                scheduler.step(val_loss)
            state = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "scaler": scaler.state_dict(),
                "best_val_dice": max(best_dice, val_dice),
                "config": config,
            }
            torch.save(state, output_dir / "last.pt")
            if val_dice > best_dice:
                best_dice, stale = val_dice, 0
                torch.save(state, output_dir / "best.pt")
            else:
                stale += 1
            if stale >= patience:
                break
    return output_dir / "best.pt"


def load_checkpoint(model, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    return checkpoint
