#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unet_mamba.config import load_config, save_config
from unet_mamba.data import build_loaders
from unet_mamba.engine import load_checkpoint, train_model
from unet_mamba.evaluation import evaluate_model
from unet_mamba.losses import SegmentationLoss
from unet_mamba.models import build_model, count_parameters
from unet_mamba.reproducibility import environment_report, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed, bool(cfg["experiment"].get("deterministic", True)))
    run_dir = Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "resolved_config.yaml")
    environment_report(run_dir / "environment.json")
    loaders = build_loaders(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(device)
    print(f"model={cfg['model']['name']} parameters={count_parameters(model):,} device={device}")
    criterion = SegmentationLoss(cfg["loss"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=float(cfg["training"].get("scheduler_factor", 0.5)),
        patience=int(cfg["training"].get("scheduler_patience", 10)),
    )
    checkpoint = train_model(model, loaders, criterion, optimizer, scheduler, device, cfg, run_dir)
    load_checkpoint(model, checkpoint, device)
    _, summary = evaluate_model(model, loaders["test"], device, cfg, run_dir / "test")
    print(summary["overall"])


if __name__ == "__main__":
    main()

