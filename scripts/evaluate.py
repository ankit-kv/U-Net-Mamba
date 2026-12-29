#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unet_mamba.config import load_config
from unet_mamba.data import build_loaders
from unet_mamba.engine import load_checkpoint
from unet_mamba.evaluation import evaluate_model
from unet_mamba.models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(device)
    load_checkpoint(model, args.checkpoint, device)
    _, summary = evaluate_model(model, build_loaders(cfg)["test"], device, cfg, args.output_dir)
    print(summary)


if __name__ == "__main__":
    main()
