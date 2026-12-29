# U-Net-Mamba for Meibomian Gland Segmentation

This PyTorch implementation combines U-Net, Mamba and channel attention for binary segmentation on MGD-1K. The model returns raw logits. The default loss combines Dice, focal and binary cross-entropy terms.

## Setup

Use Python 3.11 and a CUDA GPU. Install PyTorch and torchvision matching requirements.txt first, then install a compatible [Mamba](https://github.com/state-spaces/mamba) build for your PyTorch and CUDA versions.

```bash
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Prepare data and train

### Step 1. Prepare the MGD-1K dataset

Obtain MGD-1K separately and locate the original images, gland labels and optional eyelid labels. Run all commands from the repository root.

### Step 2. Create the manifest

Replace the paths below with your local directories. Omit `--eyelid-mask-dir` if eyelid labels are unavailable.

```bash
python scripts/create_manifest.py --image-dir "/path/to/Original Images" \
  --mask-dir "/path/to/Meibomian Gland Labels" \
  --eyelid-mask-dir "/path/to/Eyelid Labels" --output data/manifest.csv
```

### Step 3. Split the data by patient

Check the patient IDs in `data/manifest.csv` against the dataset metadata. The script keeps each patient's images in a single partition.

```bash
python scripts/create_patient_splits.py --manifest data/manifest.csv --output-dir data/splits --seeds 0
```

### Step 4. Train U-Net-Mamba

The default configuration reads `data/splits/split_seed_0.csv` and saves the best checkpoint to `runs/unet_mamba/seed_0/best.pt`.

```bash
python scripts/train.py --config configs/default.yaml
```

## Evaluate the best checkpoint

```bash
run=runs/unet_mamba/seed_0
python scripts/evaluate.py --config "$run/resolved_config.yaml" \
  --checkpoint "$run/best.pt" --output-dir "$run/evaluation"
```

Keep manifests, predictions and run directories private. They can contain patient identifiers and local paths.

## Citation

If you use this code in your research, please cite [our paper](https://doi.org/10.1007/s11760-026-05887-1).

```bibtex
@article{verma2026unetmamba,
  author  = {Verma, Ankit Kumar and Agrawal, Sakshi and Shanker, Ravi and Gautam, Anjali},
  title   = {{U-Net-mamba}: a resource-efficient {CNN}-vision mamba network to segment meibomian glands from infrared meibography images},
  journal = {Signal, Image and Video Processing},
  year    = {2026},
  volume  = {20},
  number  = {18},
  pages   = {814},
  doi     = {10.1007/s11760-026-05887-1}
}
```

