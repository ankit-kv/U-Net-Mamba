from __future__ import annotations

import re
import random
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import SegmentationTransform


FILENAME_RE = re.compile(
    r"^DMI_(?P<eye>OD|OS)_(?P<eyelid>UPPER|LOWER)_REFLECTED_IR_"
    r"(?P<patient_id>\d+)(?:_(?P<image_index>\d+))?$",
    re.IGNORECASE,
)


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def parse_mgd_filename(filename: str) -> dict[str, str]:
    match = FILENAME_RE.match(Path(filename).stem)
    if match is None:
        raise ValueError(
            f"Unsupported filename '{filename}'. Expected "
            "DMI_OD|OS_UPPER|LOWER_REFLECTED_IR_<PATIENT_ID>.<ext>"
        )
    values = {
        "eye": match.group("eye").upper(),
        "eyelid": match.group("eyelid").upper(),
        "patient_id": match.group("patient_id"),
    }
    if match.group("image_index") is not None:
        values["image_index"] = match.group("image_index")
    return values


def _files_by_stem(directory: Path) -> dict[str, Path]:
    valid = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = {p.stem: p.resolve() for p in directory.iterdir() if p.suffix.lower() in valid}
    if not files:
        raise ValueError(f"No images found in {directory}")
    return files


def create_manifest(
    image_dir: str | Path,
    mask_dir: str | Path,
    eyelid_mask_dir: str | Path | None = None,
) -> pd.DataFrame:
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    images, masks = _files_by_stem(image_dir), _files_by_stem(mask_dir)
    eyelids = _files_by_stem(Path(eyelid_mask_dir)) if eyelid_mask_dir else None
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    if missing_masks or missing_images:
        raise ValueError(
            f"Image/mask pairing failed. Missing masks={missing_masks[:5]}, "
            f"missing images={missing_images[:5]}"
        )
    rows = []
    for stem in sorted(images):
        metadata = parse_mgd_filename(images[stem].name)
        row = {
                "sample_id": stem,
                "image_path": str(images[stem]),
                "mask_path": str(masks[stem]),
                **metadata,
            }
        if eyelids is not None:
            if stem not in eyelids:
                raise ValueError(f"Missing eyelid mask for {stem}")
            row["eyelid_mask_path"] = str(eyelids[stem])
        rows.append(row)
    manifest = pd.DataFrame(rows)
    if manifest["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs found")
    return manifest


def validate_patient_independence(frame: pd.DataFrame) -> None:
    if "split" not in frame:
        raise ValueError("Split CSV must contain a 'split' column")
    overlap = frame.groupby("patient_id")["split"].nunique()
    leaking = overlap[overlap > 1].index.astype(str).tolist()
    if leaking:
        raise ValueError(f"Patient leakage detected for IDs: {leaking[:20]}")
    expected = {"train", "val", "test"}
    observed = set(frame["split"].str.lower())
    if expected - observed:
        raise ValueError(f"Missing partitions: {sorted(expected - observed)}")


def print_split_summary(frame: pd.DataFrame) -> None:
    """Print the actual patient-wise image allocation used by this run."""
    rows = []
    for split in ("train", "val", "test"):
        subset = frame[frame["split"].str.lower() == split]
        rows.append(
            {
                "Split": split,
                "Images": len(subset),
                "Patients": subset["patient_id"].nunique(),
                "Upper": int((subset["eyelid"].str.upper() == "UPPER").sum()),
                "Lower": int((subset["eyelid"].str.upper() == "LOWER").sum()),
            }
        )
    summary = pd.DataFrame(rows)
    total = {
        "Split": "total",
        "Images": int(summary["Images"].sum()),
        "Patients": frame["patient_id"].nunique(),
        "Upper": int(summary["Upper"].sum()),
        "Lower": int(summary["Lower"].sum()),
    }
    summary = pd.concat([summary, pd.DataFrame([total])], ignore_index=True)
    print("\nPatient-independent dataset split used for this run")
    print(summary.to_string(index=False))
    print()


class MGDSegmentationDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        image_size: tuple[int, int],
        resize_mode: str,
        augment: bool,
    ) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.transform = SegmentationTransform(image_size, resize_mode, augment)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        image = Image.open(row.image_path).convert("RGB")
        mask = Image.open(row.mask_path).convert("L")
        roi = None
        if "eyelid_mask_path" in self.frame.columns and pd.notna(row.eyelid_mask_path):
            roi = Image.open(row.eyelid_mask_path).convert("L")
        image, mask, valid, eyelid = self.transform(image, mask, roi)
        return {
            "image": image,
            "mask": mask,
            # Padding is a known background target and must participate in the
            # loss. valid_mask identifies real image pixels only, so full-image
            # segmentation metrics penalize predictions outside the eyelid.
            "loss_mask": torch.ones_like(mask),
            "valid_mask": valid,
            # The ground-truth eyelid annotation is never used for headline
            # Dice/IoU. It is retained only for ROI-dependent morphology.
            "eyelid_mask": eyelid,
            "sample_id": str(row.sample_id),
            "patient_id": str(row.patient_id),
            "eye": str(row.eye),
            "eyelid": str(row.eyelid).upper(),
            "image_path": str(row.image_path),
            "mask_path": str(row.mask_path),
        }


def build_loaders(config: dict) -> dict[str, DataLoader]:
    data_cfg = config["data"]
    frame = pd.read_csv(data_cfg["split_csv"], dtype={"patient_id": str})
    validate_patient_independence(frame)
    print_split_summary(frame)
    loaders = {}
    for split in ("train", "val", "test"):
        subset = frame[frame["split"].str.lower() == split]
        dataset = MGDSegmentationDataset(
            subset,
            tuple(data_cfg["image_size"]),
            data_cfg.get("resize_mode", "letterbox"),
            bool(data_cfg.get("augment", True) and split == "train"),
        )
        generator = torch.Generator().manual_seed(int(config["experiment"]["seed"]))
        loaders[split] = DataLoader(
            dataset,
            batch_size=int(data_cfg["batch_size"]),
            shuffle=split == "train",
            num_workers=int(data_cfg.get("num_workers", 4)),
            pin_memory=bool(data_cfg.get("pin_memory", True)),
            persistent_workers=int(data_cfg.get("num_workers", 4)) > 0,
            generator=generator,
            worker_init_fn=seed_worker,
        )
    return loaders

