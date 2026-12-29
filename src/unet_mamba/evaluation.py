from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from .metrics import binary_metrics, morphology_errors


@torch.inference_mode()
def evaluate_model(model, loader, device, config: dict, output_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    output_dir = Path(output_dir)
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(config["data"].get("threshold", 0.5))
    tolerance = float(config["evaluation"].get("surface_tolerance_px", 2.0))
    save_predictions = bool(config["evaluation"].get("save_predictions", True))
    compute_morphology = bool(config["evaluation"].get("compute_morphology", True))
    rows = []
    model.eval()
    for batch in tqdm(loader, desc="evaluate", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        probabilities = torch.sigmoid(model(images)).cpu().numpy()
        masks = batch["mask"].numpy()
        valid_masks = batch["valid_mask"].numpy()
        eyelid_masks = batch.get("eyelid_mask", batch["valid_mask"]).numpy()
        for index in range(images.shape[0]):
            probability = probabilities[index, 0]
            target = masks[index, 0]
            valid = valid_masks[index, 0]
            eyelid = eyelid_masks[index, 0]
            # Remove only artificial letterbox padding. Predictions outside
            # the eyelid remain and are penalized by full-image metrics.
            probability = probability * (valid >= 0.5)
            row = {
                "sample_id": batch["sample_id"][index],
                "patient_id": batch["patient_id"][index],
                "eye": batch["eye"][index],
                "eyelid": batch["eyelid"][index],
                **binary_metrics(probability, target, valid, threshold, tolerance),
            }
            if compute_morphology:
                morphology_roi = (valid >= 0.5) & (eyelid >= 0.5)
                row.update(
                    morphology_errors(
                        probability >= threshold,
                        target >= 0.5,
                        morphology_roi,
                    )
                )
            rows.append(row)
            if save_predictions:
                prediction = (((probability >= threshold) & (valid >= 0.5)) * 255).astype(np.uint8)
                Image.fromarray(prediction).save(prediction_dir / f"{row['sample_id']}.png")

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "per_image_metrics.csv", index=False)
    metric_columns = [
        column for column in frame.select_dtypes(include=[np.number]).columns
        if not column.startswith("pred_") and not column.startswith("target_")
    ]
    per_patient = frame.groupby("patient_id", as_index=False)[metric_columns].mean()
    patient_metadata = frame.groupby("patient_id", as_index=False).agg(
        n_images=("sample_id", "size"),
        eyelids=("eyelid", lambda values: "+".join(sorted(set(values)))),
    )
    per_patient = patient_metadata.merge(per_patient, on="patient_id")
    per_patient.to_csv(output_dir / "per_patient_metrics.csv", index=False)
    summary = {
        "n_images": int(len(frame)),
        "n_patients": int(frame.patient_id.nunique()),
        "overall": {column: float(frame[column].mean()) for column in metric_columns},
        "patient_macro_average": {column: float(per_patient[column].mean()) for column in metric_columns},
        "eyelid": {},
    }
    subgroup_rows = []
    for eyelid, group in frame.groupby("eyelid"):
        values = {column: float(group[column].mean()) for column in metric_columns}
        values.update(eyelid=eyelid, n_images=len(group), n_patients=group.patient_id.nunique())
        summary["eyelid"][eyelid] = values
        subgroup_rows.append(values)
    pd.DataFrame(subgroup_rows).to_csv(output_dir / "eyelid_summary.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return frame, summary

