#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unet_mamba.data import validate_patient_independence


def split_once(frame: pd.DataFrame, seed: int, train_fraction: float, val_fraction: float):
    groups = frame["patient_id"].astype(str)
    outer = GroupShuffleSplit(n_splits=1, train_size=train_fraction, random_state=seed)
    train_index, remainder_index = next(outer.split(frame, groups=groups))
    train = frame.iloc[train_index].copy()
    remainder = frame.iloc[remainder_index].copy()
    relative_val = val_fraction / (1.0 - train_fraction)
    inner = GroupShuffleSplit(n_splits=1, train_size=relative_val, random_state=seed + 10000)
    val_rel, test_rel = next(inner.split(remainder, groups=remainder["patient_id"].astype(str)))
    train["split"] = "train"
    val = remainder.iloc[val_rel].copy(); val["split"] = "val"
    test = remainder.iloc[test_rel].copy(); test["split"] = "test"
    result = pd.concat([train, val, test], ignore_index=True).sort_values("sample_id")
    validate_patient_independence(result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Create repeated patient-independent splits")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    args = parser.parse_args()
    frame = pd.read_csv(args.manifest, dtype={"patient_id": str})
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seed in args.seeds:
        split = split_once(frame, seed, args.train_fraction, args.val_fraction)
        path = output_dir / f"split_seed_{seed}.csv"
        split.to_csv(path, index=False)
        for partition, group in split.groupby("split"):
            summaries.append({
                "seed": seed, "split": partition, "images": len(group),
                "patients": group.patient_id.nunique(),
                "upper": int((group.eyelid.str.upper() == "UPPER").sum()),
                "lower": int((group.eyelid.str.upper() == "LOWER").sum()),
            })
    pd.DataFrame(summaries).to_csv(output_dir / "split_summary.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()

