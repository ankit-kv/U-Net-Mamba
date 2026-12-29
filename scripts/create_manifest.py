#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unet_mamba.data import create_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument("--eyelid-mask-dir")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frame = create_manifest(args.image_dir, args.mask_dir, args.eyelid_mask_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Saved {len(frame)} paired images from {frame.patient_id.nunique()} patients to {output}")
    print(frame.groupby(["eyelid", "eye"]).size().to_string())


if __name__ == "__main__":
    main()

