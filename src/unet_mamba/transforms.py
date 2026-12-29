from __future__ import annotations

import random

import torchvision.transforms.functional as TF
from PIL import Image


class SegmentationTransform:
    def __init__(self, size: tuple[int, int], resize_mode: str, augment: bool):
        self.size = tuple(size)
        self.resize_mode = resize_mode
        self.augment = augment

    def _resize(self, image: Image.Image, mask: Image.Image, roi: Image.Image | None):
        if self.resize_mode == "direct_resize":
            image = TF.resize(image, self.size, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.resize(mask, self.size, interpolation=TF.InterpolationMode.NEAREST)
            valid = Image.new("L", (self.size[1], self.size[0]), 255)
            eyelid = (TF.resize(roi, self.size, interpolation=TF.InterpolationMode.NEAREST)
                      if roi is not None else valid.copy())
            return image, mask, valid, eyelid
        if self.resize_mode != "letterbox":
            raise ValueError(f"Unknown resize mode: {self.resize_mode}")

        target_h, target_w = self.size
        width, height = image.size
        scale = min(target_w / width, target_h / height)
        new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
        image = TF.resize(image, [new_h, new_w], interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [new_h, new_w], interpolation=TF.InterpolationMode.NEAREST)
        valid = Image.new("L", (new_w, new_h), 255)
        eyelid = (TF.resize(roi, [new_h, new_w], interpolation=TF.InterpolationMode.NEAREST)
                  if roi is not None else valid.copy())
        pad_left = (target_w - new_w) // 2
        pad_top = (target_h - new_h) // 2
        padding = [pad_left, pad_top, target_w - new_w - pad_left, target_h - new_h - pad_top]
        image = TF.pad(image, padding, fill=0)
        mask = TF.pad(mask, padding, fill=0)
        valid = TF.pad(valid, padding, fill=0)
        eyelid = TF.pad(eyelid, padding, fill=0)
        return image, mask, valid, eyelid

    def __call__(self, image: Image.Image, mask: Image.Image, roi: Image.Image | None = None):
        if self.augment:
            if random.random() < 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
                roi = TF.hflip(roi) if roi is not None else None
            # Vertical flips are intentionally omitted because they swap anatomical orientation.
            angle = random.uniform(-15.0, 15.0)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
            mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
            roi = (TF.rotate(roi, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
                   if roi is not None else None)
            image = TF.adjust_brightness(image, random.uniform(0.8, 1.2))
            image = TF.adjust_contrast(image, random.uniform(0.8, 1.2))

        image, mask, valid, eyelid = self._resize(image, mask, roi)
        image = TF.to_tensor(image)
        mask = (TF.to_tensor(mask) >= 0.5).float()
        valid = (TF.to_tensor(valid) >= 0.5).float()
        eyelid = (TF.to_tensor(eyelid) >= 0.5).float()
        return image, mask, valid, eyelid
