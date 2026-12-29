import numpy as np
from PIL import Image

from unet_mamba.transforms import SegmentationTransform


def test_letterbox_preserves_aspect_and_marks_padding():
    image = Image.fromarray(np.full((64, 128, 3), 255, dtype=np.uint8))
    mask = Image.fromarray(np.full((64, 128), 255, dtype=np.uint8))
    image_tensor, mask_tensor, valid, eyelid = SegmentationTransform(
        (256, 256), "letterbox", False
    )(image, mask)
    assert image_tensor.shape == (3, 256, 256)
    assert mask_tensor.shape == (1, 256, 256)
    assert valid[:, :60].sum() == 0
    assert valid[:, 64:192].all()
    assert (eyelid == valid).all()


def test_eyelid_roi_does_not_replace_full_image_valid_mask():
    image = Image.fromarray(np.full((32, 64, 3), 255, dtype=np.uint8))
    mask = Image.fromarray(np.zeros((32, 64), dtype=np.uint8))
    roi_array = np.zeros((32, 64), dtype=np.uint8)
    roi_array[8:24, 16:48] = 255
    roi = Image.fromarray(roi_array)

    _, _, valid, eyelid = SegmentationTransform(
        (32, 64), "direct_resize", False
    )(image, mask, roi)

    assert valid.all()
    assert 0 < eyelid.sum() < valid.sum()
