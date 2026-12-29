import numpy as np

from unet_mamba.metrics import binary_metrics, morphology_features


def test_perfect_segmentation_metrics():
    target = np.zeros((32, 32), dtype=np.uint8)
    target[8:24, 12:20] = 1
    metrics = binary_metrics(target.astype(float), target)
    assert metrics["dice"] > 0.999
    assert metrics["boundary_f1"] > 0.999
    assert metrics["hd95_px"] == 0.0
    assert metrics["gland_detection_f1"] > 0.999


def test_morphology_area_and_dropout_are_complements():
    mask = np.zeros((10, 10), dtype=np.uint8); mask[:5] = 1
    features = morphology_features(mask)
    assert abs(features["gland_area_ratio"] - 0.5) < 1e-6
    assert abs(features["gland_dropout_ratio"] - 0.5) < 1e-6

