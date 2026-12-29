from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize


EPS = 1e-7


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    return np.logical_xor(mask, ndimage.binary_erosion(mask))


def surface_distances(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sa, sb = _surface(a), _surface(b)
    if not sa.any() and not sb.any():
        return np.array([0.0]), np.array([0.0])
    if not sa.any() or not sb.any():
        diagonal = math.hypot(*a.shape)
        return np.array([diagonal]), np.array([diagonal])
    distance_to_b = ndimage.distance_transform_edt(~sb)
    distance_to_a = ndimage.distance_transform_edt(~sa)
    return distance_to_b[sa], distance_to_a[sb]


def binary_metrics(
    probability: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray | None = None,
    threshold: float = 0.5,
    surface_tolerance: float = 2.0,
) -> dict[str, float]:
    pred = probability >= threshold
    target = target >= 0.5
    valid = np.ones_like(target, dtype=bool) if valid is None else valid >= 0.5
    pred, target = pred & valid, target & valid
    tp = np.logical_and(pred, target).sum()
    tn = np.logical_and(~pred, ~target & valid).sum()
    fp = np.logical_and(pred, ~target & valid).sum()
    fn = np.logical_and(~pred & valid, target).sum()
    dice = (2 * tp + EPS) / (2 * tp + fp + fn + EPS)
    iou = (tp + EPS) / (tp + fp + fn + EPS)
    precision = (tp + EPS) / (tp + fp + EPS)
    recall = (tp + EPS) / (tp + fn + EPS)
    specificity = (tn + EPS) / (tn + fp + EPS)
    distances_ab, distances_ba = surface_distances(pred, target)
    all_distances = np.concatenate([distances_ab, distances_ba])
    hd95 = float(np.percentile(all_distances, 95))
    assd = float((distances_ab.mean() + distances_ba.mean()) / 2)
    boundary_f1 = (
        2
        * (distances_ab <= surface_tolerance).mean()
        * (distances_ba <= surface_tolerance).mean()
        / (
            (distances_ab <= surface_tolerance).mean()
            + (distances_ba <= surface_tolerance).mean()
            + EPS
        )
    )
    nsd = float(
        ((distances_ab <= surface_tolerance).sum() + (distances_ba <= surface_tolerance).sum())
        / (len(distances_ab) + len(distances_ba) + EPS)
    )
    skeleton_pred, skeleton_target = skeletonize(pred), skeletonize(target)
    cldice = (
        2
        * ((skeleton_pred & target).sum() / (skeleton_pred.sum() + EPS))
        * ((skeleton_target & pred).sum() / (skeleton_target.sum() + EPS))
        / (
            (skeleton_pred & target).sum() / (skeleton_pred.sum() + EPS)
            + (skeleton_target & pred).sum() / (skeleton_target.sum() + EPS)
            + EPS
        )
    )
    component = component_detection_metrics(pred, target)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall_sensitivity": float(recall),
        "specificity": float(specificity),
        "false_negative_rate": float(1.0 - recall),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn + EPS)),
        "hd95_px": hd95,
        "assd_px": assd,
        "boundary_f1": float(boundary_f1),
        "normalized_surface_dice": nsd,
        "cldice": float(cldice),
        **component,
    }


def component_detection_metrics(pred: np.ndarray, target: np.ndarray, iou_threshold: float = 0.10) -> dict[str, float]:
    pred_labels, n_pred = ndimage.label(pred)
    target_labels, n_target = ndimage.label(target)
    if n_pred == 0 and n_target == 0:
        return {"gland_detection_precision": 1.0, "gland_detection_recall": 1.0, "gland_detection_f1": 1.0}
    if n_pred == 0 or n_target == 0:
        return {"gland_detection_precision": 0.0, "gland_detection_recall": 0.0, "gland_detection_f1": 0.0}
    ious = np.zeros((n_pred, n_target), dtype=float)
    for p in range(1, n_pred + 1):
        p_mask = pred_labels == p
        for t in range(1, n_target + 1):
            t_mask = target_labels == t
            intersection = np.logical_and(p_mask, t_mask).sum()
            union = np.logical_or(p_mask, t_mask).sum()
            ious[p - 1, t - 1] = intersection / (union + EPS)
    rows, cols = linear_sum_assignment(1.0 - ious)
    true_positive = int((ious[rows, cols] >= iou_threshold).sum())
    precision = true_positive / (n_pred + EPS)
    recall = true_positive / (n_target + EPS)
    f1 = 2 * precision * recall / (precision + recall + EPS)
    return {
        "gland_detection_precision": float(precision),
        "gland_detection_recall": float(recall),
        "gland_detection_f1": float(f1),
    }


def morphology_features(mask: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    binary = mask.astype(bool)
    valid = np.ones_like(binary, dtype=bool) if valid is None else valid.astype(bool)
    binary &= valid
    components = label(binary)
    properties = regionprops(components)
    skeleton = skeletonize(binary)
    major_lengths = [float(region.major_axis_length) for region in properties]
    minor_lengths = [float(region.minor_axis_length) for region in properties]
    tortuosities = []
    for region in properties:
        if region.major_axis_length > EPS:
            tortuosities.append(float(region.perimeter / (2.0 * region.major_axis_length + EPS)))
    return {
        "gland_area_ratio": float(binary.sum() / (valid.sum() + EPS)),
        "gland_dropout_ratio": float(1.0 - binary.sum() / (valid.sum() + EPS)),
        "gland_count": float(len(properties)),
        "skeleton_length_px": float(skeleton.sum()),
        "mean_gland_length_px": float(np.mean(major_lengths)) if major_lengths else 0.0,
        "mean_gland_width_px": float(np.mean(minor_lengths)) if minor_lengths else 0.0,
        "mean_tortuosity_proxy": float(np.mean(tortuosities)) if tortuosities else 0.0,
    }


def morphology_errors(pred: np.ndarray, target: np.ndarray, valid=None) -> dict[str, float]:
    predicted = morphology_features(pred, valid)
    reference = morphology_features(target, valid)
    result = {}
    for key in predicted:
        result[f"pred_{key}"] = predicted[key]
        result[f"target_{key}"] = reference[key]
        result[f"abs_error_{key}"] = abs(predicted[key] - reference[key])
    return result
