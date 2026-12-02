#!/usr/bin/env python3
"""Triangle-area-weighted part mIoU helpers (imported by eval_parts_gt_k.py)."""

from __future__ import annotations

import numpy as np


def _area_weighted_part_miou(
    pred_ins: np.ndarray,
    gt_ins: np.ndarray,
    face_areas: np.ndarray,
) -> float:
    """Per-GT-part best IoU, weighted by triangle surface area."""
    pred = np.asarray(pred_ins).reshape(-1)
    gt = np.asarray(gt_ins).reshape(-1)
    weights = np.asarray(face_areas, dtype=np.float64).reshape(-1)
    if pred.shape != gt.shape or gt.shape != weights.shape:
        raise ValueError(
            f"label/area shape mismatch: pred={pred.shape}, gt={gt.shape}, "
            f"areas={weights.shape}"
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("face areas must be finite and non-negative")

    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids != -1]
    if not len(gt_ids):
        return -1.0
    pred_ids = np.unique(pred)
    pred_ids = pred_ids[pred_ids != -1]
    if not len(pred_ids):
        return 0.0

    gt_valid = gt != -1
    pred_valid = pred != -1
    gt_index = np.searchsorted(gt_ids, gt[gt_valid])
    pred_index = np.searchsorted(pred_ids, pred[pred_valid])
    gt_area = np.bincount(
        gt_index, weights=weights[gt_valid], minlength=len(gt_ids)
    )
    pred_area = np.bincount(
        pred_index, weights=weights[pred_valid], minlength=len(pred_ids)
    )

    joint_valid = gt_valid & pred_valid
    joint_gt = np.searchsorted(gt_ids, gt[joint_valid])
    joint_pred = np.searchsorted(pred_ids, pred[joint_valid])
    intersection = np.bincount(
        joint_gt * len(pred_ids) + joint_pred,
        weights=weights[joint_valid],
        minlength=len(gt_ids) * len(pred_ids),
    ).reshape(len(gt_ids), len(pred_ids))
    union = gt_area[:, None] + pred_area[None, :] - intersection
    iou = (
        np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection, dtype=np.float64),
            where=union > 0,
        )
        * 100.0
    )
    return float(iou.max(axis=1).mean())


def _triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = np.asarray(vertices, dtype=np.float64)[np.asarray(faces)]
    areas = (
        np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=1,
        )
        * 0.5
    )
    if not np.any(areas > 0):
        raise ValueError("mesh has no positive-area triangles")
    return areas
