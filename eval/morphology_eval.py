"""Shared COCO and semantic evaluation utilities for MOBA-Net morphology analyses.

The COCO IoU matching and AP implementation are retained. The COCO ``area``
field is temporarily replaced by the requested geometric variable so that the
existing areaRng mechanism performs diameter-, diagonal-, or morphology-based
stratification without changing IoU matching.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SizeFunction = Callable[[list[float]], float]


@dataclass(frozen=True)
class Interval:
    """A stratification interval with explicit boundary inclusion."""

    name: str
    lower: float
    upper: float
    include_lower: bool = True
    include_upper: bool = True

    def contains(self, value: float) -> bool:
        lower_ok = value >= self.lower if self.include_lower else value > self.lower
        upper_ok = value <= self.upper if self.include_upper else value < self.upper
        return bool(lower_ok and upper_ok)

    def coco_range(self) -> list[float]:
        """Convert to COCOeval's inclusive endpoints using adjacent floats."""
        lower = self.lower if self.include_lower else np.nextafter(self.lower, np.inf)
        upper = self.upper if self.include_upper else np.nextafter(self.upper, -np.inf)
        return [float(lower), float(upper)]

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "lower": self.lower,
            "upper": self.upper,
            "include_lower": self.include_lower,
            "include_upper": self.include_upper,
        }


def all_interval() -> Interval:
    return Interval("all", 0.0, np.inf)


def pixel_scale_intervals() -> list[Interval]:
    """Continuous scale intervals that cover floating-point pixel sizes."""
    return [
        Interval("small", 1.0, 10.0),
        Interval("medium", 10.0, 50.0, include_lower=False),
        Interval("large", 50.0, np.inf, include_lower=False),
    ]


def aspect_ratio_intervals() -> list[Interval]:
    return [
        Interval("[0,1]", 0.0, 1.0),
        Interval("(1,2]", 1.0, 2.0, include_lower=False),
        Interval("(2,+inf)", 2.0, np.inf, include_lower=False),
    ]


def physical_intervals() -> list[Interval]:
    """Physical width/height intervals for LU and LRO-L4, in kilometres."""
    return [
        Interval("[0.1,1]", 0.1, 1.0),
        Interval("(1,5]", 1.0, 5.0, include_lower=False),
        Interval("(5,+inf)", 5.0, np.inf, include_lower=False),
    ]


def crater_diameter_pixels(bbox: list[float]) -> float:
    return float(min(bbox[2], bbox[3]))


def lineament_diagonal_pixels(bbox: list[float]) -> float:
    return float(np.hypot(bbox[2], bbox[3]))


def aspect_ratio(bbox: list[float]) -> float:
    if bbox[3] <= 0:
        raise ValueError(f"GT/prediction box height must be positive: {bbox}")
    return float(bbox[2] / bbox[3])


def physical_width(bbox: list[float], resolution: float) -> float:
    return float(bbox[2] * resolution)


def physical_height(bbox: list[float], resolution: float) -> float:
    return float(bbox[3] * resolution)


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def count_gt_by_interval(
    coco_dict: dict,
    size_fn: SizeFunction,
    intervals: list[Interval],
) -> dict[str, int]:
    annotations = coco_dict.get("annotations", [])
    return {
        interval.name: sum(
            interval.contains(size_fn(annotation["bbox"])) for annotation in annotations
        )
        for interval in intervals
    }


def _prepare_coco_for_variable(
    coco_dict: dict,
    predictions: list[dict],
    size_fn: SizeFunction,
) -> tuple[COCO, COCO]:
    """Create fresh COCO objects whose area fields encode the target variable."""
    gt_data = copy.deepcopy(coco_dict)
    for annotation in gt_data.get("annotations", []):
        annotation["area"] = size_fn(annotation["bbox"])

    prediction_data = copy.deepcopy(predictions)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_data
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(prediction_data)

    # COCO.loadRes recomputes area from bbox/mask. Replace it afterwards.
    for prediction in coco_dt.dataset.get("annotations", []):
        prediction["area"] = size_fn(prediction["bbox"])
    return coco_gt, coco_dt


def _mean_metric(
    coco_eval: COCOeval,
    interval_name: str,
    max_dets: int,
    ap: bool,
    iou_threshold: float | None = None,
) -> float | None:
    """Extract a percentage metric from COCOeval's accumulated tensors."""
    params = coco_eval.params
    area_indices = [i for i, name in enumerate(params.areaRngLbl) if name == interval_name]
    det_indices = [i for i, value in enumerate(params.maxDets) if value == max_dets]
    if not area_indices or not det_indices:
        raise ValueError(f"Unavailable interval/maxDets: {interval_name}/{max_dets}")

    if ap:
        values = coco_eval.eval["precision"]
        if iou_threshold is not None:
            iou_indices = np.where(np.isclose(params.iouThrs, iou_threshold))[0]
            values = values[iou_indices]
        values = values[:, :, :, area_indices, det_indices]
    else:
        values = coco_eval.eval["recall"]
        if iou_threshold is not None:
            iou_indices = np.where(np.isclose(params.iouThrs, iou_threshold))[0]
            values = values[iou_indices]
        values = values[:, :, area_indices, det_indices]

    valid = values[values > -1]
    if valid.size == 0:
        return None
    return float(np.mean(valid) * 100.0)


def evaluate_geometric_variable(
    coco_dict: dict,
    predictions: list[dict],
    size_fn: SizeFunction,
    intervals: list[Interval],
    max_dets: int,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Evaluate bbox and segm AP/AR for every requested geometric interval."""
    output: dict[str, dict[str, dict[str, float | None]]] = {"bbox": {}, "segm": {}}
    for task in ("bbox", "segm"):
        coco_gt, coco_dt = _prepare_coco_for_variable(coco_dict, predictions, size_fn)
        coco_eval = COCOeval(coco_gt, coco_dt, task)
        coco_eval.params.maxDets = [1, 10, int(max_dets)]
        coco_eval.params.areaRng = [interval.coco_range() for interval in intervals]
        coco_eval.params.areaRngLbl = [interval.name for interval in intervals]
        with contextlib.redirect_stdout(io.StringIO()):
            coco_eval.evaluate()
            coco_eval.accumulate()
        for interval in intervals:
            output[task][interval.name] = {
                "AP": _mean_metric(coco_eval, interval.name, max_dets, ap=True),
                "AP50": _mean_metric(coco_eval, interval.name, max_dets, ap=True, iou_threshold=0.50),
                "AP75": _mean_metric(coco_eval, interval.name, max_dets, ap=True, iou_threshold=0.75),
                "AR50": _mean_metric(coco_eval, interval.name, max_dets, ap=False, iou_threshold=0.50),
            }
    return output


def scale_metrics_for_print(
    evaluation: dict[str, dict[str, dict[str, float | None]]],
) -> dict[str, dict[str, float | None]]:
    """Convert overall/scale evaluation to the best_eval_results.txt layout."""
    output = {}
    for task in ("bbox", "segm"):
        interval_names = list(evaluation[task])
        if len(interval_names) != 4 or interval_names[0] != "all":
            raise ValueError("Expected one overall interval followed by three analysis bins")
        _, small_name, medium_name, large_name = interval_names
        overall = evaluation[task]["all"]
        output[task] = {
            "AP": overall["AP"],
            "AP50": overall["AP50"],
            "AP75": overall["AP75"],
            "APs": evaluation[task][small_name]["AP"],
            "APm": evaluation[task][medium_name]["AP"],
            "APl": evaluation[task][large_name]["AP"],
            "AR50": overall["AR50"],
        }
    return output


def paper_metrics_for_print(
    evaluation: dict[str, dict[str, dict[str, float | None]]],
    semantic_metrics: dict[str, float],
    aspect_ratio_bins: bool = False,
) -> dict[str, dict[str, float | None]]:
    """Return the 16 manuscript metrics with variable-specific bin names."""
    scale = scale_metrics_for_print(evaluation)
    bin_names = (
        ("mAP-A01", "mAP-A12", "mAP-A2+")
        if aspect_ratio_bins
        else ("mAP-S", "mAP-M", "mAP-L")
    )
    output = {}
    for source_task in ("bbox", "segm"):
        source = scale[source_task]
        output[source_task] = {
            "AP50": source["AP50"],
            "mAP": source["AP"],
            bin_names[0]: source["APs"],
            bin_names[1]: source["APm"],
            bin_names[2]: source["APl"],
            "AR50": source["AR50"],
        }
    output["sem_seg"] = {
        "mIoU": semantic_metrics["mIoU"],
        "pACC": semantic_metrics["pACC"],
        "Recall": semantic_metrics["mRecall"],
        "Dice": semantic_metrics["mDice"],
    }
    return output


def _mask_to_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    """Boundary extraction used by the released semantic evaluator."""
    if mask.ndim != 2:
        raise ValueError("mask_to_boundary expects a two-dimensional image")
    height, width = mask.shape
    diagonal = np.sqrt(height**2 + width**2)
    dilation = max(1, int(round(dilation_ratio * diagonal)))
    kernel = np.ones((3, 3), dtype=np.uint8)
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(padded, kernel, iterations=dilation)[1:-1, 1:-1]
    return mask - eroded


def _decode_semantic_predictions(records: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for record in records:
        grouped[Path(record["file_name"]).name].append(record)
    return grouped


def evaluate_semantic_segmentation(
    coco_dict: dict,
    semantic_predictions: list[dict],
    semantic_gt_dir: str | Path,
    ignore_label: int | None = None,
    compute_boundary: bool = True,
) -> dict[str, float]:
    """Evaluate binary semantic predictions against 0/1 PNG ground truth."""
    semantic_gt_dir = Path(semantic_gt_dir)
    predictions_by_name = _decode_semantic_predictions(semantic_predictions)
    categories = sorted(coco_dict.get("categories", []), key=lambda item: item["id"])
    if len(categories) != 1:
        raise ValueError("The supplied MOBA-Net analysis expects one foreground category")
    class_names = ["background", categories[0]["name"]]
    num_classes = 2
    ignore_value = num_classes if ignore_label is not None else None
    matrix_size = num_classes + 1 if ignore_label is not None else num_classes
    conf_matrix = np.zeros((matrix_size, matrix_size), dtype=np.int64)
    boundary_conf_matrix = np.zeros_like(conf_matrix)

    for image in coco_dict.get("images", []):
        basename = Path(image["file_name"]).name
        gt_path = semantic_gt_dir / basename
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing semantic GT image: {gt_path}")
        gt = np.asarray(Image.open(gt_path))
        if gt.ndim == 3:
            gt = gt[..., 0]
        gt = (gt > 0).astype(np.int64)
        if ignore_label is not None:
            original_gt = np.asarray(Image.open(gt_path))
            if original_gt.ndim == 3:
                original_gt = original_gt[..., 0]
            gt[original_gt == ignore_label] = ignore_value

        pred = np.zeros((image["height"], image["width"]), dtype=np.int64)
        records = sorted(predictions_by_name.get(basename, []), key=lambda item: item["category_id"])
        for record in records:
            decoded = mask_util.decode(record["segmentation"])
            if decoded.ndim == 3:
                decoded = decoded[..., 0]
            if decoded.shape != pred.shape:
                raise ValueError(f"Prediction shape mismatch for {basename}: {decoded.shape} vs {pred.shape}")
            pred[decoded > 0] = int(record["category_id"])
        if gt.shape != pred.shape:
            raise ValueError(f"GT/prediction shape mismatch for {basename}: {gt.shape} vs {pred.shape}")

        conf_matrix += np.bincount(
            matrix_size * pred.reshape(-1) + gt.reshape(-1),
            minlength=conf_matrix.size,
        ).reshape(conf_matrix.shape)
        if compute_boundary:
            boundary_gt = _mask_to_boundary(gt.astype(np.uint8))
            boundary_pred = _mask_to_boundary(pred.astype(np.uint8))
            boundary_conf_matrix += np.bincount(
                matrix_size * boundary_pred.reshape(-1) + boundary_gt.reshape(-1),
                minlength=boundary_conf_matrix.size,
            ).reshape(boundary_conf_matrix.shape)

    valid_matrix = conf_matrix[:num_classes, :num_classes]
    tp = valid_matrix.diagonal().astype(float)
    pos_gt = valid_matrix.sum(axis=0).astype(float)
    pos_pred = valid_matrix.sum(axis=1).astype(float)
    union = pos_gt + pos_pred - tp
    class_weights = pos_gt / np.sum(pos_gt)

    acc = np.full(num_classes, np.nan, dtype=float)
    iou = np.full(num_classes, np.nan, dtype=float)
    acc_valid = pos_gt > 0
    iou_valid = np.logical_and(acc_valid, union > 0)
    acc[acc_valid] = tp[acc_valid] / pos_gt[acc_valid]
    iou[iou_valid] = tp[iou_valid] / union[iou_valid]

    result: dict[str, float] = {
        "mIoU": float(100 * np.mean(iou[iou_valid])),
        "fwIoU": float(100 * np.sum(iou[iou_valid] * class_weights[iou_valid])),
        "mACC": float(100 * np.mean(acc[acc_valid])),
        "pACC": float(100 * np.sum(tp) / np.sum(pos_gt)),
    }

    boundary_iou = np.full(num_classes, np.nan, dtype=float)
    if compute_boundary:
        valid_boundary = boundary_conf_matrix[:num_classes, :num_classes]
        boundary_tp = valid_boundary.diagonal().astype(float)
        boundary_pos_gt = valid_boundary.sum(axis=0).astype(float)
        boundary_pos_pred = valid_boundary.sum(axis=1).astype(float)
        boundary_union = boundary_pos_gt + boundary_pos_pred - boundary_tp
        boundary_valid = boundary_union > 0
        boundary_iou[boundary_valid] = boundary_tp[boundary_valid] / boundary_union[boundary_valid]

    dice = np.full(num_classes, np.nan, dtype=float)
    recall = np.full(num_classes, np.nan, dtype=float)
    for index in range(num_classes):
        if pos_gt[index] > 0:
            dice[index] = 2.0 * tp[index] / (pos_gt[index] + pos_pred[index] + 1e-7)
            recall[index] = tp[index] / (pos_gt[index] + 1e-7)

    # Keep the same key order as best_eval_results.txt where possible.
    ordered: dict[str, float] = {
        "mIoU": result["mIoU"],
        "fwIoU": result["fwIoU"],
    }
    for index, name in enumerate(class_names):
        ordered[f"IoU-{name}"] = float(100 * iou[index])
        if compute_boundary:
            ordered[f"BoundaryIoU-{name}"] = float(100 * boundary_iou[index])
            ordered[f"min(IoU, B-Iou)-{name}"] = float(100 * min(iou[index], boundary_iou[index]))
    ordered["mACC"] = result["mACC"]
    ordered["pACC"] = result["pACC"]
    for index, name in enumerate(class_names):
        ordered[f"ACC-{name}"] = float(100 * acc[index])
    ordered["mDice"] = float(100 * np.nanmean(dice))
    ordered["mRecall"] = float(100 * np.nanmean(recall))
    for index, name in enumerate(class_names):
        ordered[f"Dice-{name}"] = float(100 * dice[index])
        ordered[f"Recall-{name}"] = float(100 * recall[index])
    return ordered


def print_results(results: dict) -> None:
    """Print the complete best_eval_results.txt-compatible text format."""
    if "segm" in results and "AP50" in results["segm"]:
        print(f"best AP50 (segm) = {results['segm']['AP50']:.4f}")
        print("------------------------------------------------------------")
    print(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=True))