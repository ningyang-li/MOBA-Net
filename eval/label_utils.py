"""Shared label-encoding utilities for MOBA-Net datasets."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util


def encode_binary_mask(mask: np.ndarray) -> dict:
    """Encode a two-dimensional 0/1 mask as JSON-compatible compressed RLE."""
    array = np.asarray(mask, dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional mask, got {array.shape}")
    rle = mask_util.encode(np.array(array[:, :, None], order="F"))[0]
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def binary_mask_to_polygon(mask: np.ndarray) -> list[list[float]]:
    """Convert a binary instance mask to COCO polygon segmentation."""
    array = np.asarray(mask, dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional mask, got {array.shape}")
    contours, _ = cv2.findContours(
        array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            # COCO polygons require at least three vertices. Use the bounding
            # rectangle for one-pixel or two-pixel connected components.
            x, y, width, height = cv2.boundingRect(contour)
            points = np.array(
                [
                    [x, y],
                    [x + width, y],
                    [x + width, y + height],
                    [x, y + height],
                ]
            )
        polygon = [float(value) for point in points for value in point]
        if len(polygon) >= 6:
            polygons.append(polygon)
    if not polygons:
        raise ValueError("Cannot convert an empty mask to a COCO polygon")
    return polygons


def encode_instance_mask(mask: np.ndarray, segmentation_format: str):
    """Encode an instance as polygon (GT-compatible) or compressed RLE."""
    if segmentation_format == "polygon":
        return binary_mask_to_polygon(mask)
    if segmentation_format == "rle":
        return encode_binary_mask(mask)
    raise ValueError(f"Unsupported segmentation format: {segmentation_format}")


def semantic_json_records(semantic_map: np.ndarray, file_name: str) -> list[dict]:
    """Convert a class-index map to the released semantic-prediction JSON schema."""
    records = []
    for label in np.unique(semantic_map):
        records.append(
            {
                "file_name": file_name,
                "category_id": int(label),
                "segmentation": encode_binary_mask(semantic_map == label),
            }
        )
    return records


def coco_skeleton(source: dict) -> dict:
    """Preserve image/category metadata while replacing annotations."""
    return {
        "info": source.get("info", {}),
        "licenses": source.get("licenses", []),
        "categories": source.get("categories", []),
        "images": source.get("images", []),
        "annotations": [],
    }


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def save_semantic_png(semantic_map: np.ndarray, directory: str | Path, file_name: str) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / Path(file_name).name
    Image.fromarray(np.asarray(semantic_map, dtype=np.uint8)).save(output_path)
    return output_path


def load_semantic_png(directory: str | Path, file_name: str) -> np.ndarray:
    path = Path(directory) / Path(file_name).name
    if not path.is_file():
        raise FileNotFoundError(f"Missing semantic label: {path}")
    array = np.asarray(Image.open(path))
    if array.ndim == 3:
        array = array[..., 0]
    return (array > 0).astype(np.uint8)


def inscribed_circle_mask(image_height: int, image_width: int, bbox: list[float]) -> np.ndarray:
    """Generate the inscribed circle of a COCO XYWH box as a binary mask."""
    x, y, width, height = [float(value) for value in bbox]
    if width <= 0 or height <= 0:
        raise ValueError(f"Crater box must have positive width and height: {bbox}")
    center_x = x + width / 2.0
    center_y = y + height / 2.0
    radius = min(width, height) / 2.0

    yy, xx = np.ogrid[:image_height, :image_width]
    mask = (xx + 0.5 - center_x) ** 2 + (yy + 0.5 - center_y) ** 2 <= radius**2
    return mask.astype(np.uint8)


def append_semantic_json(
    semantic_map: np.ndarray,
    file_name: str,
    output_path: str | Path | None,
    collected_records: list[dict],
) -> None:
    if output_path is not None:
        collected_records.extend(semantic_json_records(semantic_map, file_name))
