"""Export Detectron2-style model outputs to instance and semantic prediction JSON.

This module can be imported into the inference script, or called with a saved
Python/Detectron2 output list:
python export_predictions.py --input outputs.pt \
  --instance-output coco_instances_results.json \
  --semantic-output sem_seg_predictions.json --threshold 0.1
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from label_utils import encode_binary_mask, semantic_json_records, write_json


def to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def export_instance_outputs(outputs: list[dict]) -> list[dict]:
    """Convert instance outputs to the uploaded coco_instances_results.json schema."""
    results = []
    for output in outputs:
        image_id = output["image_id"]
        instances = output["instances"]
        if hasattr(instances, "to"):
            instances = instances.to("cpu")
        classes = to_numpy(instances.pred_classes).astype(int)
        scores = to_numpy(instances.scores).astype(float)
        boxes_object = instances.pred_boxes
        boxes = to_numpy(boxes_object.tensor if hasattr(boxes_object, "tensor") else boxes_object)
        masks = to_numpy(instances.pred_masks)
        for index in range(len(classes)):
            x1, y1, x2, y2 = [float(value) for value in boxes[index]]
            results.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(classes[index]),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(scores[index]),
                    "segmentation": encode_binary_mask(masks[index] > 0),
                }
            )
    return results


def export_semantic_outputs(outputs: list[dict], threshold: float = 0.1, argmax: bool = False) -> list[dict]:
    """Convert binary logits/class maps to the uploaded semantic JSON schema."""
    results = []
    for output in outputs:
        semantic = to_numpy(output["sem_seg"])
        if argmax:
            if semantic.ndim != 3:
                raise ValueError("--argmax expects semantic logits with shape [classes,H,W]")
            semantic_map = np.argmax(semantic, axis=0).astype(np.uint8)
        else:
            semantic_map = (np.squeeze(semantic) >= threshold).astype(np.uint8)
        if semantic_map.ndim != 2:
            raise ValueError(f"Expected a two-dimensional semantic map, got {semantic_map.shape}")
        results.extend(semantic_json_records(semantic_map, output["file_name"]))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Saved Detectron2-style output list, e.g. outputs.pt")
    parser.add_argument("--instance-output", default=None)
    parser.add_argument("--semantic-output", default=None)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--argmax", action="store_true", help="Use class-wise argmax instead of binary thresholding")
    args = parser.parse_args()
    if not args.instance_output and not args.semantic_output:
        raise ValueError("Specify at least one output JSON path")

    outputs = torch.load(args.input, map_location="cpu", weights_only=False)
    if args.instance_output:
        instance_results = export_instance_outputs(outputs)
        write_json(args.instance_output, instance_results)
        print(f"Instance predictions: {len(instance_results)} -> {args.instance_output}")
    if args.semantic_output:
        semantic_results = export_semantic_outputs(outputs, args.threshold, args.argmax)
        write_json(args.semantic_output, semantic_results)
        print(f"Semantic records: {len(semantic_results)} -> {args.semantic_output}")


if __name__ == "__main__":
    main()
