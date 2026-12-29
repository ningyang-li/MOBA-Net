"""Generate lineament instances and boxes from binary semantic PNG labels.

Each connected foreground component becomes one COCO instance. The script writes
an instance JSON with polygon or RLE masks and normalized 0/1 semantic PNG files. An
optional semantic RLE JSON can also be generated with --output-semantic-json.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from label_utils import (
    append_semantic_json,
    coco_skeleton,
    encode_instance_mask,
    load_semantic_png,
    save_semantic_png,
    write_json,
)
from morphology_eval import load_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, help="COCO JSON containing images/categories metadata")
    parser.add_argument("--semantic-input-dir", required=True, help="Directory containing source semantic PNG files")
    parser.add_argument("--output-instance-json", required=True)
    parser.add_argument("--output-semantic-dir", required=True, help="Output directory for normalized 0/1 semantic PNG files")
    parser.add_argument("--output-semantic-json", default=None, help="Optional semantic RLE JSON output")
    parser.add_argument(
        "--segmentation-format",
        choices=("polygon", "rle"),
        default="polygon",
        help="Instance segmentation format; polygon matches the existing GT JSON",
    )
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=8)
    parser.add_argument("--min-area", type=int, default=1, help="Minimum connected-component area in pixels")
    args = parser.parse_args()

    source = load_json(args.input_json)
    output = coco_skeleton(source)
    if len(output["categories"]) != 1:
        raise ValueError("Expected exactly one lineament foreground category")
    category_id = output["categories"][0]["id"]
    semantic_records = []
    next_annotation_id = 1

    for image in output["images"]:
        semantic_map = load_semantic_png(args.semantic_input_dir, image["file_name"])
        if semantic_map.shape != (image["height"], image["width"]):
            raise ValueError(f"Semantic/image shape mismatch for {image['file_name']}")

        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            semantic_map, connectivity=args.connectivity
        )
        for component in range(1, component_count):
            x, y, width, height, area = [int(value) for value in stats[component]]
            if area < args.min_area:
                continue
            component_mask = (labels == component).astype(np.uint8)
            output["annotations"].append(
                {
                    "id": next_annotation_id,
                    "image_id": image["id"],
                    "category_id": category_id,
                    "bbox": [x, y, width, height],
                    "area": area,
                    "iscrowd": 0,
                    "segmentation": encode_instance_mask(component_mask, args.segmentation_format),
                }
            )
            next_annotation_id += 1

        save_semantic_png(semantic_map, args.output_semantic_dir, image["file_name"])
        append_semantic_json(
            semantic_map, image["file_name"], args.output_semantic_json, semantic_records
        )

    write_json(args.output_instance_json, output)
    if args.output_semantic_json:
        write_json(args.output_semantic_json, semantic_records)
    print(f"Images: {len(output['images'])}")
    print(f"Lineament instances: {len(output['annotations'])}")
    print(f"Instance JSON: {args.output_instance_json}")
    print(f"Semantic PNG directory: {args.output_semantic_dir}")
    if args.output_semantic_json:
        print(f"Semantic JSON: {args.output_semantic_json}")


if __name__ == "__main__":
    main()
