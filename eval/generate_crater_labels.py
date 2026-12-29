"""Generate inscribed-circle crater instances and semantic labels from COCO boxes.

The input is a COCO-style JSON containing images and box annotations. The script
writes an instance JSON with polygon or RLE masks and 0/1 semantic PNG files. An optional
semantic RLE JSON can also be generated with --output-semantic-json.
"""

from __future__ import annotations

import argparse

import numpy as np

from label_utils import (
    append_semantic_json,
    coco_skeleton,
    encode_instance_mask,
    inscribed_circle_mask,
    save_semantic_png,
    write_json,
)
from morphology_eval import load_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, help="COCO JSON containing crater detection boxes")
    parser.add_argument("--output-instance-json", required=True)
    parser.add_argument("--output-semantic-dir", required=True, help="Output directory for 0/1 semantic PNG files")
    parser.add_argument("--output-semantic-json", default=None, help="Optional semantic RLE JSON output")
    parser.add_argument(
        "--segmentation-format",
        choices=("polygon", "rle"),
        default="polygon",
        help="Instance segmentation format; polygon matches the existing GT JSON",
    )
    args = parser.parse_args()

    source = load_json(args.input_json)
    output = coco_skeleton(source)
    images = {image["id"]: image for image in output["images"]}
    semantic_maps = {
        image_id: np.zeros((image["height"], image["width"]), dtype=np.uint8)
        for image_id, image in images.items()
    }
    semantic_records = []

    for new_id, annotation in enumerate(source.get("annotations", []), start=1):
        image_id = annotation["image_id"]
        if image_id not in images:
            raise KeyError(f"Unknown image_id {image_id} in annotation {annotation.get('id')}")
        image = images[image_id]
        mask = inscribed_circle_mask(image["height"], image["width"], annotation["bbox"])
        semantic_maps[image_id][mask > 0] = 1
        output["annotations"].append(
            {
                "id": new_id,
                "image_id": image_id,
                "category_id": annotation.get("category_id", output["categories"][0]["id"]),
                "bbox": annotation["bbox"],
                "area": int(mask.sum()),
                "iscrowd": 0,
                "segmentation": encode_instance_mask(mask, args.segmentation_format),
            }
        )

    for image_id, image in images.items():
        semantic_map = semantic_maps[image_id]
        save_semantic_png(semantic_map, args.output_semantic_dir, image["file_name"])
        append_semantic_json(
            semantic_map, image["file_name"], args.output_semantic_json, semantic_records
        )

    write_json(args.output_instance_json, output)
    if args.output_semantic_json:
        write_json(args.output_semantic_json, semantic_records)
    print(f"Images: {len(images)}")
    print(f"Crater instances: {len(output['annotations'])}")
    print(f"Instance JSON: {args.output_instance_json}")
    print(f"Semantic PNG directory: {args.output_semantic_dir}")
    if args.output_semantic_json:
        print(f"Semantic JSON: {args.output_semantic_json}")


if __name__ == "__main__":
    main()
