"""Evaluate lineament metrics using a selectable geometric stratification.

Only the 16 metrics reported in the manuscript are printed in the complete
best_eval_results.txt text format. Diagonal, width, and height analyses use
mAP-S/mAP-M/mAP-L. Aspect-ratio analysis uses mAP-A01/mAP-A12/mAP-A2+.
No analysis metadata is added to the output.

Example:
python evaluate_lineament_morphology.py --gt-json instances_sem_test2017.json \
  --instance-predictions coco_instances_results.json \
  --semantic-predictions sem_seg_predictions.json \
  --semantic-gt-dir datasets/LRO-L4/annotations/sem/test2017 \
  --resolution 0.1 --max-dets 47 --variable diagonal

Use --variable aspect_ratio, physical_width, or physical_height for the other
morphological analyses.
"""

from __future__ import annotations

import argparse

from morphology_eval import (
    all_interval,
    aspect_ratio,
    aspect_ratio_intervals,
    evaluate_geometric_variable,
    evaluate_semantic_segmentation,
    lineament_diagonal_pixels,
    load_json,
    physical_height,
    physical_intervals,
    physical_width,
    pixel_scale_intervals,
    paper_metrics_for_print,
    print_results,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-json", required=True, help="COCO instance GT JSON")
    parser.add_argument("--instance-predictions", required=True, help="COCO instance prediction JSON")
    parser.add_argument("--semantic-predictions", required=True, help="Semantic RLE prediction JSON")
    parser.add_argument("--semantic-gt-dir", required=True, help="Directory containing 0/1 semantic GT PNG files")
    parser.add_argument("--resolution", required=True, type=float, help="Spatial resolution in output units per pixel")
    parser.add_argument("--max-dets", required=True, type=int, help="TEST.DETECTIONS_PER_IMAGE used by the experiment")
    parser.add_argument(
        "--variable",
        choices=("diagonal", "aspect_ratio", "physical_width", "physical_height"),
        default="diagonal",
        help="Geometric variable used for the three scale bins",
    )
    parser.add_argument("--score-threshold", type=float, default=None, help="Optional additional prediction-score filter")
    args = parser.parse_args()

    coco_dict = load_json(args.gt_json)
    instance_predictions = load_json(args.instance_predictions)
    semantic_predictions = load_json(args.semantic_predictions)
    if args.score_threshold is not None:
        instance_predictions = [
            item for item in instance_predictions if item.get("score", 1.0) >= args.score_threshold
        ]

    if args.variable == "diagonal":
        size_fn = lineament_diagonal_pixels
        bins = pixel_scale_intervals()
    elif args.variable == "aspect_ratio":
        size_fn = aspect_ratio
        bins = aspect_ratio_intervals()
    elif args.variable == "physical_width":
        size_fn = lambda bbox: physical_width(bbox, args.resolution)
        bins = physical_intervals()
    else:
        size_fn = lambda bbox: physical_height(bbox, args.resolution)
        bins = physical_intervals()

    evaluation = evaluate_geometric_variable(
        coco_dict,
        instance_predictions,
        size_fn,
        [all_interval(), *bins],
        args.max_dets,
    )
    semantic_metrics = evaluate_semantic_segmentation(
        coco_dict,
        semantic_predictions,
        args.semantic_gt_dir,
        compute_boundary=True,
    )
    print_results(
        paper_metrics_for_print(
            evaluation,
            semantic_metrics,
            aspect_ratio_bins=args.variable == "aspect_ratio",
        )
    )


if __name__ == "__main__":
    main()
