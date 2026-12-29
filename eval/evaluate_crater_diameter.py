"""Evaluate crater metrics using diameter-based scale stratification.

Only the 16 metrics reported in the manuscript are printed in the complete
best_eval_results.txt text format. mAP-S, mAP-M, and mAP-L denote the three
diameter bins. No additional analysis metadata is added.

Example:
python evaluate_crater_diameter.py --gt-json instances_sem_test2017.json \
  --instance-predictions coco_instances_results.json \
  --semantic-predictions sem_seg_predictions.json \
  --semantic-gt-dir datasets/ChangE/annotations/sem/test2017 --max-dets 217
"""

from __future__ import annotations

import argparse

from morphology_eval import (
    all_interval,
    crater_diameter_pixels,
    evaluate_geometric_variable,
    evaluate_semantic_segmentation,
    load_json,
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
    parser.add_argument("--max-dets", required=True, type=int, help="TEST.DETECTIONS_PER_IMAGE used by the experiment")
    parser.add_argument("--score-threshold", type=float, default=None, help="Optional additional prediction-score filter")
    args = parser.parse_args()

    coco_dict = load_json(args.gt_json)
    instance_predictions = load_json(args.instance_predictions)
    semantic_predictions = load_json(args.semantic_predictions)
    if args.score_threshold is not None:
        instance_predictions = [
            item for item in instance_predictions if item.get("score", 1.0) >= args.score_threshold
        ]

    intervals = [all_interval(), *pixel_scale_intervals()]
    evaluation = evaluate_geometric_variable(
        coco_dict,
        instance_predictions,
        crater_diameter_pixels,
        intervals,
        args.max_dets,
    )
    semantic_metrics = evaluate_semantic_segmentation(
        coco_dict,
        semantic_predictions,
        args.semantic_gt_dir,
        compute_boundary=True,
    )
    print_results(paper_metrics_for_print(evaluation, semantic_metrics))


if __name__ == "__main__":
    main()
