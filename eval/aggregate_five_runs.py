"""Print two-decimal mean and standard deviation for the 16 paper metrics.

Inputs use the complete best_eval_results.txt text format, including the best
AP50 header, separator, and JSON object. Scale-bin names are mAP-S/mAP-M/mAP-L.
Aspect-ratio names are mAP-A01/mAP-A12/mAP-A2+. Legacy native COCO names are
converted automatically, and unrelated metrics are removed.

Example:
python aggregate_five_runs.py --inputs \
  seed42/best_eval_results.txt seed43/best_eval_results.txt \
  seed44/best_eval_results.txt seed45/best_eval_results.txt \
  seed46/best_eval_results.txt

The default standard deviation is the population standard deviation (ddof=0).
Use --ddof 1 for the sample standard deviation.
A second name-free value block is printed below the named results for Excel.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

SCALE_SCHEMA = OrderedDict(
    [
        ("bbox", ("AP50", "mAP", "mAP-S", "mAP-M", "mAP-L", "AR50")),
        ("segm", ("AP50", "mAP", "mAP-S", "mAP-M", "mAP-L", "AR50")),
        ("sem_seg", ("mIoU", "pACC", "Recall", "Dice")),
    ]
)
ASPECT_SCHEMA = OrderedDict(
    [
        ("bbox", ("AP50", "mAP", "mAP-A01", "mAP-A12", "mAP-A2+", "AR50")),
        ("segm", ("AP50", "mAP", "mAP-A01", "mAP-A12", "mAP-A2+", "AR50")),
        ("sem_seg", SCALE_SCHEMA["sem_seg"]),
    ]
)
SCHEMAS = {"scale": SCALE_SCHEMA, "aspect": ASPECT_SCHEMA}


def read_best_result(path: str | Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    start = text.find("{")
    if start < 0:
        raise ValueError(f"No JSON object found in {path}")
    data, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def detect_schema(data: dict) -> str:
    """Detect aspect, paper-scale, or legacy-native input."""
    if not all(group in data for group in ("bbox", "segm", "sem_seg")):
        raise ValueError("Input must contain bbox, segm, and sem_seg groups")
    if "mAP-A01" in data["bbox"] or "mAP-A01" in data["segm"]:
        return "aspect"
    if "mAP" in data["bbox"] or "mAP" in data["segm"]:
        return "scale"
    if "AP" in data["bbox"] and "AP" in data["segm"]:
        return "legacy"
    raise ValueError("Unsupported metric names in bbox/segm groups")


def normalize_to_paper_metrics(data: dict) -> OrderedDict:
    """Filter/convert input to the appropriate 16-metric paper schema."""
    mode = detect_schema(data)
    schema = SCHEMAS["aspect" if mode == "aspect" else "scale"]
    output = OrderedDict()
    if mode in ("scale", "aspect"):
        for group, metrics in schema.items():
            output[group] = OrderedDict()
            for metric in metrics:
                if metric not in data[group]:
                    raise KeyError(f"Missing metric {group}.{metric}")
                output[group][metric] = data[group][metric]
        return output

    # Legacy native COCO names are converted to the paper scale schema.
    for group in ("bbox", "segm"):
        source = data[group]
        output[group] = OrderedDict(
            [
                ("AP50", source["AP50"]),
                ("mAP", source["AP"]),
                ("mAP-S", source["APs"]),
                ("mAP-M", source["APm"]),
                ("mAP-L", source["APl"]),
                ("AR50", source["AR50"]),
            ]
        )
    semantic = data["sem_seg"]
    output["sem_seg"] = OrderedDict(
        [
            ("mIoU", semantic["mIoU"]),
            ("pACC", semantic["pACC"]),
            ("Recall", semantic["mRecall"]),
            ("Dice", semantic["mDice"]),
        ]
    )
    return output


def flatten_numeric(data: dict) -> OrderedDict:
    schema = SCHEMAS[detect_schema(data)]
    output = OrderedDict()
    for group, metrics in schema.items():
        for metric in metrics:
            value = data[group][metric]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"Metric {group}.{metric} is not numeric: {value!r}")
            output[f"{group}.{metric}"] = float(value)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, nargs="+", help="Five best_eval_results.txt files")
    parser.add_argument("--ddof", type=int, choices=(0, 1), default=0, help="Delta degrees of freedom for std")
    args = parser.parse_args()
    if len(args.inputs) != 5:
        raise ValueError(f"Exactly five input files are required; received {len(args.inputs)}")

    flattened = [flatten_numeric(normalize_to_paper_metrics(read_best_result(path))) for path in args.inputs]
    reference_keys = list(flattened[0].keys())
    for index, result in enumerate(flattened[1:], start=2):
        if list(result.keys()) != reference_keys:
            raise ValueError(f"Metric keys differ in input {index}: {args.inputs[index - 1]}")

    print(f"Runs: {len(args.inputs)}")
    print("Standard deviation: population (ddof=0)" if args.ddof == 0 else "Standard deviation: sample (ddof=1)")
    clean_values = []
    for key in reference_keys:
        values = np.array([result[key] for result in flattened], dtype=float)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=args.ddof))
        value_text = f"{mean:.2f}±{std:.2f}"
        clean_values.append(value_text)
        print(f"{key}: {value_text}")

    # Name-free values in the same order, one per line, for direct Excel pasting.
    print()
    for value_text in clean_values:
        print(value_text)


if __name__ == "__main__":
    main()
