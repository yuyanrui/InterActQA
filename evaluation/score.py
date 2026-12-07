"""Score saved predictions with exact ID coverage and per-task macro accuracy."""

import argparse
import collections
import json
from pathlib import Path
from .common import LEVELS, load_rows


def score(references, predictions):
    references, predictions = list(references), list(predictions)
    labels = {row["qa_id"]: row for row in references}
    preds = {row["qa_id"]: row for row in predictions}
    if len(labels) != len(references) or len(preds) != len(predictions):
        raise ValueError("Duplicate QA IDs in references or predictions")
    if not labels or set(labels) != set(preds):
        raise ValueError("Prediction IDs must cover all reference IDs exactly")
    groups = {level: collections.Counter() for level in LEVELS}
    invalid = collections.Counter()
    for qid, row in labels.items():
        if row.get("level") not in LEVELS or row.get("answer_letter") not in tuple(
            "ABCD"
        ):
            raise ValueError(f"Invalid reference label for {qid}")
        prediction = preds[qid]
        valid = prediction.get("status", "complete") == "complete" and prediction.get(
            "prediction"
        ) in tuple("ABCD")
        correct = valid and prediction["prediction"] == row["answer_letter"]
        groups[row["level"]].update(total=1, correct=int(correct))
        if not valid:
            invalid[prediction.get("status", "invalid_response")] += 1
    if any(not group["total"] for group in groups.values()):
        raise ValueError(
            "All three task levels are required for benchmark macro accuracy"
        )
    task_metrics = {
        level: dict(group, accuracy=100 * group["correct"] / group["total"])
        for level, group in groups.items()
    }
    return {
        "questions": len(labels),
        "per_task": task_metrics,
        "macro_accuracy": sum(x["accuracy"] for x in task_metrics.values()) / 3,
        "overall_accuracy": 100
        * sum(x["correct"] for x in task_metrics.values())
        / len(labels),
        "invalid_predictions": dict(invalid),
        "unit": "percent",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    result = score(list(load_rows(args.references)), list(load_rows(args.predictions)))
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
