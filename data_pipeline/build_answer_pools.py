#!/usr/bin/env python3
"""Freeze split-local, template-local answer pools after every stage-3 shard completes."""
import argparse, collections, json, os
from pathlib import Path
from .generate_graphs import CONFIG, atomic_json

p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True)
p.add_argument("--output-root", default=CONFIG["output_root"])
a = p.parse_args()
root = Path(a.output_root)
pools = collections.defaultdict(list)
stats = collections.Counter()
missing = 0
for line in Path(a.manifest).open():
    r = json.loads(line)
    iid = r["image_id"]
    file = root / "stage3" / r["split"] / iid[:2] / (iid + ".json")
    if not file.exists():
        missing += 1
        continue
    x = json.loads(file.read_text())
    if x.get("status") != "complete":
        missing += 1
        continue
    stats["images"] += 1
    for qa in x["qa_candidates"]:
        answer = str(qa.get("answer") or "").strip()
        if not answer:
            continue
        pools[(r["split"], qa["template_id"])].append(
            {"qa_id": qa["qa_id"], "image_id": iid, "answer": answer}
        )
        stats[qa["level"]] += 1
result = {
    "source_stage3_images": stats["images"],
    "missing_or_failed_images": missing,
    "question_counts": dict(stats),
    "pools": {
        split + "|" + template: sorted(items, key=lambda x: x["qa_id"])
        for (split, template), items in pools.items()
    },
}
atomic_json(root / "answer_pools.json", result)
print(
    json.dumps(
        {
            "images": stats["images"],
            "missing": missing,
            "qas": sum(v for k, v in stats.items() if k != "images"),
            "pools": len(pools),
        }
    )
)
