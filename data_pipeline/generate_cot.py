#!/usr/bin/env python3
"""Generate train-only evidence-grounded rationale annotations for accepted QAs."""
import argparse, base64, hashlib, json, re, time, urllib.error
from pathlib import Path
from .generate_graphs import (
    CONFIG,
    atomic_json,
    image_part,
    parse_json,
    request,
    stage_endpoint,
)

COT_ENDPOINT = stage_endpoint("cot_generation")
COT_MODEL = COT_ENDPOINT["model"]
BBOX = re.compile(r"<bbox>\s*(\[[^<>]+\])\s*</bbox>")
PROMPT_VERSION = "cot-grounded-rationale-v1"


def build_prompt(qa):
    return (
        """You are a reasoning assistant generating an explicit, evidence-grounded rationale for a visual question. Use the photograph and question-specific graph. Briefly establish the scene, identify only question-relevant entities, connect visible cues and graph relations, reason step by step, and conclude with the answer. Whenever you refer to an entity from the graph, insert its exact original-image pixel box exactly as <bbox>[xmin,ymin,xmax,ymax]</bbox>. Copy boxes only from the graph; do not invent, round, or alter coordinates. Every rationale must contain at least one exact graph-derived <bbox> tag, placed immediately after the entity phrase it grounds. Before the final answer, verify that each mentioned graph entity has its box tag and that at least one tag is present. Never invent an entity or box to satisfy this requirement. Do not claim an entity, action, relationship, or intention unsupported by the image and graph. Keep the rationale concise and directly relevant. After the rationale, the final line must be exactly "Final answer: """
        + qa["answer_letter"]
        + """". Output natural-language rationale text, not JSON, not Markdown, and no code fences. Do not include text after the final-answer line.\nQuestion: """
        + qa["question"]
        + "\nChoices: "
        + json.dumps(qa["choices"], ensure_ascii=False)
        + "\nValidated answer letter: "
        + qa["answer_letter"]
        + "\nQuestion-specific evidence graph: "
        + json.dumps(qa["evidence"], ensure_ascii=False)
    )


def validate(raw, qa):
    text = raw.get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty CoT response")
    obj = None
    try:
        obj = parse_json(text)
    except json.JSONDecodeError:
        stripped = text.strip()
        if stripped.startswith("{") or stripped.startswith("```"):
            raise ValueError("malformed CoT JSON response")
        lines = stripped.splitlines()
        match = (
            re.fullmatch(r"Final answer:\s*([ABCD])", lines[-1].strip())
            if lines
            else None
        )
        if not match:
            raise ValueError("missing explicit final-answer letter")
        rationale = "\n".join(lines[:-1]).strip()
        answer = match.group(1)
    else:
        if not isinstance(obj, dict):
            raise ValueError("CoT JSON root is not an object")
        rationale = obj.get("rationale")
        answer = obj.get("answer")
    if not isinstance(rationale, str) or len(rationale.strip()) < 30:
        raise ValueError("empty or very short rationale")
    if answer != qa["answer_letter"]:
        raise ValueError("rationale answer does not match validated QA")
    tags = BBOX.findall(rationale)
    if not tags:
        raise ValueError("no grounded entity")
    if rationale.count("<bbox>") != len(tags) or rationale.count("</bbox>") != len(
        tags
    ):
        raise ValueError("malformed bbox tag")
    allowed = {tuple(n["bbox"]) for n in qa["evidence"]["nodes"]}
    for text in tags:
        try:
            box = tuple(json.loads(text))
        except Exception:
            raise ValueError("invalid bbox tag " + text)
        if box not in allowed:
            raise ValueError("bbox not in question evidence " + str(box))
    if "<think>" in rationale or "<answer>" in rationale:
        raise ValueError("nested format tags")
    return {
        "rationale": rationale.strip(),
        "answer_letter": answer,
        "response_text": "<think>"
        + rationale.strip()
        + "</think><answer>"
        + answer
        + "</answer>",
        "bbox_tags": len(tags),
    }


def run(qa, args, root):
    if qa["split"] != "train":
        return "test_excluded"
    qid = qa["qa_id"]
    out = root / "stage5_train_cot" / qid[:2] / (qid + ".json")
    if out.exists() and json.loads(out.read_text()).get("status") == "complete":
        return "skipped"
    image = Path(CONFIG["data_root"]) / qa["source_image"]
    prompt = build_prompt(qa)
    previous = json.loads(out.read_text()) if out.exists() else {}
    attempts = list(previous.get("attempts", []))
    # Count attempts across failed-only passes and interrupted pending records.
    # Reserve an attempt durably before calling the API, so a killed worker cannot
    # reset the budget. Existing terminal artifacts are never silently retried.
    if len(attempts) >= 3:
        if previous.get("status") != "failed":
            previous["status"] = "failed"
            atomic_json(out, previous)
        return "failed"
    result = {
        "qa_id": qid,
        "image_id": qa["image_id"],
        "source_image": qa["source_image"],
        "evidence": qa["evidence"],
        "host": args.host,
        "port": args.port,
        "status": "pending",
        "attempts": attempts,
        "attempt_policy": "cumulative-max-3",
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    max_side = 1536
    image_url, _, _ = image_part(image, max_side)
    for attempt in range(len(attempts) + 1, 4):
        raw = None
        attempt_prompt = prompt
        if attempts and attempts[-1].get("error"):
            attempt_prompt += (
                "\nPrevious validation error: "
                + attempts[-1]["error"]
                + ". Correct only this error while preserving the visual evidence, exact boxes, and final-answer contract."
            )
        entry = {
            "attempt": attempt,
            "state": "started",
            "input_max_side": max_side,
            "prompt_sha256": hashlib.sha256(attempt_prompt.encode()).hexdigest(),
        }
        attempts.append(entry)
        atomic_json(out, result)
        try:
            raw = request(
                args.port, [image_url], attempt_prompt, 1300, endpoint=COT_ENDPOINT
            )
            accepted = validate(raw, qa)
            entry["state"] = "complete"
            result.update(
                status="complete",
                annotation=accepted,
                response=raw,
                image_input_max_side=max_side,
            )
            atomic_json(out, result)
            return "complete"
        except Exception as e:
            entry.update(
                state="failed",
                error=f"{type(e).__name__}: {str(e)[:400]}",
                raw_response=raw,
            )
            if isinstance(e, urllib.error.HTTPError) and e.code == 400:
                max_side = 1024
                image_url, _, _ = image_part(image, max_side)
            atomic_json(out, result)
            time.sleep(min(2**attempt, 8))
    result["status"] = "failed"
    atomic_json(out, result)
    return "failed"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--failed-only", action="store_true")
    a = p.parse_args()
    root = Path(CONFIG["output_root"])
    log = root / "logs" / f"stage5_{a.host}_{a.port}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    counts = {"complete": 0, "failed": 0, "skipped": 0, "test_excluded": 0}
    with Path(a.manifest).open() as f, log.open("a", buffering=1) as events:
        for line in f:
            row = json.loads(line)
            if (
                row["split"] != "train"
                or int(row["image_id"][:16], 16) % a.shards != a.shard
            ):
                continue
            source = (
                root
                / "stage3"
                / row["split"]
                / row["image_id"][:2]
                / (row["image_id"] + ".json")
            )
            if (
                not source.exists()
                or json.loads(source.read_text()).get("status") != "complete"
            ):
                continue
            for candidate in json.loads(source.read_text())["qa_candidates"]:
                qid = candidate["qa_id"]
                p = root / "stage4" / row["split"] / qid[:2] / (qid + ".json")
                if not p.exists():
                    continue
                qa = json.loads(p.read_text())
                if qa.get("status") != "accepted":
                    continue
                if a.failed_only:
                    cot = root / "stage5_train_cot" / qid[:2] / (qid + ".json")
                    if (
                        not cot.exists()
                        or json.loads(cot.read_text()).get("status") != "failed"
                    ):
                        continue
                try:
                    status = run(qa, a, root)
                except Exception as e:
                    status = "failed"
                    events.write(
                        json.dumps({"qa_id": qid, "error": str(e)[:500]}) + "\n"
                    )
                counts[status] += 1
                events.write(
                    json.dumps({"qa_id": qid, "status": status, "counts": counts})
                    + "\n"
                )
                print(
                    json.dumps({"qa_id": qid, "status": status, "counts": counts}),
                    flush=True,
                )
    print("SHARD_DONE", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
