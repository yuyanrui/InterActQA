#!/usr/bin/env python3
"""Build four-choice QAs and apply evidence-driven automated QA verification."""
import argparse, base64, concurrent.futures, hashlib, json, random, re, time, urllib.error
from pathlib import Path
from .generate_graphs import (
    CONFIG,
    ROOT,
    atomic_json,
    image_part,
    parse_json,
    request,
    stage_endpoint,
)
from .generate_qa import boxed_image

VERIFY_ENDPOINT = stage_endpoint("qa_verification")
VERIFY_MODEL = VERIFY_ENDPOINT["model"]


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().casefold().rstrip("."))


def sample_options(qa, pool):
    answer = qa["answer"]
    valid = {}
    for donor in pool:
        if donor["qa_id"] == qa["qa_id"] or donor["image_id"] == qa["image_id"]:
            continue
        token = norm(donor["answer"])
        if token == norm(answer) or not token:
            continue
        valid.setdefault(token, donor)
    values = list(valid.values())
    rng = random.Random(int(hashlib.sha256(qa["qa_id"].encode()).hexdigest()[:16], 16))
    rng.shuffle(values)
    if len(values) < 3:
        return None
    selected = values[:3]
    choices = [{"text": answer, "donor_qa_id": None}] + [
        {"text": d["answer"], "donor_qa_id": d["qa_id"]} for d in selected
    ]
    rng.shuffle(choices)
    return {
        "choices": {letter: x["text"] for letter, x in zip("ABCD", choices)},
        "answer_letter": "ABCD"[
            next(i for i, x in enumerate(choices) if x["donor_qa_id"] is None)
        ],
        "distractor_donor_qa_ids": [
            x["donor_qa_id"] for x in choices if x["donor_qa_id"]
        ],
    }


def refine(qa, options, port, image, max_side=1536, brief=False):
    graph = qa["evidence"]
    ids = {n["id"] for n in graph["nodes"]}
    overlay = boxed_image(image, graph, ids, max_side)
    choices = "\n".join(f"{k}. {v}" for k, v in options["choices"].items())
    prompt = (
        """You are validating one multiple-choice visual interaction question. Rely strictly on the original image, highlighted entities, and question-specific graph evidence. Check that the proposed answer is uniquely supported and the other three options are plausible but clearly incorrect. Check referenced entities, interactions, and grammar. Return ONLY JSON {"is_valid":true,"confidence":0.0,"analysis":"brief evidence-based explanation"}, where confidence is between 0 and 1. Do not accept an inference unsupported by visible cues. Question: """
        + qa["question"]
        + "\n"
        + choices
        + "\nProposed correct option: "
        + options["answer_letter"]
        + "\nEvidence: "
        + json.dumps(graph, ensure_ascii=False)
    )
    if brief:
        prompt += "\nKeep analysis to one concrete sentence of at most 25 words; validate every option before deciding."
    orig, _, _ = image_part(image, max_side)
    raw = request(
        port, [orig, overlay], prompt, 300 if brief else 600, endpoint=VERIFY_ENDPOINT
    )
    decision = parse_json(raw["content"])
    if type(decision.get("is_valid")) is not bool:
        raise ValueError("is_valid not boolean")
    confidence = decision.get("confidence")
    if not isinstance(confidence, (float, int)) or not 0 <= confidence <= 1:
        raise ValueError("confidence outside [0,1]")
    return raw, decision


def refine_batch(items, port, image, max_side=1536):
    """Validate several QAs from one image, with independent evidence and IDs."""
    nodes = {n["id"]: n for qa, _ in items for n in qa["evidence"]["nodes"]}
    overlay = boxed_image(
        image, {"nodes": list(nodes.values()), "interactions": []}, set(nodes), max_side
    )
    original, _, _ = image_part(image, max_side)
    questions = [
        {
            "item_id": i + 1,
            "question": qa["question"],
            "choices": options["choices"],
            "proposed_correct_option": options["answer_letter"],
            "evidence": qa["evidence"],
        }
        for i, (qa, options) in enumerate(items)
    ]
    prompt = (
        "Validate each multiple-choice visual interaction question independently using the original photograph, "
        "highlighted entity IDs, and only that item's graph evidence. For each item, verify that its proposed answer "
        "is uniquely supported and all other options are plausible but incorrect. Reject unseen gaze or hidden intention. "
        'Return ONLY JSON {"decisions":[{"item_id":1,"is_valid":true,'
        '"confidence":0.0,"analysis":"one concrete sentence"}]}. Include every supplied integer item_id exactly once. '
        "Confidence must be in [0,1]. Each analysis must cite visible evidence in at most 25 words. Items: "
        + json.dumps(questions, ensure_ascii=False)
    )
    raw = request(
        port,
        [original, overlay],
        prompt,
        350 * len(items) + 100,
        endpoint=VERIFY_ENDPOINT,
    )
    payload = parse_json(raw["content"])
    rows = payload.get("decisions")
    if not isinstance(rows, list):
        raise ValueError("batch decisions missing")
    decisions = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("batch decision not object")
        idx = row.get("item_id")
        if isinstance(idx, str) and idx.isdecimal():
            idx = int(idx)
        if (
            not isinstance(idx, int)
            or isinstance(idx, bool)
            or not 1 <= idx <= len(items)
            or idx in decisions
        ):
            raise ValueError("batch item IDs mismatch")
        if type(row.get("is_valid")) is not bool:
            raise ValueError("batch is_valid not boolean")
        confidence = row.get("confidence")
        if (
            not isinstance(confidence, (float, int))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("batch confidence outside [0,1]")
        if not isinstance(row.get("analysis"), str) or not row["analysis"].strip():
            raise ValueError("batch analysis missing")
        decisions[idx] = row
    if set(decisions) != set(range(1, len(items) + 1)):
        raise ValueError("batch item IDs mismatch")
    return raw, [decisions[i] for i in range(1, len(items) + 1)]


def run(qa, row, args, pools, root, brief=False):
    qid = qa["qa_id"]
    out = root / "stage4" / row["split"] / qid[:2] / (qid + ".json")
    if out.exists() and json.loads(out.read_text()).get("status") in {
        "accepted",
        "rejected",
        "no_distractors",
    }:
        return "skipped"
    entry = {
        "qa_id": qid,
        "image_id": qa["image_id"],
        "split": row["split"],
        "level": qa["level"],
        "template_id": qa["template_id"],
        "question": qa["question"],
        "free_text_answer": qa["answer"],
        "evidence": qa["evidence"],
        "source_image": row["image_path"],
        "host": args.host,
        "port": args.port,
        "status": "pending",
        "attempts": [],
    }
    options = sample_options(qa, pools.get(row["split"] + "|" + qa["template_id"], []))
    if options is None:
        entry["status"] = "no_distractors"
        atomic_json(out, entry)
        return "no_distractors"
    entry.update(options)
    image = Path(CONFIG["data_root"]) / row["image_path"]
    max_side = 1536
    for attempt in range(1, 4):
        raw = None
        try:
            raw, decision = refine(
                qa, options, args.port, image, max_side, brief and attempt == 1
            )
            entry["refinement"] = decision
            entry["response"] = raw
            entry["image_input_max_side"] = max_side
            entry["refinement_strategy"] = (
                "single-brief-v1" if brief and attempt == 1 else "single-original-v1"
            )
            entry["status"] = (
                "accepted"
                if decision["is_valid"] and decision["confidence"] > 0.6
                else "rejected"
            )
            atomic_json(out, entry)
            return entry["status"]
        except Exception as e:
            entry["attempts"].append(
                {
                    "attempt": attempt,
                    "error": f"{type(e).__name__}: {str(e)[:300]}",
                    "raw_response": raw,
                    "input_max_side": max_side,
                }
            )
            if isinstance(e, urllib.error.HTTPError) and e.code == 400:
                max_side = 1024
            atomic_json(out, entry)
            time.sleep(min(2**attempt, 8))
    entry["status"] = "failed"
    atomic_json(out, entry)
    return "failed"


def run_batch(items, row, args, root):
    image = Path(CONFIG["data_root"]) / row["image_path"]
    raw, decisions = refine_batch(items, args.port, image)
    statuses = []
    for (qa, options), decision in zip(items, decisions):
        qid = qa["qa_id"]
        entry = {
            "qa_id": qid,
            "image_id": qa["image_id"],
            "split": row["split"],
            "level": qa["level"],
            "template_id": qa["template_id"],
            "question": qa["question"],
            "free_text_answer": qa["answer"],
            "evidence": qa["evidence"],
            "source_image": row["image_path"],
            "host": args.host,
            "port": args.port,
            "status": (
                "accepted"
                if decision["is_valid"] and decision["confidence"] > 0.6
                else "rejected"
            ),
            "attempts": [],
            "refinement_strategy": "batch-brief-v1",
            "batch_size": len(items),
            "refinement": decision,
            "response": raw,
            "image_input_max_side": 1536,
            **options,
        }
        out = root / "stage4" / row["split"] / qid[:2] / (qid + ".json")
        atomic_json(out, entry)
        statuses.append(entry["status"])
    return statuses


def process_image(row, args, pools, root):
    source = (
        root
        / "stage3"
        / row["split"]
        / row["image_id"][:2]
        / (row["image_id"] + ".json")
    )
    if not source.exists():
        return []
    record = json.loads(source.read_text())
    if record.get("status") != "complete":
        return []
    output = []
    ready = []
    for qa in record["qa_candidates"]:
        out = root / "stage4" / row["split"] / qa["qa_id"][:2] / (qa["qa_id"] + ".json")
        if out.exists() and json.loads(out.read_text()).get("status") in {
            "accepted",
            "rejected",
            "no_distractors",
        }:
            output.append((qa["qa_id"], "skipped", None))
            continue
        options = sample_options(
            qa, pools.get(row["split"] + "|" + qa["template_id"], [])
        )
        if options is None:
            try:
                output.append((qa["qa_id"], run(qa, row, args, pools, root), None))
            except Exception as e:
                output.append((qa["qa_id"], "failed", str(e)[:500]))
        elif qa["level"] == "Prediction":
            # The pilot showed a stricter batch prompt changed both prediction decisions.
            try:
                output.append((qa["qa_id"], run(qa, row, args, pools, root), None))
            except Exception as e:
                output.append((qa["qa_id"], "failed", str(e)[:500]))
        else:
            ready.append((qa, options))
    for start in range(0, len(ready), args.batch_size):
        chunk = ready[start : start + args.batch_size]
        batch_error = None
        if len(chunk) > 1:
            try:
                statuses = run_batch(chunk, row, args, root)
            except Exception as e:
                batch_error = str(e)[:500]
                statuses = []
                for qa, _ in chunk:
                    try:
                        statuses.append(run(qa, row, args, pools, root, brief=True))
                    except Exception:
                        statuses.append("failed")
        else:
            qa, _ = chunk[0]
            try:
                statuses = [run(qa, row, args, pools, root, brief=True)]
            except Exception as e:
                statuses = ["failed"]
                batch_error = str(e)[:500]
        output.extend(
            (qa["qa_id"], status, batch_error)
            for (qa, _), status in zip(chunk, statuses)
        )
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--clients", type=int, default=0)
    a = p.parse_args()
    if not 1 <= a.batch_size <= 4:
        raise ValueError("batch-size must be 1..4")
    seq_file = ROOT / "runtime" / a.host / str(a.port) / "max_num_seqs"
    if a.clients == 0:
        a.clients = (
            2 if seq_file.exists() and seq_file.read_text().strip() == "2" else 1
        )
    if not 1 <= a.clients <= 2:
        raise ValueError("clients must be 1 or 2")
    root = Path(CONFIG["output_root"])
    frozen = json.loads((root / "answer_pools.json").read_text())
    pools = frozen["pools"]
    log = root / "logs" / f"stage4_{a.host}_{a.port}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    counts = {
        "accepted": 0,
        "rejected": 0,
        "no_distractors": 0,
        "failed": 0,
        "skipped": 0,
        "pending": 0,
    }

    def log_results(results, events):
        for qid, status, error in results:
            if error:
                events.write(json.dumps({"qa_id": qid, "error": error}) + "\n")
            counts[status] += 1
            line = {"qa_id": qid, "status": status, "counts": counts}
            events.write(json.dumps(line) + "\n")
            print(json.dumps(line), flush=True)

    with Path(a.manifest).open() as f, log.open("a", buffering=1) as events:
        if a.clients == 1:
            for line in f:
                row = json.loads(line)
                if int(row["image_id"][:16], 16) % a.shards != a.shard:
                    continue
                log_results(process_image(row, a, pools, root), events)
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=a.clients
            ) as executor:
                pending = []
                for line in f:
                    row = json.loads(line)
                    if int(row["image_id"][:16], 16) % a.shards != a.shard:
                        continue
                    pending.append(
                        (row, executor.submit(process_image, row, a, pools, root))
                    )
                    if len(pending) >= a.clients:
                        current, future = pending.pop(0)
                        try:
                            log_results(future.result(), events)
                        except Exception as e:
                            events.write(
                                json.dumps(
                                    {
                                        "image_id": current["image_id"],
                                        "error": str(e)[:500],
                                    }
                                )
                                + "\n"
                            )
                for current, future in pending:
                    try:
                        log_results(future.result(), events)
                    except Exception as e:
                        events.write(
                            json.dumps(
                                {"image_id": current["image_id"], "error": str(e)[:500]}
                            )
                            + "\n"
                        )
    print("SHARD_DONE", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
