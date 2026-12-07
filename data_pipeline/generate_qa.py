#!/usr/bin/env python3
"""Instantiate paper templates from fused ISG and infer higher-order short answers."""
import argparse, base64, hashlib, io, json, os, random, time, urllib.error
from pathlib import Path
from PIL import Image, ImageDraw
from .generate_graphs import (
    CONFIG,
    ROOT,
    atomic_json,
    image_part,
    parse_json,
    request,
    stage_endpoint,
)

QA_ENDPOINT = stage_endpoint("qa_generation")
QA_MODEL = QA_ENDPOINT["model"]
TEMPLATES = {
    x["template_id"]: x["question"]
    for x in json.loads((ROOT / "reference/templates.json").read_text())
}
POSTURE = {"arm-cross", "arms-akimbo", "leg-cross", "slouch", "bow"}
GESTURE = {"beckon", "palm-out", "point", "wave"}
GAZE = {"gaze-following", "gaze-aversion", "mutual-gaze"}
FACE = {"anger", "disgust", "fear", "neutral", "sadness", "smile", "surprise"}
TOUCH = {"handshake", "hit", "hug"}
TOOL = {
    "cut_with",
    "brush_with",
    "paint",
    "repair",
    "wield",
    "stick",
    "stab",
    "shear",
    "hose",
    "stir",
    "grind",
}
INGEST = {"eat", "eat_at", "drink_with", "sip", "lick", "feed"}
QA_VERSION = "template-v4-global-action-counts-mutual-gaze"
RECREATION = {
    "skateboard",
    "ski",
    "snowboard",
    "surf",
    "swing",
    "race",
    "dribble",
    "kick",
    "throw",
    "catch",
    "ride",
    "row",
    "sail",
}


def key(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:24]


def side(box, w, h):
    x = (box[0] + box[2]) / (2 * w)
    y = (box[1] + box[3]) / (2 * h)
    col = "left" if x < 1 / 3 else ("right" if x > 2 / 3 else "center")
    row = "top" if y < 1 / 3 else ("bottom" if y > 2 / 3 else "middle")
    return col if row == "middle" else row + "-" + col


def ref(node, w, h):
    kind = (
        "person" if node["id"].startswith("h") else str(node.get("category", "object"))
    )
    appearance = node.get("attributes", {}).get("appearance", "")
    if isinstance(appearance, list):
        appearance = ", ".join(str(x) for x in appearance)
    appearance = str(appearance).strip().rstrip(".")
    if appearance.lower().startswith(
        (
            "man ",
            "woman ",
            "boy ",
            "girl ",
            "person ",
            "young child ",
            "older child ",
            "young boy ",
            "young girl ",
        )
    ):
        phrase = "the " + appearance[0].lower() + appearance[1:]
    elif appearance.lower().startswith(
        ("wearing ", "holding ", "in ", "with ", "standing ", "sitting ")
    ):
        phrase = "the " + kind + " " + appearance
    elif (
        appearance
        and len(appearance.split()) <= 2
        and "," not in appearance
        and kind != "person"
    ):
        phrase = "the " + appearance + " " + kind
    else:
        phrase = "the " + kind + (" with " + appearance if appearance else "")
    return phrase[:90].rstrip(" ,") + " at the " + side(node["bbox"], w, h)


def evidence(graph, ids, all_people=False):
    keep = set(ids)
    if all_people:
        keep.update(n["id"] for n in graph["nodes"] if n["id"].startswith("h"))
    return {
        "nodes": [n for n in graph["nodes"] if n["id"] in keep],
        "interactions": [
            e
            for e in graph["interactions"]
            if e["subject"] in keep and e["target"] in keep
        ],
    }


def instantiate(
    row,
    graph,
    w,
    h,
    limits=(10, 3, 3),
    qa_version=QA_VERSION,
    contextual=False,
    semantic_fixes_v6=False,
):
    if semantic_fixes_v6 and not qa_version.startswith("template-v6-"):
        raise ValueError(
            "relation-typed semantics require a new template-v6 QA identity"
        )
    nodes = {n["id"]: n for n in graph["nodes"]}
    people = [n for n in graph["nodes"] if n["id"].startswith("h")]
    if len(people) < 2:
        return []
    results = []
    seen = set()

    def emit(t, answer, bindings, ids, all_people=False):
        if t not in TEMPLATES or not answer:
            return
        q = TEMPLATES[t]
        for k, v in bindings.items():
            q = q.replace("[" + k + "]", str(v))
        if "[" in q:
            return
        ev = evidence(graph, ids, all_people)
        if any(e.get("conflicts") for e in ev["interactions"]):
            return
        item = {
            "image_id": row["image_id"],
            "split": row["split"],
            "template_id": t,
            "level": (
                "Description"
                if t.startswith("D")
                else ("Explanation" if t.startswith("E") else "Prediction")
            ),
            "question": q,
            "answer": str(answer) if answer is not None else None,
            "evidence": ev,
            "bindings": bindings,
            "source_image": row["image_path"],
        }
        identity = {
            "image_id": row["image_id"],
            "template": t,
            "question": q,
            "bindings": bindings,
        }
        item["legacy_qa_id"] = key(identity)
        item["qa_id"] = key(dict(identity, qa_version=qa_version))
        semantic_key = key({"template": t, "question": q})
        if semantic_key not in seen:
            seen.add(semantic_key)
            results.append(item)

    for group, base, placeholder in [
        (POSTURE, 1, "PostureType"),
        (GESTURE, 5, "GestureType"),
        (FACE, 9, "ExpressionType"),
    ]:
        for label in sorted(group):
            holders = [
                n
                for n in people
                if label in n.get("attributes", {}).get("unary_interactions", [])
            ]
            if not holders:
                continue
            for n in holders[:2]:
                r = ref(n, w, h)
                emit(f"D{base:02d}", label, {"human": r}, [n["id"]])
                emit(
                    f"D{base+2:02d}",
                    len(holders),
                    {placeholder: label},
                    [n["id"] for n in holders],
                    True,
                )
                if len(holders) == 1:
                    emit(f"D{base+1:02d}", r, {placeholder: label}, [n["id"]], True)
                    emit(
                        f"D{base+3:02d}",
                        side(n["bbox"], w, h),
                        {placeholder: label},
                        [n["id"]],
                        True,
                    )
    for edge in graph["interactions"]:
        a, b = edge["subject"], edge["target"]
        label = edge["interaction"]
        if a not in nodes or b not in nodes:
            continue
        na, nb = nodes[a], nodes[b]
        ra, rb = ref(na, w, h), ref(nb, w, h)
        if label in GAZE | TOUCH and a.startswith("h") and b.startswith("h"):
            if label in TOUCH | {"mutual-gaze"} and a > b:
                continue
            gaze = label in GAZE
            group = GAZE if gaze else TOUCH
            start = 13 if gaze else 19
            b1 = {"human": ra}
            b2 = {"human1": ra, "human2": rb}
            typ = "GazeType" if gaze else "TouchType"
            emit(f"D{start:02d}", label, b1, [a, b])
            emit(f"D{start+1:02d}", label, b2, [a, b])
            peers = [
                e
                for e in graph["interactions"]
                if e["interaction"] == label
                and e["subject"].startswith("h")
                and e["target"].startswith("h")
            ]
            if len(peers) == 1:
                emit(f"D{start+2:02d}", ra + " and " + rb, {typ: label}, [a, b], True)
                emit(f"D{start+3:02d}", ra + " and " + rb, {typ: label}, [a, b], True)
                emit(
                    f"D{start+5:02d}",
                    side(na["bbox"], w, h),
                    {typ: label},
                    [a, b],
                    True,
                )
            if label == "mutual-gaze":
                count = len({eid for e in peers for eid in (e["subject"], e["target"])})
            else:
                count = (
                    len(set(e["subject"] for e in peers))
                    if gaze
                    else len(
                        {tuple(sorted([e["subject"], e["target"]])) for e in peers}
                    )
                )
            emit(f"D{start+4:02d}", count, {typ: label}, [a, b], True)
        if a.startswith("h") and b.startswith("o") and label not in GAZE | TOUCH:
            bind = {"human": ra, "object": rb, "ActionType": label}
            emit("D25", label, bind, [a, b])
            emit("D26", rb, bind, [a, b])
            matches = [
                e
                for e in graph["interactions"]
                if e["interaction"] == label
                and e["target"] == b
                and e["subject"].startswith("h")
            ]
            if len(matches) == 1:
                emit("D27", ra, bind, [a, b], True)
                emit("D30", side(na["bbox"], w, h), bind, [a, b], True)
            emit("D29", len(matches), bind, [a, b], True)
            if label in TOOL:
                kind, start = "ToolActionType", 31
            elif label in INGEST:
                kind, start = "IngestiveActionType", 35
            elif label in RECREATION:
                kind, start = "RecreationType", 39
            else:
                continue
            bb = {"human": ra, kind: label.replace("_", " ") + " action"}
            # These templates do not mention an object; their scope is the whole
            # photograph, rather than just the current edge's target object.
            global_matches = [
                e
                for e in graph["interactions"]
                if e["interaction"] == label
                and e["subject"].startswith("h")
                and e["target"].startswith("o")
            ]
            global_people = {e["subject"] for e in global_matches}
            all_ids = {
                eid for e in global_matches for eid in (e["subject"], e["target"])
            }
            emit(f"D{start:02d}", label, bb, [a, b])
            emit(f"D{start+2:02d}", len(global_people), bb, all_ids, True)
            if len(global_people) == 1:
                emit(f"D{start+1:02d}", ra, bb, [a, b], True)
                emit(f"D{start+3:02d}", side(na["bbox"], w, h), bb, [a, b], True)
    # A tool intermediary is only instantiated when the graph explicitly contains
    # both the held tool and a separate acted-on object for the same human.
    for human in people:
        hid = human["id"]
        tools = [
            e
            for e in graph["interactions"]
            if e["subject"] == hid
            and e["target"].startswith("o")
            and e["interaction"] in {"wield", "hold", "carry"}
        ]
        targets = [
            e
            for e in graph["interactions"]
            if e["subject"] == hid
            and e["target"].startswith("o")
            and e["interaction"]
            in {"cut_with", "brush_with", "stir", "stab", "repair", "paint"}
        ]
        if len(tools) == 1:
            tool = tools[0]["target"]
            for action in targets:
                target = action["target"]
                if tool != target and tool in nodes and target in nodes:
                    emit(
                        "D28",
                        ref(nodes[tool], w, h),
                        {"human": ref(human, w, h), "object": ref(nodes[target], w, h)},
                        [hid, tool, target],
                    )
    # A stable per-image rotation spreads applicable templates across the corpus.
    desc = [x for x in results if x["level"] == "Description"]
    rng = random.Random(int(row["image_id"][:16], 16))
    rng.shuffle(desc)
    chosen = desc if limits[0] is None else desc[: limits[0]]
    higher = []

    def high(t, b, ids):
        q = TEMPLATES[t]
        for k, v in b.items():
            q = q.replace("[" + k + "]", str(v))
        if "[" in q:
            return
        if contextual:
            # Preserve the visible ongoing activity for person-level higher-order
            # questions. A person-only subgraph otherwise discards its action cues.
            referenced = set(ids)
            ids = referenced | {
                eid
                for edge in graph["interactions"]
                if not edge.get("conflicts")
                and (edge["subject"] in referenced or edge["target"] in referenced)
                for eid in (edge["subject"], edge["target"])
            }
        ev = evidence(graph, ids)
        if not ev["nodes"] or any(e.get("conflicts") for e in ev["interactions"]):
            return
        item = {
            "image_id": row["image_id"],
            "split": row["split"],
            "template_id": t,
            "level": "Explanation" if t.startswith("E") else "Prediction",
            "question": q,
            "answer": None,
            "evidence": ev,
            "bindings": b,
            "source_image": row["image_path"],
        }
        identity = {
            "image_id": row["image_id"],
            "template": t,
            "question": q,
            "bindings": b,
        }
        item["legacy_qa_id"] = key(identity)
        item["qa_id"] = key(dict(identity, qa_version=qa_version))
        semantic_key = key({"template": t, "question": q})
        if semantic_key not in seen:
            seen.add(semantic_key)
            higher.append(item)

    for n in people:
        labels = set(n.get("attributes", {}).get("unary_interactions", []))
        r = ref(n, w, h)
        unary_templates = [(POSTURE, "E01"), (GESTURE, "E02"), (FACE, "E03")]
        if not semantic_fixes_v6:
            unary_templates.append((GAZE, "E05"))
        for group, t in unary_templates:
            if labels & group:
                high(t, {"human": r}, [n["id"]])
        high("P01", {"human": r}, [n["id"]])
        high("P04", {"human": r}, [n["id"]])
        high("P06", {"human": r}, [n["id"]])
        if labels & POSTURE:
            high("P07", {"human": r}, [n["id"]])
        if labels & GESTURE:
            high("P08", {"human": r}, [n["id"]])
        if labels & FACE:
            high("P09", {"human": r}, [n["id"]])
    for edge in graph["interactions"]:
        a, b, label = edge["subject"], edge["target"], edge["interaction"]
        if a not in nodes or b not in nodes:
            continue
        ra, rb = ref(nodes[a], w, h), ref(nodes[b], w, h)
        if a.startswith("h") and b.startswith("o"):
            high("E06", {"human": ra, "object": rb}, [a, b])
            high("E07", {"interaction": label}, [a, b])
            high("P03", {"human": ra}, [a, b])
            high("P05", {"human": ra, "object": rb}, [a, b])
            if label in TOOL:
                high("P02", {"human": ra}, [a, b])
        if a.startswith("h") and b.startswith("h"):
            if not semantic_fixes_v6 or label in TOUCH:
                high("E04", {"human": ra}, [a, b])
            if semantic_fixes_v6 and label in GAZE:
                high("E05", {"human": ra}, [a, b])
                if label == "mutual-gaze":
                    high("E05", {"human": rb}, [a, b])
            high("E08", {"human1": ra, "human2": rb}, [a, b])
            high("E09", {"human1": ra, "human2": rb}, [a, b])
    rng.shuffle(higher)
    explanation = [x for x in higher if x["level"] == "Explanation"]
    prediction = [x for x in higher if x["level"] == "Prediction"]
    return (
        chosen
        + (explanation if limits[1] is None else explanation[: limits[1]])
        + (prediction if limits[2] is None else prediction[: limits[2]])
    )


def boxed_image(image, graph, ids, max_side=1536):
    with Image.open(image) as im:
        canvas = im.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        for n in graph["nodes"]:
            if n["id"] not in ids:
                continue
            box = [int(x) for x in n["bbox"]]
            draw.rectangle(box, outline=(255, 0, 0), width=3)
            draw.text(
                (box[0], max(0, box[1] - 13)),
                n["id"].upper(),
                fill=(255, 255, 0),
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
        if max(canvas.size) > max_side:
            canvas.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        canvas.save(out, format="JPEG", quality=88)
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()
        },
    }


def infer_answers(candidates, row, graph, args, max_side=1536, previous_error=None):
    pending = [x for x in candidates if x["level"] != "Description"]
    if not pending:
        return None
    ev_ids = {n["id"] for c in pending for n in c["evidence"]["nodes"]}
    image = Path(CONFIG["data_root"]) / row["image_path"]
    with_box = boxed_image(image, graph, ev_ids, max_side)
    items = [
        {"item_id": i + 1, "question": x["question"], "evidence": x["evidence"]}
        for i, x in enumerate(pending)
    ]
    prompt = (
        """Answer each interaction question using the photograph and its highlighted boxes plus the provided scene graph evidence. The first image is the original; the second marks referenced entities by ID. For Explanation, infer only what is directly plausible from posture, gesture and relation. For Prediction, give the single most likely next interaction if visible evidence supports it; otherwise answer "insufficient evidence". Answers should be short, distinct, and factual, at most 20 words each. Return ONLY JSON {"answers":[{"item_id":1,"answer":"..."}]} with every supplied integer item_id exactly once, no markdown. Questions: """
        + json.dumps(items, ensure_ascii=False)
    )
    if previous_error:
        prompt += (
            "\nPrevious response failed validation: "
            + previous_error
            + ". Return valid JSON and exactly the supplied integer item_ids."
        )
    original, _, _ = image_part(image, max_side)
    raw = request(args.port, [original, with_box], prompt, 2500, endpoint=QA_ENDPOINT)
    return raw


def run(row, args, root):
    iid = row["image_id"]
    input_root = Path(getattr(args, "stage2_root", root))
    s2 = input_root / "stage2" / row["split"] / iid[:2] / (iid + ".json")
    if not s2.exists() or json.loads(s2.read_text()).get("status") != "complete":
        return "pending"
    out = root / "stage3" / row["split"] / iid[:2] / (iid + ".json")
    if out.exists():
        existing = json.loads(out.read_text())
        if (
            existing.get("status") == "complete"
            and existing.get("qa_version") == QA_VERSION
        ):
            return "skipped"
    graph = json.loads(s2.read_text())["fused_graph"]
    img = Path(CONFIG["data_root"]) / row["image_path"]
    with Image.open(img) as im:
        w, h = im.size
    questions = instantiate(row, graph, w, h)
    result = {
        "image_id": iid,
        "split": row["split"],
        "qa_version": QA_VERSION,
        "host": args.host,
        "port": args.port,
        "status": "pending",
        "qa_candidates": questions,
        "attempts": [],
    }
    pending = [x for x in questions if x["level"] != "Description"]
    if pending:
        max_side = 1536
        for attempt in range(1, 4):
            raw = None
            try:
                feedback = (
                    result["attempts"][-1]["error"] if result["attempts"] else None
                )
                raw = infer_answers(questions, row, graph, args, max_side, feedback)
                payload = parse_json(raw["content"])
                answers = {}
                for item in payload["answers"]:
                    idx = item.get("item_id")
                    if isinstance(idx, str) and idx.isdecimal():
                        idx = int(idx)
                    if (
                        not isinstance(idx, int)
                        or isinstance(idx, bool)
                        or not 1 <= idx <= len(pending)
                    ):
                        raise ValueError("answer item IDs mismatch")
                    qa_id = pending[idx - 1]["qa_id"]
                    if qa_id in answers:
                        raise ValueError("duplicate answer item ID")
                    answers[qa_id] = item["answer"]
                if set(answers) != {x["qa_id"] for x in pending}:
                    raise ValueError("answer IDs mismatch")
                for x in pending:
                    answer = answers[x["qa_id"]]
                    if (
                        not isinstance(answer, str)
                        or not answer.strip()
                        or len(answer) > 180
                    ):
                        raise ValueError("invalid short answer")
                    x["answer"] = answer.strip()
                result["answer_response"] = raw
                result["answer_id_protocol"] = "sequential-integer-v1"
                result["image_input_max_side"] = max_side
                break
            except Exception as e:
                result["attempts"].append(
                    {
                        "attempt": attempt,
                        "error": f"{type(e).__name__}: {str(e)[:400]}",
                        "raw_response": raw,
                        "input_max_side": max_side,
                    }
                )
                if isinstance(e, urllib.error.HTTPError) and e.code == 400:
                    max_side = 1024
                atomic_json(out, result)
                time.sleep(min(2**attempt, 8))
        else:
            result["status"] = "failed"
            atomic_json(out, result)
            return "failed"
    questions = [
        x
        for x in questions
        if x["answer"] and x["answer"].lower() != "insufficient evidence"
    ]
    result["qa_candidates"] = questions
    result["status"] = "complete"
    atomic_json(out, result)
    return "complete"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--retry-incomplete", action="store_true")
    p.add_argument("--output-root", default=CONFIG["output_root"])
    p.add_argument("--stage2-root", default=CONFIG["output_root"])
    a = p.parse_args()
    root = Path(a.output_root)
    existing = next((root / "stage3").glob("*/*/*.json"), None)
    if existing and json.loads(existing.read_text()).get("qa_version") != QA_VERSION:
        raise RuntimeError(
            "Existing Stage3 corpus has another version; use a new --output-root to preserve the frozen baseline"
        )
    log = root / "logs" / f"stage3_{a.host}_{a.port}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with Path(a.manifest).open() as f, log.open("a", buffering=1) as events:
        for line in f:
            row = json.loads(line)
            if int(row["image_id"][:16], 16) % a.shards != a.shard:
                continue
            if a.retry_incomplete:
                iid = row["image_id"]
                s2 = (
                    Path(a.stage2_root)
                    / "stage2"
                    / row["split"]
                    / iid[:2]
                    / (iid + ".json")
                )
                if (
                    not s2.exists()
                    or json.loads(s2.read_text()).get("status") != "complete"
                ):
                    continue
                old = root / "stage3" / row["split"] / iid[:2] / (iid + ".json")
                if (
                    old.exists()
                    and json.loads(old.read_text()).get("status") == "complete"
                ):
                    continue
            try:
                status = run(row, a, root)
            except Exception as e:
                status = "failed"
                events.write(
                    json.dumps({"image_id": row["image_id"], "error": str(e)[:500]})
                    + "\n"
                )
            events.write(
                json.dumps({"image_id": row["image_id"], "status": status}) + "\n"
            )
            print(
                json.dumps({"image_id": row["image_id"], "status": status}), flush=True
            )


if __name__ == "__main__":
    main()
