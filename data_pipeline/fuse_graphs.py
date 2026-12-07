#!/usr/bin/env python3
"""Sentence–subgraph alignment with SBERT embeddings and GPT-4o fusion."""
import argparse, hashlib, json, math, os, time, urllib.request
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from .generate_graphs import (
    CONFIG,
    ROOT,
    atomic_json,
    canonicalize_graph,
    parse_json,
    request,
    stage_endpoint,
    validate_graph,
)

FUSION_ENDPOINT = stage_endpoint("fusion")
FUSION_MODEL = FUSION_ENDPOINT["model"]
EMBEDDING_MODEL = CONFIG["alignment"]["checkpoint"]
TAU = float(CONFIG["alignment"]["tau"])
DELTA = float(CONFIG["alignment"]["delta"])
ALIGNMENT_VERSION = f"sbert-mean-tau{TAU}-delta{DELTA}-v1"


class Encoder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            EMBEDDING_MODEL, local_files_only=CONFIG.get("local_files_only", False)
        )
        self.model = (
            AutoModel.from_pretrained(
                EMBEDDING_MODEL, local_files_only=CONFIG.get("local_files_only", False)
            )
            .cpu()
            .eval()
        )

    def encode(self, texts):
        vectors = []
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                batch = self.tokenizer(
                    texts[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                hidden = self.model(**batch).last_hidden_state.float()
                mask = batch["attention_mask"].unsqueeze(-1).float()
                x = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                x = torch.nn.functional.normalize(x, p=2, dim=1)
                vectors.extend(x.numpy())
        return np.stack(vectors)


def node_text(node, graph):
    eid = node["id"]
    pieces = [
        eid,
        str(node.get("category")),
        json.dumps(node.get("attributes", {}), ensure_ascii=False),
    ]
    for e in graph["interactions"]:
        if eid in [e["subject"], e["target"]]:
            pieces.append(f"{e['subject']} {e['interaction']} {e['target']}")
    return " ".join(pieces)


def entropy(scores):
    if len(scores) < 2:
        return 0.0
    x = np.array(scores) / TAU
    x = x - x.max()
    p = np.exp(x)
    p = p / p.sum()
    return float(-(p * np.log(p + 1e-12)).sum() / math.log(len(p)))


def align(graph, sentences, encoder):
    nodes = graph["nodes"]
    n = len(nodes)
    ids = [x["id"] for x in nodes]
    lookup = {x["id"]: x for x in nodes}
    texts = [node_text(x, graph) for x in nodes] + [s["text"] for s in sentences]
    v = encoder.encode(texts)
    similarities = v[n:] @ v[:n].T
    neighbors = {eid: set() for eid in ids}
    for e in graph["interactions"]:
        a, b = e["subject"], e["target"]
        neighbors[a].add(b)
        neighbors[b].add(a)
    matches = []
    for sentence, sim in zip(sentences, similarities):
        anchor = min(range(n), key=lambda j: (-float(sim[j]), ids[j]))
        selected = {ids[anchor]}
        steps = []
        while True:
            before = entropy([sim[ids.index(eid)] for eid in selected])
            candidates = sorted(
                set().union(*(neighbors[eid] for eid in selected)) - selected
            )
            gains = []
            for cand in candidates:
                gain = (
                    entropy([sim[ids.index(eid)] for eid in selected | {cand}]) - before
                )
                if gain > DELTA:
                    gains.append((float(gain), cand))
            if not gains:
                break
            gain, cand = sorted(gains, key=lambda x: (-x[0], x[1]))[0]
            selected.add(cand)
            steps.append({"added": cand, "entropy_gain": gain})
        sub = {
            "nodes": [lookup[eid] for eid in ids if eid in selected],
            "interactions": [
                e
                for e in graph["interactions"]
                if e["subject"] in selected and e["target"] in selected
            ],
        }
        matches.append(
            {
                "sentence": sentence,
                "anchor": ids[anchor],
                "node_ids": sorted(selected),
                "steps": steps,
                "subgraph": sub,
                "node_cosines": {ids[j]: round(float(sim[j]), 6) for j in range(n)},
            }
        )
    return matches


def fusion_prompt(graph, matches):
    package = [
        {
            "sentence": m["sentence"]["text"],
            "anchor": m["anchor"],
            "subgraph": m["subgraph"],
        }
        for m in matches
    ]
    return (
        """You are fusing a structurally grounded interaction scene graph with localized interaction captions. Return ONLY JSON with key interaction_scene_graph containing nodes and interactions. Preserve ALL base node IDs, category labels, and bounding boxes exactly. Preserve every base interaction. Add only interactions strongly supported by matched caption sentences; each added interaction must use existing node IDs and one of the allowed taxonomy labels. Unary posture/gesture/expression details belong on node attributes. Do not create nodes or infer invisible gaze or emotions. For differing interactions on the same directed pair, retain both and set conflicts=true; otherwise conflicts=false. Avoid pure spatial-proximity edges. Base graph JSON: """
        + json.dumps(graph, ensure_ascii=False)
        + """\nCaption-aligned localized subgraphs JSON: """
        + json.dumps(package, ensure_ascii=False)
        + """\nAllowed labels: """
        + ", ".join(json.loads((ROOT / "reference/taxonomy.json").read_text()))
    )


def fuse_valid(base, candidate, w, h):
    g = validate_graph(candidate, w, h)
    base_nodes = {n["id"]: n for n in base["nodes"]}
    new_nodes = {n["id"]: n for n in g["nodes"]}
    if set(base_nodes) != set(new_nodes):
        raise ValueError("fusion changed node IDs")
    for eid, original in base_nodes.items():
        if (
            new_nodes[eid].get("category") != original.get("category")
            or new_nodes[eid]["bbox"] != original["bbox"]
        ):
            raise ValueError("fusion changed grounded node " + eid)
    merged = []
    seen = set()
    for e in base["interactions"] + g["interactions"]:
        key = (e["subject"], e["target"], e["interaction"])
        if key in seen:
            continue
        seen.add(key)
        merged.append(dict(e))
    by_pair = {}
    for e in merged:
        by_pair.setdefault((e["subject"], e["target"]), set()).add(e["interaction"])
    for e in merged:
        e["conflicts"] = len(by_pair[(e["subject"], e["target"])]) > 1
    return {
        "nodes": [new_nodes[n["id"]] for n in base["nodes"]],
        "interactions": merged,
    }


def run(row, args, encoder, root):
    iid = row["image_id"]
    stage1 = root / "stage1" / row["split"] / iid[:2] / (iid + ".json")
    if not stage1.exists():
        return "pending"
    prior = json.loads(stage1.read_text())
    if prior.get("status") != "complete":
        return "pending"
    out = root / "stage2" / row["split"] / iid[:2] / (iid + ".json")
    if out.exists():
        old = json.loads(out.read_text())
        if old.get("status") == "complete":
            return "skipped"
    graph = prior["branches"]["graph"]["parsed"]
    sentences = prior["branches"]["caption"]["parsed"]
    matches = align(graph, sentences, encoder)
    prompt = fusion_prompt(graph, matches)
    w, h = prior["image_size"]
    result = {
        "image_id": iid,
        "split": row["split"],
        "model": FUSION_MODEL,
        "host": args.host,
        "port": args.port,
        "alignment_version": ALIGNMENT_VERSION,
        "embedding_model": str(EMBEDDING_MODEL),
        "tau": TAU,
        "delta": DELTA,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "sentence_subgraphs": matches,
        "status": "pending",
        "attempts": [],
    }
    for attempt in range(1, 4):
        raw = None
        attempt_prompt = prompt
        if result["attempts"]:
            attempt_prompt += (
                "\nThe previous response failed validation: "
                + result["attempts"][-1]["error"]
                + ". Correct it. Preserve all base node IDs, categories, and boxes; use only the exact allowed labels."
            )
        try:
            raw = request(
                args.port,
                [],
                attempt_prompt,
                3800 + 1000 * (attempt - 1),
                endpoint=FUSION_ENDPOINT,
            )
            fused = fuse_valid(
                graph, canonicalize_graph(parse_json(raw["content"])), w, h
            )
            result.update(
                status="complete",
                fused_graph=fused,
                response=raw,
                prompt_sha256=hashlib.sha256(attempt_prompt.encode()).hexdigest(),
            )
            atomic_json(out, result)
            return "complete"
        except Exception as e:
            result["attempts"].append(
                {
                    "attempt": attempt,
                    "error": f"{type(e).__name__}: {str(e)[:300]}",
                    "raw_response": raw,
                    "prompt_sha256": hashlib.sha256(
                        attempt_prompt.encode()
                    ).hexdigest(),
                }
            )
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
    p.add_argument("--retry-incomplete", action="store_true")
    p.add_argument("--output-root", default=CONFIG["output_root"])
    a = p.parse_args()
    root = Path(a.output_root)
    encoder = Encoder()
    seen = {"complete": 0, "failed": 0, "skipped": 0, "pending": 0}
    log = root / "logs" / f"stage2_{a.host}_{a.port}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with Path(a.manifest).open() as f, log.open("a", buffering=1) as events:
        for line in f:
            row = json.loads(line)
            if int(row["image_id"][:16], 16) % a.shards != a.shard:
                continue
            if a.retry_incomplete:
                iid = row["image_id"]
                s1 = root / "stage1" / row["split"] / iid[:2] / (iid + ".json")
                if (
                    not s1.exists()
                    or json.loads(s1.read_text()).get("status") != "complete"
                ):
                    continue
                old = root / "stage2" / row["split"] / iid[:2] / (iid + ".json")
                if (
                    old.exists()
                    and json.loads(old.read_text()).get("status") == "complete"
                ):
                    continue
            try:
                status = run(row, a, encoder, root)
            except Exception as e:
                status = "failed"
                events.write(
                    json.dumps({"image_id": row["image_id"], "error": str(e)[:500]})
                    + "\n"
                )
            seen[status] += 1
            events.write(
                json.dumps(
                    {"image_id": row["image_id"], "status": status, "counts": seen}
                )
                + "\n"
            )
            print(
                json.dumps(
                    {"image_id": row["image_id"], "status": status, "counts": seen}
                ),
                flush=True,
            )
    print("SHARD_DONE", json.dumps(seen), flush=True)


if __name__ == "__main__":
    main()
