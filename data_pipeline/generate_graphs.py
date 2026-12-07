#!/usr/bin/env python3
"""Resumable dual-branch interaction graph generation (ASMv2 + GPT-4o)."""
import argparse, base64, copy, hashlib, io, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(
    Path(
        os.environ.get(
            "INTERACTQA_PIPELINE_CONFIG", ROOT / "configs/data_pipeline.json"
        )
    ).read_text()
)
TAXONOMY = json.loads((ROOT / "reference/taxonomy.json").read_text())
TAXONOMY_SET = set(TAXONOMY)
def stage_endpoint(stage):
    spec = CONFIG["models"][stage]
    if isinstance(spec, str):
        return {
            "provider": "openai_compatible",
            "model": spec,
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key_env": None,
            "anthropic_version": "2023-06-01",
        }
    return {
        "provider": spec.get("provider", "openai_compatible"),
        "model": spec["model"],
        "base_url": spec["base_url"],
        "api_key_env": spec.get("api_key_env"),
        "anthropic_version": spec.get("anthropic_version", "2023-06-01"),
    }


GRAPH_ENDPOINT = stage_endpoint("initial_isg")
CAPTION_ENDPOINT = stage_endpoint("caption")
GRAPH_MODEL = GRAPH_ENDPOINT["model"]
CAPTION_MODEL = CAPTION_ENDPOINT["model"]
MODEL = CAPTION_MODEL
PROMPT_VERSION = "stage1-dual-branch-norm1000-v1"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def parse_json(text):
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(s)


def image_part(path, max_side=1536):
    original = path.read_bytes()
    payload = original
    with Image.open(io.BytesIO(original)) as im:
        original_size = im.size
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buff = io.BytesIO()
            im.convert("RGB").save(buff, format="JPEG", quality=90)
            payload = buff.getvalue()
        sent_size = im.size
    return (
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(payload).decode()
            },
        },
        digest(original),
        {
            "original_size": list(original_size),
            "sent_size": list(sent_size),
            "sent_sha256": digest(payload),
        },
    )


def _resolve_base_url(base_url, provider, port):
    parsed = urllib.parse.urlsplit(base_url)
    if (
        provider == "openai_compatible"
        and port is not None
        and parsed.hostname in ("127.0.0.1", "localhost")
    ):
        netloc = f"{parsed.hostname}:{port}"
        return urllib.parse.urlunsplit(
            (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
        )
    return base_url


def _to_anthropic_blocks(parts, prompt):
    blocks = []
    for part in parts:
        if part.get("type") == "image_url":
            url = part["image_url"]["url"]
            if not url.startswith("data:") or ";base64," not in url:
                raise ValueError("Anthropic image block requires a base64 data URI")
            header, data = url.split(";base64,", 1)
            media_type = header[len("data:") :]
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": data,
                    },
                }
            )
        else:
            blocks.append(part)
    blocks.append({"type": "text", "text": prompt})
    return blocks


def request(port, parts, prompt, max_tokens, model=None, endpoint=None):
    cfg = dict(endpoint) if endpoint is not None else dict(CAPTION_ENDPOINT)
    provider = cfg.get("provider", "openai_compatible")
    model_id = model or cfg["model"]
    base_url = _resolve_base_url(cfg["base_url"], provider, port).rstrip("/")
    api_key_env = cfg.get("api_key_env")
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if provider in ("openai", "anthropic") and not api_key:
        raise RuntimeError(
            f"Environment variable {api_key_env!r} must be set for provider {provider!r}"
        )

    headers = {"Content-Type": "application/json"}
    if provider in ("openai", "openai_compatible"):
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        url = base_url + "/chat/completions"
        body = {
            "model": model_id,
            "messages": [
                {"role": "user", "content": parts + [{"type": "text", "text": prompt}]}
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        retry_codes = (429, 500, 502, 503, 504)
    elif provider == "anthropic":
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = cfg.get("anthropic_version", "2023-06-01")
        url = base_url + "/messages"
        body = {
            "model": model_id,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "user", "content": _to_anthropic_blocks(parts, prompt)}
            ],
        }
        retry_codes = (429, 500, 502, 503, 504, 529)
    else:
        raise ValueError(f"Unsupported API provider: {provider!r}")

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers=headers,
    )
    t = time.monotonic()
    last_error = None
    for service_attempt in range(180):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                response = json.load(r)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in retry_codes:
                raise
            last_error = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
        if service_attempt % 6 == 0:
            print(
                "SERVICE_WAIT",
                provider,
                model_id,
                service_attempt,
                type(last_error).__name__,
                file=sys.stderr,
                flush=True,
            )
        time.sleep(10)
    else:
        raise TimeoutError("service unavailable after 30 minutes: " + str(last_error))
    elapsed = time.monotonic() - t
    if provider == "anthropic":
        stop_reason = response.get("stop_reason")
        if stop_reason != "end_turn":
            raise ValueError("generation stop_reason=" + str(stop_reason))
        text_blocks = [
            block.get("text", "")
            for block in response.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        content = "".join(text_blocks)
    else:
        choice = response["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("generation finish_reason=" + str(choice["finish_reason"]))
        content = choice["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("empty model response")
    return {
        "content": content,
        "usage": response.get("usage"),
        "seconds": round(elapsed, 3),
        "model": response.get("model", model_id),
    }


def canonical_label(value):
    if not isinstance(value, str):
        raise ValueError("interaction label must be string")
    label = value.strip()
    if label in TAXONOMY_SET:
        return label
    for candidate in (
        label.replace("_", "-"),
        label.replace("-", "_"),
        label.replace(" ", "_"),
        label.replace(" ", "-"),
    ):
        if candidate in TAXONOMY_SET:
            return candidate
    raise ValueError("interaction label outside taxonomy " + label)


def canonicalize_graph(obj):
    graph = obj.get("interaction_scene_graph", obj)
    for node in graph.get("nodes", []):
        attrs = node.get("attributes", {})
        if isinstance(attrs, dict) and isinstance(
            attrs.get("unary_interactions"), list
        ):
            attrs["unary_interactions"] = [
                canonical_label(v) for v in attrs["unary_interactions"]
            ]
    for edge in graph.get("interactions", []):
        if isinstance(edge, dict) and "interaction" in edge:
            edge["interaction"] = canonical_label(edge["interaction"])
    return obj


def validate_graph(obj, w, h):
    if not isinstance(obj, dict):
        raise ValueError("root is not object")
    g = obj.get("interaction_scene_graph", obj)
    nodes = g.get("nodes")
    edges = g.get("interactions")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("nodes/interactions not lists")
    if not 2 <= len(nodes) <= 64:
        raise ValueError("node count " + str(len(nodes)))
    if len(edges) > 128:
        raise ValueError("too many interactions")
    ids = []
    people = 0
    for n in nodes:
        eid = n.get("id")
        box = n.get("bbox")
        if not isinstance(eid, str) or re.fullmatch("[ho][1-9][0-9]*", eid) is None:
            raise ValueError("invalid id " + str(eid))
        ids.append(eid)
        people += eid.startswith("h")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in box
            )
        ):
            raise ValueError("invalid bbox " + str(eid))
        x1, y1, x2, y2 = box
        if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
            raise ValueError(
                "bbox outside original image "
                + str(eid)
                + " "
                + str(box)
                + " expected width="
                + str(w)
                + " height="
                + str(h)
            )
        attrs = n.get("attributes", {})
        if not isinstance(attrs, dict):
            raise ValueError("invalid attributes " + eid)
        for label in attrs.get("unary_interactions", []):
            if label not in TAXONOMY_SET:
                raise ValueError("unary label outside taxonomy " + str(label))
    if len(ids) != len(set(ids)) or people < 2:
        raise ValueError("duplicate ids or fewer than two humans")
    for e in edges:
        if e.get("subject") not in ids or e.get("target") not in ids:
            raise ValueError("dangling interaction")
        if e["subject"] == e["target"]:
            raise ValueError("self interaction")
        if e.get("interaction") not in TAXONOMY_SET:
            raise ValueError("edge label outside taxonomy " + str(e.get("interaction")))
    return g


def validate_caption(obj):
    seq = obj.get("sentences") if isinstance(obj, dict) else None
    if not isinstance(seq, list) or not 1 <= len(seq) <= 32:
        raise ValueError("caption sentences invalid")
    for item in seq:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("text"), str)
            or len(item["text"].strip()) < 12
        ):
            raise ValueError("caption sentence invalid")
        c = item.get("confidence")
        if not isinstance(c, (int, float)) or not 0 <= c <= 1:
            raise ValueError("caption confidence invalid")
    return seq


def prompts(w, h):
    categories = ", ".join(TAXONOMY)
    graph = f"""You are constructing an interaction scene graph from the original image. Image size is {w} x {h} pixels. Return one JSON object only, without markdown, with key interaction_scene_graph, containing nodes and interactions. Each node has id h1,h2,... for every visible human or o1,o2,... for relevant objects; category (e.g. person, phone, chair); bbox [xmin,ymin,xmax,ymax] in NORMALIZED 0-1000 COORDINATES (x divided by image width times 1000, y divided by image height times 1000); attributes with appearance, position, unary_interactions (array of exact taxonomy labels). Each binary interaction has subject, target, interaction (exact taxonomy label), optional spatial_relationship and visual_evidence. Include all relevant visible people. At least two humans appear in this image. Use only visibly supported attributes. Invisible face or gaze means unknown, not an invented label. Unary posture, gesture, and facial expression belong on the human node, not as binary edges. Pure spatial proximity is not an interaction. Binary edges must refer to existing ids and reflect direction. Do not create an edge if unsupported. The ONLY allowed interaction labels are: {categories}. Return valid JSON with no additional prose."""
    caption = f"""You are independently describing human interactions from the original {w} x {h} photograph. Do not use or assume a scene graph. Return ONLY JSON {{"sentences":[{{"text":"One objective English sentence about visible people, posture, nonverbal cues, human-object interactions, or spatial context.","confidence":0.85}}]}}. Write 3-8 concise sentences, identify people by visible clothing and location, mention interaction cues aligned with this category list when visually supported: {categories}. Describe head direction and body posture only if discernible; distinguish inferred intention from visible action. Do not infer an unseen gaze or expression. Every sentence needs a number in [0,1] reflecting visual support. No markdown or other keys."""
    return {"graph": graph, "caption": caption}


def run_image(row, args, output):
    base = Path(CONFIG["data_root"])
    img = base / row["image_path"]
    if not img.is_file():
        raise FileNotFoundError(str(img))
    with Image.open(img) as im:
        w, h = im.size
    prm = prompts(w, h)
    parts = []
    image_msg, image_sha, image_meta = image_part(img)
    parts.append(image_msg)
    if image_sha != row["sha256"]:
        raise ValueError("image SHA changed from frozen manifest")
    identity = {
        "image_id": row["image_id"],
        "split": row["split"],
        "image_path": row["image_path"],
        "image_sha256": image_sha,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": {k: digest(v.encode()) for k, v in prm.items()},
        "models": {"graph": GRAPH_MODEL, "caption": CAPTION_MODEL},
        "port": args.port,
        "host": args.host,
        "image_size": [w, h],
        "raw_bbox_format": "xyxy_normalized_0_1000",
        "stored_bbox_format": "xyxy_original_pixels",
        "label_normalization": "taxonomy_exact_or_separator-only",
        "image_input": image_meta,
        "input_resize_max_side": 1536,
    }
    if output.exists():
        old = json.loads(output.read_text())
        if not (old.get("status") == "failed" and not old.get("image_sha256")):
            for key in [
                "image_id",
                "image_sha256",
                "prompt_version",
                "prompt_sha256",
                "models",
            ]:
                if old.get(key) != identity.get(key):
                    raise RuntimeError("existing output fingerprint mismatch: " + key)
        if old.get("status") == "complete":
            return "skipped"
    result = dict(identity, status="pending", branches={})
    if output.exists() and old.get("status") == "failed":
        # A bounded recovery pass should retain a branch that already passed validation.
        result["branches"] = {
            k: v
            for k, v in old.get("branches", {}).items()
            if k in ("graph", "caption")
            and isinstance(v, dict)
            and v.get("status") == "ok"
        }
    for branch in ["graph", "caption"]:
        if result["branches"].get(branch, {}).get("status") == "ok":
            continue
        branch_endpoint = GRAPH_ENDPOINT if branch == "graph" else CAPTION_ENDPOINT
        current_parts = list(parts)
        last_error = None
        result["branches"].setdefault(branch, {"attempts": []})
        current_side = 1536
        for attempt in range(1, 4):
            raw = None
            prompt = prm[branch]
            if last_error:
                prompt += (
                    "\nPrevious response failed validation: "
                    + last_error
                    + ". Correct the JSON/schema and visual grounding."
                )
            try:
                token_limit = (
                    (3200 + 1600 * (attempt - 1))
                    if branch == "graph"
                    else (1700 + 800 * (attempt - 1))
                )
                raw = request(
                    args.port,
                    current_parts,
                    prompt,
                    token_limit,
                    endpoint=branch_endpoint,
                )
                obj = parse_json(raw["content"])
                if branch == "graph":
                    raw_graph = validate_graph(canonicalize_graph(obj), 1000, 1000)
                    normalized = copy.deepcopy(raw_graph)
                    for node in normalized["nodes"]:
                        x1, y1, x2, y2 = node["bbox"]
                        node["bbox"] = [
                            round(x1 * w / 1000),
                            round(y1 * h / 1000),
                            round(x2 * w / 1000),
                            round(y2 * h / 1000),
                        ]
                    normalized = validate_graph(
                        {"interaction_scene_graph": normalized}, w, h
                    )
                else:
                    normalized = validate_caption(obj)
                result["branches"][branch].update(
                    {
                        "status": "ok",
                        "attempt": attempt,
                        "prompt_sha256": digest(prompt.encode()),
                        "response": raw,
                        "parsed": normalized,
                        "input_max_side": current_side,
                    }
                )
                atomic_json(output, result)
                break
            except (
                ValueError,
                KeyError,
                TypeError,
                urllib.error.URLError,
                TimeoutError,
            ) as exc:
                detail = (
                    exc.read().decode(errors="replace")[:300]
                    if isinstance(exc, urllib.error.HTTPError)
                    else str(exc)[:300]
                )
                last_error = f"{type(exc).__name__}: {detail}"
                result["branches"][branch]["attempts"].append(
                    {
                        "attempt": attempt,
                        "error": last_error,
                        "raw_response": raw,
                        "input_max_side": current_side,
                    }
                )
                if (
                    isinstance(exc, urllib.error.HTTPError)
                    and exc.code == 400
                    and current_side == 1536
                ):
                    current_side = 1024
                    smaller_image, _, _ = image_part(img, max_side=1024)
                    current_parts = [smaller_image]
                result["branches"][branch].update(
                    {"status": "retrying", "attempt": attempt, "error": last_error}
                )
                atomic_json(output, result)
                time.sleep(min(2**attempt, 8))
        else:
            result["status"] = "failed"
            atomic_json(output, result)
            return "failed"
    result["status"] = "complete"
    atomic_json(output, result)
    return "complete"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--failed-only", action="store_true")
    p.add_argument("--output-root", default=CONFIG["output_root"])
    args = p.parse_args()
    assert 0 <= args.shard < args.shards
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    event = root / "logs" / f"stage1_{args.host}_{args.port}.jsonl"
    event.parent.mkdir(parents=True, exist_ok=True)
    count = {"complete": 0, "failed": 0, "skipped": 0}
    seen = 0
    with Path(args.manifest).open() as f, event.open("a", buffering=1) as log:
        for line in f:
            row = json.loads(line)
            if int(row["image_id"][:16], 16) % args.shards != args.shard:
                continue
            out = (
                root
                / "stage1"
                / row["split"]
                / row["image_id"][:2]
                / (row["image_id"] + ".json")
            )
            if args.failed_only:
                if not out.exists():
                    continue
                try:
                    existing = json.loads(out.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                if existing.get("status") != "failed":
                    continue
            if args.max_items and seen >= args.max_items:
                break
            seen += 1
            t = time.monotonic()
            try:
                status = run_image(row, args, out)
            except RuntimeError:
                raise
            except Exception as exc:
                status = "failed"
                atomic_json(
                    out,
                    {
                        "status": "failed",
                        "image_id": row["image_id"],
                        "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                    },
                )
            count[status] += 1
            log.write(
                json.dumps(
                    {
                        "image_id": row["image_id"],
                        "status": status,
                        "elapsed": round(time.monotonic() - t, 2),
                        "counts": count,
                        "output": str(out),
                    }
                )
                + "\n"
            )
            print(
                json.dumps(
                    {
                        "seen": seen,
                        "image_id": row["image_id"],
                        "status": status,
                        "counts": count,
                    }
                ),
                flush=True,
            )
    print("SHARD_DONE", json.dumps(count), flush=True)


if __name__ == "__main__":
    main()
