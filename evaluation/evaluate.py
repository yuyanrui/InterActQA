"""Run image QA against an OpenAI-compatible endpoint; save predictions only."""

import argparse
import base64
import concurrent.futures
import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .common import build_prompt, file_sha256, load_rows, parse_answer


def image_content(root, source, max_image_side):
    from PIL import Image, ImageOps

    root = Path(root).resolve()
    path = (root / source).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("source_image must identify a file inside --image-root")
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        if max_image_side:
            image.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64,"
            + base64.b64encode(buffer.getvalue()).decode()
        },
    }


def predict(row, args):
    record = {
        "qa_id": row["qa_id"],
        "level": row.get("level"),
        "prediction": None,
        "status": "technical_error",
    }
    text = build_prompt(row, args.answer_format)
    picture = image_content(args.image_root, row["source_image"], args.max_image_side)
    body = {
        "model": args.model,
        "temperature": 0,
        "top_p": 1,
        "max_tokens": args.max_tokens,
        "messages": [
            {"role": "user", "content": [picture, {"type": "text", "text": text}]}
        ],
    }
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    for attempt in range(1, args.retries + 2):
        record["attempts"] = attempt
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                result = json.load(response)
            choice = result["choices"][0]
            content = choice["message"].get("content")
            answer = (
                parse_answer(content) if choice.get("finish_reason") == "stop" else None
            )
            record.update(
                response=content,
                prediction=answer,
                finish_reason=choice.get("finish_reason"),
                response_model=result.get("model"),
                status="complete" if answer else "invalid_response",
            )
            return record  # Never regenerate a returned answer based on correctness or format.
        except urllib.error.HTTPError as exc:
            record["error"] = f"HTTP {exc.code}"
            if exc.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError) as exc:
            record["error"] = type(exc).__name__
        except (ValueError, KeyError, IndexError) as exc:
            record["error"] = "Malformed API response: " + type(exc).__name__
            break
        if attempt <= args.retries:
            time.sleep(min(attempt, 3))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True, help="Served model identifier")
    parser.add_argument(
        "--base-url", required=True, help="OpenAI-compatible API base URL ending in /v1"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--answer-format", choices=("letter", "tagged"), default="letter"
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--max-image-side", type=int, default=1536, help="0 preserves original size"
    )
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args(argv)
    if (
        args.workers < 1
        or args.retries < 0
        or args.max_tokens < 1
        or args.max_image_side < 0
    ):
        parser.error("invalid worker, retry, token, or image-size limit")
    if not args.base_url.startswith(("http://", "https://")):
        parser.error("--base-url must be an HTTP(S) URL")
    data = list(load_rows(args.data))
    if not data:
        raise ValueError("Empty evaluation file")
    # Validate every record and path before sending any API requests.
    image_root = Path(args.image_root).resolve()
    for row in data:
        build_prompt(row, args.answer_format)
        path = (image_root / row["source_image"]).resolve()
        if not path.is_relative_to(image_root) or not path.is_file():
            raise ValueError(f"Invalid image for {row['qa_id']}")
    output = Path(args.output)
    metadata = output.with_suffix(output.suffix + ".config.json")
    if output.exists() or metadata.exists():
        raise FileExistsError(
            "Choose a new output path; previous predictions are not overwritten"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    settings = vars(args).copy()
    settings.update(
        input_sha256=file_sha256(args.data),
        rows=len(data),
        prompt_fields=["image", "question", "choices"],
        implementation="interactqa-evaluator",
    )
    metadata.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    with (
        output.open("x", encoding="utf-8") as stream,
        concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        # Bounded submission avoids queuing the whole benchmark in memory.
        pending = {}
        iterator = iter(data)

        def submit_next():
            row = next(iterator, None)
            if row is not None:
                pending[pool.submit(predict, row, args)] = row["qa_id"]

        for _ in range(args.workers * 2):
            submit_next()
        count = 0
        while pending:
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                qid = pending.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "qa_id": qid,
                        "status": "technical_error",
                        "prediction": None,
                        "error": type(exc).__name__,
                    }
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                count += 1
                submit_next()
                if count % 100 == 0 or count == len(data):
                    print(f"Completed {count}/{len(data)}", flush=True)


if __name__ == "__main__":
    main()
