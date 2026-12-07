"""Validate the immutable InterActQA release and prepare image-only training inputs.

Run with ``python -m training.interactr1.data --help`` from the repository root.
Ground-truth evidence is retained as reward metadata, never placed in messages.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator, Mapping


RELEASE_FILES = ("qa_train.jsonl.gz", "qa_test.jsonl.gz", "cot_train.jsonl.gz")
SYSTEM_PROMPT = (
    "You are a visual assistant answering a multiple-choice question about human interactions. "
    "Reason from the image and ground the relevant entities using "
    "<bbox>[x1, y1, x2, y2]</bbox> immediately after each entity mention. "
    "Use pixel coordinates in the original image, not normalized or resized coordinates. "
    "Put all reasoning and bounding boxes inside one <think>...</think> block, "
    "then give only the selected letter A, B, C, or D in one <answer>...</answer> block."
)


class DataValidationError(ValueError):
    """The source release cannot safely be used for the requested training run."""


def load_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream either ordinary or gzip JSONL, reporting malformed records precisely."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, TypeError) as exc:
                raise DataValidationError(
                    f"{path}:{line_number}: invalid JSON"
                ) from exc
            if not isinstance(row, dict):
                raise DataValidationError(f"{path}:{line_number}: expected an object")
            yield row


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_paths(root):
    """Accept flat releases and Hub-style data directories, compressed or plain."""
    root = Path(root)
    result = {}
    for split, stems in {
        "train": ("train", "qa_train"),
        "test": ("test", "qa_test"),
        "cot": ("cot_train",),
    }.items():
        found = [
            folder / (stem + ext)
            for folder in (root, root / "data")
            for stem in stems
            for ext in (".jsonl", ".jsonl.gz")
            if (folder / (stem + ext)).is_file()
        ]
        if len(found) != 1:
            raise DataValidationError(
                f"Expected exactly one {split} JSONL file, found {len(found)}"
            )
        result[split] = found[0]
    return result


def _hash_mapping(document):
    for key in ("sha256_checksums", "checksums", "sha256"):
        if isinstance(document.get(key), dict):
            document = document[key]
            break
    result = {}
    for name, value in document.items():
        if isinstance(value, dict):
            value = value.get("sha256")
        if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value):
            result[name.removeprefix("./")] = value.lower()
    return result


def validate_checksums(release_dir, sha256_path=None):
    """Verify every input file against a supplied or published SHA-256 manifest."""
    root = Path(release_dir)
    files = _release_paths(root)
    actual = {str(path.relative_to(root)): sha256_file(path) for path in files.values()}
    published = {}
    for filename in ("sha256.json", "manifest.json"):
        path = root / filename
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if filename == "manifest.json":
                for key in ("checksums", "sha256_checksums"):
                    if isinstance(raw.get(key), dict):
                        published[f"{filename}:{key}"] = _hash_mapping(raw[key])
            else:
                published[filename] = _hash_mapping(raw)
    manifest = root / "MANIFEST.sha256"
    if manifest.is_file():
        mapping = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value, name = line.split(None, 1)
                mapping[name.lstrip("*").removeprefix("./")] = value.lower()
        published["MANIFEST.sha256"] = mapping
    if sha256_path is not None:
        expected = _hash_mapping(
            json.loads(Path(sha256_path).read_text(encoding="utf-8"))
        )
        authority = str(sha256_path)
    elif published:
        authority, expected = next(iter(published.items()))
    else:
        raise DataValidationError(
            "Missing SHA-256 manifest; provide sha256.json or --sha256-file"
        )
    for name, value in actual.items():
        if not re.fullmatch(r"[0-9a-f]{64}", expected.get(name, "")):
            raise DataValidationError(
                f"Checksum authority needs a full SHA-256 for {name}"
            )
        if expected[name] != value:
            raise DataValidationError(f"SHA-256 mismatch for {name}")
    discrepancies = [
        {
            "source": source,
            "file": name,
            "published": checksums.get(name),
            "actual": value,
        }
        for source, checksums in published.items()
        for name, value in actual.items()
        if checksums.get(name) != value
    ]
    if discrepancies and sha256_path is None:
        raise DataValidationError("Published manifests disagree with actual files")
    return {
        "authority": authority,
        "actual_sha256": actual,
        "published_metadata_discrepancies": discrepancies,
    }


def _choices(row: Mapping[str, Any]) -> dict[str, str]:
    choices = row.get("choices", row.get("options"))
    if not isinstance(choices, dict) or set(choices) != set("ABCD"):
        raise DataValidationError(
            f"{row.get('qa_id')}: choices must have exactly A/B/C/D"
        )
    if not all(
        isinstance(choices[key], str) and choices[key].strip() for key in "ABCD"
    ):
        raise DataValidationError(f"{row.get('qa_id')}: empty/non-text option")
    if (
        len({re.sub(r"\s+", " ", choices[key]).strip().casefold() for key in "ABCD"})
        != 4
    ):
        raise DataValidationError(f"{row.get('qa_id')}: duplicate option text")
    return {key: choices[key] for key in "ABCD"}


def _answer(row: Mapping[str, Any]) -> str:
    answer = row.get("answer_letter", row.get("answer"))
    if answer not in ("A", "B", "C", "D"):
        raise DataValidationError(
            f"{row.get('qa_id')}: invalid answer_letter {answer!r}"
        )
    return answer


def image_dimensions(path: str | Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def make_messages(
    row: Mapping[str, Any], image_max_pixels: int | None = None
) -> list[dict[str, Any]]:
    """Build a fresh HF/Qwen chat prompt without answer, evidence, or teacher text."""
    path = row.get("image", row.get("image_path"))
    if not isinstance(path, str) or not path:
        raise DataValidationError(f"{row.get('qa_id')}: missing resolved image path")
    width, height = row.get("image_width"), row.get("image_height")
    if width is None or height is None:
        width, height = image_dimensions(path)
    choices = _choices(row)
    question = row.get("question")
    if not isinstance(question, str) or not question.strip():
        raise DataValidationError(f"{row.get('qa_id')}: missing question")
    text = (
        f"Original image size: {width} x {height} pixels (width x height).\n"
        f"Question: {question}\n"
        + "\n".join(f"{key}. {choices[key]}" for key in "ABCD")
    )
    image_part: dict[str, Any] = {"type": "image", "image": path}
    if image_max_pixels is not None:
        if image_max_pixels <= 0:
            raise ValueError("image_max_pixels must be positive")
        image_part["max_pixels"] = image_max_pixels
    system_prompt = SYSTEM_PROMPT
    normalization = row.get("cot_normalization", {})
    version = row.get("prompt_schema_version", normalization.get("version"))
    if version is not None:
        from .cot_normalization import NORMALIZATION_VERSION, NORMALIZED_SYSTEM_PROMPT

        if version != NORMALIZATION_VERSION:
            raise DataValidationError(f"Unknown training prompt schema: {version}")
        system_prompt = NORMALIZED_SYSTEM_PROMPT
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [image_part, {"type": "text", "text": text}]},
    ]


def _identity(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("question"),
        tuple(_choices(row).items()),
        _answer(row),
        row.get("image_id"),
        row.get("source_image"),
        json.dumps(
            row.get("evidence"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ),
    )


def _validate_row(row: Mapping[str, Any], split: str) -> None:
    if not isinstance(row.get("qa_id"), str) or not row["qa_id"]:
        raise DataValidationError("Missing qa_id")
    if row.get("split") != split:
        raise DataValidationError(
            f"{row['qa_id']}: split must be {split!r}, got {row.get('split')!r}"
        )
    if not isinstance(row.get("question"), str) or not row["question"].strip():
        raise DataValidationError(f"{row['qa_id']}: missing question")
    if not row.get("image_id") or not row.get("source_image"):
        raise DataValidationError(f"{row['qa_id']}: missing image identity")
    _choices(row)
    _answer(row)


def _response(row: Mapping[str, Any]) -> str:
    cot = row.get("cot")
    if not isinstance(cot, dict):
        raise DataValidationError(f"{row['qa_id']}: missing structured cot")
    if cot.get("answer_letter") != _answer(row):
        raise DataValidationError(f"{row['qa_id']}: CoT answer does not match final QA")
    response = cot.get("response_text")
    if not isinstance(response, str):
        raise DataValidationError(f"{row['qa_id']}: missing cot.response_text")
    match = re.fullmatch(
        r"\s*<think>(.*?)</think>\s*<answer>\s*([ABCD])\s*</answer>\s*",
        response,
        flags=re.DOTALL,
    )
    if not match or not match.group(1).strip() or match.group(2) != _answer(row):
        raise DataValidationError(
            f"{row['qa_id']}: invalid CoT response or stale answer"
        )
    return response


def prepare_release(
    release_dir: str | Path,
    image_root: str | Path,
    output_dir: str | Path,
    *,
    sha256_path: str | Path | None = None,
    check_test_disjoint: bool = True,
    expected_train: int = 167000,
    expected_cot: int = 57000,
    expected_test: int = 65000,
) -> dict[str, Any]:
    """Strictly validate source membership, images and hashes before publishing outputs."""
    release_dir, image_root, output_dir = map(
        Path, (release_dir, image_root, output_dir)
    )
    if (
        output_dir.resolve() == release_dir.resolve()
        or release_dir.resolve() in output_dir.resolve().parents
    ):
        raise DataValidationError(
            "Write derived training data outside the immutable release directory"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise DataValidationError(f"Output directory must be empty: {output_dir}")
    checksum_report = validate_checksums(release_dir, sha256_path)
    source_files = _release_paths(release_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_identity: dict[str, tuple[Any, ...]] = {}
    train_image_ids: set[str] = set()
    train_image_paths: set[str] = set()
    train_image_hashes = set()
    image_hashes = {}
    dimensions: dict[str, tuple[int, int]] = {}
    levels: dict[str, Counter] = {"rl": Counter(), "sft": Counter()}
    with tempfile.TemporaryDirectory(prefix=".interactr1-", dir=output_dir) as temp_dir:
        temp = Path(temp_dir)
        with open(temp / "rl.jsonl", "w", encoding="utf-8") as destination:
            for row in load_jsonl(source_files["train"]):
                _validate_row(row, "train")
                qa_id = row["qa_id"]
                if qa_id in train_identity:
                    raise DataValidationError(f"Duplicate train qa_id: {qa_id}")
                train_identity[qa_id] = _identity(row)
                train_image_ids.add(row["image_id"])
                image_path = (image_root / row["source_image"]).resolve()
                # Dataset split comes only from QA membership; never from the image folder.
                if image_root.resolve() not in image_path.parents:
                    raise DataValidationError(
                        f"{qa_id}: source_image escapes image root"
                    )
                if not image_path.is_file():
                    raise DataValidationError(f"{qa_id}: image missing: {image_path}")
                train_image_paths.add(str(image_path))
                if str(image_path) not in dimensions:
                    dimensions[str(image_path)] = image_dimensions(image_path)
                    image_hashes[str(image_path)] = sha256_file(image_path)
                    train_image_hashes.add(image_hashes[str(image_path)])
                width, height = dimensions[str(image_path)]
                record = _record(row, image_path, width, height)
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
                levels["rl"][row.get("level", "unknown")] += 1
        if len(train_identity) != expected_train:
            raise DataValidationError(
                f"Expected {expected_train} train QA, found {len(train_identity)}"
            )

        test_count = 0
        test_ids: set[str] = set()
        for row in load_jsonl(source_files["test"]):
            _validate_row(row, "test")
            test_count += 1
            if row["qa_id"] in test_ids:
                raise DataValidationError(f"Duplicate test qa_id: {row['qa_id']}")
            test_ids.add(row["qa_id"])
            test_path = (image_root / row["source_image"]).resolve()
            if image_root.resolve() not in test_path.parents or not test_path.is_file():
                raise DataValidationError(f"{row['qa_id']}: invalid test image path")
            if check_test_disjoint:
                if row["qa_id"] in train_identity:
                    raise DataValidationError(
                        f"Train/test qa_id overlap: {row['qa_id']}"
                    )
                if row["image_id"] in train_image_ids:
                    raise DataValidationError(
                        f"Train/test image_id overlap: {row['image_id']}"
                    )
                if (
                    str((image_root / row["source_image"]).resolve())
                    in train_image_paths
                ):
                    raise DataValidationError(
                        f"Train/test source_image overlap: {row['source_image']}"
                    )
                key = str(test_path)
                if key not in image_hashes:
                    image_hashes[key] = sha256_file(test_path)
                if image_hashes[key] in train_image_hashes:
                    raise DataValidationError(
                        f"Train/test image-content overlap: {row['qa_id']}"
                    )
        if test_count != expected_test:
            raise DataValidationError(
                f"Expected {expected_test} test QA, found {test_count}"
            )

        cot_ids: set[str] = set()
        with open(temp / "sft.jsonl", "w", encoding="utf-8") as destination:
            for row in load_jsonl(source_files["cot"]):
                _validate_row(row, "train")
                qa_id = row["qa_id"]
                if qa_id in cot_ids:
                    raise DataValidationError(f"Duplicate CoT qa_id: {qa_id}")
                cot_ids.add(qa_id)
                if qa_id not in train_identity:
                    raise DataValidationError(
                        f"CoT qa_id absent from final train QA: {qa_id}"
                    )
                if _identity(row) != train_identity[qa_id]:
                    raise DataValidationError(
                        f"CoT differs from final train question/options/answer/image: {qa_id}"
                    )
                image_path = (image_root / row["source_image"]).resolve()
                width, height = dimensions[str(image_path)]
                record = _record(row, image_path, width, height)
                record["response"] = _response(row)
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
                levels["sft"][row.get("level", "unknown")] += 1
        if len(cot_ids) != expected_cot:
            raise DataValidationError(
                f"Expected {expected_cot} CoT rows, found {len(cot_ids)}"
            )
        report = {
            "release_dir": str(release_dir.resolve()),
            "image_root": str(image_root.resolve()),
            "checksums": checksum_report,
            "train_qa": len(train_identity),
            "test_qa": test_count,
            "cot_train": len(cot_ids),
            "unique_train_images": len(dimensions),
            "test_disjoint_checked": check_test_disjoint,
            "levels": {name: dict(counts) for name, counts in levels.items()},
            "coordinate_convention": "original-image pixel xyxy",
            "prompt_fields": [
                "original image size",
                "image",
                "question",
                "sorted A/B/C/D choices",
            ],
            "derived_sha256": {
                name: sha256_file(temp / name) for name in ("rl.jsonl", "sft.jsonl")
            },
        }
        with open(temp / "validation.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        for name in ("rl.jsonl", "sft.jsonl", "validation.json"):
            os.replace(temp / name, output_dir / name)
    return report


def _record(
    row: Mapping[str, Any], image_path: Path, width: int, height: int
) -> dict[str, Any]:
    evidence = row.get("evidence")
    if not isinstance(evidence, dict) or not isinstance(evidence.get("nodes"), list):
        raise DataValidationError(
            f"{row['qa_id']}: missing question-specific evidence nodes"
        )
    return {
        "qa_id": row["qa_id"],
        "image_id": row["image_id"],
        "split": "train",
        "source_image": row["source_image"],
        "image": str(image_path),
        "image_path": str(image_path),
        "image_width": width,
        "image_height": height,
        "question": row["question"],
        "choices": _choices(row),
        "options": _choices(row),
        "answer": _answer(row),
        "answer_letter": _answer(row),
        "evidence": evidence,
        "level": row.get("level"),
        "template_id": row.get("template_id"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--sha256-file",
        help="Explicit full-hash lock; records discrepancies with stale release manifests",
    )
    parser.add_argument(
        "--allow-test-overlap",
        action="store_true",
        help="Disable disjointness checks (reported; not for benchmark training)",
    )
    parser.add_argument("--expected-train", type=int, default=167000)
    parser.add_argument("--expected-cot", type=int, default=57000)
    parser.add_argument("--expected-test", type=int, default=65000)
    args = parser.parse_args()
    report = prepare_release(
        args.release_dir,
        args.image_root,
        args.output_dir,
        sha256_path=args.sha256_file,
        check_test_disjoint=not args.allow_test_overlap,
        expected_train=args.expected_train,
        expected_cot=args.expected_cot,
        expected_test=args.expected_test,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
