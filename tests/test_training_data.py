"""Data integrity checks: split membership, stale annotations and prompt leakage."""

import copy
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from training.interactr1.data import (
    DataValidationError,
    load_jsonl,
    make_messages,
    prepare_release,
    sha256_file,
    validate_checksums,
)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.release = self.root / "release"
        self.images = self.root / "images"
        self.release.mkdir()
        # A train QA deliberately references an upstream test image directory.
        for name in ("test/a.jpg", "train/b.jpg"):
            path = self.images / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"image header mocked for unit test" + name.encode())
        self.train = {
            "qa_id": "train1",
            "image_id": "image1",
            "split": "train",
            "source_image": "test/a.jpg",
            "question": "What does the person do?",
            "choices": {"D": "run", "B": "sit", "A": "stand", "C": "walk"},
            "answer_letter": "A",
            "level": "Description",
            "evidence": {
                "nodes": [{"id": "h1", "category": "person", "bbox": [0, 0, 10, 10]}],
                "secret": "GT_REWARD_ONLY",
            },
        }
        self.test = dict(
            self.train,
            qa_id="test1",
            image_id="image2",
            split="test",
            source_image="train/b.jpg",
        )
        self.cot = copy.deepcopy(self.train)
        self.cot["cot"] = {
            "answer_letter": "A",
            "response_text": "<think>A person <bbox>[0, 0, 10, 10]</bbox> stands.</think><answer>A</answer>",
        }
        self.write_release()

    def write_release(self):
        for name, row in (
            ("qa_train.jsonl.gz", self.train),
            ("qa_test.jsonl.gz", self.test),
            ("cot_train.jsonl.gz", self.cot),
        ):
            with gzip.open(self.release / name, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        self.hashes = {
            path.name: sha256_file(path) for path in self.release.glob("*.gz")
        }
        (self.release / "sha256.json").write_text(json.dumps(self.hashes))
        (self.release / "manifest.json").write_text(
            json.dumps({"checksums": self.hashes})
        )

    def convert(self):
        with patch(
            "training.interactr1.data.image_dimensions", return_value=(640, 480)
        ):
            return prepare_release(
                self.release,
                self.images,
                self.root / "derived",
                expected_train=1,
                expected_cot=1,
                expected_test=1,
            )

    def test_original_folder_is_not_the_benchmark_split_and_prompt_has_no_gt(self):
        report = self.convert()
        self.assertTrue(report["test_disjoint_checked"])
        row = next(load_jsonl(self.root / "derived/sft.jsonl"))
        self.assertEqual(row["split"], "train")
        self.assertIn("/test/a.jpg", row["image"])
        self.assertEqual(row["evidence"]["secret"], "GT_REWARD_ONLY")
        messages = make_messages(row, image_max_pixels=1234)
        serialized = json.dumps(messages)
        self.assertNotIn("GT_REWARD_ONLY", serialized)
        self.assertNotIn(row["response"], serialized)
        self.assertNotIn("answer_letter", serialized)
        text = messages[1]["content"][1]["text"]
        self.assertIn("640 x 480", text)
        self.assertLess(text.index("A. stand"), text.index("B. sit"))
        self.assertEqual(messages[1]["content"][0]["max_pixels"], 1234)

    def test_stale_cot_question_is_rejected_without_publishing(self):
        self.cot["question"] = "Outdated question"
        self.write_release()
        with self.assertRaisesRegex(DataValidationError, "differs from final train"):
            self.convert()
        self.assertFalse((self.root / "derived/rl.jsonl").exists())

    def test_stale_cot_evidence_is_rejected_without_publishing(self):
        self.cot["evidence"]["nodes"][0]["bbox"] = [0, 0, 12, 12]
        self.write_release()
        with self.assertRaisesRegex(DataValidationError, "differs from final train"):
            self.convert()
        self.assertFalse((self.root / "derived/sft.jsonl").exists())

    def test_normalized_prompt_schema_is_global_and_does_not_read_targets(self):
        from training.interactr1.cot_normalization import NORMALIZATION_VERSION

        self.convert()
        row = next(load_jsonl(self.root / "derived/sft.jsonl"))
        row["prompt_schema_version"] = NORMALIZATION_VERSION
        first = make_messages(row)
        row["evidence"] = {"secret": "CHANGED_GT_ONLY"}
        row["answer_letter"] = "D"
        row["response"] = "CHANGED_TEACHER_ONLY"
        self.assertEqual(first, make_messages(row))
        self.assertIn("Entities:", first[0]["content"])
        self.assertNotIn("GT_REWARD_ONLY", json.dumps(first))
        row["prompt_schema_version"] = "unknown"
        with self.assertRaisesRegex(
            DataValidationError, "Unknown training prompt schema"
        ):
            make_messages(row)

    def test_stale_cot_response_answer_is_rejected(self):
        self.cot["cot"][
            "response_text"
        ] = "<think>Some rationale.</think><answer>B</answer>"
        self.write_release()
        with self.assertRaisesRegex(DataValidationError, "stale answer"):
            self.convert()

    def test_test_image_overlap_is_rejected_even_with_different_paths(self):
        self.test["image_id"] = self.train["image_id"]
        self.write_release()
        with self.assertRaisesRegex(DataValidationError, "image_id overlap"):
            self.convert()

    def test_test_source_overlap_is_rejected_even_with_different_ids(self):
        self.test["source_image"] = self.train["source_image"]
        self.write_release()
        with self.assertRaisesRegex(DataValidationError, "source_image overlap"):
            self.convert()

    def test_corrupted_data_fails_checksum(self):
        with open(self.release / "qa_train.jsonl.gz", "ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(DataValidationError, "SHA-256 mismatch"):
            validate_checksums(self.release)

    def test_different_names_with_identical_image_bytes_are_rejected(self):
        (self.images / "train/b.jpg").write_bytes(
            (self.images / "test/a.jpg").read_bytes()
        )
        with self.assertRaisesRegex(DataValidationError, "image-content overlap"):
            self.convert()

    def test_plain_hub_layout_and_text_manifest(self):
        for path in self.release.iterdir():
            path.unlink()
        data = self.release / "data"
        data.mkdir()
        for name, row in (
            ("train", self.train),
            ("test", self.test),
            ("cot_train", self.cot),
        ):
            (data / (name + ".jsonl")).write_text(json.dumps(row) + "\n")
        (self.release / "MANIFEST.sha256").write_text(
            "\n".join(
                f"{sha256_file(path)}  {path.relative_to(self.release)}"
                for path in data.iterdir()
            )
        )
        self.assertEqual(self.convert()["train_qa"], 1)

    def test_ambiguous_split_files_are_rejected(self):
        (self.release / "train.jsonl").write_text(json.dumps(self.train) + "\n")
        with self.assertRaisesRegex(DataValidationError, "exactly one train"):
            validate_checksums(self.release)

    def test_duplicate_options_are_rejected(self):
        self.train["choices"]["D"] = "  STAND  "
        self.write_release()
        with self.assertRaisesRegex(DataValidationError, "duplicate option"):
            self.convert()

    def test_explicit_lock_records_stale_manifest(self):
        lock = self.root / "lock.json"
        lock.write_text(json.dumps(self.hashes))
        stale = {name: "0" * 64 for name in self.hashes}
        (self.release / "manifest.json").write_text(json.dumps({"checksums": stale}))
        with self.assertRaisesRegex(DataValidationError, "manifests disagree"):
            validate_checksums(self.release)
        report = validate_checksums(self.release, lock)
        self.assertEqual(len(report["published_metadata_discrepancies"]), 3)

    def test_cot_must_belong_to_final_train(self):
        self.cot["qa_id"] = "orphan"
        self.write_release()
        with self.assertRaisesRegex(DataValidationError, "absent from final train"):
            self.convert()


if __name__ == "__main__":
    unittest.main()
