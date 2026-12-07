import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.common import LEVELS, build_prompt, load_rows, parse_answer
from evaluation.evaluate import predict
from evaluation.score import score


class EvaluationTests(unittest.TestCase):
    def row(self):
        return {
            "qa_id": "q1",
            "question": "What is visible?",
            "level": "Description",
            "source_image": "sample.jpg",
            "choices": dict(zip("ABCD", ["run", "sit", "stand", "walk"])),
            "answer_letter": "C",
            "evidence": {"private": "SECRET_EVIDENCE"},
            "cot": {"rationale": "SECRET_TEACHER"},
        }

    def test_prompt_does_not_include_privileged_fields(self):
        row = self.row()
        altered = copy.deepcopy(row)
        altered.update(answer_letter="A", evidence="DIFFERENT", cot="DIFFERENT")
        self.assertEqual(build_prompt(row), build_prompt(altered))
        self.assertNotIn("SECRET", build_prompt(row))
        self.assertIn("A. run\nB. sit\nC. stand\nD. walk", build_prompt(row))

    def test_strict_parser_rejects_ambiguous_outputs(self):
        for text, expected in [
            ("B", "B"),
            ("Final answer: D.", "D"),
            ("<think>Visual evidence.</think><answer>A</answer>", "A"),
            ("A or B", None),
            ("I cannot tell. B", None),
            ("<answer>A</answer><answer>B</answer>", None),
        ]:
            self.assertEqual(parse_answer(text), expected)

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            path.write_text((json.dumps(self.row()) + "\n") * 2)
            with self.assertRaises(ValueError):
                list(load_rows(path))

    def test_macro_is_not_question_weighted_and_failures_count(self):
        refs = [
            dict(self.row(), qa_id=str(i), level=level)
            for i, level in enumerate([LEVELS[0], LEVELS[0], LEVELS[1], LEVELS[2]])
        ]
        preds = [
            {
                "qa_id": str(i),
                "prediction": "C" if i < 2 else None,
                "status": "complete" if i < 2 else "technical_error",
            }
            for i in range(4)
        ]
        result = score(refs, preds)
        self.assertEqual(result["overall_accuracy"], 50)
        self.assertAlmostEqual(result["macro_accuracy"], 100 / 3)
        with self.assertRaises(ValueError):
            score(refs, preds[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            score(refs, preds + preds[:1])

    def test_malformed_returned_answer_is_not_retried(self):
        args = SimpleNamespace(
            image_root="images",
            max_image_side=0,
            answer_format="letter",
            model="test-model",
            base_url="http://localhost:8000/v1",
            max_tokens=32,
            timeout=1,
            retries=2,
        )
        payload = {
            "choices": [{"message": {"content": "A or B"}, "finish_reason": "stop"}]
        }

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(payload).encode()

        with (
            patch(
                "evaluation.evaluate.image_content", return_value={"type": "image_url"}
            ),
            patch(
                "evaluation.evaluate.urllib.request.urlopen", return_value=Response()
            ) as call,
        ):
            result = predict(self.row(), args)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(result["status"], "invalid_response")
        request = call.call_args.args[0]
        self.assertNotIn(b"SECRET", request.data)


if __name__ == "__main__":
    unittest.main()
