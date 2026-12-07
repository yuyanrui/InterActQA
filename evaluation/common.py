"""Input validation and answer parsing shared by inference and scoring."""

import gzip
import hashlib
import json
import re
from pathlib import Path

LEVELS = ("Description", "Explanation", "Prediction")
INSTRUCTION = (
    "Select the best answer to the above question based on the image. "
    "Think step by step, reasoning carefully about the visual evidence. "
    "Focus specifically on the entities mentioned in the question as they appear in the image. "
    "Respond with only the letter of the correct option."
)


def load_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    seen = set()
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("qa_id")
            if not isinstance(qid, str) or not qid or qid in seen:
                raise ValueError(f"Missing or duplicate qa_id at line {line_number}")
            seen.add(qid)
            yield row


def build_prompt(row, answer_format="letter"):
    choices = row.get("choices")
    if not isinstance(choices, dict) or set(choices) != set("ABCD"):
        raise ValueError("choices must contain exactly A/B/C/D")
    if not all(isinstance(v, str) and v.strip() for v in choices.values()):
        raise ValueError("choices must be nonempty strings")
    if len({v.strip().casefold() for v in choices.values()}) != 4:
        raise ValueError("duplicate option text")
    question = row.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    instruction = INSTRUCTION
    if answer_format == "tagged":
        instruction = (
            "Reason about the visual evidence inside <think>...</think>. "
            "Then give exactly one answer letter A, B, C, or D inside <answer>...</answer>."
        )
    # Do not serialize the record: labels, evidence, and CoTs stay out of requests.
    return (
        "Question:\n"
        + question
        + "\nOptions:\n"
        + "\n".join(f"{key}. {choices[key]}" for key in "ABCD")
        + "\n\nTask: "
        + instruction
    )


def parse_answer(content):
    if not isinstance(content, str):
        return None
    value = content.strip()
    patterns = (
        r"([ABCD])[.。]?",
        r"\(([ABCD])\)[.。]?",
        r"(?:Answer|Final answer|Correct answer|The correct answer is)\s*[:：]?\s*([ABCD])[.。]?",
        r"(?:<think>(?:(?!</?answer>).)*?</think>\s*)?<answer>\s*([ABCD])\s*</answer>",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, value, flags=re.I | re.S)
        if match:
            return match.group(1).upper()
    return None


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
