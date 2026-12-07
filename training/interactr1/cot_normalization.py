"""Normalize teacher CoT rationales with explicit entity and interaction grounding.

The original rationale text is retained verbatim in the output record. A
structured grounding summary sentence derived from the validated
question-specific ISG evidence is prepended, declaring each referenced entity
once with its bounding box and category alias, followed by its unary and binary
interaction labels (e.g., ``person_e1 performs the hold interaction toward
ball_e2``). Aliases resolve only within the same tagged sentence, and reward
extraction operates solely on the generated completion text.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping

from .rewards import (
    RewardEngine,
    _ALIAS,
    _BBOX,
    _STRUCTURE,
    _box,
    _evidence,
    canonical_label,
    format_reward,
)


NORMALIZATION_VERSION = "interactr1-evidence-audit-v1"

# Frozen benchmark taxonomy; this is global schema information, not a question's
# answer/evidence. Hyphens and underscores have the same canonical spelling.
TAXONOMY = tuple(
    """
anger arm-cross arms-akimbo beckon bow disgust fear gaze-following gaze-aversion
handshake hit hug leg-cross mutual-gaze neutral palm-out point sadness slouch
smile surprise wave adjust assemble block blow board break brush_with buy carry
catch chase check clean control cook cut cut_with direct drag dribble drink_with
drive dry eat eat_at exit feed fill flip flush fly greet grind groom herd hold
hop_on hose hunt inspect install jump kick kiss lasso launch lick lie_on lift
light load lose make milk move open operate pack paint park pay peel pet pick
pick_up pour pull push race read release repair ride row run sail scratch serve
set shear sign sip sit_at sit_on skateboard ski slide smell snowboard spin
squeeze stab stand_on stand_under stick stir stop_at straddle surf swing tag
take_photo talk_on teach text_on throw tie toast train turn walk wash watch wear
wield work_on_computer zip
""".split()
)
CANONICAL_TAXONOMY = frozenset(canonical_label(label) for label in TAXONOMY)

NORMALIZED_SYSTEM_PROMPT = (
    "You are a visual assistant answering a multiple-choice question about human interactions. "
    "Put all evidence and reasoning inside one <think>...</think> block, then return "
    "one uppercase letter A, B, C, or D inside one <answer>...</answer> block. "
    "First write a single evidence sentence beginning with 'Entities:'. Declare each "
    "question-relevant visible entity exactly once as category_eN "
    "<bbox>[x1,y1,x2,y2]</bbox>, where N is a unique positive integer and category "
    "is its object category in lowercase with underscores (use person for humans). "
    "Fold accents to ASCII and replace category punctuation with underscores. "
    "Boxes are original-image pixel xyxy coordinates, not normalized or resized. "
    "Use semicolons in that same sentence to state visible interactions: "
    "'The person_e1 performs the hold interaction toward the ball_e2' for a directed binary "
    "interaction, or 'The person_e1 performs the smile interaction' for a unary interaction. "
    "Use the declared aliases again without repeating their boxes. Do not assert "
    "hypothetical, future, or negated interactions as visible facts. After that "
    "sentence, explain the answer in ordinary prose without more bbox tags. "
    "Allowed interaction labels (use underscores in place of hyphens): "
    + ", ".join(canonical_label(label) for label in TAXONOMY)
    + "."
)


def _digest(value: Any) -> str:
    text = (
        value
        if isinstance(value, str)
        else json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_evidence_audit(evidence: Mapping[str, Any]) -> tuple[str, dict[str, int]]:
    """Render only existing validated graph nodes/tuples, without a teacher claim."""
    boxes, tuples = _evidence(evidence)
    if not boxes:
        raise ValueError("Cannot normalize a teacher against an empty evidence graph")
    unknown = {item.verb for item in tuples} - CANONICAL_TAXONOMY
    if unknown:
        raise ValueError(
            "Evidence has interaction labels outside the fixed 139-label taxonomy"
        )
    aliases = [
        canonical_label(node["category"], entity=True) + f"_e{index + 1}"
        for index, node in enumerate(evidence["nodes"])
    ]
    if not all(_ALIAS.fullmatch(alias) for alias in aliases):
        raise ValueError(
            "Evidence category cannot be represented by the documented category_eN grammar"
        )
    declarations = [
        alias + " <bbox>" + json.dumps(node["bbox"], separators=(",", ":")) + "</bbox>"
        for alias, node in zip(aliases, evidence["nodes"])
    ]
    clauses = []
    for item in sorted(
        tuples, key=lambda item: (item.entities, item.verb, item.labels)
    ):
        # A determiner makes rare category_eN names reliably nominal subjects
        # for the fixed English parser, including larger numeric suffixes.
        clause = f"The {aliases[item.entities[0]]} performs the {item.verb} interaction"
        if len(item.entities) == 2:
            clause += f" toward the {aliases[item.entities[1]]}"
        clauses.append(clause)
    sentence = "Entities: " + ", ".join(declarations)
    if clauses:
        sentence += "; " + "; ".join(clauses)
    sentence += "."
    return sentence, {
        "entity_count": len(boxes),
        "unary_tuple_count": sum(len(item.entities) == 1 for item in tuples),
        "binary_tuple_count": sum(len(item.entities) == 2 for item in tuples),
    }


def normalize_cot_response(
    response: str,
    evidence: Mapping[str, Any],
    answer_letter: str,
    *,
    alignment_verified: bool,
    reward_engine: RewardEngine | None = None,
) -> dict[str, Any]:
    """Normalize an already aligned REAL teacher; never fabricate missing reasoning.

    ``alignment_verified`` is a required acknowledgement from the recovery/data
    validation layer. This function cannot establish semantic QA alignment from
    response/evidence alone, and must not be used to repair orphan/stale CoTs.
    If an engine is supplied, require every rendered tuple to be recoverable.
    """
    if alignment_verified is not True:
        raise ValueError(
            "Teacher/question/answer/evidence alignment must be verified before normalization"
        )
    if not isinstance(response, str):
        raise ValueError("Normalization requires an existing teacher response")
    match = _STRUCTURE.fullmatch(response)
    if (
        not match
        or not match.group(1).strip()
        or answer_letter not in {"A", "B", "C", "D"}
        or match.group(2).strip() != answer_letter
    ):
        raise ValueError(
            "Teacher response is empty, malformed, or disagrees with the validated answer"
        )
    if any(
        response.count(tag) != 1
        for tag in ("<think>", "</think>", "<answer>", "</answer>")
    ):
        raise ValueError(
            "Teacher response contains duplicate/nested reasoning or answer blocks"
        )
    if format_reward(response) != 1.0:
        raise ValueError("Teacher response has malformed or out-of-scope bbox markup")
    trace = match.group(1).strip()
    original_boxes = list(_BBOX.finditer(trace))
    if trace.count("<bbox>") != len(original_boxes) or trace.count("</bbox>") != len(
        original_boxes
    ):
        raise ValueError("Teacher has malformed/nested bbox tags")
    for box in original_boxes:
        try:
            valid = _box(json.loads(box.group(1))) is not None
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("Teacher has invalid bbox coordinate syntax")
    # Retain all words AND coordinate literals. Only the markup giving a box
    # reward significance is removed from the original teacher reasoning.
    retained_rationale = _BBOX.sub(lambda item: item.group(1), trace)
    audit, counts = render_evidence_audit(evidence)
    normalized = f"<think>{audit}\n\nReasoning: {retained_rationale}</think><answer>{answer_letter}</answer>"
    metadata: dict[str, Any] = {
        "version": NORMALIZATION_VERSION,
        "kind": "derived_graph_audit_augmentation_of_verified_teacher",
        "alignment_verified_by_caller": True,
        "teacher_response_sha256": _digest(response),
        "evidence_sha256": _digest(evidence),
        "original_bbox_occurrences": len(original_boxes),
        "original_reasoning_edit": "remove_bbox_markup_only_preserve_words_and_coordinate_literals",
        "audit_source": "existing_question_specific_evidence_not_new_teacher_reasoning",
        **counts,
    }
    if reward_engine is not None:
        score = reward_engine.score(normalized, evidence, answer_letter)
        expected_interaction = (
            1.0 if counts["unary_tuple_count"] + counts["binary_tuple_count"] else 0.0
        )
        if any(
            abs(score[key] - value) > 1e-9
            for key, value in {
                "accuracy": 1.0,
                "format": 1.0,
                "grounding": 1.0,
                "interaction": expected_interaction,
            }.items()
        ):
            raise ValueError(
                f"Normalized target is not fully recovered by the fixed parser: {score}"
            )
        metadata["validated_reward_components"] = score
    return {
        "response": normalized,
        "teacher_response_original": response,
        "cot_normalization": metadata,
    }


def make_normalized_record(
    row: Mapping[str, Any],
    *,
    alignment_verified: bool,
    reward_engine: RewardEngine | None = None,
) -> dict[str, Any]:
    """Return a derived prepared training row; leave the input/source release intact."""
    evidence = row.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Prepared teacher row needs an evidence graph")
    answer = row.get("answer_letter", row.get("answer"))
    source = row.get("teacher_response_original", row.get("response"))
    if source is None and isinstance(row.get("cot"), dict):
        source = row["cot"].get("response_text")
    fields = normalize_cot_response(
        source,
        evidence,
        answer,
        alignment_verified=alignment_verified,
        reward_engine=reward_engine,
    )
    return {**row, **fields}
