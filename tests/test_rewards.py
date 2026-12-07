"""Formula, adversarial-format, and trained dependency-parser reward checks.

Parser tests require ``pip install spacy`` plus ``en_core_web_sm``; a skipped
parser test is not validation of the interaction reward. CI/training preflight
should run these tests in the same environment containing the required model.
"""

import copy
import sys
from types import SimpleNamespace

import pytest

from training.interactr1.rewards import (
    Interaction,
    RewardEngine,
    accuracy_reward,
    box_iou,
    format_reward,
    interaction_f1,
    match_boxes,
)
from training.interactr1.cot_normalization import (
    CANONICAL_TAXONOMY,
    TAXONOMY,
    NORMALIZATION_VERSION,
    make_normalized_record,
    normalize_cot_response,
    render_evidence_audit,
)


PERSON = (10.0, 10.0, 100.0, 200.0)
BALL = (120.0, 100.0, 150.0, 130.0)
OTHER = (220.0, 10.0, 310.0, 200.0)


def tag(box):
    return "<bbox>[" + ",".join(str(x) for x in box) + "]</bbox>"


def completion(trace, answer="A"):
    return f"<think>{trace}</think><answer>{answer}</answer>"


def graph(verb="hold", target_category="ball"):
    return {
        "nodes": [
            {
                "id": "h1",
                "category": "person",
                "bbox": list(PERSON),
                "attributes": {"unary_interactions": []},
            },
            {
                "id": "o1",
                "category": target_category,
                "bbox": list(BALL),
                "attributes": {"unary_interactions": []},
            },
        ],
        "interactions": [{"subject": "h1", "target": "o1", "interaction": verb}],
    }


@pytest.fixture(scope="module")
def engine():
    pytest.importorskip(
        "spacy", reason="Real spaCy dependency-parser tests require spaCy"
    )
    pytest.importorskip(
        "en_core_web_sm",
        reason="Real parser model required; there is no blank-model fallback",
    )
    return RewardEngine()


def test_hungarian_is_global_not_greedy():
    # First prediction slightly favors GT 0, but prediction 1 has no alternative.
    pred = [(0.0, 0.0, 15.0, 10.0), (0.0, 0.0, 10.0, 10.0)]
    gold = [(0.0, 0.0, 10.0, 10.0), (10.0, 0.0, 20.0, 10.0)]
    score, aligned = match_boxes(pred, gold)
    assert score == pytest.approx((1 + 0.25) / 2)
    assert aligned[0][0] == 1
    assert aligned[1][0] == 0


def test_grounding_duplicates_and_missing_boxes_are_penalized():
    assert match_boxes([PERSON, PERSON], [PERSON])[0] == pytest.approx(0.5)
    assert match_boxes([PERSON], [PERSON, BALL])[0] == pytest.approx(0.5)
    assert match_boxes([PERSON, None], [PERSON])[0] == pytest.approx(0.5)
    assert match_boxes([], [PERSON]) == (0.0, {})
    assert match_boxes([PERSON], []) == (0.0, {})


def test_iou_uses_raw_pixel_xyxy():
    assert box_iou((1000, 1000, 3000, 3000), (2000, 2000, 4000, 4000)) == pytest.approx(
        1 / 7
    )
    assert box_iou(PERSON, PERSON) == 1
    assert box_iou(PERSON, BALL) == 0
    assert box_iou(None, PERSON) == 0


@pytest.mark.parametrize(
    "answer", ["a", "A.", "Option A", "A or B", "(A)", "<answer>A</answer>", ""]
)
def test_accuracy_is_strict_single_letter(answer):
    assert accuracy_reward(completion("reason", answer), "A") == 0


def test_accuracy_accepts_whitespace_but_not_duplicate_blocks():
    assert accuracy_reward(completion("reason", " A\n"), "A") == 1
    assert accuracy_reward(completion("reason") + "<answer>A</answer>", "A") == 0
    with pytest.raises(ValueError):
        accuracy_reward(completion("reason"), "E")


def test_format_components_are_independent():
    assert format_reward(completion("The man " + tag(PERSON))) == 1
    assert (
        format_reward(completion("reason") + tag(PERSON)) == 0
    )  # extra text + exterior bbox
    assert format_reward(completion("reason", "A " + tag(PERSON))) == 0.5
    assert format_reward("<think>reason</think>") == 0.5
    assert format_reward("reason<answer>A</answer>") == 0


@pytest.mark.parametrize(
    "trace",
    [
        "<bbox>[1,2,3,4]",
        "</bbox>",
        "<bbox><bbox>[1,2,3,4]</bbox></bbox>",
        "<BBOX>[1,2,3,4]</BBOX>",
        "<bbox x='1'>[1,2,3,4]</bbox>",
    ],
)
def test_malformed_bbox_loses_ground_format(trace):
    assert format_reward(completion(trace)) == 0.5


def test_empty_bbox_policy():
    assert format_reward(completion("reason without boxes")) == 1
    assert interaction_f1(set(), set(), {}, 0.7) == 0


def test_tuple_matching_enforces_labels_direction_iou_and_global_assignment():
    gold = {Interaction((0, 1), ("person", "ball"), "hold")}
    alignment = {0: (0, 0.7), 1: (1, 1.0)}
    assert interaction_f1(gold, gold, alignment, 0.7) == 1
    assert interaction_f1(gold, gold, {0: (0, 0.6999), 1: (1, 1.0)}, 0.7) == 0
    assert interaction_f1(gold, gold, {0: (1, 1.0), 1: (0, 1.0)}, 0.7) == 0
    for wrong in [
        Interaction((1, 0), ("ball", "person"), "hold"),
        Interaction((0, 1), ("person", "dog"), "hold"),
        Interaction((0, 1), ("person", "ball"), "throw"),
    ]:
        assert interaction_f1({wrong}, gold, alignment, 0.7) == 0
    extra = gold | {Interaction((0,), ("person",), "smile")}
    assert interaction_f1(extra, gold, alignment, 0.7) == pytest.approx(2 / 3)


def test_missing_model_is_fatal(monkeypatch):
    def missing(*args, **kwargs):
        raise OSError("model missing")

    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace(load=missing))
    with pytest.raises(RuntimeError, match="No fallback"):
        RewardEngine("missing_model")


def test_blank_pipeline_is_fatal(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "spacy",
        SimpleNamespace(load=lambda *args, **kwargs: SimpleNamespace(pipe_names=[])),
    )
    with pytest.raises(RuntimeError, match="blank pipelines"):
        RewardEngine()


def test_real_parser_binary_and_score_api(engine):
    trace = f"The man {tag(PERSON)} is holding the ball {tag(BALL)}."
    reward = engine.score(completion(trace), graph(), "A")
    assert reward == {
        "accuracy": 1,
        "format": 1,
        "grounding": 1,
        "interaction": 1,
        "total": 4,
    }
    record = {"evidence": graph(), "answer_letter": "A"}
    assert engine.score(completion(trace), record) == reward


def test_real_parser_is_ground_truth_independent(engine):
    trace = f"The man {tag(PERSON)} is holding the ball {tag(BALL)}."
    original = engine.extract(trace)
    assert engine.score(completion(trace), graph("throw"), "A")["interaction"] == 0
    assert (
        engine.score(completion(trace), graph(target_category="dog"), "A")[
            "interaction"
        ]
        == 0
    )
    assert engine.extract(trace) == original
    assert Interaction((0, 1), ("person", "ball"), "hold") in original[1]


def test_real_parser_direction_and_passive(engine):
    passive = f"The ball {tag(BALL)} is held by the man {tag(PERSON)}."
    wrong = f"The ball {tag(BALL)} is holding the man {tag(PERSON)}."
    assert engine.score(completion(passive), graph(), "A")["interaction"] == 1
    assert engine.score(completion(wrong), graph(), "A")["interaction"] == 0


def test_real_parser_unary_conjunction_and_negation(engine):
    evidence = graph()
    evidence["nodes"] = evidence["nodes"][:1]
    evidence["interactions"] = []
    evidence["nodes"][0]["attributes"]["unary_interactions"] = ["smile", "wave"]
    trace = f"The woman {tag(PERSON)} is smiling and waving."
    assert engine.score(completion(trace), evidence, "A")["interaction"] == 1
    negated = f"The man {tag(PERSON)} is not holding the ball {tag(BALL)}."
    assert engine.score(completion(negated), graph(), "A")["interaction"] == 0


def test_real_parser_duplicate_and_invalid_boxes(engine):
    trace = f"The man {tag(PERSON)} {tag(PERSON)} is holding the ball {tag(BALL)}."
    result = engine.score(completion(trace), graph(), "A")
    assert result["grounding"] == pytest.approx(2 / 3)
    assert result["interaction"] == pytest.approx(2 / 3)
    trace = f"The man <bbox>[NaN,0,10,10]</bbox> is holding the ball {tag(BALL)}."
    assert engine.score(completion(trace), graph(), "A")["grounding"] == pytest.approx(
        0.5
    )


def test_real_parser_empty_trace_and_invalid_evidence(engine):
    result = engine.score(completion("There are no grounded entities."), graph(), "A")
    assert result["grounding"] == result["interaction"] == 0
    broken = copy.deepcopy(graph())
    broken["interactions"][0]["target"] = "absent"
    with pytest.raises(ValueError, match="endpoint"):
        engine.score(completion("reason"), broken, "A")


def test_real_parser_does_not_reward_lexical_bag_of_words(engine):
    trace = f"The man {tag(PERSON)} is beside the ball {tag(BALL)}. The word holding is mentioned here."
    assert engine.score(completion(trace), graph(), "A")["interaction"] == 0


def test_real_parser_prepositional_relation(engine):
    trace = f"The woman {tag(PERSON)} is sitting on the chair {tag(BALL)}."
    assert (
        engine.score(completion(trace), graph("sit_on", "chair"), "A")["interaction"]
        == 1
    )


@pytest.mark.parametrize(
    "mention",
    [
        "The man in a blue shirt",
        "The woman in red",
        "The individual",
        "The person with glasses",
        "The man at",
        "The man located at",
    ],
)
def test_natural_entity_heads_and_location_connectors(engine, mention):
    trace = f"{mention} {tag(PERSON)} is holding the ball {tag(BALL)}."
    assert engine.score(completion(trace), graph(), "A")["interaction"] == 1


def test_identified_as_keeps_subject_and_following_predicate(engine):
    trace = (
        f"The man is identified as {tag(PERSON)} and is holding the ball {tag(BALL)}."
    )
    assert engine.score(completion(trace), graph(), "A")["interaction"] == 1


def test_descriptor_lifting_never_steals_an_action_object(engine):
    trace = f"The man {tag(PERSON)} is holding the ball {tag(BALL)}."
    _, extracted = engine.extract(trace)
    assert extracted == {Interaction((0, 1), ("person", "ball"), "hold")}


@pytest.mark.parametrize(
    "verb,clause",
    [
        ("arm-cross", "crosses his arms"),
        ("leg-cross", "crosses his legs"),
        ("arms-akimbo", "keeps his arms akimbo"),
        ("palm-out", "holds his palm outward"),
        ("anger", "shows anger"),
        ("sadness", "is sad"),
        ("disgust", "shows disgust"),
        ("fear", "is afraid"),
    ],
)
def test_natural_unary_paraphrases_outside_controlled_renderer(engine, verb, clause):
    evidence = graph()
    evidence["nodes"] = evidence["nodes"][:1]
    evidence["nodes"][0]["attributes"]["unary_interactions"] = [verb]
    evidence["interactions"] = []
    trace = f"The man {tag(PERSON)} {clause}."
    assert engine.score(completion(trace), evidence, "A")["interaction"] == 1


def test_relative_clause_and_main_clause_both_remain_grounded(engine):
    evidence = graph()
    evidence["nodes"][0]["attributes"]["unary_interactions"] = ["smile"]
    trace = f"The man {tag(PERSON)}, who is holding the ball {tag(BALL)}, is smiling."
    assert engine.score(completion(trace), evidence, "A")["interaction"] == 1


@pytest.mark.parametrize("label", TAXONOMY)
@pytest.mark.parametrize("arity", [1, 2])
def test_every_frozen_taxonomy_label_survives_dependency_extraction(
    engine, label, arity
):
    # This tests the independently trained dependency model, not merely the
    # renderer's strings: ROOT/subject/object/modifier/toward links must survive.
    evidence = graph(label)
    if arity == 1:
        evidence["interactions"] = []
        evidence["nodes"][0]["attributes"]["unary_interactions"] = [label]
    source = completion("The photograph supports the selected option.")
    result = normalize_cot_response(
        source, evidence, "A", alignment_verified=True, reward_engine=engine
    )
    assert (
        result["cot_normalization"]["validated_reward_components"]["interaction"] == 1
    )
    assert result["response"].count("<bbox>") == len(evidence["nodes"])


def test_frozen_taxonomy_contract_is_139_distinct_labels():
    assert len(TAXONOMY) == len(CANONICAL_TAXONOMY) == 139


def test_evidence_audit_supports_shared_entities_and_many_predicates(engine):
    evidence = graph()
    evidence["nodes"].append(
        {
            "id": "h2",
            "category": "person",
            "bbox": list(OTHER),
            "attributes": {"unary_interactions": ["arm-cross", "neutral"]},
        }
    )
    evidence["nodes"][0]["attributes"]["unary_interactions"] = [
        "smile",
        "wave",
        "palm-out",
    ]
    evidence["interactions"].extend(
        [
            {"subject": "h2", "target": "h1", "interaction": "watch"},
            {"subject": "h1", "target": "h2", "interaction": "greet"},
            {"subject": "h2", "target": "o1", "interaction": "hold"},
        ]
    )
    result = normalize_cot_response(
        completion("The people may act later, but the answer is A."),
        evidence,
        "A",
        alignment_verified=True,
        reward_engine=engine,
    )
    assert result["response"].count("<bbox>") == 3
    assert engine.score(result["response"], evidence, "A")["total"] == 4


def test_normalization_preserves_teacher_and_requires_alignment(engine):
    original = completion(
        f"The man {tag(PERSON)} is visible. If he moves later, the result may change."
    )
    row = {
        "response": original,
        "evidence": graph(),
        "answer_letter": "A",
        "source_teacher_id": "source-7",
    }
    normalized = make_normalized_record(
        row, alignment_verified=True, reward_engine=engine
    )
    assert row["response"] == original
    assert normalized["teacher_response_original"] == original
    assert normalized["source_teacher_id"] == "source-7"
    assert normalized["cot_normalization"]["version"] == NORMALIZATION_VERSION
    assert "If he moves later, the result may change." in normalized["response"]
    assert "[10.0,10.0,100.0,200.0]" in normalized["response"]
    assert normalized["response"].split("Reasoning:", 1)[1].count("<bbox>") == 0
    assert (
        make_normalized_record(
            normalized, alignment_verified=True, reward_engine=engine
        )
        == normalized
    )
    with pytest.raises(ValueError, match="alignment"):
        make_normalized_record(row, alignment_verified=False)
    with pytest.raises(ValueError, match="disagrees"):
        normalize_cot_response(original, graph(), "B", alignment_verified=True)
    with pytest.raises(ValueError, match="empty"):
        normalize_cot_response(
            "<think></think><answer>A</answer>", graph(), "A", alignment_verified=True
        )


def test_empty_interaction_evidence_does_not_invent_a_reward(engine):
    evidence = graph()
    evidence["interactions"] = []
    normalized = normalize_cot_response(
        completion("A person and a ball are visible."),
        evidence,
        "A",
        alignment_verified=True,
        reward_engine=engine,
    )
    assert (
        normalized["cot_normalization"]["validated_reward_components"]["interaction"]
        == 0
    )
    assert "performs" not in normalized["response"]


@pytest.mark.parametrize(
    "replacement",
    [
        "does not perform the hold interaction toward the ball_e2",
        "may perform the hold interaction toward the ball_e2",
        "performs the throw interaction toward the ball_e2",
    ],
)
def test_controlled_predicates_reject_negation_future_and_wrong_labels(
    engine, replacement
):
    audit, _ = render_evidence_audit(graph())
    altered = audit.replace(
        "performs the hold interaction toward the ball_e2", replacement
    )
    assert engine.score(completion(altered), graph(), "A")["interaction"] == 0


def test_controlled_aliases_are_text_only_and_sentence_local(engine):
    audit, _ = render_evidence_audit(graph())
    assert engine.score(completion(audit), graph(), "A")["interaction"] == 1
    assert engine.score(completion(audit), graph("throw"), "A")["interaction"] == 0
    assert (
        engine.score(completion(audit), graph(target_category="dog"), "A")[
            "interaction"
        ]
        == 0
    )
    assert (
        engine.score(completion(audit.replace("ball_e2", "dog_e2")), graph(), "A")[
            "interaction"
        ]
        == 0
    )
    # A declaration in another sentence cannot ground a later untagged assertion.
    assert (
        engine.score(completion(audit.replace(";", ".", 1)), graph(), "A")[
            "interaction"
        ]
        == 0
    )
    swapped = audit.replace(
        "person_e1 performs the hold interaction toward the ball_e2",
        "ball_e2 performs the hold interaction toward the person_e1",
    )
    assert engine.score(completion(swapped), graph(), "A")["interaction"] == 0


def test_controlled_label_in_unrelated_words_is_not_an_assertion(engine):
    declaration = f"Entities: person_e1 {tag(PERSON)}, ball_e2 {tag(BALL)}"
    trace = declaration + "; the manual mentions the hold interaction toward ball_e2."
    assert engine.score(completion(trace), graph(), "A")["interaction"] == 0


def test_controlled_duplicate_declarations_still_pay_duplicate_box_penalty(engine):
    audit, _ = render_evidence_audit(graph())
    audit = audit.replace("Entities:", f"Entities: person_e1 {tag(PERSON)},", 1)
    result = engine.score(completion(audit), graph(), "A")
    assert result["grounding"] == pytest.approx(2 / 3)
    assert result["interaction"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("category", ["person's hand", "café table", "worker’s glove"])
def test_entity_spelling_normalization_is_global_and_text_derived(engine, category):
    evidence = graph(target_category=category)
    result = normalize_cot_response(
        completion("The image supports A."),
        evidence,
        "A",
        alignment_verified=True,
        reward_engine=engine,
    )
    assert engine.score(result["response"], evidence, "A")["interaction"] == 1
    assert (
        engine.score(
            result["response"], graph(target_category="unrelated object"), "A"
        )["interaction"]
        == 0
    )


def test_all_alias_positions_remain_entities_not_inventory_predicates(engine):
    evidence = {
        "nodes": [
            {
                "id": f"h{i}",
                "category": "person",
                "bbox": [i * 20, 0, i * 20 + 10, 10],
                "attributes": {"unary_interactions": ["neutral"]},
            }
            for i in range(34)
        ],
        "interactions": [
            {"subject": f"h{i}", "target": f"h{i+1}", "interaction": "watch"}
            for i in range(33)
        ],
    }
    result = normalize_cot_response(
        completion("The people are visible."),
        evidence,
        "A",
        alignment_verified=True,
        reward_engine=engine,
    )
    assert engine.score(result["response"], evidence, "A")["interaction"] == 1


def test_duplicate_ground_truth_boxes_keep_stable_one_to_one_alignment(engine):
    evidence = graph()
    evidence["nodes"][1]["bbox"] = list(PERSON)
    result = normalize_cot_response(
        completion("The image supports A."),
        evidence,
        "A",
        alignment_verified=True,
        reward_engine=engine,
    )
    assert engine.score(result["response"], evidence, "A")["total"] == 4
