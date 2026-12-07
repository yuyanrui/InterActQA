"""InterActR1 reward functions (accuracy, format, entity grounding, and interaction-aware).

Uses scipy Hungarian matching for entity grounding and spaCy dependency parsing
for extracting interaction tuples from ``<think>...</think>`` traces:

* Boxes use original-image xyxy pixels. Every closed bbox occurrence inside the
  unique think block counts, including duplicates and invalid numeric boxes;
  invalid boxes receive zero IoU. Grounding uses scipy Hungarian assignment.
* Entity tags bind to the preceding noun phrase, including its descriptive
  clothing modifiers and the explicit connectors at/located at/identified as.
  Categories come exclusively from generated text. Human nouns are normalized
  to person; other compounds are preserved. Explicit aliases such as person_e1
  may refer back to a tagged declaration within the SAME punctuation-delimited
  sentence.
* Semicolon clauses are parsed separately for robust dependency analysis.
  Controlled assertions such as
  ``person_e1 performs the hold interaction toward ball_e2`` are parsed via
  dependency subjects, the modified object ``interaction``, and a ``toward``
  complement. For parsing only, explicit ``category_eN`` tokens are projected
  to the common noun ``entity`` while a character-offset map retains the
  original alias, category, and bbox attachment.
* Verb lemmas, active/passive dependencies, conjunctions, relative clauses,
  adjectival predicates, and a prepositional-verb lexicon produce directed
  binary triplets and unary pairs. Negation creates a distinct ``not_`` label.
* Format base requires one think followed by one answer, without extra prose.
  Format grounding requires balanced, unnested bbox tags all inside the unique
  think block. Traces without bbox tags receive zero grounding and interaction
  rewards. When both tuple sets are empty, the interaction reward is zero.
* Accuracy requires exactly one answer block containing a single uppercase A-D
  (surrounding whitespace allowed). Free text, multiple answers, and lowercase
  answers are scored as incorrect.

Usage: RewardEngine().score(completion, evidence, answer="B"). Passing a whole
record containing ``evidence`` and ``answer_letter`` is also supported.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


Box = tuple[float, float, float, float]
_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_BBOX = re.compile(r"<bbox>(.*?)</bbox>", re.DOTALL)
_STRUCTURE = re.compile(
    r"\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*", re.DOTALL
)
_TAG = re.compile(r"</?bbox>")
_PEOPLE = frozenset(
    "person people man men woman women boy boys girl girls human humans child children adult adults gentleman lady gentlemen ladies individual individuals male males female females someone somebody".split()
)
_ADJECTIVES = {
    "angry": "anger",
    "sad": "sadness",
    "afraid": "fear",
    "fearful": "fear",
    "surprised": "surprise",
    "disgusted": "disgust",
    "seated": "sit",
    "crossed": "cross",
}
_PREPOSITIONAL = frozenset(
    {
        "brush_with",
        "cut_with",
        "drink_with",
        "eat_at",
        "hop_on",
        "lie_on",
        "sit_at",
        "sit_on",
        "stand_on",
        "stand_under",
        "stop_at",
        "talk_on",
        "text_on",
        "work_on",
        "point_at",
        "look_at",
        "gaze_at",
    }
)
_ALIAS = re.compile(r"(?P<category>[a-z][a-z0-9]*(?:_[a-z0-9]+)*)_e[1-9][0-9]*", re.I)
_DESCRIPTIVE = frozenset(
    "shirt jacket coat clothes clothing dress suit uniform trouser trousers pant pants shorts hat cap glasses sleeve sleeves blue red white black green yellow orange pink purple brown grey gray front back left right middle center centre foreground background".split()
)
_META_VERBS = frozenset(
    "identify locate name label describe depict represent include indicate suggest appear seem".split()
)
_EMOTIONS = frozenset("anger disgust fear sadness surprise neutral".split())
_SUBJECT_DEPS = frozenset({"nsubj", "csubj"})
_PASSIVE_DEPS = frozenset({"nsubjpass", "nsubj:pass"})


def _entity_alias(token: Any) -> str | None:
    original = token.doc.user_data.get("interactr1_aliases", {}).get(
        token.i, token.text
    )
    return original if _ALIAS.fullmatch(original) else None


def _entity_label(token: Any) -> str:
    original = _entity_alias(token)
    alias = _ALIAS.fullmatch(original) if original is not None else None
    if alias:
        return canonical_label(alias.group("category"), entity=True)
    if canonical_label(token.lemma_, entity=True) == "person":
        return "person"
    compounds = sorted(
        [child for child in token.children if child.dep_ == "compound"] + [token],
        key=lambda item: item.i,
    )
    return canonical_label(" ".join(item.lemma_ for item in compounds), entity=True)


def _mention_root(doc: Any, text: str, anchor: int) -> Any | None:
    """Resolve an explicit box attachment, using only the local dependency tree."""
    preceding = [
        token
        for token in doc
        if token.idx + len(token) <= anchor
        and not token.is_space
        and (not token.is_punct or _entity_alias(token))
    ]
    if not preceding:
        return None
    last = preceding[-1]
    if text[last.idx + len(last) : anchor].strip(" \t\r\n,:()"):
        return None
    # Explicit text aliases are valid even if spaCy tags an unusual name as X
    # or INTJ instead of a noun. Later relation roles still require dependencies.
    if _entity_alias(last):
        return last
    if last.lower_ in {"at", "as"}:
        head = last.head
        if head.pos_ in {"NOUN", "PROPN"}:
            return head
        if head.lemma_ in {"identify", "locate", "label", "name", "be"}:
            subjects = [
                child
                for child in head.children
                if child.dep_ in _SUBJECT_DEPS | _PASSIVE_DEPS
            ]
            if len(subjects) == 1:
                return subjects[0]
            if head.dep_ in {"acl", "relcl"} and head.head.pos_ in {"NOUN", "PROPN"}:
                return head.head
        return None
    chunks = [
        chunk
        for chunk in doc.noun_chunks
        if chunk.end_char <= anchor
        and not text[chunk.end_char : anchor].strip(" \t\r\n,:")
    ]
    root = max(chunks, key=lambda chunk: chunk.end_char).root if chunks else last
    # "the man in a blue shirt <bbox>" denotes the head man, not the shirt.
    # Restrict lifting to a fixed descriptive lexicon under an explicit human
    # head; never lift arbitrary objects in e.g. "man holding a ball <bbox>".
    while (
        (root.lemma_.lower() in _DESCRIPTIVE or root.lower_ in _DESCRIPTIVE)
        and root.dep_ == "pobj"
        and root.head.lower_ in {"in", "with", "at", "on"}
    ):
        head = root.head.head
        if canonical_label(head.lemma_, entity=True) != "person":
            break
        root = head
    if root.pos_ not in {"NOUN", "PROPN", "PRON"}:
        return None
    return root


def canonical_label(value: str, *, entity: bool = False) -> str:
    """Fixed lexical normalization, independent of the comparison evidence."""
    label = re.sub(r"[\s_-]+", "_", value.strip().lower())
    if entity:
        label = "".join(
            character
            for character in unicodedata.normalize("NFKD", label)
            if not unicodedata.combining(character)
        )
        label = re.sub(r"[^a-z0-9]+", "_", label).strip("_")
        return "person" if label in _PEOPLE else label
    return _ADJECTIVES.get(label, label)


def _box(value: Any) -> Box | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) for x in value):
        return None
    result = tuple(float(x) for x in value)
    if not all(math.isfinite(x) and x >= 0 for x in result):
        return None
    return result if result[2] > result[0] and result[3] > result[1] else None


def box_iou(a: Box | None, b: Box | None) -> float:
    if a is None or b is None:
        return 0.0
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match_boxes(
    predicted: Sequence[Box | None], expected: Sequence[Box]
) -> tuple[float, dict[int, tuple[int, float]]]:
    """Return Eq. (grounding_reward), and the single global box assignment."""
    if not predicted or not expected:
        return 0.0, {}
    ious = np.asarray(
        [[box_iou(a, b) for b in expected] for a in predicted], dtype=np.float64
    )
    rows, cols = linear_sum_assignment(-ious)
    matches = {int(i): (int(j), float(ious[i, j])) for i, j in zip(rows, cols)}
    return float(ious[rows, cols].sum() / max(len(predicted), len(expected))), matches


@dataclass(frozen=True)
class Interaction:
    entities: tuple[int, ...]
    labels: tuple[str, ...]
    verb: str


def interaction_f1(
    predicted: set[Interaction],
    expected: set[Interaction],
    alignment: Mapping[int, tuple[int, float]],
    threshold: float,
) -> float:
    """Exact directed tuple labels plus the global one-to-one box assignment."""
    if not predicted or not expected:
        return 0.0
    pred, gold = list(predicted), list(expected)
    correct = np.zeros((len(pred), len(gold)), dtype=np.int8)
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if (
                p.verb != g.verb
                or p.labels != g.labels
                or len(p.entities) != len(g.entities)
            ):
                continue
            correct[i, j] = all(
                k in alignment
                and alignment[k][0] == target
                and alignment[k][1] >= threshold
                for k, target in zip(p.entities, g.entities)
            )
    rows, cols = linear_sum_assignment(-correct)
    return float(2 * correct[rows, cols].sum() / (len(pred) + len(gold)))


def _think_text(completion: str) -> str | None:
    blocks = list(_THINK.finditer(completion))
    if (
        len(blocks) != 1
        or completion.count("<think>") != 1
        or completion.count("</think>") != 1
    ):
        return None
    return blocks[0].group(1)


def format_reward(completion: str) -> float:
    match = _STRUCTURE.fullmatch(completion)
    base = bool(
        match
        and match.group(1).strip()
        and match.group(2).strip()
        and all(
            completion.count(tag) == 1
            for tag in ("<think>", "</think>", "<answer>", "</answer>")
        )
    )
    think = _think_text(completion)
    ground = think is not None
    depth = 0
    if ground:
        for tag in _TAG.findall(think):
            depth += 1 if tag == "<bbox>" else -1
            if depth not in (0, 1):
                ground = False
                break
        ground = (
            ground
            and depth == 0
            and len(_TAG.findall(think)) == len(_TAG.findall(completion))
        )
        # Reject alternate/malformed bbox tag spellings rather than overlooking
        # them in the balanced-tag check.
        ground = ground and len(re.findall(r"</?bbox\b", completion, re.I)) == len(
            _TAG.findall(completion)
        )
    return 0.5 * (float(base) + float(ground))


def accuracy_reward(completion: str, answer: str) -> float:
    if not isinstance(answer, str) or not re.fullmatch(r"[A-D]", answer.strip()):
        raise ValueError("Ground-truth answer must be one uppercase letter A-D")
    blocks = list(_ANSWER.finditer(completion))
    valid = (
        len(blocks) == 1
        and completion.count("<answer>") == 1
        and completion.count("</answer>") == 1
    )
    return float(valid and blocks[0].group(1).strip() == answer.strip())


def _evidence(evidence: Mapping[str, Any]) -> tuple[list[Box], set[Interaction]]:
    nodes, edges = evidence.get("nodes"), evidence.get("interactions", [])
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("Evidence requires nodes and interactions lists")
    ids, boxes, labels, tuples = {}, [], [], set()
    for index, node in enumerate(nodes):
        box = _box(node.get("bbox"))
        category, node_id = node.get("category"), node.get("id")
        if (
            box is None
            or not isinstance(category, str)
            or not category.strip()
            or not isinstance(node_id, str)
            or node_id in ids
        ):
            raise ValueError(f"Invalid or duplicate evidence node at index {index}")
        ids[node_id] = index
        boxes.append(box)
        labels.append(canonical_label(category, entity=True))
        unary = node.get("attributes", {}).get("unary_interactions", [])
        if not isinstance(unary, list) or any(
            not isinstance(v, str) or not v.strip() for v in unary
        ):
            raise ValueError(f"Invalid unary interactions for {node_id}")
        tuples.update(
            Interaction((index,), (labels[index],), canonical_label(v)) for v in unary
        )
    for edge in edges:
        subject, target, verb = (
            edge.get("subject"),
            edge.get("target"),
            edge.get("interaction"),
        )
        if (
            subject not in ids
            or target not in ids
            or not isinstance(verb, str)
            or not verb.strip()
        ):
            raise ValueError("Evidence edge has invalid endpoint or interaction label")
        i, j = ids[subject], ids[target]
        tuples.add(Interaction((i, j), (labels[i], labels[j]), canonical_label(verb)))
    return boxes, tuples


class RewardEngine:
    def __init__(self, spacy_model: str = "en_core_web_sm", iou_threshold: float = 0.7):
        if not 0 <= iou_threshold <= 1:
            raise ValueError("iou_threshold must be between zero and one")
        try:
            import spacy

            self.nlp = spacy.load(spacy_model, disable=["ner"])
        except (ImportError, OSError) as error:
            raise RuntimeError(
                f"InterActR1 requires spaCy and a trained dependency model {spacy_model!r}; install both before training. No fallback is permitted."
            ) from error
        if "parser" not in self.nlp.pipe_names:
            raise RuntimeError(
                "InterActR1 requires a spaCy dependency parser; blank pipelines are unsupported"
            )
        # Define punctuation-delimited sentence scope before the trained parser.
        # In particular, semicolons never authorize cross-sentence coreference.
        if "sentencizer" not in self.nlp.pipe_names:
            self.nlp.add_pipe(
                "sentencizer", before="parser", config={"punct_chars": [".", "!", "?"]}
            )
        self.iou_threshold = iou_threshold
        self._clause_cache: OrderedDict[str, Any] = OrderedDict()

    def _checked_doc(self, text: str) -> Any:
        # Text-only nominal projection. Unknown/unbound aliases are projected
        # too, but cannot ground a relation unless the generated sentence also
        # declares them with a bbox. Keep exact offsets for bbox attachment.
        replacements, offsets, pieces, cursor, length = [], {}, [], 0, 0
        for token in self.nlp.make_doc(text):
            if not _ALIAS.fullmatch(token.text):
                continue
            prefix = text[cursor : token.idx]
            pieces.append(prefix)
            length += len(prefix)
            offsets[length] = token.text
            replacements.append((token.idx, token.idx + len(token), length))
            pieces.append("entity")
            length += len("entity")
            cursor = token.idx + len(token)
        pieces.append(text[cursor:])
        projected = "".join(pieces) if replacements else text
        # Normalized audit clauses recur across images, while coordinates live
        # in their separate declaration clause. Cache only short explicit audit
        # clauses, never whole teacher traces or evidence-dependent results.
        cacheable = (
            len(projected) <= 512 and bool(replacements) and "interaction" in projected
        )
        if cacheable and projected in self._clause_cache:
            self._clause_cache.move_to_end(projected)
            doc = self._clause_cache[projected]
        else:
            doc = self.nlp(projected)
        if not doc.has_annotation("DEP"):
            raise RuntimeError("spaCy returned no dependency annotation")
        if not doc.has_annotation("LEMMA") or not doc.has_annotation("POS"):
            raise RuntimeError("spaCy model must provide POS tags and lemmas")
        if cacheable:
            self._clause_cache[projected] = doc
            if len(self._clause_cache) > 4096:
                self._clause_cache.popitem(last=False)
        if replacements:
            # Cached parses are never mutated with a particular image's alias
            # map. Identical generic syntax can therefore be safely reused.
            doc = doc.copy()
            doc.user_data["interactr1_aliases"] = {
                token.i: offsets[token.idx] for token in doc if token.idx in offsets
            }
            doc.user_data["interactr1_replacements"] = replacements
        return doc

    def extract(self, trace: str) -> tuple[list[Box | None], set[Interaction]]:
        """Parse generated assertions without receiving any ground-truth data."""
        boxes, anchors, fragments, cursor, length = [], [], [], 0, 0
        for match in _BBOX.finditer(trace):
            fragment = trace[cursor : match.start()]
            fragments.append(fragment)
            length += len(fragment)
            anchors.append(length)
            # Preserve a grammatical complement for the explicit connectors.
            # Removing the coordinates outright turns "located at [box] smiles"
            # into "located at smiles" and makes smiles a noun in spaCy.
            connector = re.search(r"\b(at|as)\s*$", fragment, re.I)
            replacement = (
                (
                    " this location "
                    if connector.group(1).lower() == "at"
                    else " this entity "
                )
                if connector
                else " "
            )
            fragments.append(replacement)
            length += len(replacement)
            try:
                boxes.append(_box(json.loads(match.group(1))))
            except (ValueError, TypeError):
                boxes.append(None)
            cursor = match.end()
        if not boxes:
            return [], set()
        fragments.append(trace[cursor:])
        text = "".join(fragments)
        # Determine sentence scope without parsing untagged teacher reasoning.
        # All actual tuple/role extraction below still uses the trained parser.
        doc = self.nlp.make_doc(text)
        self.nlp.get_pipe("sentencizer")(doc)
        tuples: set[Interaction] = set()
        for sentence in doc.sents:
            local = [
                (i, anchor)
                for i, anchor in enumerate(anchors)
                if boxes[i] is not None
                and sentence.start_char <= anchor <= sentence.end_char
            ]
            if not local:
                continue  # The paper only parses sentences with grounded mentions.
            clauses = []
            aliases: dict[str, list[tuple[int, str]]] = {}
            for span in re.finditer(r"[^;]+", sentence.text):
                start = sentence.start_char + span.start()
                clause_text = span.group()
                clause_doc = self._checked_doc(clause_text)
                entities: dict[int, list[tuple[int, str]]] = {}
                for occurrence, anchor in local:
                    if not start <= anchor <= start + len(clause_text):
                        continue
                    local_anchor = anchor - start
                    projected_anchor = local_anchor + sum(
                        len("entity") - (end - begin)
                        for begin, end, _ in clause_doc.user_data.get(
                            "interactr1_replacements", []
                        )
                        if end <= local_anchor
                    )
                    root = _mention_root(clause_doc, clause_doc.text, projected_anchor)
                    if root is None:
                        continue
                    entity = (occurrence, _entity_label(root))
                    entities.setdefault(root.i, []).append(entity)
                    alias = _entity_alias(root)
                    if alias:
                        aliases.setdefault(alias.lower(), []).append(entity)
                clauses.append((clause_doc, entities))
            # Aliases are scoped to this one explicitly tagged sentence. Each
            # semicolon clause still has its OWN independently parsed subject,
            # predicate and target. Neither untagged later sentences nor the
            # evidence graph can supply missing entities or interaction labels.
            for clause_doc, entities in clauses:
                tuples.update(self._clause_interactions(clause_doc, entities, aliases))
        return boxes, tuples

    @staticmethod
    def _clause_interactions(
        doc: Any,
        entities: Mapping[int, list[tuple[int, str]]],
        aliases: Mapping[str, list[tuple[int, str]]],
    ) -> set[Interaction]:
        def one_grounded(token: Any) -> list[tuple[int, str]]:
            alias = _entity_alias(token)
            result = (
                list(aliases.get(alias.lower(), []))
                if alias
                else list(entities.get(token.i, []))
            )
            # Relative pronouns are resolved only through their local dependency
            # parent, not via a general pronoun/coreference model.
            if (
                not result
                and token.lower_ in {"who", "which", "that"}
                and token.head.dep_ == "relcl"
            ):
                result = list(entities.get(token.head.head.i, []))
            return result

        def grounded(token: Any) -> list[tuple[int, str]]:
            result = one_grounded(token)
            for conjunct in token.conjuncts:
                result.extend(one_grounded(conjunct))
            return list(dict.fromkeys(result))

        def subjects(verb: Any, visited: set[int] | None = None) -> list[Any]:
            visited = set() if visited is None else visited
            if verb.i in visited:
                return []
            visited.add(verb.i)
            result = [child for child in verb.children if child.dep_ in _SUBJECT_DEPS]
            if not result and verb.lemma_ in _META_VERBS:
                result = [
                    child for child in verb.children if child.dep_ in _PASSIVE_DEPS
                ]
            if (
                not result
                and verb.dep_ in {"acl", "relcl"}
                and verb.head.pos_ in {"NOUN", "PROPN"}
            ):
                result = [verb.head]
            if not result and verb.dep_ in {"conj", "xcomp", "advcl", "acomp"}:
                result = subjects(verb.head, visited)
            return result

        def polarity(verb: Any, extra: Sequence[Any] = ()) -> str:
            chain, seen = [verb], {verb.i}
            current = verb
            while current.dep_ in {"conj", "xcomp", "acomp"} and not any(
                child.dep_ in _SUBJECT_DEPS | _PASSIVE_DEPS
                for child in current.children
            ):
                current = current.head
                if current.i in seen:
                    break
                seen.add(current.i)
                chain.append(current)
            children = [child for item in chain for child in item.children] + list(
                extra
            )
            negated = any(
                child.dep_ == "neg" or child.lower_ in {"never", "neither", "no"}
                for child in children
            )
            hypothetical = any(
                child.dep_ in {"aux", "auxpass"}
                and child.lower_
                in {"will", "would", "may", "might", "could", "should", "can"}
                for child in children
            )
            return ("not_" if negated else "") + (
                "hypothetical_" if hypothetical else ""
            )

        def prepositional_objects(heads: Sequence[Any], words: set[str]) -> list[Any]:
            return [
                obj
                for head in heads
                for prep in head.children
                if prep.dep_ in {"prep", "agent"} and prep.lower_ in words
                for obj in prep.children
                if obj.dep_ in {"pobj", "obj"}
            ]

        tuples: set[Interaction] = set()
        for verb in doc:
            if verb.pos_ not in {"VERB", "ADJ"}:
                continue
            # An alias is an entity identifier even when the statistical POS
            # tagger mistakes an inventory item for a verb. It cannot assert an
            # interaction merely by appearing in the comma-separated inventory.
            if _entity_alias(verb):
                continue
            label = canonical_label(verb.lemma_)
            if verb.lemma_ in _META_VERBS:
                continue
            if verb.pos_ == "ADJ" and label not in _EMOTIONS | {
                "sit",
                "cross",
                "smile",
            }:
                continue
            source_entities = [
                entity for actor in subjects(verb) for entity in grounded(actor)
            ]
            # Controlled language: the predicate and its object/target positions
            # must be present in the dependency parse. A label appearing in a
            # comment, quote, answer or unrelated sentence cannot earn reward.
            markers = [
                child
                for child in verb.children
                if child.lemma_ == "interaction" and child.dep_ in {"dobj", "obj"}
            ]
            if verb.lemma_ == "perform" and len(markers) == 1:
                marker = markers[0]
                modifiers = sorted(
                    [
                        child
                        for child in marker.children
                        if child.dep_ in {"compound", "amod", "nmod"}
                    ],
                    key=lambda item: item.i,
                )
                if not modifiers:
                    continue
                relation = canonical_label("_".join(child.text for child in modifiers))
                relation = polarity(verb, list(marker.children)) + relation
                has_toward = any(
                    prep.dep_ in {"prep", "agent"}
                    and prep.lower_ in {"toward", "towards"}
                    for head in (verb, marker)
                    for prep in head.children
                )
                toward = prepositional_objects([verb, marker], {"toward", "towards"})
                target_entities = [
                    entity for target in toward for entity in grounded(target)
                ]
                for source, source_label in source_entities:
                    if has_toward:
                        for target, target_label in target_entities:
                            if source != target:
                                tuples.add(
                                    Interaction(
                                        (source, target),
                                        (source_label, target_label),
                                        relation,
                                    )
                                )
                    else:
                        tuples.add(Interaction((source,), (source_label,), relation))
                continue
            particles = [child.lemma_ for child in verb.children if child.dep_ == "prt"]
            if particles:
                label += "_" + "_".join(particles)
            patients = [child for child in verb.children if child.dep_ in _PASSIVE_DEPS]
            objects: list[tuple[Any, str]] = []
            if patients and label not in _EMOTIONS:
                actors = prepositional_objects([verb], {"by"})
                source_entities = [
                    entity for actor in actors for entity in grounded(actor)
                ]
                objects.extend((patient, label) for patient in patients)
            else:
                if patients and label in _EMOTIONS:
                    source_entities = [
                        entity for patient in patients for entity in grounded(patient)
                    ]
                direct = [
                    child
                    for child in verb.children
                    if child.dep_ in {"dobj", "obj", "iobj", "dative"}
                ]
                words = {
                    child.lemma_.lower() for obj in direct for child in obj.subtree
                }
                # Fixed, dependency-supported nominal predicates, independent of
                # the current question's evidence or labels.
                if label in {"show", "express", "feel"} and len(words & _EMOTIONS) == 1:
                    label = next(iter(words & _EMOTIONS))
                    direct = []
                elif (label == "cross" and "arm" in words) or (
                    label == "have" and {"arm", "cross"} <= words
                ):
                    label, direct = "arm_cross", []
                elif (label == "cross" and "leg" in words) or (
                    label == "have" and {"leg", "cross"} <= words
                ):
                    label, direct = "leg_cross", []
                elif (
                    label in {"keep", "have", "hold"}
                    and "arm" in words
                    and any(t.lower_ == "akimbo" for t in verb.subtree)
                ):
                    label, direct = "arms_akimbo", []
                elif (
                    label in {"hold", "hold_out", "keep", "have"}
                    and (
                        "palm" in words
                        or any(
                            child.lower_ in {"outward", "outwards"}
                            and child.dep_ == "ccomp"
                            and any(
                                subject.lemma_ == "palm" and subject.dep_ == "nsubj"
                                for subject in child.children
                            )
                            for child in verb.children
                        )
                    )
                    and any(
                        t.lower_ in {"out", "outward", "outwards"} for t in verb.subtree
                    )
                ):
                    label, direct = "palm_out", []
                elif label == "shake" and "hand" in words:
                    label, direct = "handshake", []
                    objects.extend(
                        (target, label)
                        for target in prepositional_objects([verb], {"with"})
                    )
                elif label == "follow" and "gaze" in words:
                    label, direct = "gaze_following", []
                    objects.extend(
                        (target, label)
                        for target in prepositional_objects(
                            [verb]
                            + [
                                child
                                for child in verb.children
                                if child.lemma_ == "gaze"
                            ],
                            {"of"},
                        )
                    )
                elif label == "avert" and "gaze" in words:
                    label, direct = "gaze_aversion", []
                    objects.extend(
                        (target, label)
                        for target in prepositional_objects([verb], {"from"})
                    )
                elif label == "exchange" and {"gaze", "mutual"} <= words:
                    label, direct = "mutual_gaze", []
                    objects.extend(
                        (target, label)
                        for target in prepositional_objects([verb], {"with"})
                    )
                elif label == "take" and "photo" in words:
                    label, direct = "take_photo", []
                    objects.extend(
                        (target, label)
                        for target in prepositional_objects([verb], {"with"})
                    )
                objects.extend((child, label) for child in direct)
                for prep in verb.children:
                    phrase = label + "_" + prep.lemma_
                    if prep.dep_ == "prep" and phrase in _PREPOSITIONAL:
                        relation = {
                            "point_at": "point",
                            "work_on": "work_on_computer",
                        }.get(phrase, phrase)
                        objects.extend(
                            (obj, relation)
                            for obj in prep.children
                            if obj.dep_ in {"pobj", "obj"}
                        )
            targets = [
                (entity, relation)
                for obj, relation in objects
                for entity in grounded(obj)
            ]
            for source, source_label in source_entities:
                if targets:
                    for (target, target_label), relation in targets:
                        if source != target:
                            tuples.add(
                                Interaction(
                                    (source, target),
                                    (source_label, target_label),
                                    polarity(verb) + relation,
                                )
                            )
                elif not patients or label in _EMOTIONS:
                    tuples.add(
                        Interaction((source,), (source_label,), polarity(verb) + label)
                    )
        return tuples

    def score(
        self, completion: str, evidence: Mapping[str, Any], answer: str | None = None
    ) -> dict[str, float]:
        if not isinstance(completion, str):
            raise TypeError("completion must be text")
        if answer is None:
            answer = evidence.get("answer_letter", evidence.get("answer"))
        graph = evidence.get("evidence", evidence)
        accuracy = accuracy_reward(completion, answer)
        expected_boxes, expected_tuples = _evidence(graph)
        trace = _think_text(completion)
        boxes, tuples = self.extract(trace) if trace is not None else ([], set())
        grounding, matches = match_boxes(boxes, expected_boxes)
        result = {
            "accuracy": accuracy,
            "format": format_reward(completion),
            "grounding": grounding,
            "interaction": interaction_f1(
                tuples, expected_tuples, matches, self.iou_threshold
            ),
        }
        result["total"] = sum(result.values())
        return result
