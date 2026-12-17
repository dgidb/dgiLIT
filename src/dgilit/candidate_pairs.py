"""Mention-local pairing and auditable experimental cues."""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from bisect import bisect_right

from .tagging.models import EntityMention, TaggedTextBlock


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_RESIDUE = re.compile(r"\s*[- ]?\d+\b|\s+residue\b", re.I)
_ASSAY = re.compile(r"\b(?:buffer|vehicle|control|stimulus|titrated|incubat\w*)\b", re.I)
_EXPERIMENT = re.compile(r"\b(?:treat\w*|inhibit\w*|bind\w*|activat\w*|measur\w*|expos\w*)\b", re.I)
_SEPARATE = re.compile(r"\b(?:separate|independent|unrelated) experiments?\b", re.I)
_NONHUMAN = re.compile(r"\b(?:bacteri\w*|murine|mouse|mice|rat|zebrafish|yeast)\b", re.I)
_HUMAN = re.compile(r"\bhuman\b", re.I)


@dataclass(frozen=True)
class Candidate:
    drug_id: str
    drug: str
    gene_id: str
    gene: str
    start: int
    end: int
    rank: int
    cue: str


def mapping_issue(mention: EntityMention, block: TaggedTextBlock) -> str | None:
    if mention.concept and mention.concept.error_message:
        return "normalizer_error"
    if not mention.concept_id or not mention.concept_label:
        return "unmapped"
    if any(
        other.entity_type in {"gene", "drug"} and other.entity_type != mention.entity_type
        and other.start < mention.end and mention.start < other.end
        and other.is_grounded
        for other in block.entities
    ):
        return "conflicting_entity_type"
    match_type = str(mention.concept.match_type).casefold() if mention.concept else ""
    if "ambig" in match_type:
        return "ambiguous_mapping"
    if mention.entity_type == "gene":
        identifier = mention.concept_id.casefold().removeprefix("normalize.gene.")
        if not identifier.startswith("hgnc:"):
            return "human_mapping_unverified"
        start = block.context.rfind("\n", 0, mention.start) + 1
        end = block.context.find("\n", mention.end)
        passage = block.context[start:end if end >= 0 else len(block.context)]
        if _NONHUMAN.search(passage) and not _HUMAN.search(
            block.context[max(start, mention.start - 40):mention.end + 20]
        ):
            return "species_conflict_or_ambiguity"
    return None


def _role_cue(text: str, drug: EntityMention, local: str) -> tuple[int, str]:
    if _RESIDUE.match(text[drug.end:]) and drug.text.casefold() in {
        "serine", "threonine", "tyrosine", "lysine", "cysteine", "alanine", "glycine",
    }:
        return 0, "possible_residue"
    if _SEPARATE.search(local):
        return 0, "separate_experiment"
    if _ASSAY.search(local):
        return 1, "possible_assay_condition"
    if _EXPERIMENT.search(local):
        return 3, "experimental_language"
    return 2, "local_cooccurrence"


def local_candidates(
    block: TaggedTextBlock, *, adjacent: bool, issues: dict[int, str],
) -> Iterator[Candidate]:
    text = block.context
    mentions = sorted(enumerate(block.entities), key=lambda item: item[1].start)
    for paragraph in re.finditer(r"[^\r\n]+", text):
        start, end = paragraph.span()
        boundaries = [start + match.end() for match in _SENTENCE_BREAK.finditer(paragraph[0])]
        drugs = []
        genes = []
        for index, mention in mentions:
            if index in issues or not (start <= mention.start < mention.end <= end):
                continue
            if mention.entity_type == "drug":
                drugs.append(mention)
            if mention.entity_type == "gene":
                genes.append(mention)
        candidates: dict[tuple[str, str], Candidate] = {}
        for drug in drugs:
            for gene in genes:
                left, right = sorted((drug.start, gene.start))
                if bisect_right(boundaries, right) - bisect_right(boundaries, left) > int(adjacent):
                    continue
                if not drug.concept_id or not gene.concept_id or not drug.concept_label or not gene.concept_label:
                    continue
                left_edge = max((boundary for boundary in boundaries if boundary <= left), default=start)
                right_edge = next((boundary for boundary in boundaries if boundary > right), end)
                local = text[left_edge:right_edge]
                rank, cue = _role_cue(text, drug, local)
                key = drug.concept_id, gene.concept_id
                existing = candidates.get(key)
                if existing is None or rank > existing.rank:
                    candidates[key] = Candidate(
                        drug.concept_id, drug.concept_label, gene.concept_id, gene.concept_label,
                        start, end, rank, cue,
                    )
        yield from candidates.values()
