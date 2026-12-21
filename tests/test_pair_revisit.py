from __future__ import annotations

import pytest

from dgilit.candidate_pairs import local_candidates, mapping_issue
from dgilit.dgilit_models import prepare_classification
from dgilit.tagging.models import EntityMention, NormalizedConcept, TaggedTextBlock


def mention(text: str, name: str, kind: str, identifier: str) -> EntityMention:
    start = text.index(name)
    return EntityMention(
        text=name, entity_type=kind, start=start, end=start + len(name),
        concept=NormalizedConcept(concept_id=identifier, concept_label=name),
    )


def test_local_candidates_preserve_paragraph_and_rank_assay_roles() -> None:
    text = "MDP was titrated as a stimulus. NOD2 activity was measured.\nBRCA1 was measured elsewhere."
    drug = mention(text, "MDP", "drug", "chembl:mdp")
    gene = mention(text, "NOD2", "gene", "normalize.gene.hgnc:1")
    other = mention(text, "BRCA1", "gene", "hgnc:2")
    block = TaggedTextBlock(context=text, entities=[drug, gene, other])

    assert mapping_issue(gene, block) is None
    assert not list(local_candidates(block, adjacent=False, issues={}))
    pair, = local_candidates(block, adjacent=True, issues={})
    assert pair.gene == "NOD2"
    assert pair.cue == "possible_assay_condition"
    assert text[pair.start:pair.end] == text.splitlines()[0]


def test_species_collision_goes_to_review() -> None:
    text = "Bacterial ABC is expressed."
    gene = mention(text, "ABC", "gene", "hgnc:1")
    assert mapping_issue(gene, TaggedTextBlock(context=text, entities=[gene])) == "species_conflict_or_ambiguity"


@pytest.mark.parametrize("quote", ["Drug inhibited GENE.", "DRUG  inhibited GENE.", "DRUG inhibited GENE."])
def test_v4_requires_exact_evidence_even_when_legacy_relaxation_is_enabled(quote: str) -> None:
    context = "DRUG inhibited GENE."
    value = dict(drug="DRUG", gene="GENE", interaction=True, interaction_type="inhibitor",
                 directionality="inhibiting", evidence=quote, rationale="GENE activity fell.",
                 review_required=False)
    classification = prepare_classification("v4")
    arguments = dict(context=context, candidate_drug="DRUG", candidate_gene="GENE",
                     allow_unmatched_positive=True)
    if quote == context:
        assert classification.validate(value, **arguments).interaction
    else:
        with pytest.raises(ValueError, match="exact substring"):
            classification.validate(value, **arguments)


def test_v5_requires_experimental_reasoning_and_verbatim_evidence() -> None:
    context = "Copper inhibited GENE activity in the purified enzyme assay."
    classification = prepare_classification("v5")
    arguments = dict(context=context, candidate_drug="Copper", candidate_gene="GENE",
                     allow_unmatched_positive=True)
    value = dict(
        drug="Copper", gene="GENE", interaction=True, interaction_type="inhibitor",
        directionality="inhibiting", evidence=context, review_required=False,
        chain_of_reasoning="Copper was added, and the measured GENE enzyme activity decreased.",
    )

    assert classification.validate(value, **arguments).model_dump()["chain_of_reasoning"]
    with pytest.raises(ValueError, match="chain_of_reasoning"):
        classification.validate({**value, "chain_of_reasoning": " "}, **arguments)
    with pytest.raises(ValueError, match="exact substring"):
        classification.validate({**value, "evidence": context.lower()}, **arguments)


def test_v5_requires_reasoning_for_negatives_and_accepts_an_absent_quote() -> None:
    classification = prepare_classification("v5")
    arguments = dict(context="Serine was in the medium.", candidate_drug="Serine", candidate_gene="GENE")
    value = dict(
        drug="Serine", gene="GENE", interaction=False, interaction_type=None,
        directionality=None, evidence=None, review_required=False,
    )

    with pytest.raises(ValueError, match="chain_of_reasoning"):
        classification.validate(value, **arguments)
    assert not classification.validate(
        {**value, "chain_of_reasoning": "Serine was a medium component."}, **arguments,
    ).interaction
