from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator
from wags_llm.prompts import BasePromptTemplate
from .references import (
    EXACT_EVIDENCE_PROMPT_VERSIONS,
    REF_DIR,
    VOCABULARY_PROMPT_VERSIONS,
    assemble_system_prompt,
    load_vocabulary,
)


class InteractionClassificationResult(BaseModel):
    """LLM result for classifying one candidate drug-gene pair."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    drug: str
    gene: str
    interaction: bool
    evidence: str | None = None
    interaction_type: str | None = None
    directionality: str | None = None
    error_message: str | None = None


class RunResult:
    temperature: float
    run_idx: int
    pass


class _V3Result(InteractionClassificationResult):
    _directionalities: ClassVar[Mapping[str, str]]
    _default_schema: ClassVar[dict[str, Any] | None] = None

    interaction: bool = Field(strict=True)

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # WAGS requests the default schema on every cache miss.
        schema = cls.__dict__.get("_default_schema")
        if schema is not None and not args and not kwargs:
            return deepcopy(schema)
        return super().model_json_schema(*args, **kwargs)

    @model_validator(mode="after")
    def check_decision(self):
        if self.error_message is not None:
            raise ValueError("Classification reports an error")
        if not self.interaction:
            if self.interaction_type is not None or self.directionality is not None:
                raise ValueError("Negative decisions require null type and directionality")
        else:
            if not self.evidence or not self.evidence.strip():
                raise ValueError("Positive decisions require evidence")
            if self.interaction_type is None or self.directionality is None:
                raise ValueError("Positive decisions require type and directionality")
            expected = self._directionalities[self.interaction_type]
            if expected != "unclear" and self.directionality != expected:
                raise ValueError("Interaction type and directionality disagree")
        return self


def classification_result_model(version: str) -> type[InteractionClassificationResult]:
    """Select the classification contract pinned to the given prompt."""
    if version not in VOCABULARY_PROMPT_VERSIONS:
        return InteractionClassificationResult
    return _strict_result_model(load_vocabulary(), version)


def _strict_result_model(vocabulary: dict[str, dict], version: str) -> type[_V3Result]:
    labels = tuple(sorted(vocabulary))
    extra = {}
    if version in EXACT_EVIDENCE_PROMPT_VERSIONS:
        reason_field = "chain_of_reasoning" if version == "v5" else "rationale"
        extra[reason_field] = (str, Field(min_length=1, pattern=r"\S"))
        extra["review_required"] = (bool, Field(strict=True))
    model = create_model(
        f"InteractionClassificationResult{version.upper()}", __base__=_V3Result,
        **extra,
        interaction_type=(Literal[labels] | None, ...),
        directionality=(Literal["activating", "inhibiting", "unclear"] | None, ...),
    )
    model._directionalities = MappingProxyType({name: entry["directionality"] for name, entry in vocabulary.items()})
    return model


def evidence_matches_context(evidence: str | None, context: str) -> bool:
    """Match evidence after trimming quotation marks and normalizing whitespace and case."""
    quote = " ".join((evidence or "").split()).strip('"“”')
    return bool(quote) and quote.casefold() in " ".join(context.split()).casefold()


def validate_classification(value, *, version: str, context: str,
                            candidate_drug: str, candidate_gene: str):
    """Validate a result against its source; shared by pipelines and direct runners."""
    return _validate_classification(value, classification_result_model(version), version=version,
                                    context=context, candidate_drug=candidate_drug, candidate_gene=candidate_gene)


def _validate_classification(value, result_model: type[InteractionClassificationResult], *,
                             version: str, context: str, candidate_drug: str, candidate_gene: str,
                             allow_unmatched_positive: bool = False) -> InteractionClassificationResult:
    if isinstance(value, BaseModel):
        value = value.model_dump()
    result = result_model.model_validate(value)
    if version in VOCABULARY_PROMPT_VERSIONS and (result.drug != candidate_drug or result.gene != candidate_gene):
        raise ValueError("Classification changed candidate identity")
    if version in EXACT_EVIDENCE_PROMPT_VERSIONS:
        if result.evidence is not None and (not result.evidence.strip() or result.evidence not in context):
            raise ValueError("Evidence must be an exact substring of the context")
        if getattr(result, "review_required") and result.interaction:
            raise ValueError("Review decisions cannot be accepted claims")
        if result.interaction and result.interaction_type == "other/unknown":
            raise ValueError("Untypeable interactions require review")
        return result
    verified = evidence_matches_context(result.evidence, context)
    relaxed = allow_unmatched_positive and result.interaction and bool((result.evidence or "").strip())
    if result.interaction and not verified and not relaxed:
        raise ValueError("Positive classification lacks a verifiable direct evidence quote")
    if version == "v3" and result.evidence and not verified and not relaxed:
        raise ValueError("Evidence is not a direct quote from the context")
    return result


PROMPT_NAME = "dgilit_interaction_classification"


@dataclass
class InteractionClassificationPrompt(BasePromptTemplate):
    """Prompt for classifying whether one drug-gene pair is supported by text."""

    name = PROMPT_NAME
    PROMPT_DIR = Path(__file__).parent / "dgilit_prompts"
    REF_DIR = REF_DIR

    def __init__(self, version: str):
        self.version = version
        self._system_prompt: str | None = None

    @property
    def prompt_path(self) -> Path:
        return self.PROMPT_DIR / f"{self.version}.text"

    def build_system_prompt(self) -> str:
        if self._system_prompt is not None:
            return self._system_prompt
        return self._assemble_system_prompt()

    def _assemble_system_prompt(self, *, vocabulary: dict[str, dict] | None = None) -> str:
        if not self.prompt_path.exists():
            available_versions = sorted(
                p.stem for p in self.PROMPT_DIR.glob("*.text")
            )

            raise FileNotFoundError(
                f"Prompt version '{self.version}' not found. "
                f"Available versions: {available_versions}"
            )

        return assemble_system_prompt(self.version, self.PROMPT_DIR, self.REF_DIR, vocabulary=vocabulary)

    def build_user_prompt(self, payload: Mapping[str, Any]) -> str:
        return (
            "Candidate Drug:\n"
            f"{payload['candidate_drug']}\n\n"
            "Candidate Gene:\n"
            f"{payload['candidate_gene']}\n\n"
            "Context:\n"
            f"{payload['context']}\n"
        )

    def build_payload(
        self,
        context: str,
        candidate_drug: str,
        candidate_gene: str,
    ) -> dict[str, Any]:
        return {
            "context": context,
            "candidate_drug": candidate_drug,
            "candidate_gene": candidate_gene,
        }


@dataclass(frozen=True)
class PreparedClassification:
    """The prompt and result contract pinned to one inference run."""

    prompt: InteractionClassificationPrompt
    result_model: type[InteractionClassificationResult]
    schema: dict[str, Any]

    def validate(self, value: object, *, context: str, candidate_drug: str, candidate_gene: str,
                 allow_unmatched_positive: bool = False) -> InteractionClassificationResult:
        return _validate_classification(value, self.result_model, version=self.prompt.version,
                                        context=context, candidate_drug=candidate_drug, candidate_gene=candidate_gene,
                                        allow_unmatched_positive=allow_unmatched_positive)


def prepare_classification(version: str) -> PreparedClassification:
    """Assemble the prompt and schema before starting inference."""
    prompt = InteractionClassificationPrompt(version)
    if version in VOCABULARY_PROMPT_VERSIONS:
        vocabulary = load_vocabulary(prompt.REF_DIR)
        prompt._system_prompt = prompt._assemble_system_prompt(vocabulary=vocabulary)
        model = _strict_result_model(vocabulary, version)
        schema = model.model_json_schema()
        model._default_schema = deepcopy(schema)
    else:
        prompt._system_prompt = prompt.build_system_prompt()
        model = classification_result_model(version)
        schema = model.model_json_schema()
    return PreparedClassification(prompt, model, schema)
