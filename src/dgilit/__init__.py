"""
dgiLIT: AI-assisted literature prioritization and drug-gene interaction
curation for DGIdb.
"""

from .dgilit_models import (
    InteractionClassificationPrompt,
    InteractionClassificationResult,
    classification_result_model,
    prepare_classification,
    validate_classification,
)
from .qwen import Qwen3JsonClient
from .pmc import PMCClient, PMCArticle

from .pubmed import (
    PubMedAbstract,
    PubMedAbstractSection,
    PubMedArticle,
    PubMedArticleSection,
    PubMedClient,
    PubMedFetchConfig,
    fetch_pubmed_abstracts,
)

from .tagging import (
    BioBertEntityTagger,
    CompositeEntityTagger,
    EntityMention,
    EntityPreTaggingService,
    InteractionExtractionInput,
    NormalizedConcept,
    PubTator3ChemicalTagger,
    SQLiteNormalizerCache,
    TaggedTextBlock,
    TaggerConfig,
    ViccNormalizer,
)

__version__ = "0.1.0"

__all__ = (
    "PMCClient",
    "PMCArticle",
    "Qwen3JsonClient",
    "BioBertEntityTagger",
    "CompositeEntityTagger",
    "EntityMention",
    "EntityPreTaggingService",
    "InteractionClassificationPrompt",
    "InteractionClassificationResult",
    "classification_result_model",
    "prepare_classification",
    "validate_classification",
    "InteractionExtractionInput",
    "NormalizedConcept",
    "PubMedAbstract",
    "PubMedAbstractSection",
    "PubMedArticle",
    "PubMedArticleSection",
    "PubMedClient",
    "PubMedFetchConfig",
    "PubTator3ChemicalTagger",
    "SQLiteNormalizerCache",
    "TaggedTextBlock",
    "TaggerConfig",
    "ViccNormalizer",
    "fetch_pubmed_abstracts",
)
