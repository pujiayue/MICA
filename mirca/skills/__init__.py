"""MIRCA Skills Evolution Module.

SkillX-inspired skill extraction, filtering, clustering, retrieval and
failure-driven evolution for SWE-Bench coding tasks.
"""

from .embedding_service import (
    DeterministicHashingEmbeddingService,
    EmbeddingService,
    FAISSIndex,
    MockEmbeddingService,
    make_embedding_service,
)
from .gep_bridge import (
    GEPEvent,
    GEPEventStore,
    GEPGeneMatch,
    GEPGeneRegistry,
    GEPGeneMutator,
    GEPRuntime,
    MIRCASignalExtractor,
)
from .evolution_pipeline import SkillEvolutionPipeline
from .failure_bridge import (
    EvolutionSnapshotManager,
    FailureCase,
    FailureCaseCollector,
    SkillEvolver,
)
from .llm_client import LLMClient, MockLLMClient, make_llm_client
from .skill_extractor import SWEBenchSkillExtractor
from .skill_filter import SkillFilter
from .skill_injector import SkillInjector
from .skill_merger import SkillMerger
from .skill_model import CodingSkill, SkillLibrary, SkillMetadata
from .skill_retriever import ScoredSkill, SkillRetriever
from .trajectory_adapter import (
    iter_trajectories,
    load_all_trajectories,
    load_trajectory_file,
    summarize_trajectory,
)

__all__ = [
    # GEP bridge (evolver integration)
    "MIRCASignalExtractor",
    "GEPEvent",
    "GEPEventStore",
    "GEPGeneMatch",
    "GEPGeneRegistry",
    "GEPGeneMutator",
    "GEPRuntime",
    # model
    "CodingSkill",
    "SkillLibrary",
    "SkillMetadata",
    # pipeline
    "SkillEvolutionPipeline",
    # components
    "SWEBenchSkillExtractor",
    "SkillFilter",
    "SkillMerger",
    "SkillRetriever",
    "ScoredSkill",
    "SkillInjector",
    # failure-driven evolution
    "FailureCase",
    "FailureCaseCollector",
    "SkillEvolver",
    "EvolutionSnapshotManager",
    # embedding
    "EmbeddingService",
    "DeterministicHashingEmbeddingService",
    "MockEmbeddingService",
    "FAISSIndex",
    "make_embedding_service",
    # llm
    "LLMClient",
    "MockLLMClient",
    "make_llm_client",
    # trajectory adapter
    "load_trajectory_file",
    "load_all_trajectories",
    "iter_trajectories",
    "summarize_trajectory",
]
