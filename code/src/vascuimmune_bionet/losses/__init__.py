from __future__ import annotations

from vascuimmune_bionet.losses.age_orthogonality import (
    AgePenaltyTerms,
    age_orthogonality_penalty,
    orthogonality_gradient_norm,
    projected_norm,
    unit_weights,
)
from vascuimmune_bionet.losses.alignment import (
    AlignmentLossTerms,
    LearnableTemperature,
    alignment_loss_from_terms,
    centre_targets,
    cross_entropy_reference,
    reliability_weighted_contrastive_loss,
    retrieval_accuracy,
    similarity_matrix,
)
from vascuimmune_bionet.losses.objective import (
    ObjectiveConfig,
    ObjectiveTerms,
    StatementOfObjective,
    alignment_objective,
    scalar_target_from_vector,
    statement_of_objective,
    supervised_target,
)
from vascuimmune_bionet.losses.self_supervision import (
    SelfSupervisionConfig,
    SelfSupervisionHead,
    SelfSupervisionTerms,
    cosine_momentum_schedule,
    cross_view_loss,
    ema_update,
    entropy,
    self_supervision_loss,
)

__all__ = [
    "AgePenaltyTerms",
    "AlignmentLossTerms",
    "LearnableTemperature",
    "ObjectiveConfig",
    "ObjectiveTerms",
    "SelfSupervisionConfig",
    "SelfSupervisionHead",
    "SelfSupervisionTerms",
    "StatementOfObjective",
    "age_orthogonality_penalty",
    "alignment_loss_from_terms",
    "alignment_objective",
    "centre_targets",
    "cosine_momentum_schedule",
    "cross_entropy_reference",
    "cross_view_loss",
    "ema_update",
    "entropy",
    "orthogonality_gradient_norm",
    "projected_norm",
    "reliability_weighted_contrastive_loss",
    "retrieval_accuracy",
    "scalar_target_from_vector",
    "self_supervision_loss",
    "similarity_matrix",
    "statement_of_objective",
    "supervised_target",
    "unit_weights",
]
