from __future__ import annotations

import torch

from vascuimmune_bionet.models.alignment_head import (
    AlignmentHeadConfig,
    CrossCompartmentAlignmentHead,
    ReferenceSet,
    hold_out_self,
    retrieval_readout,
    retrieval_readout_batch,
    retrieval_weights,
)


def test_alignment_head_projects_to_the_program_dimension() -> None:
    head = CrossCompartmentAlignmentHead(AlignmentHeadConfig(embed_dim=32, program_dim=5))
    embeddings = torch.randn(4, 32)
    projected = head(embeddings)
    assert projected.shape == (4, 5)


def test_alignment_head_normalizes_by_default() -> None:
    head = CrossCompartmentAlignmentHead(AlignmentHeadConfig(embed_dim=32, program_dim=5))
    projected = head(torch.randn(4, 32))
    assert torch.allclose(projected.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_scalar_target_head_projects_to_one_dimension() -> None:
    head = CrossCompartmentAlignmentHead(AlignmentHeadConfig(embed_dim=32, program_dim=5, scalar_target=True))
    assert head(torch.randn(2, 32)).shape == (2, 1)


def test_retrieval_weights_are_a_probability_distribution() -> None:
    reference = ReferenceSet(embeddings=torch.randn(8, 5), program_vectors=torch.randn(8, 5))
    embedding = torch.randn(5)
    weights = retrieval_weights(embedding, reference, temperature=0.1)
    assert weights.shape == (8,)
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-5)


def test_retrieval_readout_is_a_weighted_program_average() -> None:
    reference = ReferenceSet(embeddings=torch.randn(8, 5), program_vectors=torch.randn(8, 5))
    embedding = torch.randn(5)
    result = retrieval_readout(embedding, reference, temperature=0.1)
    weights = retrieval_weights(embedding, reference, 0.1)
    assert torch.allclose(result.readout.squeeze(0), weights @ reference.program_vectors, atol=1e-5)


def test_hold_out_self_removes_the_evaluated_participants() -> None:
    reference = ReferenceSet(embeddings=torch.randn(6, 4), program_vectors=torch.randn(6, 4))
    held_out = hold_out_self(reference, torch.tensor([0, 2]))
    assert held_out.size == 4


def test_retrieval_readout_batch_matches_the_single_implementation() -> None:
    reference = ReferenceSet(embeddings=torch.randn(8, 5), program_vectors=torch.randn(8, 5))
    embeddings = torch.randn(3, 5)
    batch = retrieval_readout_batch(embeddings, reference, temperature=0.1)
    singles = torch.stack(
        [retrieval_readout(embeddings[index], reference, 0.1).readout.squeeze(0) for index in range(3)]
    )
    assert torch.allclose(batch, singles, atol=1e-5)
