from __future__ import annotations

import torch

from vascuimmune_bionet.data.graph_features import GraphFeatureBuilder
from vascuimmune_bionet.data.schema import SegmentGraph
from vascuimmune_bionet.models.geometry_branch import (
    GeometryBranch,
    GeometryBranchConfig,
    collate_graphs,
    graph_branch_capacity,
)
from vascuimmune_bionet.models.morphology_gate import FusionConfig, MorphologyGatedFusion


def _graph(num_nodes: int, territory: int) -> SegmentGraph:
    return SegmentGraph(
        node_caliber_px=torch.rand(num_nodes) * 20 + 4,
        node_length_px=torch.rand(num_nodes) * 120 + 10,
        node_branching_deg=torch.rand(num_nodes) * 60,
        node_vessel_type=torch.full((num_nodes,), territory, dtype=torch.long),
        edge_index=torch.zeros((2, 0), dtype=torch.long),
        territory_index=torch.full((num_nodes,), territory, dtype=torch.long),
        num_nodes=num_nodes,
    )


def test_geometry_branch_outputs_two_territory_slots() -> None:
    config = GeometryBranchConfig(output_dim=16, embed_dim=16, layers=1, heads=2)
    branch = GeometryBranch(config)
    batch = collate_graphs([_graph(5, 0), _graph(6, 1)], GraphFeatureBuilder())
    output = branch(batch)
    assert output.shape == (2, 2, 16)


def test_geometry_branch_handles_an_empty_graph() -> None:
    config = GeometryBranchConfig(output_dim=16, embed_dim=16, layers=1, heads=2)
    branch = GeometryBranch(config)
    batch = collate_graphs([_graph(0, 0)], GraphFeatureBuilder())
    output = branch(batch)
    assert output.shape == (1, 2, 16)
    assert torch.isfinite(output).all()


def test_geometry_branch_capacity_is_reported() -> None:
    branch = GeometryBranch(GeometryBranchConfig(output_dim=16, embed_dim=16, layers=1, heads=2))
    report = graph_branch_capacity(branch)
    assert report["trainable_parameters"] > 0
    assert report["territories_pooled"] == 2


def test_morphology_gated_fusion_combines_both_streams() -> None:
    fusion = MorphologyGatedFusion(FusionConfig(texture_dim=16, graph_dim=16, output_dim=32))
    texture_pool = torch.randn(2, 4, 16)
    graph_pool = torch.randn(2, 2, 16)
    fused = fusion(texture_pool, graph_pool)
    assert fused.shape == (2, 4, 32)
    gates = fusion.gate_activation(texture_pool, graph_pool)
    assert torch.all(gates >= 0.0) and torch.all(gates <= 1.0)


def test_late_concatenation_loses_territory_identity() -> None:
    from vascuimmune_bionet.models.morphology_gate import LateConcatenationFusion

    fusion = LateConcatenationFusion(FusionConfig(texture_dim=16, graph_dim=16, output_dim=32))
    texture_pool = torch.randn(2, 4, 16)
    graph_pool = torch.randn(2, 2, 16)
    fused = fusion(texture_pool, graph_pool)
    assert fused.shape == (2, 4, 32)
    assert torch.allclose(fused[:, 0], fused[:, 1])
    assert torch.allclose(fused[:, 1], fused[:, 3])


def test_equal_budget_graph_attention_fusion_runs() -> None:
    from vascuimmune_bionet.models.graph_attention import (
        EqualBudgetGraphAttentionFusion,
        GraphAttentionFusionConfig,
    )

    fusion = EqualBudgetGraphAttentionFusion(
        GraphAttentionFusionConfig(texture_dim=16, graph_dim=16, output_dim=32, heads=4)
    )
    texture_pool = torch.randn(2, 4, 16)
    graph_pool = torch.randn(2, 2, 16)
    fused = fusion(texture_pool, graph_pool)
    assert fused.shape == (2, 4, 32)
