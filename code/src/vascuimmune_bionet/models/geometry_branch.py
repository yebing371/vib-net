from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vascuimmune_bionet.data.graph_features import GraphFeatureBuilder
from vascuimmune_bionet.data.schema import SegmentGraph
from vascuimmune_bionet.data.vascular_graph import GRAPH_TERRITORY_ARTERIOLAR, GRAPH_TERRITORY_VENULAR
from vascuimmune_bionet.utils.tensor import tensor_call

VESSEL_TERRITORY_COUNT = 2


@dataclass(frozen=True)
class GeometryBranchConfig:
    output_dim: int
    node_feature_dim: int = 6
    edge_feature_dim: int = 4
    embed_dim: int = 192
    layers: int = 3
    heads: int = 4
    dropout: float = 0.0


@dataclass(frozen=True)
class PaddedGraphBatch:
    node_features: torch.Tensor
    node_mask: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    edge_mask: torch.Tensor
    territory_index: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.node_features.shape[0])

    @property
    def node_count(self) -> int:
        return int(self.node_features.shape[1])


def collate_graphs(
    graphs: list[SegmentGraph],
    feature_builder: GraphFeatureBuilder,
    device: torch.device | None = None,
) -> PaddedGraphBatch:
    node_counts = [graph.num_nodes for graph in graphs]
    edge_counts = [int(graph.edge_index.shape[1]) for graph in graphs]
    maximum_nodes = max(*node_counts, 1)
    maximum_edges = max(*edge_counts, 1)
    batch = len(graphs)
    node_features = torch.zeros(batch, maximum_nodes, 6)
    node_mask = torch.zeros(batch, maximum_nodes, dtype=torch.bool)
    edge_index = torch.zeros(batch, 2, maximum_edges, dtype=torch.long)
    edge_features = torch.zeros(batch, maximum_edges, 4)
    edge_mask = torch.zeros(batch, maximum_edges, dtype=torch.bool)
    territory_index = torch.full((batch, maximum_nodes), GRAPH_TERRITORY_ARTERIOLAR, dtype=torch.long)
    for index, graph in enumerate(graphs):
        count = graph.num_nodes
        if count > 0:
            features = feature_builder.normalized(graph)
            node_features[index, :count] = features
            node_mask[index, :count] = True
            territory_index[index, :count] = graph.territory_index
        edges = graph.edge_index.shape[1]
        if edges > 0:
            edge_index[index, :, :edges] = graph.edge_index
            edge_mask[index, :edges] = True
            source = graph.edge_index[0]
            edge_features[index, :edges, 0] = graph.node_caliber_px[source] / 40.0
            edge_features[index, :edges, 1] = torch.log1p(graph.node_length_px[source]) / 6.0
            edge_features[index, :edges, 2] = graph.node_branching_deg[source].abs() / 90.0
            edge_features[index, :edges, 3] = graph.node_vessel_type[source].to(torch.float32)
    if device is not None:
        node_features = node_features.to(device)
        node_mask = node_mask.to(device)
        edge_index = edge_index.to(device)
        edge_features = edge_features.to(device)
        edge_mask = edge_mask.to(device)
        territory_index = territory_index.to(device)
    return PaddedGraphBatch(
        node_features=node_features,
        node_mask=node_mask,
        edge_index=edge_index,
        edge_features=edge_features,
        edge_mask=edge_mask,
        territory_index=territory_index,
    )


class GraphAttentionLayer(nn.Module):
    def __init__(self, config: GeometryBranchConfig) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.embed_dim // config.heads
        self.scale = float(self.head_dim) ** -0.5
        self.query = nn.Linear(config.embed_dim, config.embed_dim)
        self.key = nn.Linear(config.embed_dim, config.embed_dim)
        self.value = nn.Linear(config.embed_dim, config.embed_dim)
        self.edge_projection = nn.Linear(config.edge_feature_dim, config.heads)
        self.output = nn.Linear(config.embed_dim, config.embed_dim)
        self.norm_first = nn.LayerNorm(config.embed_dim)
        self.norm_second = nn.LayerNorm(config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.mlp = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embed_dim * 2, config.embed_dim),
        )

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, count, _ = nodes.shape
        normalized = tensor_call(self.norm_first, nodes)
        query = tensor_call(self.query, normalized).reshape(batch, count, self.heads, self.head_dim)
        key = tensor_call(self.key, normalized).reshape(batch, count, self.heads, self.head_dim)
        value = tensor_call(self.value, normalized).reshape(batch, count, self.heads, self.head_dim)
        source = edge_index[:, 0]
        target = edge_index[:, 1]
        source_index = source.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.heads, self.head_dim)
        target_index = target.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.heads, self.head_dim)
        gather_source = torch.gather(query, 1, source_index)
        gather_target = torch.gather(key, 1, target_index)
        edge_bias = tensor_call(self.edge_projection, edge_features)
        logits = (gather_source * gather_target).sum(dim=-1) * self.scale + edge_bias
        logits = logits.masked_fill(~edge_mask.unsqueeze(-1), float("-inf"))
        attention = torch.nan_to_num(tensor_call(self.dropout, logits.softmax(dim=1)), nan=0.0)
        gather_value = torch.gather(value, 1, source_index)
        weighted = attention.unsqueeze(-1) * gather_value
        aggregated = torch.zeros_like(value)
        for batch_index in range(batch):
            aggregated[batch_index].index_add_(0, target[batch_index], weighted[batch_index])
        attended = aggregated.reshape(batch, count, self.heads * self.head_dim)
        nodes = nodes + tensor_call(self.dropout, tensor_call(self.output, attended))
        return nodes + tensor_call(self.mlp, tensor_call(self.norm_second, nodes))


class GeometryBranch(nn.Module):
    def __init__(self, config: GeometryBranchConfig) -> None:
        super().__init__()
        self.config = config
        self.node_projection = nn.Linear(config.node_feature_dim, config.embed_dim)
        self.layers = nn.ModuleList([GraphAttentionLayer(config) for _ in range(config.layers)])
        self.pool_gate = nn.Linear(config.embed_dim, 1)
        self.output = nn.Linear(config.embed_dim * 2, config.output_dim)

    def forward(self, batch: PaddedGraphBatch) -> torch.Tensor:
        nodes = tensor_call(self.node_projection, batch.node_features)
        for layer in self.layers:
            nodes = layer(nodes, batch.edge_index, batch.edge_features, batch.edge_mask)
        nodes = nodes * batch.node_mask.unsqueeze(-1).to(nodes.dtype)
        territory_outputs: list[torch.Tensor] = []
        for territory in (GRAPH_TERRITORY_ARTERIOLAR, GRAPH_TERRITORY_VENULAR):
            membership = (batch.territory_index == territory) & batch.node_mask
            weights = torch.sigmoid(tensor_call(self.pool_gate, nodes)).squeeze(-1) * membership.to(
                nodes.dtype
            )
            denominator = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
            gated = (nodes * weights.unsqueeze(-1)).sum(dim=1) / denominator
            maximum = torch.where(
                membership.unsqueeze(-1),
                nodes,
                torch.full_like(nodes, float("-inf")),
            ).amax(dim=1)
            maximum = torch.nan_to_num(maximum, neginf=0.0)
            territory_outputs.append(tensor_call(self.output, torch.cat([gated, maximum], dim=-1)))
        stacked = torch.stack(territory_outputs, dim=1)
        availability = torch.stack(
            [
                ((batch.territory_index == territory) & batch.node_mask).any(dim=-1)
                for territory in (GRAPH_TERRITORY_ARTERIOLAR, GRAPH_TERRITORY_VENULAR)
            ],
            dim=-1,
        )
        return stacked * availability.to(stacked.dtype).unsqueeze(-1)


def graph_branch_capacity(branch: GeometryBranch) -> dict[str, float]:
    return {
        "trainable_parameters": float(
            sum(parameter.numel() for parameter in branch.parameters() if parameter.requires_grad)
        ),
        "layers": float(branch.config.layers),
        "heads": float(branch.config.heads),
        "territories_pooled": float(VESSEL_TERRITORY_COUNT),
    }
