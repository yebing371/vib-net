from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from torch import distributed, nn


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    backend: str


def initialise_process_group(backend: str | None = None) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 1:
        return DistributedContext(False, 0, 1, 0, backend or "none")
    resolved_backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    distributed.init_process_group(backend=resolved_backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return DistributedContext(True, rank, world_size, local_rank, resolved_backend)


def wrap_for_distributed(
    module: nn.Module,
    context: DistributedContext,
    find_unused_parameters: bool = False,
) -> nn.Module:
    if not context.enabled:
        return module
    device_ids = [context.local_rank] if torch.cuda.is_available() else None
    return nn.parallel.DistributedDataParallel(
        module, device_ids=device_ids, find_unused_parameters=find_unused_parameters
    )


def all_reduce_mean(value: float, context: DistributedContext) -> float:
    if not context.enabled:
        return value
    tensor = torch.tensor([value], dtype=torch.float64)
    if torch.cuda.is_available():
        tensor = tensor.to(torch.device("cuda", context.local_rank))
    distributed.all_reduce(tensor, op=distributed.ReduceOp.SUM)
    return float(tensor.item()) / context.world_size


def gather_reference_sets(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    context: DistributedContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not context.enabled:
        return embeddings, targets
    world_size = context.world_size
    embedding_buffers = [torch.zeros_like(embeddings) for _ in range(world_size)]
    target_buffers = [torch.zeros_like(targets) for _ in range(world_size)]
    distributed.all_gather(embedding_buffers, embeddings.contiguous())
    distributed.all_gather(target_buffers, targets.contiguous())
    return torch.cat(embedding_buffers, dim=0), torch.cat(target_buffers, dim=0)


def shard_indices(participant_count: int, context: DistributedContext) -> torch.Tensor:
    if not context.enabled:
        return torch.arange(participant_count)
    per_rank = participant_count // context.world_size
    start = context.rank * per_rank
    stop = participant_count if context.rank == context.world_size - 1 else start + per_rank
    return torch.arange(start, stop)


def barrier(context: DistributedContext) -> None:
    if context.enabled:
        distributed.barrier()


def shutdown(context: DistributedContext) -> None:
    if context.enabled and distributed.is_initialized():
        distributed.destroy_process_group()


def reference_gathering_note() -> str:
    return (
        "the contrastive alignment objective draws its negatives from every other participant"
        " in the minibatch, so the reference set is gathered across ranks at each step"
    )
