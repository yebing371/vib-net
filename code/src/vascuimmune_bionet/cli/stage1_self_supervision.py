from __future__ import annotations

import copy
import sys
from collections.abc import Sequence

import torch

from vascuimmune_bionet.cli.common import (
    MissingResourceError,
    main_options,
    report_missing,
    require_resources,
    resolve_output_root,
    resource_summary,
    write_manifest,
)
from vascuimmune_bionet.cli.pipeline import (
    build_alignment_batches,
    build_model_from_settings,
    build_trainer_from_settings,
    select_device,
)
from vascuimmune_bionet.data.cohort import (
    load_prepared_cohort,
    self_supervision_views,
)
from vascuimmune_bionet.losses.self_supervision import (
    SelfSupervisionConfig,
    SelfSupervisionHead,
    cosine_momentum_schedule,
    ema_update,
    self_supervision_loss,
)
from vascuimmune_bionet.training.checkpoint import build_metadata, save_checkpoint
from vascuimmune_bionet.utils.config import config_root, load_experiment, settings_from_config
from vascuimmune_bionet.utils.logging_utils import get_logger

LOGGER = get_logger("vascuimmune_bionet.cli.stage1")


def main(argv: Sequence[str] | None = None) -> int:
    args, configuration = main_options(argv)
    LOGGER.info("stage 1 continued fundus-domain self-supervision")
    try:
        resources = require_resources(("self_supervision",))
    except MissingResourceError as exc:
        return report_missing(exc, "stage 1")
    settings = settings_from_config(load_experiment(args.experiment, config_root()))
    cohort = load_prepared_cohort(resources["self_supervision"])
    device = select_device()
    model = build_model_from_settings(settings).to(device)
    trainer = build_trainer_from_settings(model, settings, device)
    batches = build_alignment_batches(cohort.entries, settings.train.batch_size)
    teacher = copy.deepcopy(model).to(device)
    teacher.eval()
    head = SelfSupervisionHead(
        SelfSupervisionConfig(
            input_dim=settings.model.fusion_dim,
            output_dim=settings.model.self_supervision_output_dim,
            teacher_momentum=settings.train.teacher_momentum,
            global_crops=settings.train.global_crops,
            local_crops=settings.train.local_crops,
        )
    ).to(device)
    parameters = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=settings.train.learning_rate,
        weight_decay=settings.train.weight_decay,
    )
    total_steps = max(settings.train.epochs * len(batches), 1)
    losses: list[float] = []
    step = 0
    for epoch in range(settings.train.epochs):
        epoch_losses: list[float] = []
        for batch in batches:
            moved = trainer.move_batch(batch)
            model.train()
            images, flipped = self_supervision_views(moved.images)
            outputs = model(images, moved.masks, moved.graph_batch)
            student_features = torch.cat(
                [
                    outputs.embedding,
                    model(flipped, moved.masks, moved.graph_batch).embedding,
                ],
                dim=0,
            )
            with torch.no_grad():
                teacher_features = torch.cat(
                    [
                        teacher(images, moved.masks, moved.graph_batch).embedding,
                        teacher(flipped, moved.masks, moved.graph_batch).embedding,
                    ],
                    dim=0,
                )
            terms = self_supervision_loss(
                head,
                student_features,
                torch.empty((0, student_features.shape[1]), device=device),
                teacher_features,
            )
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(terms.loss)
            torch.nn.utils.clip_grad_norm_(parameters, settings.train.gradient_clip_norm)
            optimizer.step()
            momentum = cosine_momentum_schedule(
                settings.train.teacher_momentum, 0.999, step, total_steps
            )
            ema_update(teacher, model, momentum)
            epoch_losses.append(float(terms.loss.detach().item()))
            step += 1
        mean_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        losses.append(mean_loss)
        LOGGER.info("stage 1 epoch %d self-supervision loss %.6f", epoch, mean_loss)
    output = resolve_output_root(args.output_root)
    metadata = build_metadata(
        0 if args.seed is None else int(args.seed),
        "self_supervision",
        0 if args.fold is None else int(args.fold),
        "all",
        configuration,
        epoch=settings.train.epochs,
        step=step,
        module=model,
    )
    checkpoint_path = output / f"stage1_seed{metadata.seed}.pt"
    save_checkpoint(checkpoint_path, model, metadata, seed=metadata.seed)
    payload = {
        "stage": "self_supervision",
        "experiment": args.experiment,
        "seed": metadata.seed,
        "fold": metadata.fold_index,
        "resources": {key: str(path) for key, path in resources.items()},
        "participants": len(cohort.entries),
        "epoch_losses": losses,
        "checkpoint": str(checkpoint_path),
        "configuration": configuration,
        "resource_summary": resource_summary(),
        "status": "COMPLETED",
    }
    write_manifest(output / "stage1_manifest.json", payload)
    LOGGER.info("stage 1 manifest written to %s", output / "stage1_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
