from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np
import torch

from vascuimmune_bionet.cli.common import (
    MissingResourceError,
    main_options,
    report_missing,
    require_resources,
    resolve_output_root,
    write_manifest,
)
from vascuimmune_bionet.cli.pipeline import (
    build_alignment_batches,
    build_model_from_settings,
    build_trainer_from_settings,
)
from vascuimmune_bionet.data.cohort import load_prepared_cohort
from vascuimmune_bionet.data.program_score import assign_cut_point_label
from vascuimmune_bionet.metrics.discrimination import auroc
from vascuimmune_bionet.models.alignment_head import ReferenceSet
from vascuimmune_bionet.models.encoder import VascuImmuneBioNet
from vascuimmune_bionet.training.budget import budget_matched_within, build_budget_table
from vascuimmune_bionet.training.builders import to_encoder_config
from vascuimmune_bionet.training.checkpoint import build_metadata, save_checkpoint
from vascuimmune_bionet.training.trainer import AlignmentBatch, AlignmentTrainer
from vascuimmune_bionet.utils.config import config_root, load_experiment, settings_from_config
from vascuimmune_bionet.utils.logging_utils import get_logger

LOGGER = get_logger("vascuimmune_bionet.cli.stage2")


def _readout_scores(
    model: VascuImmuneBioNet,
    trainer: AlignmentTrainer,
    reference_batches: Sequence[AlignmentBatch],
    held_out_batches: Sequence[AlignmentBatch],
    temperature: float,
) -> tuple[list[float], list[float]]:
    model.eval()
    reference_embeddings: list[torch.Tensor] = []
    reference_targets: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in reference_batches:
            moved = trainer.move_batch(batch)
            outputs = model(moved.images, moved.masks, moved.graph_batch)
            prediction = model.program_prediction(outputs)
            embedding = prediction if prediction is not None else outputs.embedding
            reference_embeddings.append(embedding.detach().cpu())
            reference_targets.append(moved.targets.detach().cpu())
        bank = ReferenceSet(
            embeddings=torch.cat(reference_embeddings, dim=0),
            program_vectors=torch.cat(reference_targets, dim=0),
        )
        predicted: list[float] = []
        observed: list[float] = []
        for batch in held_out_batches:
            moved = trainer.move_batch(batch)
            outputs = model(moved.images, moved.masks, moved.graph_batch)
            prediction = model.program_prediction(outputs)
            embedding = prediction if prediction is not None else outputs.embedding
            weights = torch.softmax(embedding.detach().cpu() @ bank.embeddings.t() / temperature, dim=-1)
            readout = weights @ bank.program_vectors
            predicted.extend(readout.mean(dim=1).tolist())
            observed.extend(moved.targets.detach().cpu().mean(dim=1).tolist())
    return predicted, observed


def main(argv: Sequence[str] | None = None) -> int:
    args, configuration = main_options(argv)
    LOGGER.info("stage 2 cross-compartment program alignment")
    try:
        resources = require_resources(("image_program",))
    except MissingResourceError as exc:
        return report_missing(exc, "stage 2")
    fold = int(args.fold if args.fold is not None else 0)
    settings = settings_from_config(load_experiment(args.experiment, config_root()))
    cohort = load_prepared_cohort(resources["image_program"])
    train_entries, held_entries = cohort.train_and_held_out(fold)
    model = build_model_from_settings(settings)
    trainer = build_trainer_from_settings(model, settings)
    train_batches = build_alignment_batches(train_entries, settings.train.batch_size)
    held_batches = build_alignment_batches(held_entries, settings.train.batch_size)
    history = trainer.fit(train_batches, settings.train.epochs)
    held_metrics: dict[str, list[float]] = {}
    for batch in held_batches:
        metrics = trainer.evaluate_batch(batch)
        for key, value in metrics.items():
            held_metrics.setdefault(key, []).append(float(value))
    predicted, observed = _readout_scores(
        model,
        trainer,
        train_batches,
        held_batches,
        settings.model.temperature,
    )
    labels = np.array([entry.target.mean().item() for entry in train_entries], dtype=np.float64)
    held_labels = np.array([entry.target.mean().item() for entry in held_entries], dtype=np.float64)
    _, cut = assign_cut_point_label(labels, "top_tertile")
    held_binary = (held_labels >= cut).astype(np.int64)
    eligible = len(held_labels) > 1 and 0 < int(held_binary.sum()) < held_binary.size
    held_auroc = (
        float(auroc(held_binary, np.asarray(predicted, dtype=np.float64))) if eligible else float("nan")
    )
    output = resolve_output_root(args.output_root)
    metadata = build_metadata(
        int(args.seed if args.seed is not None else settings.seeds[0]),
        "alignment",
        fold,
        cohort.centres()[fold],
        configuration,
        epoch=settings.train.epochs,
        step=trainer.global_step,
        module=model,
    )
    checkpoint_path = output / f"checkpoint_seed{metadata.seed}_fold{fold}.pt"
    save_checkpoint(checkpoint_path, model, metadata, seed=metadata.seed)
    payload = {
        "stage": "alignment",
        "experiment": args.experiment,
        "seed": metadata.seed,
        "fold": fold,
        "held_out_centre": cohort.centres()[fold],
        "train_participants": len(train_entries),
        "held_out_participants": len(held_entries),
        "resources": {key: str(path) for key, path in resources.items()},
        "encoder": {"image_size": to_encoder_config(settings).trunk.image_size},
        "epoch_losses": history.losses,
        "held_out_metrics": {key: float(np.mean(values)) for key, values in held_metrics.items()},
        "held_out_auroc": held_auroc,
        "checkpoint": str(checkpoint_path),
        "budget_matched_within_declared_bounds": budget_matched_within(build_budget_table()),
        "configuration": configuration,
        "status": "COMPLETED",
    }
    write_manifest(output / "stage2_manifest.json", payload)
    LOGGER.info("stage 2 manifest written to %s", output / "stage2_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
