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
    select_device,
)
from vascuimmune_bionet.cli.stage2_alignment import _readout_scores
from vascuimmune_bionet.data.cohort import load_prepared_cohort
from vascuimmune_bionet.data.program_score import assign_cut_point_label
from vascuimmune_bionet.evaluation.claims import check_summary, run_all_checks
from vascuimmune_bionet.metrics.discrimination import auroc
from vascuimmune_bionet.training.checkpoint import restore_into
from vascuimmune_bionet.utils.config import config_root, load_experiment, settings_from_config
from vascuimmune_bionet.utils.logging_utils import get_logger

LOGGER = get_logger("vascuimmune_bionet.cli.evaluate")


def main(argv: Sequence[str] | None = None) -> int:
    args, configuration = main_options(argv)
    LOGGER.info("evaluation over the reported table set")
    try:
        resources = require_resources(("image_program",))
    except MissingResourceError as exc:
        return report_missing(exc, "evaluation")
    output = resolve_output_root(args.output_root)
    checks = run_all_checks()
    fold = int(args.fold if args.fold is not None else 0)
    settings = settings_from_config(load_experiment(args.experiment, config_root()))
    seed = int(args.seed if args.seed is not None else settings.seeds[0])
    cohort = load_prepared_cohort(resources["image_program"])
    train_entries, held_entries = cohort.train_and_held_out(fold)
    device = select_device()
    model = build_model_from_settings(settings).to(device)
    trainer = build_trainer_from_settings(model, settings, device)
    checkpoint_path = output / f"checkpoint_seed{seed}_fold{fold}.pt"
    metrics: dict[str, float] = {}
    if checkpoint_path.is_file():
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        restore_into(payload, model)
        train_batches = build_alignment_batches(train_entries, settings.train.batch_size)
        held_batches = build_alignment_batches(held_entries, settings.train.batch_size)
        predicted, observed = _readout_scores(
            model,
            trainer,
            train_batches,
            held_batches,
            settings.model.temperature,
        )
        train_scores = np.array([entry.target.mean().item() for entry in train_entries], dtype=np.float64)
        _, cut = assign_cut_point_label(train_scores, "top_tertile")
        held_binary = (np.asarray(observed) >= cut).astype(np.int64)
        if len(held_binary) > 1 and 0 < held_binary.sum() < held_binary.size:
            metrics["held_out_auroc"] = float(auroc(held_binary, np.asarray(predicted, dtype=np.float64)))
        metrics["held_out_participants"] = float(len(held_entries))
        status = "COMPLETED"
    else:
        metrics["held_out_auroc"] = float("nan")
        metrics["held_out_participants"] = float(len(held_entries))
        status = "NO_CHECKPOINT"
    payload = {
        "stage": "evaluation",
        "experiment": args.experiment,
        "seed": seed,
        "fold": fold,
        "resources": {key: str(path) for key, path in resources.items()},
        "configuration": configuration,
        "metrics": metrics,
        "checkpoint": str(checkpoint_path),
        "claim_checks": check_summary(checks),
        "failed_claims": [check.claim_id for check in checks if not check.passed],
        "status": status,
    }
    write_manifest(output / "evaluation_manifest.json", payload)
    for check in checks:
        if not check.passed:
            LOGGER.warning("claim %s at %s did not reproduce", check.claim_id, check.paper_location)
    return 0


if __name__ == "__main__":
    sys.exit(main())
