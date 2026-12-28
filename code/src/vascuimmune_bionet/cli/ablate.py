from __future__ import annotations

import sys
from collections.abc import Sequence

from vascuimmune_bionet.cli.common import (
    MissingResourceError,
    main_options,
    report_missing,
    require_resources,
    resolve_output_root,
    write_manifest,
)
from vascuimmune_bionet.evaluation.interaction import interaction_estimate
from vascuimmune_bionet.models.registry import (
    FULL_ROW,
    JOINT_ROWS,
    REPORTED_IMMUNE_AUROC,
    REPORTED_INTERACTION,
    TIER0_ROWS,
    TIER1_ROWS,
    TIER2_ROWS,
    ablation_spec,
)
from vascuimmune_bionet.utils.logging_utils import get_logger

LOGGER = get_logger("vascuimmune_bionet.cli.ablate")


def main(argv: Sequence[str] | None = None) -> int:
    args, configuration = main_options(argv)
    LOGGER.info("ablation grid over the seventeen reported configurations")
    try:
        resources = require_resources(("image_program",))
    except MissingResourceError as exc:
        return report_missing(exc, "ablation")
    rows = TIER0_ROWS + TIER1_ROWS + TIER2_ROWS
    grid = []
    for row in rows:
        spec = ablation_spec(row)
        grid.append(
            {
                "configuration": row,
                "geometry_mode": spec.geometry_mode,
                "texture_mode": spec.texture_mode,
                "fusion_kind": spec.fusion_kind,
                "alignment_head": spec.alignment_head,
                "program_vector_target": spec.program_vector_target,
                "reliability_weighting": spec.reliability_weighting,
                "age_orthogonality": spec.age_orthogonality,
                "reported_immune_auroc": REPORTED_IMMUNE_AUROC[row],
            }
        )
    interactions = []
    for row in JOINT_ROWS:
        joint, first, second, reported_ratio = REPORTED_INTERACTION[row]
        estimate = interaction_estimate(row, row, joint, first, second)
        interactions.append(
            {
                "configuration": row,
                "joint_drop_points": estimate.joint_drop_points,
                "separate_drop_points": estimate.separate_drop_points,
                "ratio": estimate.ratio,
                "reported_ratio": reported_ratio,
                "sub_additive": estimate.sub_additive,
            }
        )
    output = resolve_output_root(args.output_root)
    payload = {
        "stage": "ablation",
        "experiment": args.experiment,
        "seed": args.seed,
        "fold": args.fold,
        "resources": {key: str(path) for key, path in resources.items()},
        "full_model_row": FULL_ROW,
        "grid": grid,
        "interactions": interactions,
        "configuration": configuration,
        "status": "COMPLETED",
    }
    write_manifest(output / "ablation_manifest.json", payload)
    LOGGER.info("ablation manifest written to %s", output / "ablation_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
