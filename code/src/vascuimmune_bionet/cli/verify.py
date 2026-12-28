from __future__ import annotations

import importlib
import json
import pkgutil
import sys
from collections.abc import Sequence
from dataclasses import asdict

import vascuimmune_bionet
from vascuimmune_bionet.cli.common import build_parser, resolve_output_root
from vascuimmune_bionet.evaluation.claims import check_summary, run_all_checks
from vascuimmune_bionet.models.registry import all_ablation_rows, reported_auroc
from vascuimmune_bionet.utils.config import (
    ENGINEERING_DEFAULTS,
    PAPER_VALUES,
    VARIANTS,
    config_root,
    load_experiment,
)
from vascuimmune_bionet.utils.logging_utils import configure_logging, get_logger

LOGGER = get_logger("vascuimmune_bionet.cli.verify")


def iter_module_names() -> tuple[str, ...]:
    package = vascuimmune_bionet
    names: list[str] = [package.__name__]
    for module in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}."):
        names.append(module.name)
    return tuple(sorted(names))


def import_audit() -> dict[str, object]:
    failures: dict[str, str] = {}
    for name in iter_module_names():
        if ".cli." in name:
            continue
        try:
            importlib.import_module(name)
        except Exception as error:
            failures[name] = f"{type(error).__name__}: {error}"
    return {
        "module_count": len(iter_module_names()),
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
    }


def configuration_audit() -> dict[str, object]:
    failures: dict[str, str] = {}
    for variant in VARIANTS:
        try:
            load_experiment(variant, config_root())
        except Exception as error:
            failures[variant] = f"{type(error).__name__}: {error}"
    return {
        "variant_count": len(VARIANTS),
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
    }


def ablation_map_audit() -> dict[str, object]:
    rows = all_ablation_rows()
    missing: dict[str, str] = {}
    for row in rows:
        try:
            reported_auroc(row)
        except KeyError as error:
            missing[row] = str(error)
    return {
        "row_count": len(rows),
        "missing": missing,
        "status": "PASS" if not missing else "FAIL",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser("run the in-process verification battery")
    arguments = parser.parse_args(argv)
    configure_logging()
    output = resolve_output_root(arguments.output_root)
    checks = run_all_checks()
    report = {
        "paper_value_registry": {key: value[0] for key, value in PAPER_VALUES.items()},
        "engineering_default_registry": {key: value[0] for key, value in ENGINEERING_DEFAULTS.items()},
        "claim_checks": [asdict(check) for check in checks],
        "claim_summary": check_summary(checks),
        "import_audit": import_audit(),
        "configuration_audit": configuration_audit(),
        "ablation_map_audit": ablation_map_audit(),
    }
    destination = output / "verify_report.json"
    destination.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    LOGGER.info("claim summary %s", report["claim_summary"])
    failed = [check.claim_id for check in checks if not check.passed]
    if failed:
        LOGGER.warning("claims that did not reproduce: %s", ", ".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
