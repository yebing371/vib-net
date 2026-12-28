#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${VIB_DATA_ROOT:-data}"
mkdir -p "${DATA_ROOT}"

cat <<'CHECKLIST'
Place the following files under the configured data root. Each file is the
manifest produced by the resource's own access process; none of them is
redistributable with this repository.

  mesa_image_program_manifest.json        dbGaP phs000209, phs001416 plus the
                                          coordinating-centre photograph release
  mesa_purified_arm_manifest.json         dbGaP phs000209, phs001416
  mesa_second_examination_manifest.json   dbGaP phs000209
  monocyte_array_platform_manifest.json   NCBI GEO GSE56045

UK Biobank color fundus photographs enter Stage-1 self-supervised pretraining
only and are not part of any evaluation manifest.
CHECKLIST

python3 - <<'PY'
import json
import os
from pathlib import Path

from vascuimmune_bionet.data.registry import describe_resources

root = Path(os.environ.get("VIB_DATA_ROOT", "data"))
present = sorted(path.name for path in root.glob("*.json")) if root.is_dir() else []
summary = {"data_root": str(root), "manifests_present": present, "resources": list(describe_resources())}
destination = root / "resource_inventory.json"
destination.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
print(f"wrote {destination} with {len(present)} manifest(s) present")
PY
