from __future__ import annotations

from vascuimmune_bionet.cli.ablate import main as ablate_main
from vascuimmune_bionet.cli.evaluate import main as evaluate_main
from vascuimmune_bionet.cli.stage1_self_supervision import main as stage1_main
from vascuimmune_bionet.cli.stage2_alignment import main as stage2_main
from vascuimmune_bionet.cli.verify import main as verify_main

__all__ = [
    "ablate_main",
    "evaluate_main",
    "stage1_main",
    "stage2_main",
    "verify_main",
]
