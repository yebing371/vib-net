from __future__ import annotations

import pytest

from vascuimmune_bionet.data.splits import (
    ParticipantRecord,
    assert_participant_level_exclusion,
    build_leave_one_centre_out_folds,
    fold_assignment_from_folds,
    nested_arm_folds,
)


def _participants() -> list[ParticipantRecord]:
    records: list[ParticipantRecord] = []
    for centre_index, centre in enumerate(
        ["baltimore", "chicago", "forsyth", "los_angeles", "manhattan", "st_paul"]
    ):
        for local in range(10):
            records.append(
                ParticipantRecord(
                    participant_id=f"{centre}_{local:02d}",
                    centre=centre,
                    resource="mesa",
                    eyes=("right",),
                )
            )
    return records


def test_leave_one_centre_out_produces_one_fold_per_centre() -> None:
    folds = build_leave_one_centre_out_folds(_participants(), "mesa")
    assert len(folds) == 6
    for fold in folds:
        assert fold.fold_count == 6
        assert fold.held_out_centre not in fold.train_centres


def test_held_out_participants_belong_to_the_held_out_centre() -> None:
    folds = build_leave_one_centre_out_folds(_participants(), "mesa")
    for fold in folds:
        for participant in fold.held_out_participants:
            assert participant.startswith(fold.held_out_centre)


def test_participant_level_exclusion_is_a_partition() -> None:
    folds = build_leave_one_centre_out_folds(_participants(), "mesa")
    assignment = fold_assignment_from_folds(folds)
    assert len(assignment) == 60
    assert_participant_level_exclusion(assignment, 6)


def test_nested_arm_uses_only_the_declared_centres() -> None:
    folds = nested_arm_folds(
        _participants(), "mesa", centre_subset=["baltimore", "chicago", "forsyth", "los_angeles"]
    )
    assert len(folds) == 4
    centres = {fold.held_out_centre for fold in folds}
    assert centres == {"baltimore", "chicago", "forsyth", "los_angeles"}


def test_empty_resource_raises() -> None:
    with pytest.raises(ValueError):
        build_leave_one_centre_out_folds(_participants(), "unknown_resource")
