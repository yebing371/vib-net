from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vascuimmune_bionet.data.schema import FoldSpec


@dataclass(frozen=True)
class ParticipantRecord:
    participant_id: str
    centre: str
    resource: str
    eyes: tuple[str, ...]


def build_leave_one_centre_out_folds(
    participants: Sequence[ParticipantRecord],
    resource: str,
) -> list[FoldSpec]:
    scoped = [participant for participant in participants if participant.resource == resource]
    if not scoped:
        raise ValueError(f"no participants for resource {resource}")
    centres = sorted({participant.centre for participant in scoped})
    folds: list[FoldSpec] = []
    for index, held_out in enumerate(centres):
        folds.append(
            FoldSpec(
                fold_index=index,
                held_out_centre=held_out,
                train_centres=tuple(centre for centre in centres if centre != held_out),
                held_out_participants=tuple(
                    participant.participant_id for participant in scoped if participant.centre == held_out
                ),
            )
        )
    return folds


def held_out_participants(fold: FoldSpec) -> tuple[str, ...]:
    return fold.held_out_participants


def training_participants(
    participants: Sequence[ParticipantRecord],
    fold: FoldSpec,
) -> tuple[str, ...]:
    excluded = set(fold.held_out_participants)
    return tuple(
        participant.participant_id
        for participant in participants
        if participant.participant_id not in excluded
    )


def assert_participant_level_exclusion(
    fold_membership: Mapping[str, str],
    fold_count: int,
) -> None:
    seen: dict[str, set[str]] = {}
    for participant, resource_scoped_fold in fold_membership.items():
        seen.setdefault(participant, set()).add(resource_scoped_fold)
    leaking = {participant for participant, folds in seen.items() if len(folds) > 1}
    if leaking:
        raise ValueError(f"participants assigned to more than one fold: {sorted(leaking)[:5]}")
    if fold_count <= 0:
        raise ValueError("fold count must be positive")


def fold_assignment_from_folds(folds: Sequence[FoldSpec]) -> dict[str, str]:
    assignment: dict[str, str] = {}
    for fold in folds:
        for participant in fold.held_out_participants:
            assignment[participant] = fold.held_out_centre
    return assignment


def nested_arm_folds(
    participants: Sequence[ParticipantRecord],
    resource: str,
    centre_subset: Sequence[str] | None = None,
) -> list[FoldSpec]:
    scoped = [
        participant
        for participant in participants
        if participant.resource == resource
        and (centre_subset is None or participant.centre in set(centre_subset))
    ]
    if not scoped:
        raise ValueError("no participants in the requested centre subset")
    trimmed = [
        ParticipantRecord(
            participant_id=participant.participant_id,
            centre=participant.centre,
            resource=participant.resource,
            eyes=participant.eyes,
        )
        for participant in scoped
    ]
    return build_leave_one_centre_out_folds(trimmed, resource)
