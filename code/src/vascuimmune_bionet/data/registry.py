from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AccessStatus = Literal["open", "controlled", "application", "unspecified"]

ACCESS_ORDER: tuple[AccessStatus, ...] = ("open", "controlled", "application", "unspecified")


@dataclass(frozen=True)
class DatasetLink:
    name: str
    accession: str
    url: str
    licence: str
    role: str
    evidence: str
    verified_reachable: bool = False
    content_matches: bool = False

    @property
    def verified(self) -> bool:
        return self.verified_reachable and self.content_matches


def build_dataset_links() -> tuple[DatasetLink, ...]:
    return (
        DatasetLink(
            name="Multi-Ethnic Study of Atherosclerosis phenotype and examination data",
            accession="dbGaP phs000209",
            url="https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000209",
            licence="dbGaP controlled-access terms following data-access committee approval",
            role="image-program fitting, target sensitivity, self-supervision pool",
            evidence="page returned HTTP 200 and names MESA and the Multi-Ethnic Study of Atherosclerosis",
            verified_reachable=True,
            content_matches=True,
        ),
        DatasetLink(
            name="Multi-Ethnic Study of Atherosclerosis monocyte transcriptome sequencing",
            accession="dbGaP phs001416",
            url="https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs001416",
            licence="dbGaP controlled-access terms following data-access committee approval",
            role="image-program fitting, target sensitivity",
            evidence="page returned HTTP 200 and names MESA and the Multi-Ethnic Study of Atherosclerosis",
            verified_reachable=True,
            content_matches=True,
        ),
        DatasetLink(
            name="Monocyte transcriptome array platform",
            accession="NCBI GEO GSE56045",
            url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE56045",
            licence="NCBI GEO open-access terms",
            role="cross-platform concordance",
            evidence=(
                "series metadata names 1,202 CD14+ monocyte samples from MESA examination 1 and 5, "
                "matching the realised count the study reports"
            ),
            verified_reachable=True,
            content_matches=True,
        ),
        DatasetLink(
            name="UK Biobank color fundus photographs",
            accession="UK Biobank application (Stage-1 self-supervised pretraining only)",
            url="https://www.ukbiobank.ac.uk/",
            licence="UK Biobank standard data-access terms following an approved application",
            role="trunk pretraining only (Stage 1)",
            evidence=(
                "automated requests returned HTTP 403 from this environment, so the link could not be "
                "confirmed here and it is not listed in dataset_urls.txt"
            ),
            verified_reachable=False,
            content_matches=False,
        ),
    )


def verified_dataset_links() -> tuple[DatasetLink, ...]:
    return tuple(link for link in build_dataset_links() if link.verified)


def unverified_dataset_links() -> tuple[DatasetLink, ...]:
    return tuple(link for link in build_dataset_links() if not link.verified)


@dataclass(frozen=True)
class ResourceCard:
    name: str
    role: str
    participants: int
    images_or_samples: int
    centres: int
    folds: str
    accession: str | None
    access_status: AccessStatus
    licence: str
    source_url: str
    verified_reachable: bool = False
    content_matches: bool = False

    @property
    def is_publicly_downloadable(self) -> bool:
        return self.access_status == "open"

    @property
    def url_verified(self) -> bool:
        return self.verified_reachable and self.content_matches


def build_resource_cards() -> tuple[ResourceCard, ...]:
    return (
        ResourceCard(
            name="Multi-Ethnic Study of Atherosclerosis, fifth examination",
            role="image-program fitting",
            participants=918,
            images_or_samples=918,
            centres=6,
            folds="leave-one-centre-out, 6",
            accession="dbGaP phs000209, phs001416",
            access_status="controlled",
            licence="dbGaP controlled-access terms and MESA coordinating-centre data-sharing terms",
            source_url="https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000209",
            verified_reachable=True,
            content_matches=True,
        ),
        ResourceCard(
            name="Multi-Ethnic Study of Atherosclerosis, purified-monocyte arm",
            role="target sensitivity",
            participants=389,
            images_or_samples=389,
            centres=4,
            folds="leave-one-centre-out, 4",
            accession="dbGaP phs000209, phs001416",
            access_status="controlled",
            licence="dbGaP controlled-access terms and MESA coordinating-centre data-sharing terms",
            source_url="https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000209",
            verified_reachable=True,
            content_matches=True,
        ),
        ResourceCard(
            name="Multi-Ethnic Study of Atherosclerosis, second examination",
            role="self-supervision only",
            participants=6176,
            images_or_samples=6176,
            centres=6,
            folds="excluded fold-wise",
            accession="dbGaP phs000209",
            access_status="controlled",
            licence="dbGaP controlled-access terms and MESA coordinating-centre data-sharing terms",
            source_url="https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000209",
            verified_reachable=True,
            content_matches=True,
        ),
        ResourceCard(
            name="Monocyte transcriptome array platform",
            role="cross-platform concordance",
            participants=600,
            images_or_samples=1202,
            centres=4,
            folds="leave-one-centre-out, 4",
            accession="NCBI GEO GSE56045",
            access_status="open",
            licence="NCBI GEO open-access terms",
            source_url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE56045",
            verified_reachable=True,
            content_matches=True,
        ),
        ResourceCard(
            name="UK Biobank color fundus photographs",
            role="trunk pretraining only (Stage 1)",
            participants=0,
            images_or_samples=0,
            centres=0,
            folds="not evaluated",
            accession="UK Biobank application (Stage-1 pretraining only)",
            access_status="application",
            licence="UK Biobank standard data-access terms",
            source_url="https://www.ukbiobank.ac.uk/",
        ),
    )


def dataset_url_lines() -> tuple[str, ...]:
    return tuple(f"{link.url}\t{link.accession}\t{link.licence}" for link in verified_dataset_links())


def describe_resources() -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "name": card.name,
            "role": card.role,
            "participants": card.participants,
            "images_or_samples": card.images_or_samples,
            "centres": card.centres,
            "folds": card.folds,
            "accession": card.accession,
            "access_status": card.access_status,
            "licence": card.licence,
            "source_url": card.source_url,
            "url_verified": card.url_verified,
        }
        for card in build_resource_cards()
    )


def verified_dataset_urls(cards: tuple[ResourceCard, ...]) -> tuple[str, ...]:
    seen: list[str] = []
    for card in cards:
        if card.url_verified and card.source_url and card.source_url not in seen:
            seen.append(card.source_url)
    return tuple(seen)


def unusable_urls(cards: tuple[ResourceCard, ...]) -> tuple[str, ...]:
    return tuple(card.name for card in cards if not card.url_verified)


def resource_by_name(name: str) -> ResourceCard:
    for card in build_resource_cards():
        if card.name == name:
            return card
    raise KeyError(name)


def blocked_resources() -> tuple[str, ...]:
    return tuple(card.name for card in build_resource_cards() if not card.is_publicly_downloadable)
