from __future__ import annotations

from vascuimmune_bionet.evaluation.claims import check_summary, run_all_checks


def test_all_claim_checks_run_without_error_and_pass() -> None:
    checks = run_all_checks()
    assert len(checks) > 30
    summary = check_summary(checks)
    assert summary["FAIL"] == 0


def test_the_reported_primary_quantities_reproduce() -> None:
    checks = {check.claim_id: check for check in run_all_checks()}
    assert checks["table4_tier1_removal_sum"].passed
    assert checks["table2_immune_separation"].passed
    assert checks["figure4_null_standard_deviation"].passed
    assert checks["table3_venular_minus_matched_gap"].passed
    assert checks["table_s2_budget_ratio"].passed
    assert checks["table_s8_primary_rejections"].passed


def test_the_ablation_deltas_are_internally_consistent() -> None:
    checks = {check.claim_id: check for check in run_all_checks()}
    failing = [
        check
        for check in checks.values()
        if check.claim_id.startswith("table4_delta::") and not check.passed
    ]
    assert failing == []


def test_the_per_seed_table_reproduces_the_reported_summaries() -> None:
    checks = {check.claim_id: check for check in run_all_checks()}
    assert checks["table_s3_immune_mean"].passed
    assert checks["table_s3_immune_sd"].passed
    assert checks["table_s3_venular_share_mean"].passed
    assert checks["table_s3_concordance_sd"].passed


def test_the_centre_deltas_reproduce_the_reported_table() -> None:
    checks = {check.claim_id: check for check in run_all_checks()}
    failing = [
        check
        for check in checks.values()
        if check.claim_id.startswith("table_s4_") and check.claim_id.endswith("_delta")
        and not check.passed
    ]
    assert failing == []
