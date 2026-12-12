from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from allocator import allocate_budget
from metrics import compute_case_candidates
from models import (
    AdLimitSnapshot,
    AdRecord,
    CampaignBrief,
    CaseBundle,
    DeliveryRecord,
    OutcomeSnapshot,
    RequestRecord,
    ScopeRecord,
    SecondarySnapshot,
)
from nl_schema import ExtractedIncentiveRule, NLInstructionExtraction, ValidatedNLParams
from verifier import verify_case_decision


def _make_bundle(
    *,
    objective: str = "cost_per_outcome",
    question: str = "Synthetic test",
    budget_usd: float = 100.0,
    as_of: str = "2026-06-10",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 10.0,
    ads: list[AdRecord] | None = None,
    scopes: list[ScopeRecord] | None = None,
    deliveries: list[DeliveryRecord] | None = None,
    outcomes: dict[str, OutcomeSnapshot] | None = None,
    secondary_reports: dict[str, SecondarySnapshot] | None = None,
    ad_limits: dict[tuple[str, str], AdLimitSnapshot] | None = None,
) -> CaseBundle:
    req = RequestRecord(
        case_id="syn_case",
        campaign_id="syn_camp",
        question=question,
        as_of=as_of,
        decision_deadline="2026-06-15",
        budget_usd=budget_usd,
        objective=objective,  # type: ignore[arg-type]
        success_event="syn_event",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric="syn_sec",
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=secondary_limit_pct,
    )
    return CaseBundle(
        request=req,
        brief=CampaignBrief(campaign_id="syn_camp", title="Syn", raw_markdown="", file_path=""),
        ads=ads or [AdRecord(ad_id="ad_1", campaign_id="syn_camp", media_path="x.jpg", ad_source="campaign", brand="B")],
        scopes=scopes or [ScopeRecord(scope_id="sc_1", case_id="syn_case", country="US", audience="A", platform="FB", channel="fb_feed", eligible=1)],
        deliveries=deliveries or [DeliveryRecord(delivery_id="del_1", scope_id="sc_1", delivery_date="2026-06-01", impressions=1000, clicks=50, interactions=60, spend_usd=50.0, ad_id="ad_1")],
        outcomes=outcomes if outcomes is not None else {"del_1": OutcomeSnapshot(report_id="out_1", delivery_id="del_1", event="syn_event", stage="outcome", count=10, reported_on="2026-06-05")},
        secondary_reports=secondary_reports if secondary_reports is not None else {"del_1": SecondarySnapshot(report_id="sec_1", delivery_id="del_1", metric="syn_sec", numerator=1, denominator=20, window_days=3, reported_on="2026-06-05")},
        ad_limits=ad_limits or {},
        ab_tests=[],
        video_metrics=[],
    )


def test_reservation_price_below_budget() -> None:
    bundle = _make_bundle(
        objective="net_value",
        question="subtract the per-order incentive",
        budget_usd=150.0,
        incentive_cost_usd=1.0,
        ads=[
            AdRecord(ad_id="ad_1", campaign_id="syn_camp", media_path="x.jpg", ad_source="campaign", brand="B"),
            AdRecord(ad_id="ad_2", campaign_id="syn_camp", media_path="y.jpg", ad_source="campaign", brand="B"),
        ],
        deliveries=[
            DeliveryRecord(delivery_id="del_1", scope_id="sc_1", delivery_date="2026-06-01", impressions=1000, clicks=50, interactions=60, spend_usd=50.0, ad_id="ad_1"),
            DeliveryRecord(delivery_id="del_2", scope_id="sc_1", delivery_date="2026-06-01", impressions=1000, clicks=50, interactions=60, spend_usd=50.0, ad_id="ad_2"),
        ],
        outcomes={
            "del_1": OutcomeSnapshot(report_id="out_1", delivery_id="del_1", event="syn_event", stage="outcome", count=10, reported_on="2026-06-05"),
            "del_2": OutcomeSnapshot(report_id="out_2", delivery_id="del_2", event="syn_event", stage="outcome", count=20, reported_on="2026-06-05"),
        },
        secondary_reports={
            "del_1": SecondarySnapshot(report_id="sec_1", delivery_id="del_1", metric="syn_sec", numerator=1, denominator=20, window_days=3, reported_on="2026-06-05"),
            "del_2": SecondarySnapshot(report_id="sec_2", delivery_id="del_2", metric="syn_sec", numerator=1, denominator=20, window_days=3, reported_on="2026-06-05"),
        },
    )
    cands = compute_case_candidates(
        bundle,
        per_ad_contributions={"ad_1": 10.0, "ad_2": 10.0},
        reservation_mode=True,
        reservation_prices={"ad_1": 100.0, "ad_2": 120.0},
    )
    assert all(c.primary.status == "projected" for c in cands)
    allocs, unalloc = allocate_budget(bundle.request, cands)
    assert len(allocs) == 1
    assert allocs[0].ad_variant_id == "ad_2"
    assert allocs[0].allocation_usd == 120
    assert unalloc == 30
    vp = ValidatedNLParams(
        per_ad_contributions={"ad_1": 10.0, "ad_2": 10.0},
        reservation_mode=True,
        reservation_prices={"ad_1": 100.0, "ad_2": 120.0},
        incentive_rule_verified=True,
        validated_extraction=NLInstructionExtraction(
            incentive_rule=ExtractedIncentiveRule(
                apply_incentive_subtraction=True,
                incentive_cost_usd=1.0,
                original_text_evidence="subtract the per-order incentive",
                confidence="EXPLICIT",
            )
        ),
    )
    assert verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=vp.per_ad_contributions,
        reservation_mode=True,
        reservation_prices=vp.reservation_prices,
        validated_params=vp,
    ) == []


def test_reservation_negative_net_value_abstains() -> None:
    bundle = _make_bundle(objective="net_value", question="subtract the per-order incentive", budget_usd=100.0, incentive_cost_usd=5.0)
    cands = compute_case_candidates(
        bundle,
        per_ad_contributions={"ad_1": 6.0},
        reservation_mode=True,
        reservation_prices={"ad_1": 100.0},
    )
    allocs, unalloc = allocate_budget(bundle.request, cands)
    assert allocs == []
    assert unalloc == 100
    vp = ValidatedNLParams(
        per_ad_contributions={"ad_1": 6.0},
        reservation_mode=True,
        reservation_prices={"ad_1": 100.0},
        incentive_rule_verified=True,
        validated_extraction=NLInstructionExtraction(
            incentive_rule=ExtractedIncentiveRule(
                apply_incentive_subtraction=True,
                incentive_cost_usd=5.0,
                original_text_evidence="subtract the per-order incentive",
                confidence="EXPLICIT",
            )
        ),
    )
    assert verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=vp.per_ad_contributions,
        reservation_mode=True,
        reservation_prices=vp.reservation_prices,
        validated_params=vp,
    ) == []


def test_verifier_catches_corrupted_candidate_metrics() -> None:
    bundle = _make_bundle(objective="cost_per_outcome", budget_usd=100.0)
    cands = compute_case_candidates(bundle)
    allocs, unalloc = allocate_budget(bundle.request, cands)
    assert verify_case_decision(bundle, cands, allocs, unalloc) == []

    # 1. Corrupt primary.value
    c_bad_val = cands[0].model_copy(deep=True)
    c_bad_val.primary.value = 999.0
    errs = verify_case_decision(bundle, [c_bad_val], allocs, unalloc)
    assert any("Corrupted cost_per_outcome" in e for e in errs)

    # 2. Corrupt secondary.meets_limit
    c_bad_sec = cands[0].model_copy(deep=True)
    c_bad_sec.secondary.meets_limit = False
    errs = verify_case_decision(bundle, [c_bad_sec], allocs, unalloc)
    assert any("Corrupted secondary metric/meets_limit" in e for e in errs)

    # 3. Corrupt eligible flag
    c_bad_elig = cands[0].model_copy(deep=True)
    c_bad_elig.eligible = False
    errs = verify_case_decision(bundle, [c_bad_elig], allocs, unalloc)
    assert any("Corrupted eligibility" in e for e in errs)

    # 4. Corrupt ad_max_spend_usd
    c_bad_cap = cands[0].model_copy(deep=True)
    c_bad_cap.ad_max_spend_usd = 10.0
    errs = verify_case_decision(bundle, [c_bad_cap], allocs, unalloc)
    assert any("Corrupted ad_max_spend_usd" in e for e in errs)


def test_secondary_operators_ge_and_le() -> None:
    # 18 / 20 = 90%
    sec = {"del_1": SecondarySnapshot(report_id="sec_1", delivery_id="del_1", metric="syn_sec", numerator=18, denominator=20, window_days=3, reported_on="2026-06-05")}
    b_ge_pass = _make_bundle(secondary_operator=">=", secondary_limit_pct=85.0, secondary_reports=sec)
    c_ge_pass = compute_case_candidates(b_ge_pass)
    assert c_ge_pass[0].secondary.meets_limit is True

    b_ge_fail = _make_bundle(secondary_operator=">=", secondary_limit_pct=95.0, secondary_reports=sec)
    c_ge_fail = compute_case_candidates(b_ge_fail)
    assert c_ge_fail[0].secondary.meets_limit is False
    allocs, unalloc = allocate_budget(b_ge_fail.request, c_ge_fail)
    assert allocs == [] and unalloc == 100

    b_le_fail = _make_bundle(secondary_operator="<=", secondary_limit_pct=85.0, secondary_reports=sec)
    assert compute_case_candidates(b_le_fail)[0].secondary.meets_limit is False


def test_zero_outcomes_and_null_denominator() -> None:
    b_zero = _make_bundle(
        outcomes={"del_1": OutcomeSnapshot(report_id="out_1", delivery_id="del_1", event="syn_event", stage="outcome", count=0, reported_on="2026-06-05")},
        secondary_reports={"del_1": SecondarySnapshot(report_id="sec_1", delivery_id="del_1", metric="syn_sec", numerator=0, denominator=None, window_days=3, reported_on="2026-06-05")},
    )
    cands = compute_case_candidates(b_zero)
    assert cands[0].primary.status == "unavailable"
    assert cands[0].primary.value is None
    assert cands[0].secondary.status == "unavailable"
    assert cands[0].secondary.meets_limit is None
    allocs, unalloc = allocate_budget(b_zero.request, cands)
    assert allocs == [] and unalloc == 100
    assert verify_case_decision(b_zero, cands, allocs, unalloc) == []


def test_shared_scope_cap_contention() -> None:
    bundle = _make_bundle(
        budget_usd=100.0,
        ads=[
            AdRecord(ad_id="ad_1", campaign_id="syn_camp", media_path="x.jpg", ad_source="campaign", brand="B"),
            AdRecord(ad_id="ad_2", campaign_id="syn_camp", media_path="y.jpg", ad_source="campaign", brand="B"),
        ],
        scopes=[ScopeRecord(scope_id="sc_1", case_id="syn_case", country="US", audience="A", platform="FB", channel="fb_feed", eligible=1, max_spend_usd=60.0)],
        deliveries=[
            DeliveryRecord(delivery_id="del_1", scope_id="sc_1", delivery_date="2026-06-01", impressions=1000, clicks=50, interactions=60, spend_usd=50.0, ad_id="ad_1"),
            DeliveryRecord(delivery_id="del_2", scope_id="sc_1", delivery_date="2026-06-01", impressions=1000, clicks=50, interactions=60, spend_usd=50.0, ad_id="ad_2"),
        ],
        outcomes={
            "del_1": OutcomeSnapshot(report_id="out_1", delivery_id="del_1", event="syn_event", stage="outcome", count=25, reported_on="2026-06-05"),
            "del_2": OutcomeSnapshot(report_id="out_2", delivery_id="del_2", event="syn_event", stage="outcome", count=10, reported_on="2026-06-05"),
        },
        secondary_reports={
            "del_1": SecondarySnapshot(report_id="sec_1", delivery_id="del_1", metric="syn_sec", numerator=1, denominator=20, window_days=3, reported_on="2026-06-05"),
            "del_2": SecondarySnapshot(report_id="sec_2", delivery_id="del_2", metric="syn_sec", numerator=1, denominator=20, window_days=3, reported_on="2026-06-05"),
        },
        ad_limits={
            ("sc_1", "ad_1"): AdLimitSnapshot(limit_id="lim_1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=40.0, effective_on="2026-06-05", reported_on="2026-06-05", reason="cap"),
            ("sc_1", "ad_2"): AdLimitSnapshot(limit_id="lim_2", scope_id="sc_1", ad_id="ad_2", max_spend_usd=50.0, effective_on="2026-06-05", reported_on="2026-06-05", reason="cap"),
        },
    )
    cands = compute_case_candidates(bundle)
    allocs, unalloc = allocate_budget(bundle.request, cands)
    assert [(a.ad_variant_id, a.allocation_usd) for a in allocs] == [("ad_1", 40), ("ad_2", 20)]
    assert unalloc == 40
    assert verify_case_decision(bundle, cands, allocs, unalloc) == []


def test_partial_window_non_null_numerator() -> None:
    # delivery_date=2026-06-05, window_days=7, as_of=2026-06-10 -> incomplete window with non-null numerator
    bundle = _make_bundle(
        as_of="2026-06-10",
        deliveries=[DeliveryRecord(delivery_id="del_1", scope_id="sc_1", delivery_date="2026-06-05", impressions=1000, clicks=50, interactions=60, spend_usd=50.0, ad_id="ad_1")],
        secondary_reports={"del_1": SecondarySnapshot(report_id="sec_1", delivery_id="del_1", metric="syn_sec", numerator=1, denominator=20, window_days=7, reported_on="2026-06-09", settles_on="2026-06-12")},
    )
    cands = compute_case_candidates(bundle)
    assert cands[0].secondary.status == "partial_window"
    assert cands[0].secondary.value == 5.0
    assert cands[0].secondary.meets_limit is None
    allocs, unalloc = allocate_budget(bundle.request, cands)
    assert allocs == [] and unalloc == 100
    assert verify_case_decision(bundle, cands, allocs, unalloc) == []
