from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative_engine import build_creative_evidence
from creative_validator import validate_synthesis
from loader import DatasetLoader
from models import (
    ABTestRecord,
    AdRecord,
    CampaignBrief,
    CaseBundle,
    DeliveryRecord,
    OutcomeSnapshot,
    RequestRecord,
    ScopeRecord,
    SecondarySnapshot,
    VideoSegmentMetric,
)
from nl_schema import (
    ComparisonDraft,
    CreativeRecommendationDraft,
    EvidenceRefDraft,
    ExtractedDateConstraint,
    ExtractedTestFees,
    LLMCaseInterpretation,
    NLInstructionExtraction,
    ValidatedNLParams,
)

LOADER = DatasetLoader()


def _syn_bundle(
    *,
    as_of: str = "2026-06-10",
    ab_tests: list[ABTestRecord] | None = None,
    deliveries: list[DeliveryRecord] | None = None,
    outcomes: dict[str, OutcomeSnapshot] | None = None,
    secondary_reports: dict[str, SecondarySnapshot] | None = None,
    video_metrics: list[VideoSegmentMetric] | None = None,
) -> CaseBundle:
    req = RequestRecord(
        case_id="syn_c5",
        campaign_id="syn_camp",
        question="Test creative",
        as_of=as_of,
        decision_deadline="2026-06-15",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="ev",
        secondary_metric="sec",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    return CaseBundle(
        request=req,
        brief=CampaignBrief(campaign_id="syn_camp", title="T", raw_markdown="", file_path=""),
        ads=[
            AdRecord(ad_id="ad_1", campaign_id="syn_camp", ad_copy="Order now", media_path="a.jpg", ad_source="campaign", brand="B"),
            AdRecord(ad_id="ad_2", campaign_id="syn_camp", ad_copy="Try today", media_path="b.jpg", ad_source="campaign", brand="B"),
        ],
        scopes=[ScopeRecord(scope_id="sc_1", case_id="syn_c5", country="US", audience="A", platform="FB", channel="fb", eligible=1)],
        deliveries=deliveries or [],
        outcomes=outcomes or {},
        secondary_reports=secondary_reports or {},
        ad_limits={},
        ab_tests=ab_tests or [],
        video_metrics=video_metrics or [],
    )


def test_real_sample_case_01_and_case_32_creative_evidence() -> None:
    # case_01 has ab-test_01 and video_segment_metrics
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    s01 = build_creative_evidence(b01, unallocated_budget_usd=15.0)
    assert len(s01.ab_comparisons) == 1
    assert s01.ab_comparisons[0].comparison_id == "ab-test_01"
    assert s01.ab_comparisons[0].is_randomized is True
    assert s01.ab_comparisons[0].is_confounded is False
    assert len(s01.video_segments) >= 1
    assert any(v.timestamp_range == "00:03–00:04" for v in s01.video_segments)

    # case_32 has ab-test_32 where both flavor and composition changed (confounded)
    b32 = LOADER.load_case_bundle("case_32", "sample_marketing_requests.csv")
    s32 = build_creative_evidence(b32, unallocated_budget_usd=0.0)
    assert len(s32.ab_comparisons) == 1
    assert s32.ab_comparisons[0].is_confounded is True
    assert s32.ab_comparisons[0].experiment_status == "inconclusive_confounded"
    assert s32.ab_comparisons[0].classification != "causal_supported"


def test_multi_delivery_arm_pooling_and_randomized_vs_non_randomized_significance() -> None:
    dels = [
        DeliveryRecord(delivery_id="d1", scope_id="sc_1", delivery_date="2026-06-01", impressions=1000, clicks=100, interactions=110, spend_usd=50.0, ad_id="ad_1"),
        DeliveryRecord(delivery_id="d2", scope_id="sc_1", delivery_date="2026-06-02", impressions=1000, clicks=100, interactions=110, spend_usd=50.0, ad_id="ad_1"),
        DeliveryRecord(delivery_id="d3", scope_id="sc_1", delivery_date="2026-06-01", impressions=2000, clicks=200, interactions=220, spend_usd=100.0, ad_id="ad_2"),
    ]
    outs = {
        "d1": OutcomeSnapshot(report_id="o1", delivery_id="d1", event="ev", stage="outcome", count=5, reported_on="2026-06-05"),
        "d2": OutcomeSnapshot(report_id="o2", delivery_id="d2", event="ev", stage="outcome", count=5, reported_on="2026-06-05"),
        "d3": OutcomeSnapshot(report_id="o3", delivery_id="d3", event="ev", stage="outcome", count=40, reported_on="2026-06-05"),
    }
    secs = {
        "d1": SecondarySnapshot(report_id="s1", delivery_id="d1", metric="sec", numerator=1, denominator=50, window_days=3, reported_on="2026-06-05"),
        "d2": SecondarySnapshot(report_id="s2", delivery_id="d2", metric="sec", numerator=1, denominator=50, window_days=3, reported_on="2026-06-05"),
        "d3": SecondarySnapshot(report_id="s3", delivery_id="d3", metric="sec", numerator=20, denominator=100, window_days=3, reported_on="2026-06-05"),
    }
    ab_rand = [
        ABTestRecord(comparison_id="cmp_1", arm_id="arm_A", delivery_id="d1", assignment_method="Assigned at random", changed_element="Control", held_fixed="Audience", reported_on="2026-06-05"),
        ABTestRecord(comparison_id="cmp_1", arm_id="arm_A", delivery_id="d2", assignment_method="Assigned at random", changed_element="Control", held_fixed="Audience", reported_on="2026-06-05"),
        ABTestRecord(comparison_id="cmp_1", arm_id="arm_B", delivery_id="d3", assignment_method="Assigned at random", changed_element="Changed headline", held_fixed="Audience", reported_on="2026-06-05"),
    ]
    b_rand = _syn_bundle(ab_tests=ab_rand, deliveries=dels, outcomes=outs, secondary_reports=secs)
    s_rand = build_creative_evidence(b_rand, 0.0)
    assert s_rand.ab_comparisons[0].arms[0].qualifying_outcomes == 10
    assert s_rand.ab_comparisons[0].is_randomized is True
    assert s_rand.ab_comparisons[0].classification == "observed_difference_only"
    assert s_rand.ab_comparisons[0].p_value is None

    # Non-randomized -> is_randomized is False, still descriptive only
    ab_nonrand = [r.model_copy(update={"assignment_method": "Manual split by day"}) for r in ab_rand]
    b_nr = _syn_bundle(ab_tests=ab_nonrand, deliveries=dels, outcomes=outs, secondary_reports=secs)
    s_nr = build_creative_evidence(b_nr, 0.0)
    assert s_nr.ab_comparisons[0].is_randomized is False
    assert s_nr.ab_comparisons[0].classification == "observed_difference_only"
    assert s_nr.ab_comparisons[0].p_value is None


def test_pending_unavailable_mismatched_windows_and_small_sample() -> None:
    dels = [
        DeliveryRecord(delivery_id="d1", scope_id="sc_1", delivery_date="2026-06-01", impressions=4, clicks=2, interactions=2, spend_usd=10.0, ad_id="ad_1"),
        DeliveryRecord(delivery_id="d2", scope_id="sc_1", delivery_date="2026-06-01", impressions=4, clicks=2, interactions=2, spend_usd=10.0, ad_id="ad_2"),
    ]
    outs = {
        "d1": OutcomeSnapshot(report_id="o1", delivery_id="d1", event="ev", stage="outcome", count=1, reported_on="2026-06-05"),
        "d2": OutcomeSnapshot(report_id="o2", delivery_id="d2", event="ev", stage="outcome", count=2, reported_on="2026-06-05"),
    }
    secs_mismatch = {
        "d1": SecondarySnapshot(report_id="s1", delivery_id="d1", metric="sec", numerator=0, denominator=10, window_days=3, reported_on="2026-06-05"),
        "d2": SecondarySnapshot(report_id="s2", delivery_id="d2", metric="sec", numerator=0, denominator=10, window_days=7, reported_on="2026-06-05"),
    }
    ab = [
        ABTestRecord(comparison_id="cmp_1", arm_id="arm_A", delivery_id="d1", assignment_method="Random", changed_element="Control", held_fixed="All", reported_on="2026-06-05"),
        ABTestRecord(comparison_id="cmp_1", arm_id="arm_B", delivery_id="d2", assignment_method="Random", changed_element="Variant", held_fixed="All", reported_on="2026-06-05"),
    ]
    b_mis = _syn_bundle(ab_tests=ab, deliveries=dels, outcomes=outs, secondary_reports=secs_mismatch)
    assert build_creative_evidence(b_mis, 0.0).ab_comparisons[0].experiment_status == "incompatible_design"

    # Compatible windows but secondary_denominator=4 (<5) -> insufficient_sample, p_value=None
    secs_ok = {k: v.model_copy(update={"window_days": 3, "denominator": 4}) for k, v in secs_mismatch.items()}
    b_small = _syn_bundle(ab_tests=ab, deliveries=dels, outcomes=outs, secondary_reports=secs_ok)
    s_small = build_creative_evidence(b_small, 0.0)
    assert s_small.ab_comparisons[0].classification == "insufficient_sample"
    assert s_small.ab_comparisons[0].p_value is None

    # Pending arm -> pending_arm
    outs_pend = dict(outs)
    outs_pend["d2"] = OutcomeSnapshot(report_id="o2", delivery_id="d2", event="ev", stage="outcome", count=None, reported_on="2026-06-05", settles_on="2026-06-15")
    b_pend = _syn_bundle(ab_tests=ab, deliveries=dels, outcomes=outs_pend, secondary_reports=secs_ok)
    assert build_creative_evidence(b_pend, 0.0).ab_comparisons[0].experiment_status == "pending_arm"


def test_zero_video_playbacks_and_test_feasibility() -> None:
    dels = [DeliveryRecord(delivery_id="d1", scope_id="sc_1", delivery_date="2026-06-01", impressions=100, clicks=10, interactions=10, spend_usd=10.0, ad_id="ad_1")]
    vids = [VideoSegmentMetric(segment_report_id="vs_1", delivery_id="d1", segment_start_ms=0, segment_end_ms=3000, playbacks_at_start=0, playbacks_at_end=0, cta_clicks=0, reported_on="2026-06-05")]
    b = _syn_bundle(deliveries=dels, video_metrics=vids)

    # Unverified fees -> fees_verified=False
    s_unv = build_creative_evidence(b, unallocated_budget_usd=60.0, validated_nl=None)
    assert s_unv.video_segments[0].cta_clicks_per_100_starts is None
    assert s_unv.video_segments[0].completion_rate_pct is None
    assert s_unv.test_feasibility.fees_verified is False
    assert s_unv.test_feasibility.fits_budget is None

    # Verified fees -> fits_budget=True without altering available_for_test_usd=60.0
    vp = ValidatedNLParams(
        validated_extraction=NLInstructionExtraction(
            test_fees=ExtractedTestFees(per_arm_cost_usd=25.0, original_text_evidence="$25 per arm", confidence="EXPLICIT", validation_status="VERIFIED"),
            dates=[ExtractedDateConstraint(date_iso="2026-06-12", kind="test_deadline", original_text_evidence="by 2026-06-12", confidence="EXPLICIT", validation_status="VERIFIED")],
        )
    )
    s_ver = build_creative_evidence(b, unallocated_budget_usd=60.0, validated_nl=vp)
    assert s_ver.test_feasibility.fees_verified is True
    assert s_ver.test_feasibility.estimated_cost_usd == 50.0
    assert s_ver.test_feasibility.fits_budget is True
    assert s_ver.test_feasibility.available_for_test_usd == 60.0


def test_creative_validator_rejects_unsupported_causal_visual_and_fabricated_claims() -> None:
    b32 = LOADER.load_case_bundle("case_32", "sample_marketing_requests.csv")
    sum32 = build_creative_evidence(b32, unallocated_budget_usd=0.0)

    bad_syn = LLMCaseInterpretation(
        creative_recommendations=[
            CreativeRecommendationDraft(
                ad_variant_id="ad_102",
                element="cup count",
                proposed_change="Show a smiling barista in the background",
                reference="00:03–00:04",  # Not in video_segment_metrics & media not inspected
                reason="Visual detail",
                source_id="ad_102",
            ),
            CreativeRecommendationDraft(
                ad_variant_id="ad_9999",  # Fabricated ad_id
                element="copy",
                proposed_change="Change copy",
                reason="Test",
            ),
        ],
        comparisons=[
            ComparisonDraft(
                status="analyzed",
                comparison_id="ab-test_32",
                arms=["arm_01", "arm_02"],
                varied=["flavor", "composition"],
                held_fixed=["audience"],
                finding="The one-cup framing caused the lift and is statistically significant.",  # Confounded!
            )
        ],
        evidence_refs=[
            EvidenceRefDraft(source_id="fabricated_ref_99", detail="Fake"),
            EvidenceRefDraft(source_id="ab-test_32", detail="Valid ref"),
        ],
        rationale="This proves that the framing caused the lift.",
    )
    res = validate_synthesis(b32, sum32, bad_syn, media_inspected_ads=set())
    assert res.creative_confidence == "LOW"
    assert res.rejected_count >= 5
    assert len(res.creative_recommendations) == 0
    assert len(res.comparisons) == 0
    assert [r["source_id"] for r in res.evidence_refs] == ["ab-test_32"]


def test_creative_validator_independently_catches_tampered_p_value_and_classification() -> None:
    b32 = LOADER.load_case_bundle("case_32", "sample_marketing_requests.csv")
    sum32 = build_creative_evidence(b32, unallocated_budget_usd=0.0)

    # Deliberately tamper summary's classification to causal_supported and fabricate p_value=0.0001
    tampered_cmp = sum32.ab_comparisons[0].model_copy(
        update={"classification": "causal_supported", "p_value": 0.0001, "is_confounded": False}
    )
    tampered_sum = sum32.model_copy(update={"ab_comparisons": [tampered_cmp]})

    syn = LLMCaseInterpretation(
        comparisons=[
            ComparisonDraft(
                status="analyzed",
                comparison_id="ab-test_32",
                arms=["arm_01", "arm_02"],
                varied=["flavor", "composition"],
                held_fixed=["audience"],
                finding="Oolong caused the lift (p < 0.001).",
            )
        ]
    )
    res = validate_synthesis(b32, tampered_sum, syn)
    assert res.creative_confidence == "LOW"
    assert res.rejected_count >= 2
    assert any("Tampered/mismatched statistical summary" in f.reason for f in res.findings if not f.valid)
    assert any("Causal claim in ab-test_32 not supported" in f.reason for f in res.findings if not f.valid)
