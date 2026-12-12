from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from creative_engine import build_creative_evidence
from creative_validator import validate_synthesis
from loader import DatasetLoader
from media_inspector import select_authorized_media_assets
from nl_schema import (
    CreativeRecommendationDraft,
    MediaObservationDraft,
    SynthesisResponse,
)

LOADER = DatasetLoader()


def test_secondary_significance_disabled_when_independence_unestablished() -> None:
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    summary = build_creative_evidence(b01, unallocated_budget_usd=15.0)
    cmp0 = summary.ab_comparisons[0]
    # Even though Boston video (12%) vs text (4%) differs descriptively, secondary_reports lacks user-independence metadata
    assert cmp0.p_value is None
    assert cmp0.statistical_method is None
    assert cmp0.classification == "observed_difference_only"


def test_media_observation_trust_boundary_all_six_scenarios() -> None:
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    summary = build_creative_evidence(b01, 15.0)
    # Suppose only ad_13 (.mp4) and ad_12 (.jpg) were loaded; test individually
    # Note: in case_01, ad_12 is text/jpg? Let's check actual media_path extensions
    ad_paths = {a.ad_id: a.media_path for a in b01.ads}
    jpg_ad = next((aid for aid, p in ad_paths.items() if p.endswith(".jpg")), None)
    mp4_ad = next((aid for aid, p in ad_paths.items() if p.endswith(".mp4")), None)
    inspected = {x for x in [jpg_ad] if x is not None}

    # 1. Valid observation on inspected asset -> preserved as UNVERIFIED_MODEL_OBSERVATION (not established fact)
    # 2. Fabricated visual detail on inspected ad -> still marked UNVERIFIED_MODEL_OBSERVATION
    # 3. Claim attributed to wrong (uninspected) ad -> rejected
    # 4. Observation for asset that failed to load (not in inspected) -> rejected
    # 5. Invented media identifier/ad_id -> rejected
    # 6. Unsupported audio claim on image-only (.jpg) asset -> rejected
    syn = SynthesisResponse(
        creative_recommendations=[
            CreativeRecommendationDraft(
                ad_variant_id=mp4_ad or "ad_13",
                element="background",
                proposed_change="Change the blue shirt in background",  # wrong/uninspected ad
                reason="Test",
            )
        ],
        media_observations=[
            MediaObservationDraft(
                ad_id=jpg_ad or "ad_12",
                observed_details="Shows a cup on a counter (or fabricated detail)",
                interpretation="Clear product focus",
            ),
            MediaObservationDraft(
                ad_id="ad_invented_999",  # invented ID
                observed_details="Shows something",
            ),
            MediaObservationDraft(
                ad_id=mp4_ad or "ad_13",  # failed to load / not in inspected
                observed_details="Shows phone shot",
            ),
            MediaObservationDraft(
                ad_id=jpg_ad or "ad_12",
                observed_details="Upbeat voiceover and background music",  # audio claim on .jpg
            ),
        ],
    )
    res = validate_synthesis(b01, summary, syn, media_inspected_ads=inspected)
    assert res.rejected_count == 4
    assert len(res.media_observations) == 1
    assert res.media_observations[0]["asset_loaded"] is True
    assert res.media_observations[0]["verification_status"] == "UNVERIFIED_MODEL_OBSERVATION"
    # Confirm select_authorized_media_assets never opens non-bundle paths
    assert all(a.ad_id in ad_paths for a in select_authorized_media_assets(b01))
