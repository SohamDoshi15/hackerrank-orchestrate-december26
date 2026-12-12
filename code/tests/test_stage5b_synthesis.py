from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from pydantic import SecretStr

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from allocator import allocate_budget
from creative_engine import build_creative_evidence
from creative_synthesis import synthesize_case_creative
from creative_validator import validate_synthesis
from gemini_adapter import GeminiAdapter, GeminiConfig
from llm_adapter import MockLLMAdapter, UsageTracker
from loader import DatasetLoader
from media_inspector import needs_media_inspection, select_authorized_media_assets
from metrics import compute_case_candidates
from nl_schema import (
    ComparisonDraft,
    CreativeRecommendationDraft,
    EvidenceRefDraft,
    SynthesisResponse,
)

LOADER = DatasetLoader()


def test_valid_grounded_synthesis_and_financial_isolation() -> None:
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    cands = compute_case_candidates(b01)
    allocs_before, unalloc_before = allocate_budget(b01.request, cands)
    summary = build_creative_evidence(b01, unalloc_before)

    syn = SynthesisResponse(
        creative_recommendations=[
            CreativeRecommendationDraft(
                ad_variant_id="ad_13",
                element="video opening",
                proposed_change="Open with the phone shot.",
                reference="00:03–00:04",
                reason="Higher CTA clicks per 100 starts.",
                source_id="video-segment_02",
            )
        ],
        comparisons=[
            ComparisonDraft(
                status="analyzed",
                comparison_id="ab-test_01",
                arms=["arm_01", "arm_02"],
                varied=["video attached versus text only"],
                held_fixed=["copy", "CTA", "offer", "audience", "placement", "spend"],
                finding="Video cost $6 per order with 12% uninstalls; text cost $9 per order with 4% uninstalls.",
            )
        ],
        evidence_refs=[
            EvidenceRefDraft(source_id="ab-test_01", detail="Boston video vs text comparison"),
            EvidenceRefDraft(source_id="video-segment_02", detail="00:03–00:04 segment"),
        ],
        rationale="Boston text passes the 10% uninstall cap at $9 per order.",
    )
    adapter = MockLLMAdapter(canned_responses={"case_01": syn})  # type: ignore[dict-item]
    tracker = UsageTracker()
    res = synthesize_case_creative(b01, cands, allocs_before, unalloc_before, summary, adapter, tracker=tracker)

    assert res.synthesis_status == "ok"
    assert res.creative_confidence == "HIGH"
    assert res.rejected_count == 0
    assert len(res.creative_recommendations) == 1
    assert len(res.comparisons) == 1
    assert tracker.total_calls == 1

    # Financial allocations remain completely unchanged
    allocs_after, unalloc_after = allocate_budget(b01.request, cands)
    assert allocs_after == allocs_before
    assert unalloc_after == unalloc_before


def test_numeric_mismatch_and_primary_significance_rejected() -> None:
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    summary = build_creative_evidence(b01, 15.0)
    bad_syn = SynthesisResponse(
        comparisons=[
            ComparisonDraft(
                status="analyzed",
                comparison_id="ab-test_01",
                arms=["arm_01", "arm_02"],
                varied=["video vs text"],
                held_fixed=["audience"],
                finding="Video cost $999 per order and showed a statistically significant primary improvement.",
            )
        ]
    )
    res = validate_synthesis(b01, summary, bad_syn)
    assert res.rejected_count >= 1
    assert res.comparisons == []


def test_media_inspector_only_resolves_authorized_assets_and_blocks_uninspected_claims() -> None:
    # case_01 mentions "opening-shot" / "timestamp" -> triggers media inspection of authorized ads only
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    assert needs_media_inspection(b01) is True
    assets = select_authorized_media_assets(b01)
    assert all(a.ad_id in {ad.ad_id for ad in b01.ads} for a in assets)

    # case_02 does not ask about visual/audio media -> zero media assets loaded
    b02 = LOADER.load_case_bundle("case_02", "sample_marketing_requests.csv")
    assert needs_media_inspection(b02) is False
    assert select_authorized_media_assets(b02) == []

    # Visual claim on ad_12 without media_inspected_ads={"ad_12"} -> rejected
    summary = build_creative_evidence(b01, 15.0)
    vis_syn = SynthesisResponse(
        creative_recommendations=[
            CreativeRecommendationDraft(
                ad_variant_id="ad_12",
                element="background",
                proposed_change="Change the blue shirt in the background",
                reason="Visual observation",
                source_id="ad_12",
            )
        ]
    )
    res = validate_synthesis(b01, summary, vis_syn, media_inspected_ads=set())
    assert res.rejected_count == 1
    assert res.creative_recommendations == []


def test_llm_failure_and_malformed_synthesis_preserve_financial_decision() -> None:
    b01 = LOADER.load_case_bundle("case_01", "sample_marketing_requests.csv")
    cands = compute_case_candidates(b01)
    allocs, unalloc = allocate_budget(b01.request, cands)
    summary = build_creative_evidence(b01, unalloc)

    class _BadClient:
        def __init__(self) -> None:
            self.models = SimpleNamespace(
                generate_content=lambda **_: SimpleNamespace(
                    text="{malformed json",
                    usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, total_token_count=15),
                )
            )

    cfg = GeminiConfig(api_key=SecretStr("test-key"), model="gemini-3.5-flash-lite")
    adapter = GeminiAdapter(config=cfg, client=_BadClient(), sleep_fn=lambda _: None)
    tracker = UsageTracker()
    res = synthesize_case_creative(b01, cands, allocs, unalloc, summary, adapter, tracker=tracker)

    assert res.synthesis_status == "failed"
    assert res.creative_confidence == "LOW"
    assert res.creative_recommendations == []
    assert res.error_message is not None
    assert tracker.failed_calls == 1
    # Financial allocations remain intact
    assert len(allocs) == 2 and unalloc == 15
