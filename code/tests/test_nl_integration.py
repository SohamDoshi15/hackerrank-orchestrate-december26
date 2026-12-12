from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from allocator import allocate_budget
from llm_adapter import MockLLMAdapter, UsageTracker
from loader import DatasetLoader
from metrics import compute_case_candidates
from nl_schema import (
    ExtractedPerAdContribution,
    ExtractedReservationOption,
    NLInstructionExtraction,
)
from nl_validator import validate_nl_extractions
from verifier import verify_case_decision

LOADER = DatasetLoader()
ALL_SCORED = LOADER.load_all_requests("marketing_requests.csv")
NL_NET_VALUE_CASES = [r for r in ALL_SCORED if r.objective == "net_value" and r.outcome_value_usd is None]
RESERVATION_CASES = [r for r in NL_NET_VALUE_CASES if r.incentive_cost_usd is not None]


def test_nl_net_value_count_and_reservation_count() -> None:
    assert len(NL_NET_VALUE_CASES) == 16
    assert len(RESERVATION_CASES) == 10


@pytest.mark.parametrize("req", NL_NET_VALUE_CASES, ids=[r.case_id for r in NL_NET_VALUE_CASES])
def test_all_16_nl_net_value_cases(req) -> None:
    bundle = LOADER.load_case_bundle(req.case_id, "marketing_requests.csv")
    adapter = MockLLMAdapter()
    tracker = UsageTracker()

    interp, usage = adapter.interpret_case(bundle)
    tracker.add(usage)
    assert tracker.total_calls == 1
    assert tracker.total_tokens > 0

    validated = validate_nl_extractions(bundle, interp.nl_extractions)
    assert len(validated.per_ad_contributions) >= 1
    assert validated.rejected_items == []

    if req.incentive_cost_usd is not None:
        assert validated.reservation_mode is True
        assert len(validated.reservation_prices) >= 1

    cands = compute_case_candidates(
        bundle,
        per_ad_contributions=validated.per_ad_contributions,
        reservation_mode=validated.reservation_mode,
        reservation_prices=validated.reservation_prices,
        incentive_rule_verified=validated.incentive_rule_verified,
    )
    allocs, unalloc = allocate_budget(req, cands)
    errs = verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=validated.per_ad_contributions,
        reservation_mode=validated.reservation_mode,
        reservation_prices=validated.reservation_prices,
        incentive_rule_verified=validated.incentive_rule_verified,
        validated_params=validated,
    )
    assert errs == [], f"{req.case_id} verifier errors: {errs}"


def test_reject_ambiguous_fabricated_conflicting_and_future_extractions() -> None:
    bundle = LOADER.load_case_bundle("case_36", "marketing_requests.csv")

    # Ambiguous + Fabricated + Conflicting + Future effective date
    bad_ext = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=22.0,
                effective_date="2026-12-15",
                original_text_evidence="$22 per qualifying unit for ad_09",
                entity_ref="ad_09",
                confidence="AMBIGUOUS",
            ),
            ExtractedPerAdContribution(
                value_usd=99.0,
                effective_date="2026-12-15",
                original_text_evidence="completely fabricated sentence not in bundle",
                entity_ref="ad_11",
                confidence="EXPLICIT",
            ),
            ExtractedPerAdContribution(
                value_usd=25.0,
                effective_date="2099-01-01",
                original_text_evidence="$25 for ad_11",
                entity_ref="ad_11",
                confidence="EXPLICIT",
            ),
        ]
    )
    validated = validate_nl_extractions(bundle, bad_ext)
    assert validated.per_ad_contributions == {}
    assert all(i.validation_status == "REJECTED" for i in validated.validated_extraction.per_ad_contributions)

    # Unverified/rejected values must force abstention (unavailable -> $0 allocated)
    cands = compute_case_candidates(bundle, per_ad_contributions=validated.per_ad_contributions)
    allocs, unalloc = allocate_budget(bundle.request, cands)
    assert allocs == []
    assert unalloc == bundle.request.budget_usd

    # Conflicting values for the same ad_id must both be rejected
    conflict_ext = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=22.0,
                original_text_evidence="$22 per qualifying unit for ad_09",
                entity_ref="ad_09",
                confidence="EXPLICIT",
            ),
            ExtractedPerAdContribution(
                value_usd=25.0,
                original_text_evidence="$25 for ad_11",
                entity_ref="ad_09",
                confidence="EXPLICIT",
            ),
        ]
    )
    v_conf = validate_nl_extractions(bundle, conflict_ext)
    assert "ad_09" not in v_conf.per_ad_contributions
    assert all(i.validation_status == "REJECTED" for i in v_conf.validated_extraction.per_ad_contributions)


def test_reject_cross_client_and_peer_entity_refs() -> None:
    bundle = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    peer_ads = [a.ad_id for a in bundle.ads if a.ad_source == "peer"]
    cross_ad = "ad_9999"

    bad_ext = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=22.0,
                original_text_evidence="$22 per qualifying unit for ad_09",
                entity_ref=cross_ad,
                confidence="EXPLICIT",
            ),
        ],
        reservation_mode=True,
        reservation_options=[
            ExtractedReservationOption(
                reservation_price_usd=125.0,
                scope_id="scope_99999",
                original_text_evidence="$125 block",
                entity_ref=peer_ads[0] if peer_ads else "ad_09",
                confidence="EXPLICIT",
            )
        ],
    )
    validated = validate_nl_extractions(bundle, bad_ext)
    assert validated.per_ad_contributions == {}
    assert validated.reservation_prices == {}
    assert validated.reservation_mode is False
    assert len(validated.rejected_items) == 2


def test_verifier_catches_corrupted_extracted_financials() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    interp, _ = MockLLMAdapter().interpret_case(bundle)
    validated = validate_nl_extractions(bundle, interp.nl_extractions)

    # Compute candidates using corrupted contribution, then verify against true validated params
    corrupted_contribs = {k: v + 50.0 for k, v in validated.per_ad_contributions.items()}
    cands = compute_case_candidates(
        bundle,
        per_ad_contributions=corrupted_contribs,
        reservation_mode=validated.reservation_mode,
        reservation_prices=validated.reservation_prices,
    )
    allocs, unalloc = allocate_budget(bundle.request, cands)
    errs = verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=validated.per_ad_contributions,
        reservation_mode=validated.reservation_mode,
        reservation_prices=validated.reservation_prices,
    )
    assert any("Corrupted projected net_value" in e for e in errs)
