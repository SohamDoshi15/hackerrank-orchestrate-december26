from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from allocator import allocate_budget
from loader import DatasetLoader
from metrics import compute_case_candidates
from nl_schema import (
    ExtractedIncentiveRule,
    ExtractedPerAdContribution,
    ExtractedReservationOption,
    NLInstructionExtraction,
)
from nl_validator import validate_nl_extractions
from verifier import verify_case_decision

LOADER = DatasetLoader()


def test_adversarial_swapped_contributions_in_question_rejected() -> None:
    # case_36: "$22 per qualifying unit for ad_09 and $25 for ad_11" -> swap 25 and 22
    bundle = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    swapped = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=25.0,
                effective_date="2026-12-15",
                original_text_evidence=bundle.request.question,
                entity_ref="ad_09",
                confidence="EXPLICIT",
            ),
            ExtractedPerAdContribution(
                value_usd=22.0,
                effective_date="2026-12-15",
                original_text_evidence=bundle.request.question,
                entity_ref="ad_11",
                confidence="EXPLICIT",
            ),
        ]
    )
    v = validate_nl_extractions(bundle, swapped)
    assert v.per_ad_contributions == {}
    assert len(v.rejected_items) == 2
    assert all(i.validation_status == "REJECTED" for i in v.validated_extraction.per_ad_contributions)


def test_adversarial_swapped_ad_limits_quotation_wrong_entity_rejected() -> None:
    # case_59: ad_101 has $9.20, ad_102 has $6.30 -> attach ad_102's real quote to ad_101
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    lim_102 = next(lim for (_, aid), lim in bundle.ad_limits.items() if aid == "ad_102")
    swapped = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=6.30,
                original_text_evidence=lim_102.reason,
                entity_ref="ad_101",
                confidence="EXPLICIT",
            )
        ]
    )
    v = validate_nl_extractions(bundle, swapped)
    assert v.per_ad_contributions == {}
    assert v.validated_extraction.per_ad_contributions[0].validation_status == "REJECTED"


def test_adversarial_swap_reservation_price_and_contribution_rejected() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    lim_101 = next(lim for (sid, aid), lim in bundle.ad_limits.items() if aid == "ad_101")
    swapped = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=135.0,  # booking price put in contribution
                original_text_evidence=lim_101.reason,
                entity_ref="ad_101",
                confidence="EXPLICIT",
            )
        ],
        reservation_mode=True,
        reservation_options=[
            ExtractedReservationOption(
                reservation_price_usd=9.20,  # contribution put in reservation_price
                original_text_evidence=lim_101.reason,
                entity_ref="ad_101",
                confidence="EXPLICIT",
            )
        ],
    )
    v = validate_nl_extractions(bundle, swapped)
    assert v.per_ad_contributions == {}
    assert v.reservation_prices == {}
    assert v.reservation_mode is False
    assert len(v.rejected_items) == 2


def test_adversarial_incentive_cost_in_wrong_field_and_disabled_subtraction_rejected() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    bad = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=0.55,
                original_text_evidence="subtract the per-order incentive in this request",
                entity_ref="ad_101",
                confidence="EXPLICIT",
            )
        ],
        incentive_rule=ExtractedIncentiveRule(
            apply_incentive_subtraction=False,
            incentive_cost_usd=0.55,
            original_text_evidence="subtract the per-order incentive in this request",
            confidence="EXPLICIT",
        ),
    )
    v = validate_nl_extractions(bundle, bad)
    assert v.per_ad_contributions == {}
    assert v.validated_extraction.incentive_rule is not None
    assert v.validated_extraction.incentive_rule.validation_status == "REJECTED"


def test_adversarial_ungrounded_effective_date_and_unauthorized_ad_rejected() -> None:
    bundle = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    bad = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=22.0,
                effective_date="2026-12-14",  # not in question
                original_text_evidence=bundle.request.question,
                entity_ref="ad_09",
                confidence="EXPLICIT",
            ),
            ExtractedPerAdContribution(
                value_usd=25.0,
                effective_date="2026-12-15",
                original_text_evidence=bundle.request.question,
                entity_ref="ad_999",  # unauthorized ad
                confidence="EXPLICIT",
            ),
        ]
    )
    v = validate_nl_extractions(bundle, bad)
    assert v.per_ad_contributions == {}
    assert len(v.rejected_items) == 2


def test_verifier_independently_catches_swapped_reservation_provenance() -> None:
    # Even if BOTH metrics.py and verifier.py are passed swapped NL values, verifier checks bundle.ad_limits
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    swapped_contribs = {"ad_101": 6.30, "ad_102": 9.20}
    res_prices = {"ad_101": 135.0, "ad_102": 135.0}
    cands = compute_case_candidates(
        bundle,
        per_ad_contributions=swapped_contribs,
        reservation_mode=True,
        reservation_prices=res_prices,
    )
    allocs, unalloc = allocate_budget(bundle.request, cands)
    errs = verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=swapped_contribs,
        reservation_mode=True,
        reservation_prices=res_prices,
    )
    assert any("mismatches ad_limits contribution" in e for e in errs)
