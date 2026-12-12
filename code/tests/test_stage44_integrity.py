from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from allocator import allocate_budget
from llm_adapter import MockLLMAdapter
from loader import DatasetLoader
from metrics import compute_case_candidates
from nl_schema import (
    ExtractedPerAdContribution,
    ExtractedTextRule,
    NLInstructionExtraction,
)
from nl_validator import validate_nl_extractions
from verifier import verify_case_decision

LOADER = DatasetLoader()


def test_missing_or_rejected_incentive_rule_blocks_allocation() -> None:
    bundle = LOADER.load_case_bundle("case_145", "marketing_requests.csv")
    interp, _ = MockLLMAdapter().interpret_case(bundle)
    # Remove incentive_rule (simulating missing/rejected incentive rule)
    interp.nl_extractions.incentive_rule = None
    validated = validate_nl_extractions(bundle, interp.nl_extractions)
    assert validated.incentive_rule_verified is False

    cands = compute_case_candidates(
        bundle,
        per_ad_contributions=validated.per_ad_contributions,
        reservation_mode=validated.reservation_mode,
        reservation_prices=validated.reservation_prices,
        incentive_rule_verified=validated.incentive_rule_verified,
    )
    assert all(c.primary.status == "unavailable" and c.primary.value is None for c in cands)
    allocs, unalloc = allocate_budget(bundle.request, cands)
    assert allocs == []
    assert unalloc == bundle.request.budget_usd
    assert (
        verify_case_decision(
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
        == []
    )


def test_incorrect_incentive_subtraction_caught_by_verifier() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    interp, _ = MockLLMAdapter().interpret_case(bundle)
    validated = validate_nl_extractions(bundle, interp.nl_extractions)
    cands = compute_case_candidates(
        bundle,
        per_ad_contributions=validated.per_ad_contributions,
        reservation_mode=validated.reservation_mode,
        reservation_prices=validated.reservation_prices,
        incentive_rule_verified=validated.incentive_rule_verified,
    )
    # Corrupt primary.value to omit incentive subtraction
    cands[0].primary.value = float(cands[0].primary.value or 0) + 10.0
    allocs, unalloc = allocate_budget(bundle.request, cands)
    errs = verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=validated.per_ad_contributions,
        reservation_mode=validated.reservation_mode,
        reservation_prices=validated.reservation_prices,
        incentive_rule_verified=validated.incentive_rule_verified,
    )
    assert any("Corrupted projected net_value" in e for e in errs)


def test_tampered_validated_params_and_wrong_ad_or_res_price_caught_by_verifier() -> None:
    # 1. Wrong ad contribution assigned to another ad in case_36 (non-reservation)
    b36 = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    tampered_36 = {"ad_09": 25.0, "ad_11": 22.0}
    cands_36 = compute_case_candidates(b36, per_ad_contributions=tampered_36)
    allocs_36, unalloc_36 = allocate_budget(b36.request, cands_36)
    errs_36 = verify_case_decision(b36, cands_36, allocs_36, unalloc_36, per_ad_contributions=tampered_36)
    assert any("mismatches question terms" in e for e in errs_36)

    # 2. Wrong reservation price in case_59
    b59 = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    tampered_res = {"ad_101": 99.0, "ad_102": 135.0}
    cands_59 = compute_case_candidates(
        b59,
        per_ad_contributions={"ad_101": 9.2, "ad_102": 6.3},
        reservation_mode=True,
        reservation_prices=tampered_res,
        incentive_rule_verified=True,
    )
    allocs_59, unalloc_59 = allocate_budget(b59.request, cands_59)
    errs_59 = verify_case_decision(
        b59,
        cands_59,
        allocs_59,
        unalloc_59,
        per_ad_contributions={"ad_101": 9.2, "ad_102": 6.3},
        reservation_mode=True,
        reservation_prices=tampered_res,
        incentive_rule_verified=True,
    )
    assert any("mismatches ad_limits booking price" in e for e in errs_59)


def test_post_as_of_effective_date_and_fabricated_provenance_in_verifier() -> None:
    b36 = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    ext = NLInstructionExtraction(
        per_ad_contributions=[
            ExtractedPerAdContribution(
                value_usd=22.0,
                effective_date="2099-01-01",
                original_text_evidence=b36.request.question,
                entity_ref="ad_09",
                confidence="EXPLICIT",
            )
        ]
    )
    v = validate_nl_extractions(b36, ext)
    assert v.per_ad_contributions == {}

    # Fabricated future ad_limit in a copied bundle -> verifier catches
    b59 = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    first_key = next(iter(b59.ad_limits))
    bad_limits = dict(b59.ad_limits)
    bad_limits[first_key] = b59.ad_limits[first_key].model_copy(update={"reported_on": "2099-01-01"})
    b59_bad = b59.model_copy(update={"ad_limits": bad_limits})
    errs = verify_case_decision(b59_bad, [], [], b59_bad.request.budget_usd)
    assert any("exceeds as_of" in e for e in errs)


def test_valid_financials_with_unresolved_non_financial_extraction_still_succeeds() -> None:
    b36 = LOADER.load_case_bundle("case_36", "marketing_requests.csv")
    interp, _ = MockLLMAdapter().interpret_case(b36)
    interp.nl_extractions.creative_instructions.append(
        ExtractedTextRule(
            value="Change headline",
            original_text_evidence="Nonexistent creative instruction text",
            confidence="EXPLICIT",
        )
    )
    validated = validate_nl_extractions(b36, interp.nl_extractions)
    assert validated.per_ad_contributions == {"ad_09": 22.0, "ad_11": 25.0}
    assert len(validated.rejected_items) == 1

    cands = compute_case_candidates(b36, per_ad_contributions=validated.per_ad_contributions)
    allocs, unalloc = allocate_budget(b36.request, cands)
    assert len(allocs) >= 1
    assert verify_case_decision(
        b36,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=validated.per_ad_contributions,
        validated_params=validated,
    ) == []
