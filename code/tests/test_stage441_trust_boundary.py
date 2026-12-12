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
from nl_validator import validate_nl_extractions
from verifier import verify_case_decision

LOADER = DatasetLoader()


def test_boolean_tampering_incentive_rule_verified_caught() -> None:
    bundle = LOADER.load_case_bundle("case_145", "marketing_requests.csv")
    interp, _ = MockLLMAdapter().interpret_case(bundle)
    assert interp.nl_extractions.incentive_rule is not None
    interp.nl_extractions.incentive_rule.confidence = "AMBIGUOUS"

    vp = validate_nl_extractions(bundle, interp.nl_extractions)
    assert vp.incentive_rule_verified is False

    # Manually flip boolean to True
    tampered = vp.model_copy(deep=True)
    tampered.incentive_rule_verified = True

    cands = compute_case_candidates(
        bundle,
        per_ad_contributions=tampered.per_ad_contributions,
        reservation_mode=tampered.reservation_mode,
        reservation_prices=tampered.reservation_prices,
        incentive_rule_verified=tampered.incentive_rule_verified,
    )
    allocs, unalloc = allocate_budget(bundle.request, cands)
    errs = verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=tampered.per_ad_contributions,
        reservation_mode=tampered.reservation_mode,
        reservation_prices=tampered.reservation_prices,
        incentive_rule_verified=tampered.incentive_rule_verified,
        validated_params=tampered,
    )
    assert any("Tampered incentive_rule_verified=True" in e for e in errs)


def test_financial_parameter_and_provenance_tampering_caught() -> None:
    bundle = LOADER.load_case_bundle("case_59", "marketing_requests.csv")
    interp, _ = MockLLMAdapter().interpret_case(bundle)
    vp = validate_nl_extractions(bundle, interp.nl_extractions)

    # 1. Tamper per-ad contribution value
    t_contrib = vp.model_copy(deep=True)
    t_contrib.per_ad_contributions["ad_101"] = 99.0
    cands = compute_case_candidates(
        bundle,
        per_ad_contributions=t_contrib.per_ad_contributions,
        reservation_mode=t_contrib.reservation_mode,
        reservation_prices=t_contrib.reservation_prices,
        incentive_rule_verified=t_contrib.incentive_rule_verified,
    )
    allocs, unalloc = allocate_budget(bundle.request, cands)
    errs = verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=t_contrib.per_ad_contributions,
        reservation_mode=t_contrib.reservation_mode,
        reservation_prices=t_contrib.reservation_prices,
        incentive_rule_verified=t_contrib.incentive_rule_verified,
        validated_params=t_contrib,
    )
    assert any("mismatches ad_limits contribution" in e for e in errs)

    # 2. Tamper reservation price
    t_res = vp.model_copy(deep=True)
    t_res.reservation_prices["ad_101"] = 100.0
    errs_res = verify_case_decision(
        bundle,
        cands,
        allocs,
        unalloc,
        per_ad_contributions=t_res.per_ad_contributions,
        reservation_mode=t_res.reservation_mode,
        reservation_prices=t_res.reservation_prices,
        incentive_rule_verified=t_res.incentive_rule_verified,
        validated_params=t_res,
    )
    assert any("mismatches ad_limits booking price" in e for e in errs_res)

    # 3. Tamper incentive_rule cost/subtraction while keeping incentive_rule_verified=True
    t_inc = vp.model_copy(deep=True)
    assert t_inc.validated_extraction.incentive_rule is not None
    t_inc.validated_extraction.incentive_rule.apply_incentive_subtraction = False
    errs_inc = verify_case_decision(
        bundle, [], [], bundle.request.budget_usd, validated_params=t_inc
    )
    assert any("Tampered incentive_rule_verified=True" in e for e in errs_inc)

    # 4. Tamper effective_date to post-as_of and validation_status to VERIFIED
    t_date = vp.model_copy(deep=True)
    t_date.validated_extraction.per_ad_contributions[0].effective_date = "2099-01-01"
    t_date.validated_extraction.per_ad_contributions[0].validation_status = "VERIFIED"
    errs_date = verify_case_decision(
        bundle, [], [], bundle.request.budget_usd, validated_params=t_date
    )
    assert any("Post-as_of effective_date" in e for e in errs_date)

    # 5. Tamper validation_status on AMBIGUOUS item
    t_amb = vp.model_copy(deep=True)
    t_amb.validated_extraction.per_ad_contributions[0].confidence = "AMBIGUOUS"
    t_amb.validated_extraction.per_ad_contributions[0].validation_status = "VERIFIED"
    errs_amb = verify_case_decision(
        bundle, [], [], bundle.request.budget_usd, validated_params=t_amb
    )
    assert any("Ambiguous per_ad_contribution marked VERIFIED" in e for e in errs_amb)
